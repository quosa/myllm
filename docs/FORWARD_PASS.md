# One forward pass, from `nn.Module` down to GPU kernels

This document follows **one forward pass** of `model.py` through four levels of abstraction:

1. **the outline**: what a transformer does, in words
2. **`mlx.nn` code**: the modules and `mx.` calls in `model.py` that do it
3. **MLX graph primitives**: the lazy graph MLX builds from that code before anything runs
4. **Metal compute kernels**: the GPU programs that actually execute

Every name and count below comes from a real run of
[`profiling/trace_forward.py`](../profiling/trace_forward.py) on a deliberately tiny model: 1 layer,
2 heads, `n_embd` 64, a 16-token vocabulary, a 4-token prompt, random weights. It's small enough
that the whole pass fits on one screen, but it contains every operation the full-size model uses.
Reproduce it with:

```bash
python profiling/trace_forward.py               # level 3: the graph -> profiling/out/forward.svg
python profiling/trace_forward.py --kernels     # + level 4: which Metal kernels ran (Instruments)
python profiling/trace_forward.py --capture     # + profiling/out/forward.gputrace (Xcode, press Replay)
python profiling/trace_forward.py --layers 2    # watch the graph grow
```

---

## Level 1 — the outline

```
input text
  │  tokenizer (Python, CPU: not part of the model)
  ▼
token ids                     (B, T)          integers, e.g. [[1, 2, 3, 4]]
  │
embeddings                    (B, T, C)       one learned vector per token id
  │
  │   ┌─────────────────────────────────────────┐   ┐
  ├──►│ RMSNorm (ln1)                           │   │  one Block,
  │   │ RoPE + multi-head attention             │   │  repeated n_layer times
  │   └────────────────────┬────────────────────┘   │
  + ◄──────────────────────┘  residual              │
  │   ┌─────────────────────────────────────────┐   │
  ├──►│ RMSNorm (ln2)                           │   │
  │   │ MLP (up → GELU → down)                  │   │
  │   └────────────────────┬────────────────────┘   │
  + ◄──────────────────────┘  residual              ┘
  │
RMSNorm (ln_f)                (B, T, C)
  │
output layer (tied)           (B, T, vocab)   logits: one score per vocabulary entry
  │  softmax + sampling (sample.py: not part of the model either)
  ▼
next token
```

That's the outline you suggested, and it's right. Three details worth adding:

- **Tokenizing happens outside the model, and so does sampling.** The model takes integer ids and returns
  logits. The tokenizer (`data.py` / `bpe.py`) and the softmax + top-k/top-p sampling (`sample.py`)
  run in Python around it.
- **RoPE is part of attention, not a step of its own.** It rotates only Q and K, inside
  `CausalSelfAttention`. The residual stream `x` is never rotated, which is why there is no
  "add position embeddings" step after the token embeddings.
- **The output layer has no weights of its own.** It reuses the embedding matrix ("tied"):
  `token_emb.as_linear(x)` computes `x · Eᵀ`, scoring each position against every token's
  embedding.

The norm-before-sublayer placement shown above (`x + attn(norm(x))`) is called **pre-norm**.

---

## Between the levels: how MLX code becomes GPU work

Before the table, here's the conceptual layer that connects Python to the GPU. If you've written a
renderer, most of it will look familiar.

```
 Python: model(idx)            builds a GRAPH of primitives; nothing runs  (lazy evaluation)
           │
 mx.eval(logits)               walks the graph in dependency order and, for each primitive:
           │
           ├─ views (Reshape, Transpose, Broadcast, Split ...)
           │     → no GPU work: a new shape/strides header over the SAME buffer
           │
           └─ compute primitives (AddMM, Softmax, RMSNorm ...)
                 → picks a Metal kernel specialized for this dtype, layout and shape
                   (the name encodes it: steel_gemm_fused_nt_float32_..._bm64_bn64, vv_Addfloat32)
                 → gets that kernel's compute PIPELINE STATE (compiled once, then cached)
                 → encodes a DISPATCH into the current compute command encoder:
                       setComputePipelineState + setBuffer(inputs, output) + dispatchThreadgroups
           │
 command buffer committed      the GPU runs the dispatches in order
           │
 mx.eval returns               after waiting for the buffer to complete (the "sync")
```

| Metal / MLX concept | renderer analogy | in this model |
|---|---|---|
| `MTLBuffer` | a vertex/constant buffer | each `mx.array`'s memory. On Apple silicon the CPU and GPU share it (unified memory), so there are no uploads or downloads |
| compute pipeline state | a compiled shader / PSO | one per kernel name in the Level 4 column. Built on first use, which is why the first forward pass is slower |
| dispatch (`dispatchThreadgroups`) | a draw call | one compute primitive, e.g. one matmul |
| threadgroup | a workgroup / tile | e.g. `bm64_bn64`: one threadgroup computes a 64×64 tile of a matmul's output |
| compute command encoder | a render pass | MLX records a run of dispatches into one encoder |
| command buffer | a frame's command buffer | the unit committed to the GPU queue. For this tiny pass, Instruments shows a command buffer with a single compute encoder |
| `mx.eval` | waiting on a fence / present | the CPU blocks until the GPU finishes |

Two consequences you've already met in the profilers:

- **Per-dispatch overhead dominates small models.** This pass encodes a few dozen dispatches, each
  doing almost no math. That is why `profiling/profile_infer.py` measured about 1 ms per forward pass
  regardless of prompt length: the time goes to encoding, launching and syncing, not to arithmetic.
- **Views are free; copies aren't.** Reshape and transpose cost nothing until a kernel needs the
  data *contiguous*, and then MLX inserts a copy kernel (`g3_copy`) or a "general" strided variant
  of the kernel (`g2_`/`g3_` prefixes).

### Reading a kernel name

MLX's kernel names describe themselves:

| part | meaning |
|---|---|
| `v_` | unary op on a contiguous array (`v_Cosfloat32float32`) |
| `vv_` | binary op, both inputs contiguous (`vv_Addfloat32`) |
| `vs_` / `sv_` | binary op, vector ∘ scalar / scalar ∘ vector (`vs_Multiplyfloat32` for `att * hd**-0.5`) |
| `g2_` / `g3_` / `gg2_` | "general": strided, non-contiguous inputs of rank 2/3. Slower than the contiguous variant |
| `steel_gemm_…` | MLX's matrix-multiply kernels ("steel" is the matmul kernel family) |
| `_nt` / `_nn` | whether the second matrix is read transposed (`nt` = A·Bᵀ) or not (`nn` = A·B) |
| `bm64_bn64_bk16` | the tile: 64×64 output per threadgroup, stepping 16 along the inner dimension |
| `use_out_source_t` | the kernel also adds a third input to the result: the **bias**, fused into the matmul |
| `splitk` | the inner dimension is split across threadgroups and the partial sums added by an `accum` kernel |
| `float32` / `bfloat16` | the dtype. Run `--medium`-style bf16 and every name changes |
| `Ef4BroadcastBAFf4Divide…Erf…` | a kernel **generated at run time** by `mx.compile`, which fused a chain of elementwise ops into one |

---

## Levels 2–4 — the map

Every row is a step of the outline. **Level 2** is the code from `model.py`, **level 3** is the
compute primitives in the MLX graph (from `profiling/out/forward.dot`), and **level 4** is the Metal
kernels that ran them. In this run the graph had **101 primitives: 43 compute + 58 views**, and the
GPU used **26 distinct kernels**.

| outline step | level 2: `mlx.nn` code | level 3: MLX primitives | level 4: Metal kernel(s) |
|---|---|---|---|
| **embeddings** | `self.token_emb(idx)` (`nn.Embedding`) | `Gather` | `gatherfloat32int32_1_2_int`: copy row `id` of the table for each token |
| **RMSNorm** (`ln1`) | `self.ln1(x)` (`nn.RMSNorm`) | `RMSNorm` | `rmsfloat32`: the whole norm (square, mean, rsqrt, scale) in **one** kernel |
| **attention: Q, K, V** | `self.qkv(x)` (`nn.Linear` C→3C) then `mx.split`, `reshape`, `transpose` | `AddMM`, then views `Split`/`Reshape`/`Transpose` | `steel_gemm_fused_nt_…use_out_source_t…`: x·Wᵀ **+ bias** in one kernel. The split into q/k/v and heads is free |
| **RoPE tables** | `rope_tables(T, hd, base)` | `Arange`, `Negative`, `Divide`, `Power`, `Multiply`, `Cos`, `Sin` | `arangefloat32`, `v_Negativefloat32float32`, `vs_Dividefloat32`, `sv_Powerfloat32`, `v_Cos…`, `v_Sin…`: **recomputed on every forward pass, in every layer** |
| **RoPE rotation** (q and k) | `apply_rope`: `mx.split`, `x1*cos - x2*sin`, `x2*cos + x1*sin`, `mx.concatenate` | `Multiply` ×4, `Subtract`, `Add`, `Concatenate` (per tensor) | `g2_`/`g3_Multiplyfloat32` (strided: the halves are views), `vv_Subtractfloat32`, `vv_Addfloat32`, `gg2_copyfloat32float32` (the concatenate) |
| **scores Q·Kᵀ/√d** | `(q @ mx.swapaxes(k, -2, -1)) * hd**-0.5` | `Matmul`, `Multiply` | `steel_gemm_fused_nt_…` (no bias: `use_out_source_n`), `vs_Multiplyfloat32` |
| **causal mask** | `mx.arange`, `k_pos <= q_pos`, `mx.where(mask, att, -inf)` | `Arange` ×2, `Add`, `LessEqual`, `Select` | `arangeint32`, `vs_Addint32`, `g2_LessEqualint32`, `g2_Selectfloat32` |
| **softmax** | `mx.softmax(att, axis=-1)` | `Softmax` | `block_softmax_float32`: max, exp, sum and divide for a row in one kernel |
| **weights · V** | `att @ v` | `Matmul` | `steel_gemm_fused_nn_…` |
| **merge heads** | `y.transpose(0, 2, 1, 3).reshape(B, T, C)` | `Transpose`, `Reshape` | `g3_copyfloat32float32`: the **one** reshape that has to copy, because the transposed data isn't contiguous |
| **output projection** | `self.proj(y)` (`nn.Linear` C→C) | `AddMM` | `steel_gemm_fused_nt_…use_out_source_t…` (the same kernel as qkv) |
| **residual** | `x = x + self.attn(...)` | `Add` | `vv_Addfloat32` |
| **RMSNorm** (`ln2`) | `self.ln2(x)` | `RMSNorm` | `rmsfloat32` |
| **MLP up** | `self.up(x)` (`nn.Linear` C→4C) | `AddMM` | `steel_gemm_fused_nt_…use_out_source_t…` |
| **GELU** | `nn.gelu(h)` | `Compiled(Broadcast, Divide, Erf, Add, Multiply …)` | `Ef4BroadcastBAFf4DivideAEGf4ErfF…_contiguous`: `nn.gelu` is wrapped in `mx.compile`, so its formula `x·½(1+erf(x/√2))` becomes **one generated kernel** |
| **MLP down** | `self.down(h)` (`nn.Linear` 4C→C) | `AddMM` | `steel_gemm_splitk_nt_…` + `steel_gemm_splitk_accum_…_axbpy`: a long inner dimension (256) and a small output, so MLX **splits K** across threadgroups and sums the parts (plus the bias) in a second kernel |
| **residual** | `x = x + self.ffn(...)` | `Add` | `vv_Addfloat32` |
| **RMSNorm** (`ln_f`) | `self.ln_f(x)` | `RMSNorm` | `rmsfloat32` |
| **output layer** | `self.token_emb.as_linear(x)` | views `Flatten`, `Transpose`, then `Matmul` | `steel_gemm_fused_nt_…`: x·Eᵀ against the **same** embedding table the first row gathered from |

### What the map shows

- **Most of the graph is free.** 58 of 101 primitives are views (`Reshape`, `Transpose`,
  `Broadcast`, `ExpandDims`, `Split` …). The heads in multi-head attention are pure bookkeeping:
  `(B, T, C)` → `(B, n_head, T, hd)` is a different set of strides over the same memory.
- **The math lives in a handful of matmuls.** Six per layer (`qkv`, Q·Kᵀ, weights·V, `proj`, `up`,
  `down`), plus the output layer once. In a large model these are nearly all the run time. In this tiny
  one they're about as cheap as the elementwise kernels.
- **Fusion happens at three places:**
  1. *Hand-written fused kernels:* `RMSNorm` and `Softmax` are single kernels, not chains of ops.
  2. *Epilogue fusion:* the bias of `nn.Linear` is added inside the matmul (`AddMM`, `use_out_source_t`).
  3. *JIT fusion:* `mx.compile` turns a chain of elementwise ops into one generated kernel (GELU here;
     the whole training step in `train.py`).
- **The kernel depends on the shape.** `up` (K=64) and `down` (K=256) are the same `nn.Linear`, but
  they get different kernels: plain tiled GEMM vs split-K. Change `--embd` or `--tokens` and the
  choices change too.
- **Cheap wins are visible.** The RoPE table chain (arange → negate → divide → power → outer
  product → cos/sin) is recomputed in every layer of every
  forward pass. Caching it once per model would remove it. The `g2_`/`g3_` strided variants show
  where non-contiguous data costs a little extra.
- **Layers repeat the same kernels.** With `--layers 2` the graph grows from 101 to 195 primitives,
  but the set of kernels stays the same: each layer encodes the same dispatches again with
  different buffers.

### Decode: one token turns every matmul into a `gemv`

The map above is a 4-token prompt. Run `python profiling/trace_forward.py --tokens 1 --kernels`
(one token, as in a decode step) and all the `steel_gemm_*` kernels are replaced by **`gemv`**,
matrix × vector:

| kernel | is |
|---|---|
| `gemv_float32_…_axpby1` | `nn.Linear` (`qkv`, `proj`, `up`, `down`). `axpby` is BLAS for α·A·x + β·y, and `1` = with the bias |
| `gemv_float32_…_axpby0` | no bias: Q·Kᵀ and the tied output head |
| `gemv_t_float32_…` | the matrix read transposed: attention weights · V |

The `tm1`/`tm4` variants are tile sizes picked for the shape.

A `gemv` reads every weight from memory once and does a single multiply-add with it, so its speed
is set by **memory bandwidth**, not arithmetic. That's the "decode is bandwidth-bound" rule, visible
in one kernel. Profiling `profiling/out/decode_step.gputrace` (Replay → Profile, 6-layer default
model) shows it:

- 279 dispatches, in compute encoders of ~51 commands each.
- `gemv_…_axpby1` alone is **199 µs = 42.6% of the step's GPU time** (≈ 470 µs total). The four
  `nn.Linear`s hold nearly all the weights (6 × 12·C² floats ≈ 10.6 MB), so that's ≈ **53 GB/s**
  (the Bandwidth counter peaks at ~88 GiB/s), about a tenth of what the M4 Max's memory can
  deliver. 192×768 matrices are too small to keep the whole GPU streaming.
- Everything else is small on the GPU: `rmsfloat32` 1.4%, softmax 1.1%, each RoPE-table kernel
  under 1%. Their real cost is on the CPU (encoding and launching, see the Time Profiler below).
- 470 µs of GPU work against ~1.1 ms per token of wall time (`profile_infer.py`): the GPU is busy
  less than half the time. Occupancy and ALU utilisation stay near zero between the bursts.

At a larger size the same `gemv` would run close to the bandwidth limit, and that's when 4-bit
weights (fewer bytes to read) start to pay off.

### Where to look next

- `open profiling/out/forward.svg`: the level 3 graph as a picture. Arrows show data dependencies,
  boxes are primitives.
- `open profiling/out/forward.gputrace`, then **Replay**: every dispatch of level 4 in order, with
  its pipeline, buffers (open them to see the actual q, k, v and attention numbers) and, after
  profiling, its GPU time. It needs Xcode's Metal Toolchain
  (`xcodebuild -downloadComponent MetalToolchain`). The file is about 95 MB because a capture
  snapshots every live buffer, not just the model's.
- Instruments, below: the same work as a **timeline**, CPU and GPU side by side.

---

## Recording a timeline in Instruments

A `.gputrace` is a single frozen step. To see a run *over time* (when the CPU encodes work, when the
GPU runs it, and the gaps in between) record it with Instruments' **Metal System Trace**. If
you've profiled a renderer, this is the same view.

### Set up a recording (once)

1. `open -a Instruments` and pick the **Metal System Trace** template.
2. **Target**: in the target menu at the top left, choose *Choose Target…* and set:
   - **Executable**: the real interpreter, `$(pyenv which python3)` (here
     `~/.pyenv/versions/myllm/bin/python3`) or `.venv/bin/python3`. Not the `python3` pyenv *shim*,
     which is a shell script: Instruments would trace bash.
   - **Arguments**: e.g. `profiling/profile_infer.py --quantize 0`, `profiling/profile_train.py
     --steps 20` or `profiling/trace_forward.py`. Keep runs short, because traces get big fast.
   - **Working directory**: the repo root.
3. **GPU counters** (optional, gives utilisation graphs): select the **Metal GPU Counters** track and,
   in its recording options at the bottom, pick a **counter set** (e.g. *Performance Limiters*;
   names vary by Xcode version). Without this, the run records only one useless counter.
4. File → **Save as Template…** keeps this setup. From the terminal you can then record with
   `xcrun xctrace record --template <your.tracetemplate> --launch -- <python> <script> …`

Or skip the UI and get the basic timeline (no counter set) from the terminal:

```bash
xcrun xctrace record --template 'Metal System Trace' --output profiling/out/infer.trace \
      --launch -- "$(pyenv which python3)" profiling/profile_infer.py --quantize 0 --decode_tokens 64
open profiling/out/infer.trace
```

### Reading it

From top to bottom, the tracks in a recording of `profile_infer.py` look like this:

| track | what it shows | in an MLX run |
|---|---|---|
| **Metal Application**: Encoder Time | when the CPU is *encoding* GPU commands | MLX's `eval_gpu` turning graph primitives into dispatches |
| **GPU** (M4 Max) | when the GPU *executes* your command buffers; expand it for the **Compute** channel | isolated spikes = warm-up and single small dispatches; a solid band = back-to-back passes |
| **Metal Resource Events** | GPU memory allocated over time | weights, activations, KV cache, MLX's buffer cache |
| **Display**, **Thermal State** | the window server's frames; chip temperature | not your work. "Nominal" = no throttling |
| **Time Profiler**: CPU Usage | sampled CPU call stacks (the bottom panel) | Python + MLX building and encoding the graph |

**The CPU side, the call tree.** Open
`python3 → … → mlx::core::eval → mlx::core::gpu::eval`. Its children are the **graph primitives
from the Level 3 column**, each with the CPU time spent encoding it. In one `profile_infer.py`
run: `gpu::eval` took 198 ms (38% of all samples), split into `binary_op_gpu_inplace` 54 ms
(every elementwise add/multiply: RoPE, mask, residuals), `AddMM::eval_gpu` 22 ms (the
`nn.Linear`s), `Matmul` 13 ms, `concatenate` 12 ms, `Arange` 9 ms (the RoPE tables and mask,
rebuilt every pass), then `Compiled`, `Softmax`, `Gather`, … This is the **submission cost** per
dispatch: the draw-call cost of a renderer. Most of the remaining samples are Python itself
running `model.py`.

**The GPU side.** Drag across the solid band of the GPU track to select a range, then switch the
bottom panel (the *Profile* dropdown) to the GPU/Metal views. You get command buffers and encoders
with their **GPU** durations. Compare them with the CPU time over the same range:

- GPU durations much shorter than the wall time, with holes in the GPU track → **CPU-submission-bound**
  (Python + encoding can't feed the GPU fast enough). This is the small model.
- a GPU track that's solid, and counters showing high shader-core/ALU utilisation → **GPU-bound**.
  Record `profiling/profile_train.py` to see the difference: the compiled step is fewer, bigger
  dispatches.
- Turn on the shader timeline in the GPU instrument's recording options to label each dispatch
  with its kernel (`steel_gemm_…`, `rmsfloat32`, …), the names from the Level 4 column.

**The GPU Counters tab** (in the track filter row at the top) holds the counter graphs over time:
utilisation, ALU, memory bandwidth, limiters. They only appear if you picked a counter set before
recording. For per-*kernel* counters, use the `.gputrace` instead: Replay → Profile.

### Two other gauges

- `sudo powermetrics --samplers gpu_power -i 500`: a live text readout of **GPU HW active residency**
  (the % of time the GPU is on), frequency and power, with no Xcode needed. Run it next to `train.py`.
- Xcode's GPU gauge in the debug navigator: only for apps launched from an Xcode scheme, so not
  practical for a Python script.

---

## Appendix A — SwiGLU instead of GELU

Most current LLMs (Llama, Qwen, Mistral …) use **SwiGLU** in the MLP instead of GELU. It's a *gated*
MLP: two parallel up-projections, one of them passed through SiLU and used to scale the other.

```python
# GELU MLP (this repo)                    # SwiGLU MLP (e.g. Llama)
h = nn.gelu(self.up(x))                   h = nn.silu(self.gate(x)) * self.up(x)
return self.down(h)                       return self.down(h)
```

- **One extra weight matrix** (`gate`). To keep the parameter count equal to a 4·C GELU MLP, the
  hidden size is usually about (8/3)·C instead of 4·C.
- **Graph and kernels** (measured the same way): the `gate` and `up` projections are two more
  `AddMM` → `steel_gemm_fused_nt…` dispatches; `nn.silu`, also wrapped in `mx.compile`, becomes one
  generated kernel `Bf4SigmoidACf4MultiplyAB_V…_contiguous` (x·sigmoid(x)); and the gating `*` is a
  `vv_Multiplyfloat32`.
- So compared with GELU it costs one more matmul and one more elementwise kernel per layer, in
  exchange for generally better quality at the same parameter count.
