# myllm — Architecture & Reference

A complete walkthrough of how `myllm` works, end to end. The source files are heavily
commented and meant to be read directly; this document is the map that ties them together and
the reference for every knob. If you only read one source file, read `model.py`.

`myllm` is a small, educational GPT written in Apple's [MLX](https://github.com/ml-explore/mlx).
It is a ~2024-era transformer (RoPE, RMSNorm, GELU (not SwiGLU!), KV cache) kept
deliberately tiny (~2.7M params by default) so it trains in minutes on an Apple-Silicon laptop.
Every design choice optimizes for *understanding* over performance.

## Contents

1. [The big picture](#1-the-big-picture)
2. [Data & tokenization](#2-data--tokenization)
3. [The model](#3-the-model-modelpy)
4. [Training (pretraining)](#4-training-trainpy)
5. [Sampling / generation](#5-sampling--generation-samplepy)
6. [Configuration reference](#6-configuration-reference-configpy)
7. [Checkpoint format](#7-checkpoint-format)
8. [Parameter budget](#8-parameter-budget)
9. [What's modern vs. GPT-2](#9-whats-modern-vs-gpt-2)
10. [Glossary](#10-glossary)

---

## 1. The big picture

An LLM is a function that, given a sequence of tokens, predicts the next one. Training nudges
that function until its predictions match real text; sampling runs it forward repeatedly to
generate.

```
text ──► tokenizer ──► token ids (integers)
                          │
                          ▼
              ┌───────────────────────────┐
              │ token embedding (B,T,C)    │  "what is each token?"
              └───────────────────────────┘
                          │   (position is injected later, inside attention, via RoPE)
                          ▼
              ┌───────────────────────────┐
              │  N × Transformer Block     │
              │   x += attn(rmsnorm(x))    │  tokens mix information
              │   x += ffn(rmsnorm(x))     │  each token "thinks"
              └───────────────────────────┘
                          │
                          ▼
                   final RMSNorm
                          │
                          ▼
              LM head (tied to token embedding) ──► logits (B,T,vocab)
                          │
            ┌─────────────┴──────────────┐
       training: cross-entropy      inference: sample next token, append, repeat
       vs. the true next token
```

Shapes are written throughout the code as `(B, T, C)`:

| symbol | meaning |
|--------|---------|
| `B` | batch size (sequences processed in parallel) |
| `T` | time / sequence length (number of tokens, ≤ `block_size`) |
| `C` | channels = `n_embd`, the width of the model |

MLX specifics that shape the code:

- **Unified memory, no devices.** MLX runs on the Apple-Silicon GPU automatically — there is no
  `.to(device)`. Arrays just live in one place.
- **Lazy evaluation.** Operations build a computation graph; nothing actually computes until you
  call `mx.eval(...)` (or pull a Python value out with `.item()` / `print`). The training and
  sampling loops call `mx.eval` at the points where work should happen.
- **A module is a dict.** Any `mx.array` attribute on an `nn.Module` is a trainable parameter.

---

## 2. Data & tokenization

> Files: `data.py`, `bpe.py`

A model never sees text — it sees integers. Tokenization is the bottom layer: text ↔ integers.

### Char-level tokenizer (default)

`CharTokenizer` (`data.py`) is maximally transparent: **one token = one character**. The
vocabulary is literally `sorted(set(text))`, so for TinyStories it's 91 unique characters.
`encode` maps a string to a list of ids; `decode` maps ids back. Unknown characters at sampling
time are silently dropped so a stray keystroke can't crash the prompt loop.

Pros: zero magic, tiny vocab. Con: the model spends its whole context window on individual
letters — `block_size = 128` only sees 128 characters.

### BPE tokenizer (optional)

Set `tokenizer = "bpe"` in `config.py` to use `bpe.py`, a from-scratch **byte-level
Byte-Pair Encoding** tokenizer (in the spirit of Karpathy's minbpe). The algorithm:

1. Start from the raw bytes of the text (256 base byte tokens).
2. Find the most frequent adjacent pair of tokens and **merge** it into one new token.
3. Repeat until the vocab reaches `bpe_vocab_size`.

So common chunks like `the`, `" and"`, `ing` become single tokens. One token now covers several
characters, and the same `block_size` stretches over far more text (~3.5× on TinyStories at
vocab 1024: 22.5M characters become 6.5M tokens). `decode` glues each token's bytes back together and UTF-8 decodes.

Key functions in `bpe.py`: `get_stats` (count adjacent pairs), `merge` (replace a pair),
`BPETokenizer.train` / `.encode` / `.decode`. Run `python bpe.py` for a standalone demo. The
algorithm is the naive one (pure Python), so merges are learned from the first `bpe_train_chars`
characters of the corpus only, then applied to all of it.

### Batching

`get_batch(data, block_size, batch_size)` (`data.py`) picks `batch_size` random start positions
in the corpus and gathers a `(batch_size, block_size)` grid of windows. The target `y` is simply
the input `x` shifted left by one: at every position `t`, the model must predict token `t+1`
from tokens `0..t`. That single shift is the entire supervised signal.

### Tokenized-corpus cache (memory-mapped)

`load_tokens` tokenizes the whole corpus **once** and writes the ids to a binary blob
(`<corpus>.<tokenizer>.tokens.bin`, uint16) plus a JSON sidecar, then returns a **`np.memmap`** of
it. Memory-mapping means the ids stay on disk and the OS pages in only the windows `get_batch`
actually samples — so a corpus larger than RAM still trains, and re-runs skip re-encoding. The
cache is keyed by a fingerprint of the tokenizer itself (a hash of its `to_meta()`: the char vocab
or the BPE merge list) plus the corpus length, and rebuilt automatically if either changes.
`get_batch` selects start positions with MLX's RNG (so `config.seed` still controls batching),
gathers those windows from the memmap, and moves just that small batch onto the GPU as int32.

### Training on your own data

`read_corpus` (`data.py`) picks the source in priority order: **(1)** if `config.data_dir` is set,
`build_corpus_from_dir` concatenates every text file under it matching `config.data_glob`
(sorted, blank-line-separated) into `data_path`; **(2)** else an existing `data_path` is read as-is;
**(3)** else `data_url` is downloaded (the TinyStories demo). Everything downstream (tokenize →
memmap cache → train) is unchanged, so dropping `.txt` files in a folder is the whole workflow.
Prefer `tokenizer="bpe"` for real prose/code — char-level wastes the context window on a big corpus.

### Serialization

Both tokenizers expose `to_meta()` (serialize) and `from_meta()` (rebuild), and
`data.load_tokenizer(meta)` dispatches on the saved `type` field. This is how `sample.py`
reconstructs the exact tokenizer from `ckpt.json` without re-reading the corpus.

---

## 3. The model (`model.py`)

The core file, written bottom to top. Below, each component in the order it appears. (For what each
line turns into on the GPU, see [`FORWARD_PASS.md`](FORWARD_PASS.md).)

### 3.1 Token embedding

`nn.Embedding(vocab_size, n_embd)` — a lookup table turning each token id into a learned
`C`-dimensional vector. There is **no position embedding table**; position is supplied by RoPE
inside attention (below).

### 3.2 RoPE — rotary position embeddings

Attention is order-blind: shuffle the tokens and the math is unchanged. RoPE injects position by
**rotating** each token's Query and Key vectors by an angle proportional to its position. Because
a rotation by angle `θ_i` followed by a dot product depends only on the *difference* of the two
positions, the model naturally perceives *relative distance* — and it generalizes to distances
it never saw at exactly that absolute position.

- `rope_tables(seq_len, head_dim, base)` precomputes `cos`/`sin` of the per-dimension-pair angles.
  Frequencies are geometrically spaced (`base^(-i/half)`): fast-spinning pairs first, slow last —
  like the hands of many clocks. `base` is `rope_base` (default 10000).
- `apply_rope(x, cos, sin)` applies the 2-D rotation to each dimension pair:
  `x1' = x1·cos − x2·sin`, `x2' = x2·cos + x1·sin`.

`head_dim` must be even (asserted) because RoPE rotates dimensions in pairs.

### 3.3 Causal self-attention (`CausalSelfAttention`)

The one mechanism that makes a transformer a transformer. Each token produces a **Query** ("what
am I looking for?"), a **Key** ("what do I offer?"), and a **Value** ("what do I pass on?"). A
token's new representation is a weighted average of the Values of all earlier tokens, weighted by
how well its Query matches each Key:

```
attention = softmax( Q · Kᵀ / √head_dim )      # (T, T), one row per token
output    = attention · V
```

- **Causal mask.** Each query at absolute position `p` may attend only to keys at positions
  `≤ p`. Future positions get `-inf` before the softmax, so they contribute ~0. The mask is built
  generally to also handle the KV cache (see §5): `mask[i, j] = (j ≤ offset + i)`.
- **Multi-head.** The `C` channels are split into `n_head` independent sub-spaces; attention runs
  in each, so heads can specialize. They are merged back at the end via the output projection.
- **Written longhand on purpose.** The explicit `Q·Kᵀ/√d`, mask, and softmax are kept visible —
  MLX ships a fused `mx.fast.scaled_dot_product_attention`, but seeing the steps is the point. Do
  not replace it.

### 3.4 RMSNorm

`nn.RMSNorm(n_embd)` rescales each token vector by its root-mean-square, then multiplies by a
learned per-channel gain. Like LayerNorm but with no mean-subtraction and no bias — cheaper, and
just as effective in practice. Applied **pre-norm**: before each sub-layer, inside the residual.

### 3.5 Feed-forward (`MLP`)

After attention mixes information across tokens, the feed-forward network is where each token
"thinks" on its own. It is GPT-2's plain MLP: expand each token vector to 4× the width, apply a
nonlinearity, project back down. The nonlinearity is **GELU**, a smooth version of ReLU:

```
hidden = gelu(up(x))        # up: C -> 4C,  gelu(z) = z · Φ(z)  (Φ = the normal CDF)
out    = down(hidden)       # down: 4C -> C
```

At the default `n_embd=192` the hidden width is 768. (Modern models such as Llama use a *gated*
variant, SwiGLU, with three matrices instead of two; this repo keeps the simpler GPT-2 form.)

### 3.6 Transformer block (`Block`)

```
x = x + attention(rmsnorm(x))
x = x + feedforward(rmsnorm(x))
```

The residual `x +` lets gradients flow straight through, so many blocks stack without the signal
vanishing. RMSNorm keeps each token vector at a sane scale before each sub-layer. The
feed-forward is a dense `MLP`.

### 3.7 The full model (`GPT`)

Embedding → `n_layer` blocks → final RMSNorm → LM head.

- **Weight tying.** The output projection (the "LM head") reuses the token embedding matrix via
  `token_emb.as_linear(x)` — the same matrix maps ids→vectors on the way in and vectors→logits on
  the way out. This saves parameters and tends to help. There is deliberately **no separate
  `lm_head` weight** to keep in sync.
- **Loss.** Cross-entropy at every position between the predicted next-token distribution and the
  true next token, averaged.
- **Initialization (`_init_weights`).** GPT-2 recipe: normal, std 0.02. The output projection of
  each residual sub-layer (attention's `proj` and the feed-forward's `down`) is additionally
  scaled by `1/√(2·n_layer)` so the residual stream's variance doesn't grow with depth —
  stabilizing training. RMSNorm gains stay at their default 1.0.

`GPT.__call__(idx, targets=None, caches=None)` returns `(logits, loss, new_caches)`.

---

## 4. Training (`train.py`)

The job of training: repeatedly (1) grab a random batch, (2) predict the next token at every
position, (3) measure loss, (4) backprop, (5) step the optimizer.

### One-call forward + backward

MLX has no `loss.backward()`. `nn.value_and_grad(model, loss_fn)` returns a function that runs
the forward pass **and** computes gradients of the loss w.r.t. every parameter in one shot.

### The compiled step

The entire step — forward, backward, grad clip, optimizer update, weight decay — is wrapped in
`mx.compile`, which traces the lazy graph once and fuses it into a single optimized kernel (a
significant speedup). Model and optimizer state are captured as both `inputs` and `outputs` so
MLX knows those arrays are updated in place across calls. So is `mx.random.state`, the global
random key. Nothing in today's step is random (there is no dropout, and batches are sampled outside
the step), so capturing it is a no-op kept on purpose: the key is itself an array that changes each
time you sample, and if a compiled function *does* use randomness without capturing it, the graph
keeps the key it saw while tracing and crashes a few steps in with
`IndexError: unordered_map::at: key not found`. Any compiled function that uses randomness must
capture it:

```python
state = [model.state, optimizer.state, mx.random.state]

@partial(mx.compile, inputs=state, outputs=state)
def step(x, y):
    loss, grads = loss_and_grad(model, x, y)
    grads, _ = optim.clip_grad_norm(grads, config.grad_clip)   # cap gradient spikes
    optimizer.update(model, grads)
    # decoupled weight decay on weight matrices only (see below)
    ...
    return loss
```

### Learning-rate schedule

A **warmup → cosine decay** schedule (standard for transformers): linearly ramp the LR from 0
over the first `warmup_iters` steps (so early, half-random gradients don't blow things up), then
cosine-decay down to `min_lr` over the rest. Built with `optim.linear_schedule`,
`optim.cosine_decay`, and stitched at the warmup boundary with `optim.join_schedules`. The live
status line prints the current LR so you can watch it ramp and ease off.

### Selective (decoupled) weight decay

Weight decay should pull the big weight **matrices** toward zero but **not** the 1-D RMSNorm
gains, biases, or the token embedding — shrinking those just hurts. MLX's optimizers apply decay
uniformly, so AdamW's built-in `weight_decay` is turned **off** and decay is applied manually:

- `build_decay_mask` precomputes a flat `{param_name: 1.0 or 0.0}` map. The rule "2-D **and** not
  the token embedding" cleanly selects exactly the Linear weights.
- Inside the step: `w ← w − lr · weight_decay · mask · w`, then `.astype(w.dtype)`. The cast
  matters under bf16: `lr` is a float32 array, and mixed-precision math promotes to the wider
  type, so without it the first step would silently turn every bf16 weight (and then Adam's
  moments) into float32.

This is the "W" in AdamW, made selective.

### Scaling up: precision & memory

One config knob lets a much bigger model train on the same laptop (`config.medium()` flips it on
for a ~26M-param preset):

- **`dtype="bfloat16"`.** Right after init the model is cast to bf16 (`tree_map(astype)`), so
  weights *and* optimizer moments live in half precision — ~2× less memory and faster matmuls.
  The one place low precision bites, the softmax/log inside the loss, is kept in float32 by
  upcasting the logits in `GPT.__call__`. Everything else must *stay* bf16: MLX promotes
  bf16 × float32 to float32, so `apply_rope` casts its float32 `cos`/`sin` tables to the input's
  dtype (otherwise every layer after RoPE would silently run in float32). (Teaching simplification: real mixed precision also
  keeps an fp32 *master* copy of the weights for the update; here the bf16 weights are the master.)

### Profiling (`profiling/profile_train.py`)

`python profiling/profile_train.py` times the three phases of a run with the real `train.py` pieces and the
current config, then scales them up to a predicted full-run time. On the default model (M-series
laptop, idle GPU):

| phase | per call | share of a 5000-iter run |
|-------|----------|--------------------------|
| `get_batch` (memmap → GPU) | ~0.3 ms | <1% |
| compiled train step (fwd + bwd + update) | ~39 ms | ~82% (~208k tokens/s) |
| eval batch (uncompiled fwd + `.item()`) | ~9.7 ms | ~17% (21 evals × 2 splits × 100 batches) |

It predicts ~239 s against a measured ~242 s. Takeaways: the step is GPU-bound (data loading is
negligible), and monitoring costs a sixth of the run, so `eval_iters` is the cheapest knob.

Because MLX is lazy, every timer brackets its work with `mx.eval(...)`, the same way a renderer
waits on a fence before reading a GPU timer; otherwise you time how fast Python *describes* the
work. The first compiled call traces and builds the graph, so a few untimed warm-up steps come first.

For a deeper look: `--capture` records one step as a Metal GPU capture
(`profiling/out/train_step.gputrace`, several GB, gitignored). Open it in Xcode and press Replay for
per-kernel timings, like a frame capture. For a whole-run timeline with GPU idle gaps (stalls), use
Instruments:
`xcrun xctrace record --template 'Metal System Trace' --launch -- "$(pyenv which python3)" train.py`.

### Monitoring & checkpoint

- `estimate_loss` averages the loss over `eval_iters` batches on both train and val splits every
  `eval_interval` steps (a single batch's loss is too noisy; watching val loss reveals
  overfitting).
- On finish, weights are saved with `mx.savez` to `ckpt.npz`, and the tokenizer + config to
  `ckpt.json` (see §7).

---

## 5. Sampling / generation (`sample.py`)

Generation is autoregressive: forward pass → logits for the next token → pick one → append →
repeat. The loop is `sample.generate(model, idx, ...)`, a plain function in `sample.py` next to
the CLI and the interactive REPL. It is deliberately **not** a method on `GPT`: the model is only
the network (ids → logits, plus the optional KV cache in and out), and *choosing* tokens is
inference policy layered on top.

### The KV cache

Naively, every step re-reads the entire context (O(T²) over a sequence). Instead each attention
layer **remembers its past Keys and Values**, so a new token is one forward pass over a *single*
token (O(T) per token). Implementation:

- `CausalSelfAttention` accepts a `(past_k, past_v)` cache, concatenates the new K/V, and returns
  the updated cache. RoPE uses the cache length as a position `offset` so new tokens get the right
  absolute positions.
- `generate` keeps a per-layer cache and feeds **only the newest token** on the fast path. It
  rebuilds the cache from scratch only when there isn't one yet, or when the sequence grows past
  `block_size` — re-priming on the last `block_size` tokens keeps every RoPE position inside
  `[0, block_size)`, the range the model trained on.

> **Limitation:** because re-priming keeps positions in range, generating *past* `block_size`
> falls back to O(T²) per step. Fine for a tiny model; documented in `sample.generate`'s docstring.

### Sampling controls

Applied per step, in this order:

| control | flag | effect |
|---------|------|--------|
| repetition penalty | `--repetition_penalty` (1.0 = off) | dampens logits of tokens already in the context (HF convention: divide positive / multiply negative logits by the penalty) to avoid loops |
| temperature | `--temperature` (0.8) | divides logits; <1 sharpens (more confident), >1 flattens (more random); 0 = greedy (argmax; skips top-k/top-p) |
| top-k | `--top_k` (40, 0 = off) | keep only the `k` most likely tokens |
| top-p (nucleus) | `--top_p` (0 = off) | keep the smallest set of tokens whose probabilities sum to `p`; adapts the candidate count per step |
| quantize | `--quantize` (0 = off; 2/3/4/6/8) | n-bit weights for smaller/faster inference (see below); orthogonal to the sampling controls |

Then a token is **sampled** (not argmaxed) from the surviving logits via
`mx.random.categorical`, so output has variety.

### Quantized inference (`--quantize`)

`sample.py --quantize {2,3,4,6,8}` shrinks the weights *after* loading the float checkpoint, with
MLX's `nn.quantize`. Each weight matrix is split into groups of `--q_group_size` (64) columns;
each group is stored as small ints plus a scale, so a 4-bit model is ~1/6–1/8 the size of float32
and decodes faster. A `class_predicate` quantizes only `Linear`/`Embedding` layers whose last
dimension divides the group size, and the **tied LM
head comes along for free** — it reuses the now-`QuantizedEmbedding` weight via `as_linear`. The
GELU hidden width `4·n_embd` is a multiple of 64 whenever `n_embd` is a multiple of 16, so every
matrix quantizes at the default sizes. On the default model
4-bit is ~6.2× smaller (10.7 MB → 1.7 MB) and still writes coherent stories.

### Profiling inference (`profiling/profile_infer.py`)

Generation has two phases with different bottlenecks, so `profiling/profile_infer.py` measures them separately:

- **Prefill**: one forward pass over the whole prompt. On a big model it is *compute-bound*
  (lots of rows per matmul). Metric: prompt tokens/s, felt as time-to-first-token.
- **Decode**: one token per step through the KV cache. On a big model it is
  *memory-bandwidth-bound* (every weight is read for every token), which is why quantization
  speeds it up. Metric: ms/token. Measured between `on_token` callbacks of the real `generate`.

At this repo's sizes both phases are mostly **overhead-bound**: a forward pass is hundreds of small
kernels plus Python plus a sync, about 1 ms whatever the work. Measured on an M-series laptop:

| | default (2.7M, fp32) | `--medium` (26M, bf16, random init) |
|---|---|---|
| prefill, 1 token → full window | 1.2 → 1.3 ms (flat) | 1.2 → 3.2 ms (starts to grow) |
| prefill, batch 32 (default) / 8 (medium), full window | 4.8 ms, ~860k tok/s | 11 ms, ~184k tok/s |
| decode ms/token (KV cache) | ~1.1 ms | ~1.2 ms |
| decode past `block_size` (re-priming) | ~1.5 ms | ~3.3 ms |
| decode at 4-bit | no faster | no faster |

Reading it: a flat prefill curve means the GPU is not saturated; at default size the KV cache
barely helps (one cached token costs nearly as much as re-reading 128), and quantizing doesn't help
either, because decode is not bandwidth-bound yet. Its "effective bandwidth" (weight bytes ÷
ms/token) is ~10 GB/s, far below the hardware. At medium size the KV cache starts paying (1.2 vs 3.3
ms). The textbook behaviour (compute-bound prefill, bandwidth-bound decode, faster quantized decode)
needs a much bigger model. `--capture` writes one decode step as `profiling/out/decode_step.gputrace` to see the
individual kernels in Xcode (open it, press Replay; needs Xcode's Metal Toolchain). It's tens to
hundreds of MB, because a capture snapshots every live buffer.

### From `nn.Module` to GPU kernels (`profiling/trace_forward.py`)

[`FORWARD_PASS.md`](FORWARD_PASS.md) follows one forward pass of a tiny 1-layer model through four
levels: the outline → the `mlx.nn` code → the MLX graph primitives (`mx.export_to_dot`, drawn as
`profiling/out/forward.svg`) → the Metal kernels that ran (`--kernels`, from an Instruments Metal
System Trace). It also covers how MLX turns primitives into pipeline states, dispatches and command
buffers.

### Streaming

`sample.generate` accepts an `on_token` callback invoked with each token id as it's produced.
`sample.py -i` uses it to print characters live while the KV cache is reused internally — one
forward step per character instead of re-reading the prompt each time. (With BPE, a token that is
a partial multibyte UTF-8 sequence renders as `�` mid-stream; harmless for ASCII corpora.)

---

## 6. Configuration reference (`config.py`)

Every hyperparameter lives in one `Config` dataclass. Changing model-shape numbers is the whole
story of LLM scaling in miniature.

### Model shape

| field | default | meaning |
|-------|---------|---------|
| `block_size` | 128 | context length — how many previous tokens the model can see |
| `n_embd` | 192 | model width `C` (size of each token vector); must be divisible by `n_head` |
| `n_head` | 6 | number of attention heads |
| `n_layer` | 6 | number of transformer blocks (depth = reasoning steps) |
| `rope_base` | 10000.0 | RoPE frequency base (θ) |
| `dtype` | "float32" | weight/compute precision; `"bfloat16"` ~halves memory to fit a bigger model (§4) |

> **`config.medium()`** returns a ~26M-param preset (`n_embd=512`, `n_layer=8`, `block_size=256`,
> bf16, BPE 1024). Change the last line of `config.py` to `config = medium()` to train it; expect
> hours (about 1 s/step × 20000 steps) instead of the default's ~5 min.

### Training

| field | default | meaning |
|-------|---------|---------|
| `batch_size` | 64 | text windows per gradient step |
| `learning_rate` | 3e-4 | peak LR after warmup |
| `min_lr` | 3e-5 | LR floor at the end of cosine decay |
| `warmup_iters` | 100 | steps to linearly ramp LR from 0 |
| `max_iters` | 5000 | total training steps |
| `eval_interval` | 250 | how often to measure val loss |
| `eval_iters` | 100 | batches averaged per loss estimate |
| `weight_decay` | 0.1 | decoupled decay, weight matrices only |
| `grad_clip` | 1.0 | max gradient norm |

### Tokenizer & data

| field | default | meaning |
|-------|---------|---------|
| `tokenizer` | "char" | `"char"` or `"bpe"` |
| `bpe_vocab_size` | 1024 | target vocab when using BPE |
| `bpe_train_chars` | 1,000,000 | learn BPE merges from this many leading characters (naive BPE is slow) |
| `data_url` | TinyStories (valid split) | corpus download URL |
| `data_dir` | "" | if set, concatenate every matching file under this folder into the corpus |
| `data_glob` | "**/*.txt" | which files under `data_dir` to include |
| `data_path` | tinystories.txt | local corpus file |

### Bookkeeping

| field | default | meaning |
|-------|---------|---------|
| `ckpt_path` | ckpt.npz | trained weights |
| `meta_path` | ckpt.json | tokenizer + config sidecar |
| `seed` | 1337 | RNG seed |

---

## 7. Checkpoint format

A checkpoint is **two files** (both gitignored, both regenerable by retraining):

- **`ckpt.npz`** — all weights, saved via `mx.savez` (a flat dict of `param_name → array`).
- **`ckpt.json`** — a human-readable sidecar with two keys:
  - `"tokenizer"` — `tokenizer.to_meta()`: for char, the vocab as one string in id order; for
    BPE, the ordered merge list. `data.load_tokenizer` dispatches on its `type`.
  - `"config"` — the full `Config` as a dict, so `sample.py` rebuilds the exact model shape.

This lets sampling reconstruct both the tokenizer and the model without re-reading the corpus.
**Preserve this contract if you touch save/load.** (Note: weights from the older GPT-2-style
architecture are not loadable by the current model — retrain.)

---

## 8. Parameter budget

The defaults give **~2.68M** parameters. Rough breakdown per the default config
(`n_embd=192`, `n_layer=6`, `n_head=6`, vocab≈65 for char):

- Token embedding (also the tied LM head): `vocab × n_embd`.
- Per block: attention `qkv + proj` (= `4 × n_embd²`) + GELU `up + down`
  (= `2 × n_embd × hidden`, `hidden = 4 × n_embd`) + two RMSNorm gains.
- Final RMSNorm.

If you change `n_embd` / `n_layer` / `n_head`, update the param-count mentions in `README.md`,
`config.py`, and this file.

---

## 9. What's modern vs. GPT-2

`myllm` started as a faithful GPT-2 (2019) and was modernized to ~2024 spec:

| component | GPT-2 (original) | myllm (now) |
|-----------|------------------|-------------|
| position | learned position table | **RoPE** (rotate Q/K) |
| normalization | LayerNorm | **RMSNorm** |
| inference | recompute full context each token | **KV cache** (O(T)/token) |
| training | constant LR, uniform decay | **warmup→cosine LR**, selective decay, `mx.compile` |
| regularization | dropout 0.1 everywhere | **no dropout** (val loss 0.778 vs 0.804 with it) |
| tokenizer | BPE | char (default) or from-scratch **BPE** |

Each change is the prevailing default in current open models (Llama, Mistral, Qwen, …).

---

## 10. Glossary

- **token** — an integer the model actually consumes; one character (char tokenizer) or a
  subword chunk (BPE).
- **embedding** — a learned vector representing a token (or, originally, a position).
- **logits** — raw, unnormalized next-token scores; softmax turns them into probabilities.
- **head** — one of `n_head` parallel attention sub-spaces.
- **residual stream** — the running `x` that each sub-layer adds into (`x += sublayer(x)`).
- **causal mask** — prevents a position from attending to the future it's predicting.
- **KV cache** — stored past Keys/Values that make incremental generation O(T) per token.
- **RoPE / RMSNorm / GELU** — see §3.
- **warmup / cosine decay** — the LR schedule shape (§4).
- **perplexity** — `exp(loss)`; intuitively, the model's effective branching factor.

### Further reading

- Karpathy, *nanoGPT* and *minbpe* — the spiritual ancestors of this repo.
- The MLX docs: <https://ml-explore.github.io/mlx/>.

### Possible next steps (not yet built)

- An attention-weight **heatmap** visualizer.
- A hand-written **autograd** engine (`tensor.py`, micrograd-style) to demystify backprop.

