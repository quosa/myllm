# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

`myllm` is an **educational** GPT in Apple's **MLX** — a small, heavily-commented nanoGPT-style
transformer whose purpose is *understanding the lowest layers of an LLM*, not production use.
Optimize every change for **readability and pedagogy over performance or cleverness.** The
comments are the product; keep them accurate and plain.

Architecturally it's a ~2024-era transformer: **RoPE** position encoding, **RMSNorm**,
**GELU** feed-forward, a **KV cache** at inference. Tokenizer is char-level by default with an
optional from-scratch **BPE** (`bpe.py`). Training uses `mx.compile`, a warmup→cosine LR
schedule, and decoupled weight decay on matrices only.

## Environment

- Python **3.13** (NOT 3.14 — MLX has no 3.14 wheels yet). The venv lives in `.venv/`.
- Activate with `source .venv/bin/activate`. Deps: `mlx`, `numpy`, + `pytest` for tests (see `requirements.txt`).
- To recreate the env: `./setup.sh` (override interpreter with `PY=python3.x ./setup.sh`).
- **Apple-Silicon only.** MLX runs on the Mac GPU via unified memory — there is no device
  selection (`.to(device)` / `pick_device()` are gone) and no CUDA/CPU fallback.
- MLX is **lazy**: ops build a graph; work happens at `mx.eval(...)` (or `.item()`/`print`).

## Commands

```bash
python data.py                       # download + tokenize the corpus, print stats
python bpe.py                        # standalone BPE demo (train + encode/decode)
python train.py                      # pretrain (5000 iters, ~5 min), saves ckpt.npz + ckpt.json
python sample.py --prompt "Once upon a time"   # one-shot generation from the checkpoint
python sample.py -i                  # interactive: load once, loop prompts, stream output
pytest                               # test suite (~1 s, tiny random models; no dataset needed)
python profiling/profile_train.py    # per-phase timing, predicted run time, peak memory (--capture: GPU trace)
python profiling/profile_infer.py    # prefill sweep + decode ms/token, float vs 4/8-bit (--medium, --batch, --capture)
python profiling/trace_forward.py    # tiny forward pass -> MLX graph svg (--kernels: Metal kernel list, --capture: gputrace)
```

`sample.py` flags: `--prompt`, `--tokens`, `--temperature` (0.8; 0 = greedy), `--top_k` (40), `--top_p`
(0=off), `--repetition_penalty` (1.0=off), `--quantize` (0=off; 2/3/4/6/8-bit inference) +
`--q_group_size` (64), `-i`/`--interactive`, `--ckpt`, `--meta`.

Toggle behavior from `config.py`: `tokenizer` (`"char"`/`"bpe"`) + `bpe_vocab_size`,
`dtype` (`"bfloat16"` to scale up), `data_url`. `config.medium()` is a ~26M bf16 preset (switch the last line of `config.py`; hours to train).

The tokenized corpus is cached to disk and **memory-mapped** (`data.load_tokens`): `data.py`
writes `<corpus>.<tokenizer>.tokens.bin` (+ `.json`) once and `get_batch` reads windows from the
memmap, so a corpus bigger than RAM still trains. The cache files are gitignored.

**Train on your own data:** set `config.data_dir` to a folder (and optionally `data_glob`); every
matching text file is concatenated into `data_path` by `data.read_corpus`, then tokenized/cached as
usual. Empty `data_dir` falls back to `data_url` (the TinyStories demo). Prefer `tokenizer="bpe"`
for real prose/code.

Full end-to-end reference (math, every module, config table, training/sampling internals):
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md). Keep it in sync when you change architecture or
config.

## Layout (read in this order to understand it)

| file        | role |
|-------------|------|
| `data.py`   | tokenizers (`CharTokenizer`, dispatch to `bpe`) + `get_batch` window sampler + save/load. |
| `bpe.py`    | from-scratch byte-level BPE tokenizer (minbpe-style). Used when `config.tokenizer="bpe"`. |
| `model.py`  | the GPT. **Core file.** `CausalSelfAttention` (RoPE, KV cache) → `MLP` → `Block` → `GPT`. Only `nn.Module`s: forward pass + loss, no generation. |
| `train.py`  | pretraining loop. `build_model` / `build_optimizer` (warmup→cosine) / `make_train_step` (the `mx.compile`d step + masked weight decay) are reused by `profiling/profile_train.py` and the tests; `estimate_loss`, save. |
| `profiling/trace_forward.py` | one tiny forward pass at every level: `mx.export_to_dot` graph -> `profiling/out/forward.svg`, `--kernels` re-runs itself under `xctrace` (Metal System Trace) and maps kernel names to model.py ops, `--capture` writes `forward.gputrace`. Walkthrough in `docs/FORWARD_PASS.md`; keep its tables in sync if model.py changes. |
| `profiling/profile_infer.py` | prefill sweep (B x T -> ms, prompt tok/s) and per-token decode latency via `generate`'s `on_token`, float vs quantized, effective GB/s; `--random`/`--medium` profile an untrained model of a config. |
| `profiling/profile_train.py` | times get_batch / compiled step / eval batch with explicit `mx.eval` syncs (MLX is lazy), predicts full-run time, peak memory; `--capture` writes a Metal `.gputrace` (GBs; gitignored). |
| `sample.py` | `load_model` + the generation loop `generate(model, idx, ...)` (KV cache, temperature/top-k/top-p/rep-penalty) + CLI; `-i` REPL. Sampling lives here, NOT in `model.py`. |
| `config.py` | single `Config` dataclass with every hyperparameter, commented. `from_saved` rebuilds one from `ckpt.json`, ignoring removed knobs. |
| `tests/`    | pytest: `test_model` (shapes, causality, KV cache vs full forward, init, param-count formula, overfit), `test_data`, `test_sample`, `test_train`. `test_param_count_matches_formula` is strict on purpose: update its formula when changing the architecture. |

## Conventions / things to preserve

- **Attention is written out longhand** in `CausalSelfAttention.__call__` (explicit Q·Kᵀ/√d,
  causal mask, softmax, RoPE) *on purpose* — do NOT replace it with
  `mx.fast.scaled_dot_product_attention`. Visibility is the point.
- Tensor shapes are documented inline as `(B, T, C)` (batch, time, channels=n_embd). Keep this
  notation when adding code.
- All hyperparameters go in `config.py` — don't hardcode them elsewhere.
- The checkpoint is **two files**: `ckpt.npz` (weights, via `mx.savez`) + `ckpt.json`
  (`tokenizer.to_meta()` — the char vocab string OR the BPE merge list — plus the `config`) so
  `sample.py` can rebuild the tokenizer and model shape without re-reading the corpus. Tokenizers
  expose `to_meta()` / `from_meta()`; `data.load_tokenizer()` dispatches on the saved `type`.
  Preserve that contract if you touch save/load.
- The output LM head is **tied** to `token_emb` via `token_emb.as_linear(x)` in `GPT.__call__`
  (MLX's weight-tying idiom) — there is deliberately no separate `lm_head` weight to keep in sync.
- Defaults give a **~2.7M-param** model. If you change `n_embd`/`n_layer`/`n_head`, update the
  param-count mentions in `README.md` and `config.py` to stay accurate.

## Generated/ignored files (in `.gitignore`, safe to delete & regenerate)

`.venv/`, `__pycache__/`, `tinystories.txt` (re-downloads), `*.tokens.bin`/`.json` (token cache,
rebuilt), `ckpt.npz` + `ckpt.json` (retrain).

## When adding features

Likely next steps the user has discussed: an attention-weight heatmap visualizer, and a
hand-written autograd engine (`tensor.py`, micrograd-style) to demystify backprop. Match the
existing heavy-comment style — assume the reader is learning how LLMs work from this code.
