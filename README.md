# myllm — a tiny LLM you can actually read

A small, heavily-commented GPT in Apple's [MLX](https://github.com/ml-explore/mlx).
The goal is **understanding**: every layer that makes a modern LLM work is here, written plainly,
small enough to train on an Apple-Silicon laptop (runs on the Mac GPU via MLX) in a few minutes.

It is deliberately in the spirit of Karpathy's nanoGPT, but the code is annotated so you can
trace a single character all the way from text → token → embedding → attention → logits → loss
→ gradient, and back.

> **Full walkthrough:** see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for an end-to-end
> reference — the math, every module, the training/sampling internals, and a complete config
> reference.

## The layers, bottom to top

This is the whole stack of "what is happening at the lowest layers of an LLM":

1. **Tokenizer** (`data.py`) — turns text into integers. We use a *character-level* tokenizer
   (one token per character) so there's zero magic: the vocab is just the set of unique
   characters in the training file.
2. **Token embedding** (`model.py`) — each token id looks up a learned vector. Position is
   *not* a separate table; it's injected inside attention by RoPE (below).
3. **Self-attention + RoPE** (`model.py: CausalSelfAttention`) — every position builds a Query,
   Key, and Value; attention is `softmax(Q·Kᵀ / √d) · V`, masked so a position can only see
   the past. **RoPE** rotates each token's Q/K by its position, so the dot product encodes how
   far apart two tokens are. This is where tokens "talk to each other."
4. **Feed-forward** (`model.py: MLP`) — a small per-token network, `down(gelu(up(x)))`, that does
   the "thinking" after tokens have mixed information.
5. **Transformer block** (`model.py: Block`) — attention + feed-forward, each wrapped in an
   **RMSNorm** and a residual (skip) connection. Stack N of these.
6. **LM head** (`model.py`) — a final linear layer (weight-tied to the token embedding)
   projecting back to vocab size, giving a logit (score) for every possible next character.
7. **Loss** — cross-entropy between predicted next-char distribution and the actual next char.
8. **Training loop** (`train.py`) — sample random chunks of text, predict the next char at
   every position, backprop, step the optimizer.
9.  **Sampling** (`sample.py`) — feed a prompt, get logits for the next char, sample from the
   softmax, append, repeat. A **KV cache** makes each new char one forward step over a single
   token instead of re-reading the whole context. (The loop lives in `sample.py`, not the model:
   `model.py` is only the network.)

This is a ~2024-era transformer, not the original 2019 GPT-2: it uses RoPE (not learned
position embeddings), RMSNorm (not LayerNorm), and a KV cache at inference.
See the top of `model.py` for why each is the modern default.

## Quick start

```bash
# 1. set up the environment (creates ./.venv and installs mlx)
./setup.sh

# 2. activate it
source .venv/bin/activate

# 3. download + tokenize TinyStories (~22MB of simple children's stories)
python data.py

# 4. train (writes ckpt.npz + ckpt.json). ~5 minutes on a Mac.

# (optional) run the test suite — a couple of seconds, no dataset needed
pytest

# (optional) profile: time per phase + predicted run time for the current config
python profiling/profile_train.py
python profiling/profile_infer.py    # prefill vs decode, float vs quantized
python profiling/trace_forward.py --kernels   # one tiny forward pass: graph (svg) + the Metal kernels it ran
python train.py

# 5a. generate text from the trained model (one-shot)
python sample.py --prompt "Once upon a time"

# 5b. ...or run it interactively: loads once, then loop typing prompts and watch it stream
python sample.py -i
```

> It's a *character-level story continuer*, not a chatbot — give it the start of a sentence
> and it keeps writing in that style.

### Train on your own data

Point it at a folder of text files and it builds the corpus for you — no code changes:

```python
# in config.py
config.data_dir  = "./mydata"   # every *.txt under here becomes the training corpus
config.tokenizer = "bpe"        # subwords beat char-level on real prose/code
config = medium()               # (optional) the larger ~26M preset (hours to train)
```

```bash
python train.py            # trains on your corpus
python sample.py -i        # try it out
```

A 2.7–26M model won't be an assistant, but on focused data it makes a surprisingly decent
domain-specific autocomplete / text generator.

## Files

| file        | what it is |
|-------------|------------|
| `data.py`   | downloads the corpus, builds the tokenizer, makes train/val tensors, saves/loads vocab |
| `bpe.py`    | a from-scratch byte-level BPE tokenizer (used when `tokenizer = "bpe"`) |
| `model.py`  | the GPT itself — embeddings, attention, feed-forward, blocks, head. **Read this first.** |
| `train.py`  | the pretraining loop (`mx.compile`, warmup→cosine LR, weight decay) + loss reporting |
| `sample.py` | the generation loop (KV cache, temperature/top-k/top-p) + CLI (`-i` = interactive REPL) |
| `config.py` | one place for all hyperparameters (model size, lr, tokenizer, etc.) |
| `profiling/trace_forward.py` | one tiny forward pass at every level: MLX graph (`forward.svg`), Metal kernels (`--kernels`), Xcode capture (`--capture`). Explained in [`docs/FORWARD_PASS.md`](docs/FORWARD_PASS.md) |
| `profiling/profile_infer.py` | inference profiling: prefill (prompt tok/s) vs decode (ms/token), float vs 4/8-bit, `--medium` for the big preset |
| `profiling/profile_train.py` | where a training run's time goes: per-phase timings, predicted run time, peak memory; `--capture` = Metal GPU trace |
| `tests/`    | `pytest` safety net: tokenizers, batching, KV cache, init, checkpoint round-trip, learning |

## Knobs to play with

Everything is in `config.py`.

- **Size.** Raise `n_layer`, `n_head`, `n_embd`, `block_size` to make it "smarter" — and watch
  training slow down. That trade-off *is* the lesson of LLM scaling, in miniature. Defaults are
  ~2.7M params so it trains fast.
- **Tokenizer.** `tokenizer = "bpe"` (with `bpe_vocab_size`) swaps the char tokenizer for a
  subword one, so the same `block_size` covers far more text.
- **Data.** Point `data_url` / `data_path` at a different corpus to train on something other
  than TinyStories.
- **Scale it up.** `dtype = "bfloat16"` (half-precision weights) lets a much bigger model fit on
  the laptop. `config.medium()` is a ready ~26M-param preset that turns it on — change the last
  line of `config.py` to `config = medium()`. The tokenized corpus is cached to disk and
  memory-mapped, so it scales to corpora bigger than RAM.

Sampling controls (flags on `sample.py`): `--temperature`, `--top_k`, `--top_p` (nucleus),
`--repetition_penalty`, `--tokens`, `--quantize 4`/`8` (n-bit weights — ~6× smaller, still coherent).
