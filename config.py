"""
config.py — every knob in one place.

These defaults make a *small* model (~2.7M params) that trains in a few minutes on a laptop
on Apple-Silicon (MLX runs on the GPU via unified memory — no device juggling needed).
Raise the model-size numbers to make it smarter (and slower). That trade-off is the whole
story of LLM scaling, in miniature.
"""
from dataclasses import dataclass, fields


@dataclass
class Config:
    # --- model shape ---------------------------------------------------------
    # block_size = context length = how many previous tokens the model can
    # look at when predicting the next one.
    block_size: int = 128
    # n_embd = the width of the model: the size of each token's vector. Every
    # embedding, attention projection, and MLP works in this many dimensions.
    n_embd: int = 192
    # n_head = how many parallel attention "heads". n_embd must be divisible by it.
    n_head: int = 6
    # n_layer = how many transformer blocks are stacked. Depth = reasoning steps.
    n_layer: int = 6
    # (No dropout knob: like current LLMs (Llama, Mistral, Qwen) we train without dropout. It
    # regularizes against overfitting, but with ~2 passes over the corpus there is little to
    # prevent, and turning it off gave a clearly lower val loss here: 0.778 vs 0.804.)
    # rope_base = the "theta" of Rotary Position Embeddings. Positions are encoded by
    # *rotating* each token's Q/K vectors by an angle proportional to its position (there is
    # no learned position table anymore). This base sets how fast the rotation frequencies
    # fall off across the head dimension; 10000 is the value used by GPT-NeoX/Llama/etc.
    rope_base: float = 10000.0

    # --- scaling knobs (train a BIGGER model on the same laptop) ------------
    # dtype: the precision weights and compute use. "float32" is the safe default; "bfloat16"
    # halves memory and speeds up the matmuls, so you can fit/serve a model ~twice as big — at a
    # small precision cost. We keep the loss in float32 regardless (see model.GPT.__call__). NOTE:
    # this is a teaching simplification — production "mixed precision" also keeps a float32 master
    # copy of the weights for the optimizer; here the bf16 weights ARE the master copy.
    dtype: str = "float32"

    # --- training ------------------------------------------------------------
    batch_size: int = 64        # how many text chunks per gradient step
    learning_rate: float = 3e-4 # peak AdamW step size (after warmup)
    min_lr: float = 3e-5        # cosine-decay the LR down to this by the final step
    warmup_iters: int = 100     # linearly ramp the LR up from 0 over the first N steps
    max_iters: int = 5000       # total training steps
    eval_interval: int = 250    # how often to measure val loss
    eval_iters: int = 100       # how many batches to average for each loss estimate
    weight_decay: float = 0.1   # decoupled weight decay, applied to weight matrices only
    grad_clip: float = 1.0      # clip gradients to this norm (training stability)

    # --- tokenizer & data ----------------------------------------------------
    # "char" = one token per character (zero magic, tiny vocab). "bpe" = a small subword
    # tokenizer trained on the corpus (see bpe.py): one token ~ a few characters, so the same
    # block_size covers far more text. char is the default for transparency.
    tokenizer: str = "char"
    bpe_vocab_size: int = 1024          # target vocab size when tokenizer == "bpe"
    # bpe.py is the naive minbpe algorithm — O(corpus x merges) in pure Python — so training it on
    # a 20M+ char corpus is painfully slow. Like real tokenizers (GPT-2's BPE was NOT trained on
    # all of WebText), we LEARN the merges from a representative sample of this many chars, then
    # apply them to the whole corpus. Raise it for slightly better merges at the cost of time.
    bpe_train_chars: int = 1_000_000
    # Where the raw training text comes from. Swap this (and data_path) to train on something
    # else. Currently: TinyStories (valid split, ~22MB) — simple synthetic kids' stories that
    # a tiny model can actually learn to write coherently. The original Tiny Shakespeare lives
    # at https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
    data_url: str = (
        "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"
        "TinyStoriesV2-GPT4-valid.txt"
    )
    # TRAIN ON YOUR OWN DATA: set data_dir to a folder and every text file under it (matching
    # data_glob) is concatenated into one corpus at data_path — no URL needed. This is the easy
    # path to a model that writes like *your* notes/code/docs. For real prose or code prefer the
    # BPE tokenizer (tokenizer="bpe"); char-level wastes the context window on a big corpus. When
    # data_dir is empty we fall back to data_url (the TinyStories demo).
    data_dir: str = ""                  # e.g. "./mydata" — leave empty to use data_url
    data_glob: str = "**/*.txt"         # which files under data_dir to include (recursive)

    # --- bookkeeping ---------------------------------------------------------
    data_path: str = "tinystories.txt"  # raw training text
    # MLX saves model weights to a .npz; the tokenizer vocab + this config go in a
    # small human-readable .json sidecar (open it to literally see the vocabulary).
    ckpt_path: str = "ckpt.npz"         # trained weights
    meta_path: str = "ckpt.json"        # vocab + config, so sample.py can rebuild both
    seed: int = 1337


def from_saved(d: dict) -> Config:
    """
    Rebuild a Config from the dict saved in a checkpoint's .json sidecar. Keys this Config no
    longer has (a knob that was removed after the checkpoint was trained, e.g. the old MoE
    settings) are dropped instead of crashing — as long as the weights still fit the model,
    an old checkpoint keeps loading.
    """
    known = {f.name for f in fields(Config)}
    return Config(**{k: v for k, v in d.items() if k in known})


def medium() -> Config:
    """
    A scaled-up preset (~26M params vs. the ~2.7M default) for when you want the model to
    actually get *good* rather than just demonstrate the mechanics. It leans on the bfloat16
    `dtype` knob above so it still fits a laptop. Expect training to take much longer than the
    default ~5 min.

    To use it, change the last line of this file to `config = medium()`, then run
    `python train.py` (it takes hours, not minutes). block_size is bigger too, and with the BPE
    tokenizer each of those 256 positions covers ~3.5 characters, so the model sees far more text.
    """
    return Config(
        n_embd=512, n_head=8, n_layer=8,                 # wider + deeper
        block_size=256,                                  # longer context
        dtype="bfloat16",                                # half-precision weights -> fits in memory
        tokenizer="bpe", bpe_vocab_size=1024,            # subwords: real tokens + far more context
        batch_size=32,                                   # bigger model -> smaller batch to fit
        max_iters=20000, warmup_iters=400,               # more steps for the larger capacity
    )


# A single shared instance the other files import. Change to `medium()` for the larger preset.
config = Config()
