"""
sample.py — generate text from a trained checkpoint.

One-shot (generate once and exit):
    python sample.py --prompt "Once upon a time" --tokens 500

Interactive (load the model ONCE, then keep typing prompts):
    python sample.py -i

This loads ckpt.npz (weights) and ckpt.json (vocab + config), rebuilds the tokenizer from the
saved vocab, encodes your prompt to ids, and lets the model extend it one token at a time.
MLX runs on the Apple-Silicon GPU automatically.

The generation loop lives HERE, not in model.py, on purpose: the model is just a function from
token ids to next-token scores (logits). Everything about *choosing* the next token — temperature,
top-k, top-p, repetition penalty — and the loop that feeds each choice back in, is inference
policy layered on top of that function.

Reminder: the model is a text *continuer*, not a chatbot — give it the start of something and it
keeps writing in that style.
"""
import argparse
import json

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from config import from_saved
from data import load_tokenizer
from model import GPT


# --- loading --------------------------------------------------------------------------------------

def _nbytes(model) -> int:
    """Total bytes of all parameter arrays — used to show the quantization size win."""
    return sum(p.nbytes for _, p in tree_flatten(model.parameters()))


def quantize_model(model, bits: int, group_size: int):
    """
    Shrink the model to `bits`-bit weights in place with MLX's nn.quantize. Each weight matrix is
    split into groups of `group_size` columns; each group is stored as small ints plus a scale
    (and zero-point), so a 4-bit model is ~1/8 the size of float32 and decodes faster.

    We only quantize Linear/Embedding layers whose last dimension divides evenly into the group
    size.
    The tied LM head comes along for free: it reuses the now-quantized token-embedding weight.
    """
    def can_quantize(_path, module):
        return (isinstance(module, (nn.Linear, nn.Embedding))
                and module.weight.shape[-1] % group_size == 0)
    nn.quantize(model, group_size=group_size, bits=bits, class_predicate=can_quantize)


def load_model(ckpt_path: str, meta_path: str, quantize: int = 0, q_group_size: int = 64):
    """Rebuild the tokenizer + model config from the JSON sidecar, then load the weights once."""
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    # Rebuild whichever tokenizer was used at train time (char vocab or BPE merges).
    tokenizer = load_tokenizer(meta["tokenizer"])

    cfg = from_saved(meta["config"])
    model = GPT(cfg, vocab_size=tokenizer.vocab_size)
    model.load_weights(ckpt_path)
    if quantize:
        before = _nbytes(model)
        quantize_model(model, bits=quantize, group_size=q_group_size)
        mx.eval(model.parameters())
        after = _nbytes(model)
        print(f"quantized to {quantize}-bit (group {q_group_size}): "
              f"{before/1e6:.1f}MB -> {after/1e6:.1f}MB ({before/after:.1f}x smaller)")
    model.eval()
    return model, tokenizer.encode, tokenizer.decode


# --- choosing the next token ----------------------------------------------------------------------

def apply_repetition_penalty(logits, idx, penalty):
    """
    Discourage the model from looping by dampening the logits of tokens already in `idx`.
    HuggingFace convention: divide positive logits / multiply negative logits by `penalty`
    (>1), which pushes already-seen tokens toward lower probability either way.
    logits: (B, vocab) ; idx: (B, T) the sequence so far.
    """
    vocab = logits.shape[-1]
    # (B, vocab) bool: which token ids have appeared in each row's history.
    seen = (idx[..., None] == mx.arange(vocab)).any(axis=1)
    penalized = mx.where(logits > 0, logits / penalty, logits * penalty)
    return mx.where(seen, penalized, logits)


def sample_top_p(logits, top_p):
    """
    Nucleus sampling: keep the smallest set of most-likely tokens whose probabilities sum
    to >= top_p, then sample from just those. Adapts the candidate set per step (unlike
    top_k's fixed count). We sort, mask the tail, and sample in sorted space to avoid an
    unsort. logits: (B, vocab) -> next-token ids (B,).
    """
    order = mx.argsort(-logits, axis=-1)               # tokens sorted most-likely first
    sorted_logits = mx.take_along_axis(logits, order, axis=-1)
    probs = mx.softmax(sorted_logits, axis=-1)
    cum_before = mx.cumsum(probs, axis=-1) - probs     # cumulative prob BEFORE each token
    keep = cum_before < top_p                          # keep up to & including the crossing
    sorted_logits = mx.where(keep, sorted_logits, float("-inf"))
    choice = mx.random.categorical(sorted_logits)      # (B,) index into the sorted order
    return mx.take_along_axis(order, choice[:, None], axis=-1)[:, 0]


def generate(model, idx, max_new_tokens: int, temperature: float = 1.0,
             top_k: int | None = None, top_p: float | None = None,
             repetition_penalty: float = 1.0, on_token=None):
    """
    Autoregressive sampling with a KV cache. idx: (B, T) prompt ids -> (B, T + max_new_tokens).
    Each step:
      1. forward pass -> logits for the next token
      2. (optional) repetition penalty on tokens already generated
      3. scale by temperature, then (optional) top_k / top_p filtering
      4. sample one token (or, at temperature <= 0, just take the most likely one: greedy)
      5. append it and repeat
    If `on_token` is given it is called with each new token id as it is produced, so a caller can
    stream output live (the -i mode uses this). If it returns a truthy value, generation stops.

    The KV cache is the speed trick: each block remembers its past Keys/Values, so a new token is
    one forward pass over a *single* token (O(T) instead of O(T^2)). We rebuild the cache from
    scratch only when we don't have one yet, or when the sequence has grown past block_size —
    re-priming on the last block_size tokens keeps every RoPE position inside [0, block_size),
    the range the model was trained on.
    """
    block_size = model.block_size
    caches = None
    for _ in range(max_new_tokens):
        if caches is None or idx.shape[1] > block_size:
            logits, _, caches = model(idx[:, -block_size:], caches=None)
        else:
            logits, _, caches = model(idx[:, -1:], caches=caches)

        logits = logits[:, -1, :]                      # (B, vocab) — only the last step
        if repetition_penalty != 1.0:
            logits = apply_repetition_penalty(logits, idx, repetition_penalty)

        if temperature <= 0:
            # Temperature -> 0 sharpens the distribution onto its single highest logit, so the
            # limit IS greedy decoding. Dividing by 0 would give inf/nan, so take the argmax directly.
            next_id = mx.argmax(logits, axis=-1)
        else:
            logits = logits / temperature
            if top_k is not None:
                k = min(top_k, logits.shape[-1])
                kth = mx.sort(logits, axis=-1)[:, -k][:, None]  # k-th largest logit per row
                logits = mx.where(logits < kth, float("-inf"), logits)
            if top_p is not None:
                next_id = sample_top_p(logits, top_p)
            else:
                next_id = mx.random.categorical(logits)   # sample (not argmax) for variety
        next_id = next_id[:, None].astype(idx.dtype)

        idx = mx.concatenate([idx, next_id], axis=1)
        mx.eval(idx)
        if on_token is not None and on_token(int(next_id[0, 0])):
            break                                      # callback asked to stop
    return idx


# --- CLI ------------------------------------------------------------------------------------------

def stream(model, encode, decode, prompt, args, gen_kwargs):
    """Echo the prompt, then print each generated token as soon as it is sampled."""
    print(prompt, end="", flush=True)
    idx = mx.array(encode(prompt) or encode("\n"))[None]   # (1, T)
    generate(model, idx, args.tokens,
             on_token=lambda t: print(decode([t]), end="", flush=True), **gen_kwargs)
    print()


def run_interactive(model, encode, decode, args, gen_kwargs):
    print("interactive mode — type and press Enter; Ctrl-D or Ctrl-C to quit.")
    print(f"(temperature={args.temperature}, top_k={args.top_k}, top_p={args.top_p}, "
          f"rep_penalty={args.repetition_penalty}, {args.tokens} tokens per reply)")
    while True:
        try:
            prompt = input("\n> ")
        except (EOFError, KeyboardInterrupt):
            print("\nbye")
            return
        stream(model, encode, decode, prompt, args, gen_kwargs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prompt", type=str, default="\n", help="text to start generation from")
    p.add_argument("--tokens", type=int, default=500, help="how many tokens to generate")
    p.add_argument("--temperature", type=float, default=0.8,
                   help="higher = more random/creative, lower = more confident/repetitive "
                        "(0 = greedy: always the most likely token)")
    p.add_argument("--top_k", type=int, default=40,
                   help="only sample from the k most likely next tokens (0 = disabled)")
    p.add_argument("--top_p", type=float, default=0.0,
                   help="nucleus sampling: keep the smallest set of tokens summing to this "
                        "probability (0 = disabled)")
    p.add_argument("--repetition_penalty", type=float, default=1.0,
                   help="dampen tokens already generated to avoid loops (1.0 = off, try ~1.2)")
    p.add_argument("-i", "--interactive", action="store_true",
                   help="load the model once and keep prompting in a loop, streaming output")
    p.add_argument("--quantize", type=int, default=0, choices=[0, 2, 3, 4, 6, 8],
                   help="quantize weights to this many bits for smaller/faster inference "
                        "(0 = off; try 4 or 8)")
    p.add_argument("--q_group_size", type=int, default=64,
                   help="quantization group size (columns sharing one scale); must divide the "
                        "weight widths")
    p.add_argument("--ckpt", type=str, default="ckpt.npz")
    p.add_argument("--meta", type=str, default="ckpt.json")
    args = p.parse_args()

    model, encode, decode = load_model(args.ckpt, args.meta,
                                       quantize=args.quantize, q_group_size=args.q_group_size)
    # Collect the sampling controls once; 0/off values become None so generate() skips them.
    gen_kwargs = dict(
        temperature=args.temperature,
        top_k=args.top_k if args.top_k > 0 else None,
        top_p=args.top_p if args.top_p > 0 else None,
        repetition_penalty=args.repetition_penalty,
    )

    if args.interactive:
        run_interactive(model, encode, decode, args, gen_kwargs)
    else:
        stream(model, encode, decode, args.prompt, args, gen_kwargs)


if __name__ == "__main__":
    main()
