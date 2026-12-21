"""
profiling/profile_infer.py — where does INFERENCE time go? Prefill and decode, measured separately.

    python profiling/profile_infer.py                     # the trained ckpt.npz, float vs 4-bit vs 8-bit
    python profiling/profile_infer.py --random            # a random-init model of the CURRENT config instead
    python profiling/profile_infer.py --medium            # random-init medium() preset (~26M, bf16): watch
                                                #   the bottleneck shift without training it first
    python profiling/profile_infer.py --batch 1,8,32      # prefill at several batch sizes
    python profiling/profile_infer.py --capture           # also record ONE decode step as a Metal GPU trace

Generating text has two phases with completely different performance profiles:

  PREFILL (prompt processing): one forward pass over all T prompt tokens at once. The matmuls get
    B*T rows, so there is lots of parallel work. On a big model this is COMPUTE-bound; the metric
    is prompt tokens/s, and the user feels it as "time to first token".

  DECODE (generation): one token per step through the KV cache. Each step is a forward pass over a
    SINGLE token, but it still has to read every weight (and the cache). On a big model this is
    MEMORY-BANDWIDTH-bound: time per token ~ bytes read / bandwidth. That is why quantization
    (fewer bytes per weight) speeds up decode in particular. The metric is ms per token.

On a TINY model neither is true: both phases are OVERHEAD-bound. A forward pass is hundreds of
small GPU kernels plus Python issuing them plus a sync, and that fixed cost (~1 ms here) dwarfs the
actual math. The signatures to look for in the output:
  - prefill time that barely changes with prompt length      -> overhead-bound (GPU not saturated)
  - prefill time growing ~linearly with B*T                  -> compute-bound
  - decode "effective bandwidth" far below the chip's ~100+ GB/s, and quantizing not helping
                                                             -> overhead-bound
  - quantizing cutting decode ms/token                       -> bandwidth-bound
Renderer analogy: a tiny model is draw-call-bound, not fill-rate- or bandwidth-bound.

As with profile_train.py, every timer brackets its work with mx.eval (MLX is lazy), and each
measurement is warmed up first.

Run it from anywhere; paths (--ckpt, the corpus, the capture) are resolved against the repo root.
"""
import argparse
import os
import statistics
import sys
import time
from pathlib import Path

# This script lives in profiling/: import config/model/train from the repo root, and resolve the
# relative paths in config.py (ckpt.npz, the corpus) against the repo root too.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

# Metal only allows GPU captures if this is set BEFORE MLX is imported — so parse args first.
ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="ckpt.npz")
ap.add_argument("--meta", default="ckpt.json")
ap.add_argument("--random", action="store_true",
                help="profile a random-init model built from config.config instead of a checkpoint")
ap.add_argument("--medium", action="store_true",
                help="profile a random-init config.medium() model (implies --random)")
ap.add_argument("--vocab", type=int, default=0,
                help="vocab size for --random (default: bpe_vocab_size for BPE configs, else 96)")
ap.add_argument("--quantize", default="0,4,8",
                help="comma-separated bit widths to compare (0 = unquantized)")
ap.add_argument("--batch", default="1", help="comma-separated batch sizes for the prefill sweep")
ap.add_argument("--decode_tokens", type=int, default=0,
                help="tokens to generate (default: block_size + 64, to cross the block_size cliff)")
ap.add_argument("--capture", action="store_true", help="write profiling/out/decode_step.gputrace (one step)")
args = ap.parse_args()
args.random = args.random or args.medium
if args.capture:
    os.environ["MTL_CAPTURE_ENABLED"] = "1"

import mlx.core as mx                                            # noqa: E402
from mlx.utils import tree_map                                   # noqa: E402

from config import config, medium                                # noqa: E402
from model import GPT                                            # noqa: E402
from sample import _nbytes, generate, load_model, quantize_model # noqa: E402

CAPTURE_PATH = Path("profiling/out/decode_step.gputrace")
PROMPT = 8                       # decode starts after an 8-token prompt


def get_model(bits: int):
    """The model to profile, optionally quantized to `bits`. Returns (model, vocab_size)."""
    if not args.random:
        model, encode, _ = load_model(args.ckpt, args.meta, quantize=bits)
        return model, model.token_emb.weight.shape[0]
    cfg = medium() if args.medium else config
    vocab = args.vocab or (cfg.bpe_vocab_size if cfg.tokenizer == "bpe" else 96)
    mx.random.seed(cfg.seed)
    model = GPT(cfg, vocab)
    if cfg.dtype != "float32":
        dt = getattr(mx, cfg.dtype)
        model.update(tree_map(lambda p: p.astype(dt), model.parameters()))
    if bits:
        quantize_model(model, bits=bits, group_size=64)
    mx.eval(model.parameters())
    return model, vocab


def timed(fn, reps: int = 20, warmup: int = 3) -> float:
    """Median seconds per call of fn(), which must force its own work with mx.eval."""
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def prefill_sweep(model, vocab, batches):
    """One forward pass over a whole (B, T) prompt, for growing T: the prompt-processing cost."""
    bs = model.block_size
    lengths = sorted({1, 16, bs // 4, bs // 2, bs})
    print(f"\nPREFILL  (one forward pass over the whole prompt)")
    print(f"{'B':>4} {'T':>5} {'ms':>8} {'prompt tok/s':>14}")
    for B in batches:
        for T in lengths:
            idx = mx.random.randint(0, vocab, (B, T))
            s = timed(lambda: mx.eval(model(idx)[0]))
            print(f"{B:>4} {T:>5} {1000 * s:8.2f} {B * T / s:14,.0f}")


def decode_profile(model, vocab, n_new):
    """Per-token latency of the real generate() loop, measured between on_token callbacks."""
    idx = mx.random.randint(0, vocab, (1, PROMPT))
    generate(model, idx, 5, top_k=40)                  # warm-up
    gaps, last = [], [0.0]

    def on_token(_):
        now = time.perf_counter()
        gaps.append(now - last[0])
        last[0] = now

    last[0] = time.perf_counter()
    generate(model, idx, n_new, top_k=40, on_token=on_token)
    # gaps[i] is the token at absolute position PROMPT + i. gaps[0] includes the prompt's prefill.
    bs = model.block_size
    cached = [g for i, g in enumerate(gaps[1:], start=1) if PROMPT + i < bs]
    reprime = [g for i, g in enumerate(gaps) if PROMPT + i > bs]
    return gaps[0], statistics.median(cached), (statistics.median(reprime) if reprime else None)


def capture_decode_step(model, vocab):
    """Record a single KV-cached decode step (prime the cache first, then capture one token)."""
    if os.path.exists(CAPTURE_PATH):
        raise SystemExit(f"{CAPTURE_PATH} already exists — delete it first")
    idx = mx.random.randint(0, vocab, (1, PROMPT))
    _, _, caches = model(idx)
    mx.eval(caches)
    nxt = mx.random.randint(0, vocab, (1, 1))
    CAPTURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    mx.eval(nxt)
    # synchronize() on both sides: start/stop around a queue with work still in flight can give an
    # empty or partial capture.
    mx.synchronize()
    mx.metal.start_capture(str(CAPTURE_PATH))
    logits, _, caches = model(nxt, caches=caches)
    mx.eval(logits, caches)
    mx.synchronize()
    mx.metal.stop_capture()
    print(f"\nwrote {CAPTURE_PATH} (one decode step) — open it with:  open {CAPTURE_PATH}")


def main():
    bits_list = [int(b) for b in args.quantize.split(",")]
    batches = [int(b) for b in args.batch.split(",")]

    model, vocab = get_model(0)
    cfg = medium() if args.medium else config
    src = (f"random {cfg.dtype} {'medium()' if args.medium else 'config'} model"
           if args.random else args.ckpt)
    print(f"{src}: {model.num_params() / 1e6:.2f}M params, vocab {vocab}, "
          f"block_size {model.block_size}, {_nbytes(model) / 1e6:.1f} MB of weights")
    prefill_sweep(model, vocab, batches)

    n_new = args.decode_tokens or model.block_size + 64
    print(f"\nDECODE  (generate {n_new} tokens after an {PROMPT}-token prompt, batch 1, top_k 40)")
    print(f"{'weights':>9} {'MB':>7} {'1st tok ms':>11} {'ms/token':>9} {'tok/s':>8} "
          f"{'eff. GB/s':>10} {'re-prime ms':>12}")
    for bits in bits_list:
        m = model if bits == 0 else get_model(bits)[0]
        mb = _nbytes(m) / 1e6
        first, per_tok, reprime = decode_profile(m, vocab, n_new)
        # If decode were purely bandwidth-bound, every token would cost (weight bytes / bandwidth).
        # Turn that around: weight bytes / measured time = the bandwidth we'd *need* to be using.
        eff_gbs = mb / 1e3 / per_tok
        name = "float" if bits == 0 else f"{bits}-bit"
        rp = f"{1000 * reprime:12.2f}" if reprime is not None else f"{'-':>12}"
        print(f"{name:>9} {mb:7.1f} {1000 * first:11.2f} {1000 * per_tok:9.2f} "
              f"{1 / per_tok:8,.0f} {eff_gbs:10.1f} {rp}")
    print("  ms/token  = median over positions that use the KV cache (before block_size)")
    print("  re-prime  = median past block_size, where every step re-runs the whole window")
    print("  eff. GB/s = weight MB / ms per token; far below the chip's bandwidth = overhead-bound")

    if args.capture:
        capture_decode_step(model, vocab)


if __name__ == "__main__":
    main()
