"""
profiling/profile_train.py — where does a training run's time go?

    python profiling/profile_train.py                   # time each phase, predict the full run, peak memory
    python profiling/profile_train.py --steps 200       # more steps = steadier numbers
    python profiling/profile_train.py --capture         # also record ONE training step as a Metal GPU trace

It uses the real pieces from train.py (build_model / build_optimizer / make_train_step and
estimate_loss's loss_fn), for whatever `config.config` currently is — so switching config.py to
`medium()` profiles the medium model. Nothing is saved; no checkpoint is touched.

THE ONE THING TO KNOW ABOUT TIMING MLX: it is lazy. `loss = step(x, y)` only *builds* the graph and
returns almost instantly; the GPU does the work when something forces it (`mx.eval(...)`,
`.item()`, `print`). So every timer below brackets the work with an explicit `mx.eval` — the
same reason a renderer waits on a fence before reading a GPU timer. Without it you would be timing
how fast Python can describe the work, not how fast the GPU does it.

The three phases of a training run:
  - get_batch  : NumPy gathers random windows from the memory-mapped corpus -> GPU arrays.
  - train step : the compiled forward + backward + optimizer update (+ weight decay). GPU-bound.
  - eval batch : estimate_loss's forward pass — NOT compiled, no backward, and `.item()` makes
                 Python wait for the result before issuing the next one. Short bursts + syncs.

--capture writes `profiling/out/train_step.gputrace`, a Metal GPU capture of one compiled step (the
equivalent of an Xcode frame capture; several GB). Open it, press Replay, and you see every kernel
mx.compile produced — the matmuls, softmax, fused elementwise ops — with their GPU timings. For a
whole-run timeline showing GPU idle gaps (stalls), use Instruments instead:
    xcrun xctrace record --template 'Metal System Trace' --launch -- "$(pyenv which python3)" train.py

Run it from anywhere; paths (--ckpt, the corpus, the capture) are resolved against the repo root.
"""
import argparse
import os
import sys
import time
from pathlib import Path

# This script lives in profiling/: import config/model/train from the repo root, and resolve the
# relative paths in config.py (ckpt.npz, the corpus) against the repo root too.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

# Metal only allows GPU captures if this is set BEFORE the Metal device is created, i.e. before
# MLX is imported — so parse --capture first.
ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=100, help="training steps to time")
ap.add_argument("--warmup", type=int, default=10,
                help="untimed steps first: the first call traces + compiles the graph")
ap.add_argument("--eval_batches", type=int, default=50, help="eval forward passes to time")
ap.add_argument("--capture", action="store_true", help="write profiling/out/train_step.gputrace (one step)")
args = ap.parse_args()
if args.capture:
    os.environ["MTL_CAPTURE_ENABLED"] = "1"

import mlx.core as mx                                         # noqa: E402  (after the env var)

from config import config                                     # noqa: E402
from data import get_batch, load_data                         # noqa: E402
from train import build_model, build_optimizer, loss_fn, make_train_step   # noqa: E402

CAPTURE_PATH = Path("profiling/out/train_step.gputrace")


def ms(seconds: float) -> str:
    return f"{1000 * seconds:7.2f} ms"


def main():
    mx.random.seed(config.seed)
    train_data, val_data, tokenizer = load_data()
    model = build_model(tokenizer.vocab_size)
    step, state = make_train_step(model, build_optimizer())
    B, T = config.batch_size, config.block_size
    print(f"model {model.num_params()/1e6:.2f}M params, dtype={config.dtype}, "
          f"batch {B} x block {T} = {B*T:,} tokens/step")

    # Warm-up: the FIRST call of a compiled function traces the Python code and builds the fused
    # graph, which is slow and not representative. Run a few steps untimed.
    t0 = time.perf_counter()
    for _ in range(args.warmup):
        x, y = get_batch(train_data, T, B)
        step(x, y)
        mx.eval(state)
    print(f"warm-up ({args.warmup} steps, includes compiling): {time.perf_counter() - t0:.2f} s")
    mx.reset_peak_memory()

    # Phase 1 + 2: the training loop, split into its two halves.
    t_batch = t_step = 0.0
    for _ in range(args.steps):
        t0 = time.perf_counter()
        x, y = get_batch(train_data, T, B)
        mx.eval(x, y)                                  # make sure the batch is really on the GPU
        t1 = time.perf_counter()
        step(x, y)
        mx.eval(state)                                 # force the GPU to finish the whole step
        t2 = time.perf_counter()
        t_batch += t1 - t0
        t_step += t2 - t1
    t_batch /= args.steps
    t_step /= args.steps

    # Phase 3: an eval batch, exactly as estimate_loss does it (uncompiled forward + .item()).
    t0 = time.perf_counter()
    for _ in range(args.eval_batches):
        x, y = get_batch(val_data, T, B)
        loss_fn(model, x, y).item()
    t_eval = (time.perf_counter() - t0) / args.eval_batches

    # Scale up to a full `python train.py` run with the current config.
    n_steps = config.max_iters + 1
    n_evals = config.max_iters // config.eval_interval + 1
    total_train = n_steps * (t_batch + t_step)
    total_eval = n_evals * 2 * config.eval_iters * t_eval      # train AND val split each time
    total = total_train + total_eval

    print()
    print(f"{'phase':<12} {'per call':>11}   full run ({config.max_iters} iters)")
    print(f"{'get_batch':<12} {ms(t_batch)}   {n_steps * t_batch:7.1f} s  "
          f"({100 * n_steps * t_batch / total:4.1f}%)")
    print(f"{'train step':<12} {ms(t_step)}   {n_steps * t_step:7.1f} s  "
          f"({100 * n_steps * t_step / total:4.1f}%)   {B * T / t_step:,.0f} tokens/s")
    print(f"{'eval batch':<12} {ms(t_eval)}   {total_eval:7.1f} s  "
          f"({100 * total_eval / total:4.1f}%)   {n_evals} evals x 2 splits x {config.eval_iters}")
    print(f"{'predicted':<12} {'':>11}   {total:7.1f} s  (~{total / 60:.1f} min)")
    # Peak includes everything the backward pass keeps alive (activations, e.g. one
    # (B, n_head, T, T) attention matrix per layer) plus MLX's buffer cache, which holds on to freed
    # GPU memory for reuse — so it is far bigger than the weights themselves.
    print(f"peak memory during the timed steps: {mx.get_peak_memory() / 1e6:,.0f} MB")

    if args.capture:
        if os.path.exists(CAPTURE_PATH):
            raise SystemExit(f"{CAPTURE_PATH} already exists — delete it first")
        CAPTURE_PATH.parent.mkdir(parents=True, exist_ok=True)
        x, y = get_batch(train_data, T, B)
        mx.eval(x, y)
        # synchronize() on both sides: start/stop around a queue with work still in flight can
        # give an empty or partial capture.
        mx.synchronize()
        mx.metal.start_capture(str(CAPTURE_PATH))
        step(x, y)
        mx.eval(state)
        mx.synchronize()
        mx.metal.stop_capture()
        print(f"\nwrote {CAPTURE_PATH} — open it with:  open {CAPTURE_PATH}")


if __name__ == "__main__":
    main()
