"""
profiling/trace_forward.py — see ONE tiny forward pass at every level, from nn.Module to GPU kernel.

    python profiling/trace_forward.py               # the MLX graph: forward.dot / forward.svg + op table
    python profiling/trace_forward.py --kernels     # + the actual Metal kernels the GPU ran (Instruments)
    python profiling/trace_forward.py --capture     # + forward.gputrace for Xcode (open it, press Replay)
    python profiling/trace_forward.py --layers 2 --tokens 8     # grow it step by step

The model is deliberately tiny — 1 layer, 2 heads, 64 wide, a 16-token vocab, a 4-token prompt,
random weights — so every operation fits on one screen and maps back to a line of model.py.
docs/FORWARD_PASS.md walks through the output level by level.

The levels (numbered as in docs/FORWARD_PASS.md):
  1-2. the outline and the mlx.nn code -> model.py itself
  3. MLX graph primitives              -> mx.export_to_dot: the lazy graph BEFORE anything runs
                                          (Gather, AddMM, Matmul, Softmax, ... plus free "views")
  4. Metal compute kernels             -> --kernels records the run with Instruments' Metal System
                                          Trace and lists the pipelines our process used
                                          (steel_gemm_*, rmsfloat32, block_softmax_float32, ...)

Two details that make level 4 clean:
  - the weights are created on the CPU stream, so random-number kernels from initialization don't
    show up — every GPU kernel listed belongs to the forward pass;
  - Instruments is launched on sys.executable (the real interpreter), not a pyenv/venv shim script.
Outputs go to profiling/out/ (gitignored).
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))                # so `import model` works from this subfolder
OUT = ROOT / "profiling" / "out"
CHILD_ENV = "TRACE_FORWARD_CHILD"            # under Instruments: a file the child writes its pid to

ap = argparse.ArgumentParser()
ap.add_argument("--layers", type=int, default=1)
ap.add_argument("--heads", type=int, default=2)
ap.add_argument("--embd", type=int, default=64)
ap.add_argument("--vocab", type=int, default=16)
ap.add_argument("--tokens", type=int, default=4, help="prompt length T")
ap.add_argument("--kernels", action="store_true",
                help="record with Instruments (Metal System Trace) and list the GPU kernels used")
ap.add_argument("--capture", action="store_true",
                help="write profiling/out/forward.gputrace (open in Xcode, then press Replay)")
args = ap.parse_args()
if args.capture:
    os.environ["MTL_CAPTURE_ENABLED"] = "1"  # must be set before MLX creates the Metal device

import mlx.core as mx                        # noqa: E402

from config import Config                    # noqa: E402
from model import GPT                        # noqa: E402

# MLX ops that (usually) only change an array's shape/strides metadata and share its buffer — no
# GPU kernel. Split is a set of slices; Reshape of a non-contiguous array is the exception: it has
# to copy (that's the g3_copy kernel when the attention heads are merged back).
VIEW_OPS = {"Reshape", "Transpose", "Broadcast", "ExpandDims", "Squeeze", "Flatten", "Unflatten",
            "Split", "Slice", "AsStrided"}

# How to read a kernel name: MLX's prefixes say how the inputs are laid out in memory.
#   v_ unary, contiguous     vv_ binary, both contiguous      vs_/sv_ vector op scalar
#   ss_ scalar-scalar        s_ scalar      g2_/g3_/gg2_ "general": strided (non-contiguous) inputs
# and the suffix is the dtype (float32, int32 ...).
KERNEL_MEANING = [     # in forward-pass order; the first matching pattern wins
    (r"^gather",                                "embedding lookup: gather rows of the token table"),
    (r"^rms",                                   "RMSNorm, one fused kernel (ln1, ln2, ln_f)"),
    (r"^steel_gemm_fused_nt.*use_out_source_t", "matmul x·Wᵀ + bias in one kernel: nn.Linear (qkv, proj, up)"),
    # With a single token (--tokens 1, i.e. a decode step) every matmul is matrix x VECTOR: gemv.
    (r"^gemv_float.*axpby1",                    "gemv W·x + bias (axpby1): nn.Linear, one token (decode)"),
    (r"^arangefloat",                           "RoPE tables: arange of frequency index / positions"),
    (r"Negative|^vs_Divide",                    "RoPE tables: -i / half"),
    (r"Power",                                  "RoPE tables: base ** (-i/half)"),
    (r"^sv_Multiply",                           "RoPE tables: position x frequency (one position: scalar · vector)"),
    (r"^v_Cos|^v_Sin",                          "RoPE tables: cos / sin of position x frequency"),
    (r"^g[23]_Multiply",                        "RoPE rotation: x1·cos, x2·sin ... (strided halves)"),
    (r"^vv_Subtract",                           "RoPE rotation: x1·cos - x2·sin"),
    (r"^vv_Add",                                "elementwise add: RoPE (x2·cos + x1·sin) and the residuals"),
    (r"^gg2_copy",                              "concatenate: glue the two rotated RoPE halves back together"),
    (r"^steel_gemm_fused_nt",                   "matmul A·Bᵀ: Q·Kᵀ scores, and the tied output head"),
    (r"^gemv_float.*axpby0",                    "gemv, no bias (axpby0): Q·Kᵀ scores / tied output head, one token"),
    (r"^vs_Multiply",                           "scale scores by 1/sqrt(head_dim)"),
    (r"^arangeint|^(vs|ss)_Addint",             "causal mask: positions (offset + arange)"),
    (r"LessEqual",                              "causal mask: k_pos <= q_pos"),
    (r"Select",                                 "causal mask: where(mask, scores, -inf)"),
    (r"^block_softmax",                         "softmax over each attention row"),
    (r"^steel_gemm_fused_nn",                   "matmul A·B: attention weights · V"),
    (r"^gemv_t_",                               "gemv, matrix read transposed: attention weights · V, one token"),
    (r"^g3_copy",                               "strided copy: transpose -> reshape when merging heads"),
    (r"Erf",                                    "GELU: x·Φ(x) via erf, JIT-fused into one kernel"),
    (r"Sigmoid.*Multiply",                      "SiLU: x·sigmoid(x), JIT-fused (SwiGLU)"),
    (r"^steel_gemm_splitk_nt",                  "split-K matmul, partial sums: nn.Linear with a long inner dim (MLP down)"),
    (r"^steel_gemm_splitk_accum.*axbpy",        "split-K: add up the partial sums + bias"),
]


def describe(kernel: str) -> tuple[int, str]:
    """(position in the forward pass, meaning) for a kernel name; unknown ones sort last."""
    for i, (pattern, meaning) in enumerate(KERNEL_MEANING):
        if re.search(pattern, kernel):
            return i, meaning
    return len(KERNEL_MEANING), "?"


def build():
    """The tiny model + prompt. Weights are made on the CPU so no init kernels touch the GPU."""
    cfg = Config(n_layer=args.layers, n_head=args.heads, n_embd=args.embd,
                 block_size=max(16, args.tokens))
    with mx.stream(mx.cpu):
        mx.random.seed(0)
        model = GPT(cfg, args.vocab)
        mx.eval(model.parameters())
    idx = mx.array([[i % args.vocab for i in range(1, args.tokens + 1)]])
    return model, idx


def graph_level(model, idx):
    """Level 3: export the lazy graph of one forward pass, before it runs, and summarize it."""
    OUT.mkdir(parents=True, exist_ok=True)
    logits = model(idx)[0]                   # builds the graph only — nothing has executed yet
    dot_path = OUT / "forward.dot"
    mx.export_to_dot(str(dot_path), logits)
    ops = re.findall(r'label ?= ?"([A-Za-z]+)', dot_path.read_text())
    compute = [o for o in ops if o not in VIEW_OPS]
    views = [o for o in ops if o in VIEW_OPS]
    print(f"model: {args.layers} layer(s), {args.heads} heads, n_embd {args.embd}, vocab {args.vocab}, "
          f"prompt of {args.tokens} tokens")
    print(f"\nMLX GRAPH (level 3): {len(ops)} primitives = {len(compute)} that compute + "
          f"{len(views)} views (metadata only)")
    for name in sorted(set(compute), key=lambda n: (-compute.count(n), n)):
        print(f"  {compute.count(name):3d}  {name}")
    print("  views: " + ", ".join(f"{views.count(n)} {n}" for n in sorted(set(views))))
    if shutil.which("dot"):
        svg = OUT / "forward.svg"
        subprocess.run(["dot", "-Tsvg", str(dot_path), "-o", str(svg)], check=True)
        print(f"\nwrote {dot_path.relative_to(ROOT)} and {svg.relative_to(ROOT)} — open {svg.relative_to(ROOT)}")
    else:
        print(f"\nwrote {dot_path.relative_to(ROOT)} (install graphviz to render it: brew install graphviz)")


def run_forward_for_trace(model, idx):
    """What the Instruments child does: a few forward passes, synchronized, with small gaps."""
    for _ in range(3):
        mx.eval(model(idx)[0])
        mx.synchronize()
        time.sleep(0.1)


def kernel_level():
    """Level 4: re-run this script under Instruments and list the Metal pipelines our process used."""
    if not shutil.which("xcrun"):
        sys.exit("--kernels needs Xcode's command line tools (xcrun xctrace)")
    with tempfile.TemporaryDirectory() as tmp:
        trace = Path(tmp) / "forward.trace"
        child = [sys.executable, __file__, "--layers", str(args.layers), "--heads", str(args.heads),
                 "--embd", str(args.embd), "--vocab", str(args.vocab), "--tokens", str(args.tokens)]
        # The child must not inherit MTL_CAPTURE_ENABLED (from --capture): with it, Xcode's capture
        # layer adds its own GTMTLCapture_* kernels to the list.
        child_env = {k: v for k, v in os.environ.items() if k != "MTL_CAPTURE_ENABLED"}
        pid_file = Path(tmp) / "child.pid"
        child_env[CHILD_ENV] = str(pid_file)
        print("\nrecording a Metal System Trace (takes ~10 s) ...")
        subprocess.run(["xcrun", "xctrace", "record", "--template", "Metal System Trace",
                        "--output", str(trace), "--launch", "--", *child],
                       env=child_env, check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        xml = subprocess.run(["xcrun", "xctrace", "export", "--input", str(trace), "--xpath",
                              '/trace-toc/run/data/table[@schema="metal-shader-profiler-shader-list"]'],
                             check=True, capture_output=True, text=True).stdout
        child_pid = int(pid_file.read_text())
    # Only the child's kernels: the trace sees every process on the GPU, including this parent and
    # any other python3 (e.g. a training run) that happens to be running.
    kernels = shader_names(xml, pid=child_pid)
    kernels.sort(key=lambda k: describe(k)[0])
    print(f"\nMETAL KERNELS (level 4): {len(kernels)} distinct compute pipelines, in forward-pass "
          f"order (each runs once or more)")
    for k in kernels:
        short = k if len(k) <= 60 else k[:57] + "..."
        print(f"  {short:<60}  {describe(k)[1]}")


def shader_names(xml: str, pid: int) -> list[str]:
    """Pull 'Shader Name' out of xctrace's metal-shader-profiler-shader-list, for one process.
    xctrace XML de-duplicates repeated values as id/ref pairs, so we resolve those as we go."""
    ids, names = {}, []

    def value(el):
        if "ref" in el.attrib:
            return ids.get(el.attrib["ref"])
        v = el.attrib.get("fmt", el.text)
        if "id" in el.attrib:
            ids[el.attrib["id"]] = v
        for child in el:
            value(child)
        return v

    for row in ET.fromstring(xml).iter("row"):
        cells = [value(c) for c in row]
        if any(c and str(c).endswith(f"({pid})") for c in cells):
            names.append(cells[1].rsplit(" (", 1)[0])    # drop the " (id)" suffix
    return list(dict.fromkeys(names))


def capture_level(model, idx):
    """An Xcode GPU capture of one forward pass. The synchronize() calls matter: without them the
    capture can start/stop around an empty command queue and come out (nearly) empty."""
    path = OUT / "forward.gputrace"
    if path.exists():
        shutil.rmtree(path)
    mx.eval(model(idx)[0])                   # warm-up: build pipelines outside the capture
    mx.synchronize()
    mx.metal.start_capture(str(path))
    mx.eval(model(idx)[0])
    mx.synchronize()
    mx.metal.stop_capture()
    print(f"\nwrote {path.relative_to(ROOT)} — `open {path.relative_to(ROOT)}`, then press Replay "
          f"(needs Xcode's Metal Toolchain)")


def main():
    model, idx = build()
    if os.environ.get(CHILD_ENV):
        Path(os.environ[CHILD_ENV]).write_text(str(os.getpid()))
        run_forward_for_trace(model, idx)
        return
    graph_level(model, idx)
    if args.kernels:
        kernel_level()
    if args.capture:
        capture_level(model, idx)


if __name__ == "__main__":
    main()
