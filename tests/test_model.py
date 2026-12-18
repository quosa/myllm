"""
tests/test_model.py — a small safety net for stripping model.py down.

The idea: rip something out of model.py, run `pytest`, and see what breaks. Every test builds a
TINY random-init model (2 layers, 32-dim) so the whole file runs in a couple of seconds and
needs no dataset or checkpoint.

All calls into the model go through the two helpers `build()` and `forward()` below. If you
change GPT's constructor or its return value (e.g. drop the KV cache so it no longer returns
`caches`), fix it in ONE place here instead of in every test.
"""
import math
import os

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import pytest

from config import Config
from model import GPT

VOCAB = 65   # about the size of the char-level Shakespeare/TinyStories vocab


def tiny_config() -> Config:
    # Small enough to be instant, big enough to exercise every code path (2 layers, 4 heads).
    # dropout=0 so forward passes are deterministic and the overfit test is not fighting noise.
    return Config(block_size=16, n_embd=32, n_head=4, n_layer=2, dropout=0.0)


def build(cfg: Config | None = None) -> GPT:
    mx.random.seed(0)
    return GPT(cfg or tiny_config(), VOCAB)


def forward(model, idx, targets=None):
    """Return (logits, loss). Adapt this if GPT.__call__'s signature/return changes."""
    out = model(idx, targets)
    return out[0], out[1]


def random_batch(B=4, T=16, seed=1):
    # (B, T) token ids, and the same sequence shifted by one as next-token targets.
    key = mx.random.key(seed)
    data = mx.random.randint(0, VOCAB, (B, T + 1), key=key)
    return data[:, :-1], data[:, 1:]


# --- building / forward pass --------------------------------------------------------------------

def test_builds_and_has_parameters():
    model = build()
    mx.eval(model.parameters())
    n = sum(p.size for _, p in nn.utils.tree_flatten(model.parameters()))
    assert n > 0


def test_forward_shapes_and_initial_loss():
    model = build()
    x, y = random_batch()
    logits, loss = forward(model, x, y)
    mx.eval(logits, loss)

    assert logits.shape == (4, 16, VOCAB)              # (B, T, vocab)
    assert loss.shape == ()                            # a scalar
    # A freshly initialised model is ~uniform over the vocab, so its cross-entropy should be
    # close to ln(vocab). Way off means a broken init, a wrong loss, or a shape mix-up.
    assert abs(loss.item() - math.log(VOCAB)) < 0.5


def test_causal_future_tokens_do_not_leak():
    # Changing the LAST token must not change the logits at any EARLIER position: position t may
    # only look at tokens 0..t. If you break the causal mask, this is the test that fails.
    model = build()
    x, _ = random_batch(B=1)
    x2 = mx.concatenate([x[:, :-1], (x[:, -1:] + 1) % VOCAB], axis=1)
    a, _ = forward(model, x)
    b, _ = forward(model, x2)
    assert mx.allclose(a[:, :-1], b[:, :-1], atol=1e-5).item()
    assert not mx.allclose(a[:, -1], b[:, -1], atol=1e-5).item()


# --- training -----------------------------------------------------------------------------------

def test_can_overfit_one_batch():
    # The classic sanity check: a model that cannot memorise ONE batch cannot learn anything.
    # This is also the smallest possible MLX training loop:
    #   nn.value_and_grad(model, fn) -> calls fn, returns (loss, grads w.r.t. model's params)
    #   optimizer.update(model, grads) -> applies the step to the model in place
    model = build()
    x, y = random_batch()
    opt = optim.AdamW(learning_rate=3e-3)

    def loss_fn(model, x, y):
        return forward(model, x, y)[1]

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    first = None
    for _ in range(60):
        loss, grads = loss_and_grad(model, x, y)
        opt.update(model, grads)
        mx.eval(model.parameters(), opt.state, loss)
        first = first if first is not None else loss.item()

    assert loss.item() < 0.5 * first, f"loss only went {first:.3f} -> {loss.item():.3f}"


# --- inference ----------------------------------------------------------------------------------

def greedy_reference(model, idx, n):
    """The dumbest correct generator: re-run the FULL sequence every step, take the argmax."""
    for _ in range(n):
        logits, _ = forward(model, idx[:, -model.block_size:])
        next_id = mx.argmax(logits[:, -1, :], axis=-1)[:, None].astype(idx.dtype)
        idx = mx.concatenate([idx, next_id], axis=1)
    return idx


def test_generate_shape_and_range():
    model = build()
    prompt = mx.array([[1, 2, 3]])
    out = model.generate(prompt, max_new_tokens=10, temperature=1.0, top_k=5)
    assert out.shape == (1, 13)
    assert mx.array_equal(out[:, :3], prompt).item()   # the prompt is kept, tokens appended
    assert ((out >= 0) & (out < VOCAB)).all().item()


@pytest.mark.parametrize("n_new", [5, 30])   # 30 > block_size: exercises the context sliding
def test_generate_matches_naive_greedy(n_new):
    # top_k=1 makes sampling greedy (only the argmax survives the filter), so model.generate —
    # with its KV cache and window re-priming — must produce exactly what the naive
    # full-recompute loop produces. If you remove the KV cache, this should STILL pass.
    model = build()
    prompt = mx.array([[5, 6, 7, 8]])
    fast = model.generate(prompt, max_new_tokens=n_new, temperature=1.0, top_k=1)
    slow = greedy_reference(model, prompt, n_new)
    assert fast.tolist() == slow.tolist()


# --- the real trained checkpoint ----------------------------------------------------------------

@pytest.mark.skipif(not (os.path.exists("ckpt.npz") and os.path.exists("ckpt.json")),
                    reason="no trained ckpt.npz/ckpt.json (run train.py)")
# EXPECTED to fail right now: the existing ckpt was trained with GQA (separate q_proj/kv_proj)
# and a SwiGLU feed-forward (ffn.gate); the model now has one fused `qkv` and a GELU MLP.
# Remove this marker after retraining with train.py.
@pytest.mark.xfail(reason="ckpt.npz predates fused qkv + SwiGLU->GELU — retrain", raises=ValueError)
def test_trained_checkpoint_still_loads():
    # The tiny random models above can't tell you whether your EXISTING checkpoint still fits
    # the model. This one can: load_weights is strict, so a renamed/removed/reshaped parameter
    # fails here. If you change the architecture on purpose (e.g. swap RoPE for a learned
    # position table), this failing is expected — retrain with train.py.
    from sample import load_model
    model, encode, decode = load_model("ckpt.npz", "ckpt.json")
    out = model.generate(mx.array([encode("Once upon a time")]), max_new_tokens=20, top_k=1)
    assert len(decode(out[0].tolist())) > len("Once upon a time")
