"""
tests/test_model.py — the model itself: shapes, causality, the KV cache, init, and that it learns.

Every test builds a TINY random-init model (2 layers, 32-dim) so the whole file runs in a couple of
seconds and needs no dataset or checkpoint (except the last test, which loads the real one if it
exists).

All calls into the model go through the two helpers `build()` and `forward()` below. If you
change GPT's constructor or its return value, fix it in ONE place here instead of in every test.
"""
import math
import os

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import pytest
from mlx.utils import tree_flatten, tree_map

from config import Config
from model import GPT
from sample import generate

VOCAB = 65   # about the size of a char-level vocab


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
    n = sum(p.size for _, p in tree_flatten(model.parameters()))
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


def test_rejects_sequence_longer_than_block_size():
    model = build()
    with pytest.raises(AssertionError):
        forward(model, mx.zeros((1, model.block_size + 1), dtype=mx.int32))


def test_param_count_matches_formula():
    # Guards both the architecture and the "~2.7M params" claims in README/config/docs. Per block:
    #   qkv  : C x 3C weight + 3C bias      proj : C x C  + C
    #   up   : C x 4C        + 4C           down : 4C x C + C
    #   ln1, ln2 : C each
    # = 12C^2 + 11C. Plus the (tied) token embedding V x C and the final norm C.
    cfg = Config()                                   # the real default shape
    C, L, V = cfg.n_embd, cfg.n_layer, VOCAB
    expected = V * C + L * (12 * C * C + 11 * C) + C
    assert GPT(cfg, V).num_params() == expected
    assert round(expected / 1e6, 2) == 2.68          # what the docs say


def test_residual_output_projections_get_scaled_init():
    # _init_weights finds attention's `proj` and the MLP's `down` BY NAME and shrinks their init by
    # 1/sqrt(2*n_layer). Rename either layer and the scaling silently stops applying — training
    # still works, so nothing else would notice. This test does.
    cfg = Config()
    mx.random.seed(0)
    model = GPT(cfg, VOCAB)
    small = 0.02 / (2 * cfg.n_layer) ** 0.5
    for name, w in tree_flatten(model.parameters()):
        if not name.endswith(".weight") or w.ndim != 2:
            continue                                 # skip biases and RMSNorm gains
        scaled = name.endswith("attn.proj.weight") or name.endswith("ffn.down.weight")
        want = small if scaled else 0.02
        got = mx.std(w).item()
        assert abs(got - want) / want < 0.1, f"{name}: std {got:.4f}, expected {want:.4f}"


def test_kv_cache_matches_full_forward():
    # Feeding a sequence one token at a time through the KV cache must give the SAME logits as one
    # full forward pass. This pins down the cache concat, the RoPE `offset`, and the generalized
    # causal mask all at once (a sharper check than comparing sampled tokens).
    model = build()
    x, _ = random_batch(B=2, T=12)
    full, _ = forward(model, x)                      # (B, T, vocab) in one go

    logits, _, caches = model(x[:, :5])              # prime the cache on a 5-token prefix
    steps = [logits]
    for t in range(5, x.shape[1]):                   # then one token at a time
        logits, _, caches = model(x[:, t:t + 1], caches=caches)
        steps.append(logits)
    incremental = mx.concatenate(steps, axis=1)
    assert mx.allclose(full, incremental, atol=1e-4).item()


@pytest.mark.xfail(strict=True, reason="REVIEW: RoPE's float32 cos/sin promote bf16 Q/K to float32")
def test_bfloat16_model_stays_bfloat16():
    # With cfg.dtype="bfloat16" (medium preset) the whole forward pass should run in bf16; only the
    # loss upcasts to float32 on purpose. If something mixes in a float32 array, MLX promotes the
    # result and everything after it silently runs in float32 — costing the memory/speed bf16 is for.
    model = build()
    model.update(tree_map(lambda p: p.astype(mx.bfloat16), model.parameters()))
    x, y = random_batch()
    logits, loss, caches = model(x, y)
    assert loss.dtype == mx.float32                  # deliberate upcast for the loss
    assert logits.dtype == mx.bfloat16
    assert caches[0][0].dtype == mx.bfloat16         # the cached Keys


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
    out = generate(model, prompt, max_new_tokens=10, temperature=1.0, top_k=5)
    assert out.shape == (1, 13)
    assert mx.array_equal(out[:, :3], prompt).item()   # the prompt is kept, tokens appended
    assert ((out >= 0) & (out < VOCAB)).all().item()


@pytest.mark.parametrize("n_new", [5, 30])   # 30 > block_size: exercises the context sliding
def test_generate_matches_naive_greedy(n_new):
    # top_k=1 makes sampling greedy (only the argmax survives the filter), so sample.generate —
    # with its KV cache and window re-priming — must produce exactly what the naive
    # full-recompute loop produces. If you remove the KV cache, this should STILL pass.
    model = build()
    prompt = mx.array([[5, 6, 7, 8]])
    fast = generate(model, prompt, max_new_tokens=n_new, temperature=1.0, top_k=1)
    slow = greedy_reference(model, prompt, n_new)
    assert fast.tolist() == slow.tolist()


# --- the real trained checkpoint ----------------------------------------------------------------

@pytest.mark.skipif(not (os.path.exists("ckpt.npz") and os.path.exists("ckpt.json")),
                    reason="no trained ckpt.npz/ckpt.json (run train.py)")
def test_trained_checkpoint_still_loads():
    # The tiny random models above can't tell you whether your EXISTING checkpoint still fits
    # the model. This one can: load_weights is strict, so a renamed/removed/reshaped parameter
    # fails here. If you change the architecture on purpose (e.g. swap RoPE for a learned
    # position table), this failing is expected — retrain with train.py.
    from sample import load_model
    model, encode, decode = load_model("ckpt.npz", "ckpt.json")
    out = generate(model, mx.array([encode("Once upon a time")]), max_new_tokens=20, top_k=1)
    assert len(decode(out[0].tolist())) > len("Once upon a time")
