"""
tests/test_sample.py — generation and the checkpoint contract: the sampling helpers, the
generate loop's callback, and that a saved checkpoint loads back into an identical model.
"""
import json
from dataclasses import asdict

import mlx.core as mx
import pytest
from mlx.utils import tree_flatten

from config import Config
from data import CharTokenizer
from model import GPT
from sample import apply_repetition_penalty, generate, load_model, sample_top_p

TINY = dict(block_size=16, n_head=4, n_layer=2, dropout=0.0)


def build(n_embd=32, vocab=65):
    mx.random.seed(0)
    return GPT(Config(n_embd=n_embd, **TINY), vocab)


# --- sampling helpers -------------------------------------------------------------------------

def test_top_p_tiny_is_greedy():
    # With top_p -> 0 only the single most likely token survives the nucleus.
    logits = mx.random.normal((8, 50))
    for _ in range(5):
        assert mx.array_equal(sample_top_p(logits, 1e-6), mx.argmax(logits, axis=-1)).item()


def test_repetition_penalty_lowers_only_seen_tokens():
    logits = mx.array([[2.0, -2.0, 2.0, -2.0]])
    seen = mx.array([[0, 1]])                            # tokens 0 and 1 already generated
    out = apply_repetition_penalty(logits, seen, 2.0)
    # Seen tokens get LESS likely whatever their sign; unseen ones are untouched.
    assert out.tolist() == [[1.0, -4.0, 2.0, -2.0]]


def test_on_token_can_stop_generation():
    model = build()
    out = generate(model, mx.array([[1, 2, 3]]), max_new_tokens=10, on_token=lambda t: True)
    assert out.shape == (1, 4)                           # stopped right after the first new token


@pytest.mark.xfail(strict=True, reason="REVIEW: --temperature 0 divides logits by zero")
def test_temperature_zero_means_greedy():
    model = build()
    prompt = mx.array([[5, 6, 7]])
    greedy = generate(model, prompt, max_new_tokens=8, top_k=1)
    assert generate(model, prompt, max_new_tokens=8, temperature=0.0).tolist() == greedy.tolist()


# --- checkpoint round-trip --------------------------------------------------------------------

def save_like_train(model, tok, cfg, tmp_path):
    """Write a checkpoint in exactly the format train.py does (weights .npz + meta .json)."""
    ckpt, meta = tmp_path / "ckpt.npz", tmp_path / "ckpt.json"
    mx.savez(str(ckpt), **dict(tree_flatten(model.parameters())))
    meta.write_text(json.dumps({"tokenizer": tok.to_meta(), "config": asdict(cfg)}))
    return str(ckpt), str(meta)


def test_checkpoint_roundtrip_gives_identical_model(tmp_path):
    tok = CharTokenizer("abcdefghij klmnop.\n")
    model = build(vocab=tok.vocab_size)
    ckpt, meta = save_like_train(model, tok, model.cfg, tmp_path)

    loaded, encode, decode = load_model(ckpt, meta)
    x = mx.array([encode("abc def")])
    assert mx.allclose(model(x)[0], loaded(x)[0]).item()
    assert decode(encode("abc def")) == "abc def"


def test_quantized_checkpoint_still_generates(tmp_path):
    # n_embd=64 so every matrix's last dim divides the default group size (64) and gets quantized.
    tok = CharTokenizer("abcdefghij klmnop.\n")
    model = build(n_embd=64, vocab=tok.vocab_size)
    ckpt, meta = save_like_train(model, tok, model.cfg, tmp_path)

    loaded, encode, _ = load_model(ckpt, meta, quantize=4)
    assert "scales" in loaded.blocks[0].attn.qkv     # it really is a QuantizedLinear now
    out = generate(loaded, mx.array([encode("abc")]), max_new_tokens=5, top_k=5)
    assert out.shape == (1, 8)
