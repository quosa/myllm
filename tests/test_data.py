"""
tests/test_data.py — the bottom layer: tokenizers, the batch sampler, the token cache, and the
config round-trip. None of these need a GPU model or the real corpus.
"""
import numpy as np
import mlx.core as mx
import pytest

import data
from bpe import BPETokenizer
from config import Config, from_saved
from data import CharTokenizer, get_batch, load_tokenizer

TEXT = "the cat sat on the mat. the dog ate the hat.\n" * 20


# --- char tokenizer ---------------------------------------------------------------------------

def test_char_roundtrip_and_meta():
    tok = CharTokenizer(TEXT)
    ids = tok.encode("the cat")
    assert tok.decode(ids) == "the cat"
    assert tok.vocab_size == len(set(TEXT))
    # The saved vocab must rebuild the SAME id mapping, or a checkpoint decodes to gibberish.
    again = load_tokenizer(tok.to_meta())
    assert isinstance(again, CharTokenizer)
    assert again.encode(TEXT) == tok.encode(TEXT)


def test_char_drops_unknown_characters():
    tok = CharTokenizer(TEXT)
    assert tok.decode(tok.encode("cat🙂Z")) == "cat"    # emoji and 'Z' aren't in the vocab


# --- BPE tokenizer ----------------------------------------------------------------------------

def test_bpe_roundtrip_any_text():
    tok = BPETokenizer().train(TEXT, vocab_size=270)
    assert tok.vocab_size == 270
    # Byte-level: text the tokenizer never saw (accents, emoji) still round-trips exactly.
    for s in ["the cat sat", "café ✓ 🙂", ""]:
        assert tok.decode(tok.encode(s)) == s
    assert len(tok.encode("the cat sat")) < len("the cat sat".encode())   # it actually compresses


def test_bpe_meta_rebuilds_identical_tokenizer():
    tok = BPETokenizer().train(TEXT, vocab_size=270)
    again = load_tokenizer(tok.to_meta())
    assert isinstance(again, BPETokenizer)
    assert again.encode(TEXT) == tok.encode(TEXT)        # merge ORDER survived the JSON trip


# --- batches --------------------------------------------------------------------------------

def test_get_batch_targets_are_inputs_shifted_by_one():
    # Use data[i] = i so "the next token" is literally "+1".
    corpus = np.arange(1000, dtype=np.uint16)
    mx.random.seed(0)
    x, y = get_batch(corpus, block_size=16, batch_size=8)
    assert x.shape == y.shape == (8, 16)
    assert x.dtype == y.dtype == mx.int32
    assert mx.array_equal(y, x + 1).item()
    assert (y.max() < 1000).item()                       # windows never run off the end


# --- tokenized-corpus cache -------------------------------------------------------------------

@pytest.mark.xfail(strict=True, reason="REVIEW: token cache key ignores the BPE merges")
def test_token_cache_rebuilds_when_tokenizer_changes(tmp_path, monkeypatch):
    # Two BPE tokenizers with the SAME vocab size but different merges (e.g. after changing
    # bpe_train_chars) encode the corpus differently. The cache must notice, or training silently
    # runs on ids from the old tokenizer while ckpt.json saves the new one.
    monkeypatch.setattr(data.config, "data_path", str(tmp_path / "corpus.txt"))
    monkeypatch.setattr(data.config, "tokenizer", "bpe")
    tok_a = BPETokenizer().train("the cat sat. " * 50, vocab_size=260)
    tok_b = BPETokenizer().train("a dog ate a hat. " * 50, vocab_size=260)
    assert tok_a.encode(TEXT) != tok_b.encode(TEXT)

    data.load_tokens(TEXT, tok_a)                        # writes the cache
    ids = data.load_tokens(TEXT, tok_b)                  # should rebuild, not reuse
    assert ids.tolist() == tok_b.encode(TEXT)


# --- config -----------------------------------------------------------------------------------

def test_from_saved_ignores_removed_knobs():
    saved = {**Config(n_layer=3).__dict__, "use_moe": True, "n_kv_head": 2}   # knobs since removed
    cfg = from_saved(saved)
    assert cfg.n_layer == 3
    assert not hasattr(cfg, "use_moe")
