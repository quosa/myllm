"""
tests/test_train.py — pieces of the training loop that can be checked without a training run.
"""
from mlx.utils import tree_flatten
import mlx.nn as nn

from config import Config
from model import GPT
from train import build_decay_mask


def test_weight_decay_hits_exactly_the_linear_weights():
    # Decay should shrink the Linear weight matrices only: never biases, RMSNorm gains, or the
    # (tied) token embedding. Adding a new 2-D parameter that shouldn't decay would trip this.
    model = GPT(Config(n_embd=32, n_head=4, n_layer=2), 65)
    mask = build_decay_mask(model.parameters())
    linear_weights = {f"{name}.weight" for name, m in model.named_modules()
                      if isinstance(m, nn.Linear)}
    decayed = {name for name, on in mask.items() if on == 1.0}
    assert decayed == linear_weights
    assert set(mask) == {name for name, _ in tree_flatten(model.parameters())}   # nothing missed
