"""
tests/test_train.py — pieces of the training loop that can be checked without a training run.
"""
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten

from config import Config
from model import GPT
from train import build_decay_mask, make_train_step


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


def test_compiled_train_step_learns():
    # The REAL compiled step from train.py (mx.compile + clip + AdamW + masked weight decay), not a
    # re-implementation. Overfitting one fixed batch must drive the loss down. If you ever add
    # randomness inside the step (dropout, say) and break the compile state list, this crashes.
    mx.random.seed(0)
    model = GPT(Config(block_size=16, n_embd=32, n_head=4, n_layer=2), 65)
    step, state = make_train_step(model, optim.AdamW(learning_rate=3e-3, weight_decay=0.0))
    data = mx.random.randint(0, 65, (4, 17), key=mx.random.key(1))
    x, y = data[:, :-1], data[:, 1:]
    losses = []
    for _ in range(60):
        loss = step(x, y)
        mx.eval(state, loss)
        losses.append(loss.item())
    assert losses[-1] < 0.5 * losses[0], f"loss only went {losses[0]:.3f} -> {losses[-1]:.3f}"
