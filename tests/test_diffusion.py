"""Diffusion machinery tests: flow matching, deep supervision, EMA, sampling.

Runs under pytest or plain `python tests/test_diffusion.py`.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch

from looped_dit_repro.diffusion import (
    ModelEMA,
    deep_supervision_loss,
    euler_sample,
    make_noisy,
    sample_t,
    velocity_mse,
    velocity_target,
)
from looped_dit_repro.model import LoopedMMDiT, ModelConfig

torch.manual_seed(0)


def test_sample_t_distribution():
    g = torch.Generator().manual_seed(3)
    t = sample_t(4096, torch.device("cpu"), g)
    assert t.min() > 0 and t.max() < 1
    # LogitNormal(-0.8, 0.8): mean of sigmoid around 0.33, left-skewed
    assert 0.25 < t.mean().item() < 0.42


def test_make_noisy_formula():
    g = torch.Generator().manual_seed(4)
    x = torch.randn(5, 3, 8, 8, generator=g)
    t = 0.05 + 0.85 * torch.rand(5, generator=g)  # away from t=1 for stable recovery
    x_t, eps = make_noisy(x, t, generator=g)
    # recompute eps from the relation and check it matches the returned one
    t4 = t.view(-1, 1, 1, 1)
    eps_recovered = (x_t - t4 * x) / (1 - t4)
    assert torch.allclose(eps_recovered, eps, atol=1e-5)
    # noise scale: std of eps ≈ 2.0
    assert abs(eps.std().item() - 2.0) < 0.15


def test_velocity_target_and_clamp():
    x = torch.randn(4, 3, 8, 8)
    t = torch.tensor([0.0, 0.5, 0.99, 1.0])
    x_t, _ = make_noisy(x, t)
    v = velocity_target(x, x_t, t)
    # t=0: x_t = eps, v = (x - eps)/1
    assert torch.allclose(v[0], (x[0] - x_t[0]) / 1.0, atol=1e-6)
    # t=0.99: 1-t = 0.01 clamped to 0.05
    denom = (1 - t[2]).clamp(min=0.05)
    assert torch.allclose(v[2], (x[2] - x_t[2]) / denom, atol=1e-6)
    # t=1: x_t = x, v = 0
    assert torch.allclose(v[3], torch.zeros_like(v[3]), atol=1e-6)


def test_deep_supervision_final_mean():
    target = torch.zeros(2, 3, 8, 8)
    final = torch.ones(2, 3, 8, 8)          # l_final = 1
    exits = {
        1: torch.full((2, 3, 8, 8), 2.0),   # l_1 = 4
        2: torch.full((2, 3, 8, 8), 3.0),   # l_2 = 9
        3: torch.zeros(2, 3, 8, 8),         # l_3 = 0
    }
    total, logs = deep_supervision_loss(final, exits, target, 4, "final_mean")
    expect = 1.0 + (4 + 9 + 0) / 3
    assert abs(total.item() - expect) < 1e-5
    assert abs(logs["exit_1"] - 4.0) < 1e-5


def test_deep_supervision_exponential():
    target = torch.zeros(2, 3, 8, 8)
    final = torch.ones(2, 3, 8, 8)          # w_4 = 1     -> 1
    exits = {
        1: torch.full((2, 3, 8, 8), 2.0),   # w_1 = 1/8   -> 0.5
        2: torch.full((2, 3, 8, 8), 3.0),   # w_2 = 1/4   -> 2.25
        3: torch.zeros(2, 3, 8, 8),         # w_3 = 1/2   -> 0
    }
    total, _ = deep_supervision_loss(final, exits, target, 4, "exponential")
    assert abs(total.item() - (1 + 0.5 + 2.25)) < 1e-5


def test_deep_supervision_final_only():
    target = torch.zeros(1, 3, 4, 4)
    final = torch.ones(1, 3, 4, 4)
    total, logs = deep_supervision_loss(final, {}, target, 4, "final")
    assert abs(total.item() - 1.0) < 1e-5
    assert "exit_1" not in logs


def test_ema_tracks_parameters():
    cfg = ModelConfig(hidden=16, heads=2, head_dim=8, mlp_inner=8,
                      image_size=8, patch_size=4, loop_split=(1, 1, 1),
                      num_loops=1, preamble_depth=1, bottleneck=4)
    m = LoopedMMDiT(cfg)
    ema = ModelEMA(m, decay=0.5)
    before = {k: v.clone() for k, v in m.state_dict().items()}
    with torch.no_grad():
        for p in m.parameters():
            p.add_(1.0)
    ema.update(m)
    sd = ema.state_dict()
    key = "head.bias"
    # shadow = 0.5 * old + 0.5 * (old + 1) = old + 0.5
    assert torch.allclose(sd[key], before[key] + 0.5)
    assert all(v.device.type == "cpu" for v in sd.values())


def test_ema_copy_to():
    cfg = ModelConfig(hidden=16, heads=2, head_dim=8, mlp_inner=8,
                      image_size=8, patch_size=4, loop_split=(1, 1, 1),
                      num_loops=1, preamble_depth=1, bottleneck=4)
    m = LoopedMMDiT(cfg)
    ema = ModelEMA(m, decay=0.0)  # decay 0 -> shadow = model exactly
    with torch.no_grad():
        for p in m.parameters():
            p.add_(1.0)
    ema.update(m)
    m2 = LoopedMMDiT(cfg)
    ema.copy_to(m2)
    for p1, p2 in zip(m.parameters(), m2.parameters()):
        assert torch.allclose(p1, p2)


def test_ema_preserves_non_float_buffers():
    """Non-floating state (int buffers) must be cloned verbatim, never coerced
    with .float() (which corrupts dtype and breaks load_state_dict)."""
    import torch.nn as nn

    class Toy(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.randn(4))
            self.register_buffer("counter", torch.tensor(7, dtype=torch.int64))

    m = Toy()
    ema = ModelEMA(m, decay=0.999)
    assert ema.shadow["counter"].dtype == torch.int64
    with torch.no_grad():
        m.counter.fill_(42)
        m.w.add_(1.0)
    ema.update(m)
    assert ema.shadow["counter"].dtype == torch.int64
    assert ema.shadow["counter"].item() == 42  # verbatim clone, not averaged


def test_euler_sample_shapes_and_range():
    cfg = ModelConfig(hidden=16, heads=2, head_dim=8, mlp_inner=8,
                      image_size=8, patch_size=4, loop_split=(1, 1, 1),
                      num_loops=2, preamble_depth=1, bottleneck=4)
    m = LoopedMMDiT(cfg).eval()
    ids = torch.randint(1, 18, (2, 12))
    mask = ids != 0
    uncond_ids = torch.zeros_like(ids)
    uncond_mask = torch.zeros_like(mask)
    g = torch.Generator().manual_seed(7)
    out = euler_sample(m, ids, mask, uncond_ids, uncond_mask,
                       cfg_scale=1.0, steps=3, generator=g)
    assert out.shape == (2, 3, 8, 8)
    assert out.min() >= -1 and out.max() <= 1
    # determinism: same seed -> same output
    g2 = torch.Generator().manual_seed(7)
    out2 = euler_sample(m, ids, mask, uncond_ids, uncond_mask,
                        cfg_scale=1.0, steps=3, generator=g2)
    assert torch.allclose(out, out2)
    # CFG path runs
    out3 = euler_sample(m, ids, mask, uncond_ids, uncond_mask,
                        cfg_scale=2.0, steps=2, generator=torch.Generator().manual_seed(8))
    assert out3.shape == (2, 3, 8, 8)


def _main():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"{len(fns)} tests passed")


if __name__ == "__main__":
    _main()