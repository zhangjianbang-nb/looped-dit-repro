"""Model tests: shapes, weight sharing, exits, XSA math, gate init, RoPE.

Runs under pytest or plain `python tests/test_model.py`.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch

from looped_dit_repro.model import (
    LoopedMMDiT,
    ModelConfig,
    apply_rope,
    axial_rope_positions,
    exclusive_self_attention,
)

torch.manual_seed(0)


def _tiny_cfg(**kw):
    base = dict(
        hidden=32, heads=2, head_dim=16, mlp_inner=16,
        image_size=16, patch_size=8, loop_split=(1, 1, 1),
        num_loops=2, preamble_depth=1, bottleneck=8,
        vocab_size=18, max_text_len=12,
    )
    base.update(kw)
    return ModelConfig(**base)


def _inputs(cfg, b=2):
    x = torch.randn(b, 3, cfg.image_size, cfg.image_size)
    ids = torch.randint(1, cfg.vocab_size, (b, cfg.max_text_len))
    mask = torch.ones(b, cfg.max_text_len, dtype=torch.bool)
    return x, ids, mask


def test_forward_shapes():
    cfg = _tiny_cfg()
    m = LoopedMMDiT(cfg)
    x, ids, mask = _inputs(cfg)
    pred, extras = m(x, ids, mask)
    assert pred.shape == (2, 3, cfg.image_size, cfg.image_size)
    assert torch.isfinite(pred).all()
    assert "exits" not in extras


def test_exits_and_hidden():
    cfg = _tiny_cfg(num_loops=4, loop_split=(1, 2, 1))
    m = LoopedMMDiT(cfg)
    x, ids, mask = _inputs(cfg)
    pred, extras = m(x, ids, mask, exit_loops=(1, 2, 3), collect_hidden=True)
    assert set(exits_keys := extras["exits"].keys()) == {1, 2, 3}
    for r, p in extras["exits"].items():
        assert p.shape == pred.shape
    assert len(extras["hidden"]) == 4
    assert all(h.shape[1] == m.img_tokens for h in extras["hidden"])


def test_shared_vs_independent_params():
    shared = LoopedMMDiT(_tiny_cfg(share_loop_weights=True, num_loops=4))
    deeper = LoopedMMDiT(_tiny_cfg(share_loop_weights=False, num_loops=4))
    n_shared_blocks = shared.cfg.loop_split[1]
    assert len(shared.loop_blocks) == n_shared_blocks
    assert len(deeper.loop_blocks) == n_shared_blocks * 4
    assert shared.n_params() < deeper.n_params()


def test_deeper_sweep_beyond_depth_raises():
    m = LoopedMMDiT(_tiny_cfg(share_loop_weights=False, num_loops=4))
    x, ids, mask = _inputs(m.cfg)
    try:
        m(x, ids, mask, num_loops=5)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for depth sweep beyond trained depth")


def test_depth_sweep_shared():
    m = LoopedMMDiT(_tiny_cfg(share_loop_weights=True, num_loops=4))
    x, ids, mask = _inputs(m.cfg)
    for n in (1, 3, 8):
        pred, _ = m(x, ids, mask, num_loops=n)
        assert pred.shape == (2, 3, 16, 16)


def test_xsa_removes_own_value_direction():
    torch.manual_seed(1)
    a = torch.randn(3, 7, 16)
    v = torch.randn(3, 7, 16)
    out = exclusive_self_attention(a, v)
    v_hat = torch.nn.functional.normalize(v, dim=-1)
    dot = (out * v_hat).sum(-1).abs().max()
    assert dot < 1e-4, f"XSA output not orthogonal to own value dir: {dot}"
    # unchanged component norm: out == a - proj_v(a)
    assert out.shape == a.shape


def test_gate_modules_and_init():
    m = LoopedMMDiT(_tiny_cfg(use_gate=True))
    blk = m.loop_blocks[0]
    assert hasattr(blk, "img_gate") and hasattr(blk, "txt_gate")
    assert torch.all(blk.img_gate.bias == 0)
    assert torch.all(blk.txt_gate.bias == 0)
    # no gate on pre/post blocks
    assert not hasattr(m.pre_blocks[0], "img_gate")
    assert not hasattr(m.post_blocks[0], "img_gate")


def test_xsa_and_gate_mutually_exclusive():
    try:
        LoopedMMDiT(_tiny_cfg(use_xsa=True, use_gate=True))
    except AssertionError:
        pass
    else:
        raise AssertionError("XSA and gate should be mutually exclusive")


def test_rope_identity_and_shapes():
    x = torch.randn(2, 4, 5, 16)
    cos = torch.ones(5, 8)
    sin = torch.zeros(5, 8)
    out = apply_rope(x, cos, sin)
    assert torch.allclose(out, x, atol=1e-6)
    cos, sin = axial_rope_positions(4, 4, 16, torch.device("cpu"))
    assert cos.shape == (16, 8) and sin.shape == (16, 8)


def test_uncond_forward_matches_pad_rule():
    """All-PAD ids with all-False mask (CFG uncond) must run without NaN."""
    cfg = _tiny_cfg()
    m = LoopedMMDiT(cfg)
    x, ids, mask = _inputs(cfg)
    uncond_ids = torch.zeros_like(ids)
    uncond_mask = uncond_ids != 0  # the train/infer consistency rule
    assert not uncond_mask.any()
    pred, _ = m(x, uncond_ids, uncond_mask)
    assert torch.isfinite(pred).all()
    # The head is zero-init at start (diffusion convention), so every forward
    # outputs zeros; randomize it to check conditioning actually flows through
    # the masked joint attention and the uncond path differs from the cond one.
    with torch.no_grad():
        m.head.weight.normal_(0, 0.02)
    pred, _ = m(x, uncond_ids, uncond_mask)
    pred_c, _ = m(x, ids, mask)
    assert torch.isfinite(pred).all()
    assert not torch.allclose(pred, pred_c)


def test_full_size_model_forward():
    """The actual repro config must forward on CPU (small batch)."""
    cfg = ModelConfig()
    m = LoopedMMDiT(cfg)
    x = torch.randn(2, 3, 64, 64)
    ids = torch.randint(1, 18, (2, 12))
    mask = ids != 0
    pred, _ = m(x, ids, mask, exit_loops=(1, 2, 3), collect_metrics=True)
    assert pred.shape == (2, 3, 64, 64)
    assert torch.isfinite(pred).all()


def test_t_conditioning_shapes_and_influence():
    """use_t_conditioning: t required, embedding well-formed, t changes output."""
    from looped_dit_repro.model import timestep_embedding

    cfg = _tiny_cfg(use_t_conditioning=True)
    m = LoopedMMDiT(cfg)
    x, ids, mask = _inputs(cfg)

    # embedding: (B, hidden), values in [-1, 1]
    t = torch.rand(5)
    emb = timestep_embedding(t, cfg.hidden)
    assert emb.shape == (5, cfg.hidden)
    assert torch.isfinite(emb).all() and emb.abs().max() <= 1.0 + 1e-6

    # missing t must raise
    try:
        m(x, ids, mask)
    except AssertionError:
        pass
    else:
        raise AssertionError("expected AssertionError when t is None")

    # head is zero-init; randomize so t-conditioning can actually move the output
    with torch.no_grad():
        m.head.weight.normal_(0, 0.02)
    t_lo = torch.zeros(2)
    t_hi = torch.ones(2)
    p_lo, _ = m(x, ids, mask, t=t_lo)
    p_hi, _ = m(x, ids, mask, t=t_hi)
    assert torch.isfinite(p_lo).all() and torch.isfinite(p_hi).all()
    assert not torch.allclose(p_lo, p_hi), "t-conditioning has no influence"


def test_t_conditioning_default_off_unchanged():
    """Default (use_t_conditioning=False) path is bit-identical with or without t."""
    cfg = _tiny_cfg()  # default off
    m = LoopedMMDiT(cfg)
    assert not hasattr(m, "t_proj")
    x, ids, mask = _inputs(cfg)
    with torch.no_grad():
        m.head.weight.normal_(0, 0.02)
    p1, _ = m(x, ids, mask)
    p2, _ = m(x, ids, mask, t=torch.rand(2))
    assert torch.equal(p1, p2)


def _main():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"{len(fns)} tests passed")


if __name__ == "__main__":
    _main()