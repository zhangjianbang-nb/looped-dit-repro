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
    """Per-head semantics: inputs are (B, heads, S, head_dim); the projection
    G = I - v_hat v_hat^T acts inside each head's head_dim space."""
    torch.manual_seed(1)
    b, h, s, d = 3, 2, 7, 16
    a = torch.randn(b, h, s, d)
    v = torch.randn(b, h, s, d)
    out = exclusive_self_attention(a, v)
    v_hat = torch.nn.functional.normalize(v, dim=-1)
    dot = (out * v_hat).sum(-1).abs().max()  # per (b, head, token)
    assert dot < 1e-4, f"XSA output not orthogonal to own value dir: {dot}"
    assert out.shape == a.shape


def test_xsa_matches_official_formula():
    """Bit-level cross-check against the official Looped-DiT one-liner
    (per-head, float32 upcast, applied to the joint output after SDPA)."""
    torch.manual_seed(5)
    b, h, s, d = 2, 2, 6, 8
    out = torch.randn(b, h, s, d)
    v = torch.randn(b, h, s, d)
    ref = exclusive_self_attention(out, v)
    # verbatim official implementation shape:
    v_hat = torch.nn.functional.normalize(v.float(), dim=-1)
    off = (out.float() - (out.float() * v_hat).sum(dim=-1, keepdim=True) * v_hat).to(out.dtype)
    assert torch.equal(ref, off), "XSA deviates from the official formula"


def test_xsa_per_head_differs_from_concatenated():
    """Pin the math the external review flagged: the projection acts in each
    head's head_dim space, NOT in the concatenated hidden space. The two are
    mathematically different operations."""
    torch.manual_seed(7)
    b, h, s, d = 1, 2, 4, 8
    out = torch.randn(b, h, s, d)
    v = torch.randn(b, h, s, d)
    per_head = exclusive_self_attention(out, v)
    # per-head property: the output is orthogonal to EACH head's own v direction
    v_hat = torch.nn.functional.normalize(v, dim=-1)
    assert (per_head * v_hat).sum(-1).abs().max() < 1e-4
    # concatenated variant: ONE projection in (B, S, H*D) space, whose dot
    # mixes heads and whose normalization spans the full hidden dim
    o_flat = out.reshape(b, s, h * d)
    v_flat = v.reshape(b, s, h * d)
    v_hat_c = torch.nn.functional.normalize(v_flat, dim=-1)
    cat = (o_flat - (o_flat * v_hat_c).sum(-1, keepdim=True) * v_hat_c).reshape(b, h, s, d)
    diff = (per_head - cat).abs().max()
    assert diff > 1e-3, "per-head and concatenated XSA unexpectedly coincide"
    # and the concatenated output is NOT orthogonal to each head's own v:
    # it only guarantees orthogonality to the single global v_hat_c
    resid = (cat * v_hat).sum(-1).abs().max()
    assert resid > 1e-3, "concatenated XSA unexpectedly per-head orthogonal"


def test_xsa_joint_application_equals_split():
    """XSA is a per-token projection: applying it to the joint (text+image)
    attention output equals applying it to each stream with its own v - which
    is exactly the official call order (project jointly, then split)."""
    torch.manual_seed(6)
    b, h, st, si, d = 2, 2, 4, 5, 8
    q = torch.randn(b, h, st + si, d)
    k = torch.randn(b, h, st + si, d)
    v = torch.randn(b, h, st + si, d)
    F = torch.nn.functional
    a_joint = exclusive_self_attention(F.scaled_dot_product_attention(q, k, v), v)
    t_part, i_part = a_joint[:, :, :st], a_joint[:, :, st:]
    a_t = exclusive_self_attention(F.scaled_dot_product_attention(q[:, :, :st], k, v), v[:, :, :st])
    a_i = exclusive_self_attention(F.scaled_dot_product_attention(q[:, :, st:], k, v), v[:, :, st:])
    assert torch.allclose(t_part, a_t, atol=1e-6)
    assert torch.allclose(i_part, a_i, atol=1e-6)


def test_xsa_idempotent():
    """G = I - v_hat v_hat^T is a projection: applying it twice = once."""
    torch.manual_seed(8)
    a = torch.randn(2, 3, 5, 8)
    v = torch.randn(2, 3, 5, 8)
    once = exclusive_self_attention(a, v)
    twice = exclusive_self_attention(once, v)
    assert torch.allclose(once, twice, atol=1e-5)


def test_xsa_and_gate_only_on_loop_blocks():
    """SMA mechanisms (XSA / gate) belong to the loop stage only (paper Sec. 3.3)."""
    mx = LoopedMMDiT(_tiny_cfg(use_xsa=True))
    assert all(b.use_xsa for b in mx.loop_blocks)
    assert all(not b.use_xsa for b in list(mx.pre_blocks) + list(mx.post_blocks))
    assert not any(hasattr(b, "img_gate") for b in mx.preamble)
    mg = LoopedMMDiT(_tiny_cfg(use_gate=True))
    assert all(hasattr(b, "img_gate") and hasattr(b, "txt_gate") for b in mg.loop_blocks)
    assert all(
        not hasattr(b, "img_gate") for b in list(mg.pre_blocks) + list(mg.post_blocks)
    )


def test_padding_invariance():
    """External review P0-2 test: the same caption at different padding lengths
    (and with arbitrary PAD token ids) must give identical image predictions -
    PAD keys are masked in every stage, including the post-loop decode and all
    deep-supervision exits."""
    torch.manual_seed(9)
    cfg = _tiny_cfg()
    m = LoopedMMDiT(cfg).eval()
    with torch.no_grad():
        m.head.weight.normal_(0, 0.02)  # head is zero-init; make it informative
    x = torch.randn(1, 3, cfg.image_size, cfg.image_size)
    content = [2, 5, 9, 3, 7]
    l = cfg.max_text_len

    ids_a = torch.zeros(1, l, dtype=torch.long)
    ids_a[0, : len(content)] = torch.tensor(content)
    mask_a = ids_a != 0

    # same real region, arbitrary ids in the padded tail
    ids_b = ids_a.clone()
    ids_b[0, len(content):] = torch.tensor([4, 11, 6, 13, 8, 15, 1, 17])[: l - len(content)]
    mask_b = ids_a != 0  # mask unchanged: the tail is padding in both

    # same real region, shorter sequence (L = len(content) + 3); the tail is
    # padding, so mask_c marks ONLY the content region (not ids != 0)
    ids_c = torch.zeros(1, len(content) + 3, dtype=torch.long)
    ids_c[0, : len(content)] = torch.tensor(content)
    ids_c[0, len(content):] = torch.tensor([11, 4, 9])
    mask_c = torch.zeros(1, len(content) + 3, dtype=torch.bool)
    mask_c[0, : len(content)] = True

    with torch.no_grad():
        pa, _ = m(x, ids_a, mask_a)
        pb, _ = m(x, ids_b, mask_b)
        pc, _ = m(x, ids_c, mask_c)
    assert torch.allclose(pa, pb, atol=1e-5), f"PAD ids leak: {(pa - pb).abs().max()}"
    assert torch.allclose(pa, pc, atol=1e-5), f"pad length leaks: {(pa - pc).abs().max()}"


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


def test_validate_is_strictly_fixed():
    """External review P0-3: validation must resample neither t nor eps. Two
    evaluate_val calls on the same model give bit-identical losses (the
    (t, eps) pair is pinned by VAL_GEN_SEED inside evaluate_val)."""
    from looped_dit_repro.data import make_fixed_batch
    from looped_dit_repro.model import ModelConfig
    from looped_dit_repro.train import evaluate_val

    cfg = ModelConfig(hidden=64, heads=2, head_dim=32, mlp_inner=68,
                      loop_split=(1, 1, 1), preamble_depth=1, bottleneck=192)
    m = LoopedMMDiT(cfg).eval()
    with torch.no_grad():
        m.head.weight.normal_(0, 0.02)
    val_batch = make_fixed_batch(2, 999_001)
    dev = torch.device("cpu")
    l1 = evaluate_val(m, val_batch, cfg.num_loops, dev)
    l2 = evaluate_val(m, val_batch, cfg.num_loops, dev)
    assert l1 == l2, f"validation not fixed: {l1} vs {l2}"


def test_ckpt_roundtrip_weights_only():
    """Checkpoints must load with torch.load(weights_only=True) - no arbitrary
    pickle - and round-trip bit-exactly (this is how sample.py/probe.py load)."""
    import tempfile
    from dataclasses import asdict

    cfg = _tiny_cfg()
    m = LoopedMMDiT(cfg)
    sd = {k: v.clone() for k, v in m.state_dict().items()}
    payload = dict(model=sd, ema=sd, cfg=asdict(cfg), vmeta={"deep_sup": True}, step=3)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "ckpt.pt")
        torch.save(payload, p)
        loaded = torch.load(p, weights_only=True)  # must not need weights_only=False
    m2 = LoopedMMDiT(cfg)
    m2.load_state_dict(loaded["model"])
    for k in sd:
        assert torch.equal(sd[k], loaded["model"][k]), k
    assert loaded["step"] == 3


def _main():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"{len(fns)} tests passed")


if __name__ == "__main__":
    _main()