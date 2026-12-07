"""Miniature pixel-space Looped MMDiT, a from-scratch reproduction study of
"Looped Diffusion Transformer" (arXiv 2609.40305).

Architecture (faithful to the paper, scaled down):
  - Two streams (image patches / text tokens) with separate qkv, out-proj and
    SwiGLU MLPs, refined by joint attention over cat([text; image]).
  - A text preamble (single-stream blocks) encodes the prompt first.
  - The trunk is split (pre, loop, post) = loop_split. The loop stage is a
    stack of blocks whose weights are SHARED and applied num_loops times:
        h(0) = A(h_in),  h(r) = B(h(r-1)),  x_hat = C(h(N))
  - Two fixes for naive looping, applied only inside the loop stage:
      * Self-Modulating Attention: XSA (per-head parameter-free projection
        G = I - v_hat v_hat^T that removes each token's own value direction
        from its attention write; verified against the official Looped-DiT
        code, applied to the joint attention output right after SDPA) or a
        token-dependent sigmoid gate on the block's normed input (per-head
        scalar, modality-specific; Qiu et al. 2026 semantics as in the
        official code).
      * Deep supervision is handled in diffusion.py (decode intermediate loop
        states through the shared post stage).
  - No explicit timestep conditioning (the paper trains without it; the model
    infers t from the noise magnitude of x_t).

Deviations from the paper (all disclosed in README):
  - hidden 256 / 8 heads / 64 image tokens instead of 768 / 12 / 1024.
  - learned text embeddings + template captions instead of T5-XXL.
  - 64x64 images, patch 8 (paper-scale bottleneck replaced by a measured
    fix; see diagnostics/).
  - the official code never pads text (T5 embeddings, no PAD token); this
    repo's synthetic pipeline pads to a fixed length, so padding masks are
    threaded through every stage including the post-loop decode (a
    pipeline-specific necessity, not a paper element).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------- utils


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inv = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * inv * self.weight


class SwiGLU(nn.Module):
    def __init__(self, dim: int, inner: int):
        super().__init__()
        self.w_in = nn.Linear(dim, 2 * inner, bias=False)
        self.w_out = nn.Linear(inner, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xz = self.w_in(x)
        x, z = xz.chunk(2, dim=-1)
        return self.w_out(F.silu(x) * z)


def _rope_cache(positions: torch.Tensor, head_dim: int, base: float = 10000.0):
    """Interleaved-pair RoPE cache. positions: (S,) long. Returns cos, sin: (S, head_dim//2)."""
    half = head_dim // 2
    freq_i = torch.arange(half, dtype=torch.float32, device=positions.device)
    inv_freq = base ** (-freq_i / half)
    ang = positions.float()[:, None] * inv_freq[None, :]  # (S, half)
    return ang.cos(), ang.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: (B, H, S, D) with cos/sin broadcastable over (S, D//2). Pairwise rotation."""
    shape = x.shape
    x2 = x.reshape(*shape[:-1], shape[-1] // 2, 2)
    a, b = x2[..., 0], x2[..., 1]
    cos = cos.unsqueeze(0).unsqueeze(0)  # (1,1,S,half)
    sin = sin.unsqueeze(0).unsqueeze(0)
    out = torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1)
    return out.reshape(*shape)


def axial_rope_positions(grid_h: int, grid_w: int, head_dim: int, device):
    """Axial 2D RoPE: first half of the pairs use row positions, second half col.

    Returns (cos, sin) each of shape (grid_h*grid_w, head_dim//2).
    """
    n = grid_h * grid_w
    rows = torch.arange(grid_h, device=device).repeat_interleave(grid_w)
    cols = torch.arange(grid_w, device=device).repeat(grid_h)
    half = head_dim // 2
    quarter = half // 2
    # freqs for row part and col part (same geometric series, quarter of pairs each)
    freq_i = torch.arange(quarter, dtype=torch.float32, device=device)
    inv_freq = 10000.0 ** (-freq_i / quarter)
    ang_row = rows.float()[:, None] * inv_freq[None, :]  # (n, quarter)
    ang_col = cols.float()[:, None] * inv_freq[None, :]
    cos = torch.cat([ang_row.cos(), ang_col.cos()], dim=-1)  # (n, half)
    sin = torch.cat([ang_row.sin(), ang_col.sin()], dim=-1)
    return cos, sin


def exclusive_self_attention(attn_out: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """XSA (Zhai 2026, arXiv 2603.09078; verified against the official Looped-DiT
    code): remove each token's own value direction from its attention write,
    PER HEAD, i.e. the parameter-free projection G = I - v_hat v_hat^T acts in
    each head's head_dim space, not in the concatenated hidden space.
    attn_out, v: (B, heads, S, head_dim), heads first, token-aligned.
    Applied to the joint-attention output immediately after SDPA (official
    call order), so text and image tokens are projected with their own v."""
    v_hat = F.normalize(v.float(), dim=-1)
    out_f = attn_out.float()
    return (out_f - (out_f * v_hat).sum(-1, keepdim=True) * v_hat).to(attn_out.dtype)


# ----------------------------------------------------------------------------- blocks


class TextPreambleBlock(nn.Module):
    """Single-stream pre-norm block refining text tokens only (MiniT2I preamble)."""

    def __init__(self, hidden: int, heads: int, head_dim: int, mlp_inner: int):
        super().__init__()
        self.heads = heads
        self.head_dim = head_dim
        self.norm1 = RMSNorm(hidden)
        self.qkv = nn.Linear(hidden, 3 * hidden, bias=False)
        self.out = nn.Linear(hidden, hidden, bias=False)
        self.q_norm = RMSNorm(head_dim)
        self.k_norm = RMSNorm(head_dim)
        self.norm2 = RMSNorm(hidden)
        self.mlp = SwiGLU(hidden, mlp_inner)

    def forward(self, txt, cos, sin, attn_mask=None):
        b, s, _ = txt.shape
        n = self.norm1(txt)
        q, k, v = self.qkv(n).chunk(3, dim=-1)
        q = self.q_norm(q.view(b, s, self.heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(k.view(b, s, self.heads, self.head_dim)).transpose(1, 2)
        v = v.view(b, s, self.heads, self.head_dim).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        a = self.out(a.transpose(1, 2).reshape(b, s, -1))
        txt = txt + a
        return txt + self.mlp(self.norm2(txt))


class MMDiTBlock(nn.Module):
    """Double-stream block: separate img/txt streams, joint attention.

    use_xsa / use_gate implement Self-Modulating Attention and are only enabled
    for loop-stage blocks (paper Sec. 3.3).
    """

    def __init__(
        self,
        hidden: int = 256,
        heads: int = 8,
        head_dim: int = 32,
        mlp_inner: int = 682,
        use_xsa: bool = False,
        use_gate: bool = False,
        update_text: bool = True,
    ):
        super().__init__()
        assert not (use_xsa and use_gate), "XSA and gate are mutually exclusive"
        self.hidden = hidden
        self.heads = heads
        self.head_dim = head_dim
        self.use_xsa = use_xsa
        self.use_gate = use_gate
        self.update_text = update_text

        self.img_norm1 = RMSNorm(hidden)
        self.txt_norm1 = RMSNorm(hidden)
        self.img_qkv = nn.Linear(hidden, 3 * hidden, bias=False)
        self.txt_qkv = nn.Linear(hidden, 3 * hidden, bias=False)
        self.img_out = nn.Linear(hidden, hidden, bias=False)
        self.txt_out = nn.Linear(hidden, hidden, bias=False)
        self.q_norm = RMSNorm(head_dim)
        self.k_norm = RMSNorm(head_dim)

        self.img_norm2 = RMSNorm(hidden)
        self.txt_norm2 = RMSNorm(hidden)
        self.img_mlp = SwiGLU(hidden, mlp_inner)
        self.txt_mlp = SwiGLU(hidden, mlp_inner)

        if use_gate:
            # token-dependent per-head scalar gate G = sigmoid(w . n + b),
            # modality-specific; weights default-init, bias zero-init so the
            # gate starts input-dependent around 0.5 and learns to modulate.
            self.img_gate = nn.Linear(hidden, heads)
            self.txt_gate = nn.Linear(hidden, heads)
            nn.init.zeros_(self.img_gate.bias)
            nn.init.zeros_(self.txt_gate.bias)

    def _stream_attn(
        self,
        img,
        txt,
        img_cos,
        img_sin,
        txt_cos,
        txt_sin,
        attn_mask,
        metrics: dict | None,
        tag: str,
    ):
        b, si, _ = img.shape
        st = txt.shape[1]
        ni = self.img_norm1(img)
        nt = self.txt_norm1(txt)
        qi, ki, vi = self.img_qkv(ni).chunk(3, dim=-1)
        qt, kt, vt = self.txt_qkv(nt).chunk(3, dim=-1)

        q_i = self.q_norm(qi.view(b, si, self.heads, self.head_dim)).transpose(1, 2)
        k_i = self.k_norm(ki.view(b, si, self.heads, self.head_dim)).transpose(1, 2)
        v_i = vi.view(b, si, self.heads, self.head_dim).transpose(1, 2)
        q_t = self.q_norm(qt.view(b, st, self.heads, self.head_dim)).transpose(1, 2)
        k_t = self.k_norm(kt.view(b, st, self.heads, self.head_dim)).transpose(1, 2)
        v_t = vt.view(b, st, self.heads, self.head_dim).transpose(1, 2)

        q_i = apply_rope(q_i, img_cos, img_sin)
        k_i = apply_rope(k_i, img_cos, img_sin)
        q_t = apply_rope(q_t, txt_cos, txt_sin)
        k_t = apply_rope(k_t, txt_cos, txt_sin)

        q = torch.cat([q_t, q_i], dim=2)
        k = torch.cat([k_t, k_i], dim=2)
        v = torch.cat([v_t, v_i], dim=2)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)

        if self.use_xsa:
            # per-head projection in head space, applied to the joint attention
            # output right after SDPA (exact official call order)
            a = exclusive_self_attention(a, v)

        a_t = a[:, :, :st]
        a_i = a[:, :, st:]

        a_i = a_i.transpose(1, 2).reshape(b, si, self.hidden)
        a_t = a_t.transpose(1, 2).reshape(b, st, self.hidden)

        if self.use_gate:
            # per-head gate y <- y * sigmoid(W_g u + b) on the block's NORMED
            # input u (Qiu et al. 2026, arXiv 2505.06708; official Looped-DiT
            # code gates on the normed block input, not on the raw write)
            g_i = torch.sigmoid(self.img_gate(ni)).view(b, si, self.heads, 1)
            g_t = torch.sigmoid(self.txt_gate(nt)).view(b, st, self.heads, 1)
            a_i = (
                a_i.view(b, si, self.heads, self.head_dim) * g_i
            ).reshape(b, si, self.hidden)
            a_t = (
                a_t.view(b, st, self.heads, self.head_dim) * g_t
            ).reshape(b, st, self.hidden)

        if metrics is not None:
            # attention write norm vs residual norm ratio (paper Fig. 9b style)
            with torch.no_grad():
                metrics.setdefault(f"{tag}.write_ratio", []).append(
                    a_i.norm(dim=-1).mean().item() / (img.norm(dim=-1).mean().item() + 1e-8)
                )
        return self.img_out(a_i), (self.txt_out(a_t) if self.update_text else None)


def _forward_block(
    block: MMDiTBlock,
    img,
    txt,
    img_cos,
    img_sin,
    txt_cos,
    txt_sin,
    attn_mask,
    metrics=None,
    tag: str = "",
):
    da_i, da_t = block._stream_attn(
        img, txt, img_cos, img_sin, txt_cos, txt_sin, attn_mask, metrics, tag
    )
    img = img + da_i
    if block.update_text and da_t is not None:
        txt = txt + da_t
    img = img + block.img_mlp(block.img_norm2(img))
    if block.update_text:
        txt = txt + block.txt_mlp(block.txt_norm2(txt))
    return img, txt


# ----------------------------------------------------------------------------- model


@dataclass
class ModelConfig:
    hidden: int = 256
    heads: int = 8
    head_dim: int = 32
    mlp_inner: int = 682
    image_size: int = 64
    # patch 8 (64 tokens) instead of 16: with patch 16 a patch is 3*16^2 = 768-d
    # while the bottleneck+hidden pathway caps the per-token input rank at 256,
    # which measurably floors the achievable MSE (see README "rank wall"
    # analysis). patch 8 -> 192-d patches, fully capturable at hidden 256.
    patch_size: int = 8
    loop_split: tuple = (2, 2, 2)  # pre-loop A / looped B / post-loop C
    num_loops: int = 4
    share_loop_weights: bool = True
    preamble_depth: int = 2
    bottleneck: int = 256  # >= 3*patch^2 = 192 so the input pathway is full rank
    vocab_size: int = 18
    max_text_len: int = 12
    use_xsa: bool = False
    use_gate: bool = False
    # Optional (default off, paper-faithful): explicit timestep conditioning.
    # The paper trains with NO explicit t (the model infers it from noise
    # magnitude). This flag adds a sinusoidal t-embedding injected into the
    # image stream as a disclosed extension; with it off the t-free path is
    # bit-identical (see tests).
    use_t_conditioning: bool = False


def timestep_embedding(t: torch.Tensor, dim: int, max_period: float = 1000.0):
    """Sinusoidal embedding for t in [0, 1]. Returns (B, dim)."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period)
        * torch.arange(half, device=t.device, dtype=torch.float32)
        / half
    )
    args = t.float().reshape(-1, 1) * freqs[None, :]  # (B, half)
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class PatchEmbed(nn.Module):
    """Conv bottleneck patch embedding, exactly as the official Looped-DiT code:
    proj2(proj1(x)) with NO nonlinearity in between, bias-free patch-proj conv,
    xavier_uniform init on both convs. (An earlier revision of this repo had an
    undocumented GELU between the convs; removed for fidelity - disclosed in
    README. Paper: bottleneck 128 at 260M scale.)"""

    def __init__(self, image_size: int, patch_size: int, in_ch: int, hidden: int, bottleneck: int):
        super().__init__()
        self.grid = image_size // patch_size
        self.conv1 = nn.Conv2d(in_ch, bottleneck, patch_size, stride=patch_size, bias=False)
        self.conv2 = nn.Conv2d(bottleneck, hidden, 1)
        nn.init.xavier_uniform_(self.conv1.weight)
        nn.init.xavier_uniform_(self.conv2.weight)

    def forward(self, x):
        x = self.conv2(self.conv1(x))
        return x.flatten(2).transpose(1, 2)  # (B, S, hidden)


class LoopedMMDiT(nn.Module):
    def __init__(self, cfg: ModelConfig | None = None, **overrides):
        super().__init__()
        cfg = cfg or ModelConfig()
        for k, v in overrides.items():
            setattr(cfg, k, v)
        self.cfg = cfg
        h, d = cfg.hidden, cfg.head_dim
        n_pre, n_loop, n_post = cfg.loop_split
        self.img_tokens = (cfg.image_size // cfg.patch_size) ** 2

        self.patch_embed = PatchEmbed(
            cfg.image_size, cfg.patch_size, 3, h, cfg.bottleneck
        )
        self.txt_embed = nn.Embedding(cfg.vocab_size, h)
        self.txt_pos = nn.Embedding(cfg.max_text_len, h)

        self.preamble = nn.ModuleList(
            [TextPreambleBlock(h, cfg.heads, d, cfg.mlp_inner) for _ in range(cfg.preamble_depth)]
        )

        def make_block(use_mod, update_text=True):
            return MMDiTBlock(
                hidden=h,
                heads=cfg.heads,
                head_dim=d,
                mlp_inner=cfg.mlp_inner,
                use_xsa=use_mod and cfg.use_xsa,
                use_gate=use_mod and cfg.use_gate,
                update_text=update_text,
            )

        self.pre_blocks = nn.ModuleList([make_block(False) for _ in range(n_pre)])
        # Loop stage. share_loop_weights=True: one stack of n_loop blocks whose
        # weights are reused for every loop pass (the paper's Looped-DiT).
        # share_loop_weights=False: "deeper" baseline, n_loop copies of the
        # stage with INDEPENDENT weights, executed once (depth without reuse).
        self.loop_stage_len = n_loop
        if cfg.share_loop_weights:
            self.loop_blocks = nn.ModuleList([make_block(True) for _ in range(n_loop)])
        else:
            self.loop_blocks = nn.ModuleList(
                [make_block(True) for _ in range(n_loop * cfg.num_loops)]
            )
        self.post_blocks = nn.ModuleList(
            [make_block(False, update_text=(i < n_post - 1)) for i in range(n_post)]
        )

        self.final_norm = RMSNorm(h)
        self.head = nn.Linear(h, cfg.patch_size * cfg.patch_size * 3)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

        # optional explicit timestep conditioning (disclosed deviation)
        if cfg.use_t_conditioning:
            self.t_proj = nn.Sequential(
                nn.Linear(h, 4 * h),
                nn.SiLU(),
                nn.Linear(4 * h, h),
            )

        # rope caches (fixed grids)
        dev = torch.device("cpu")
        ic, is_ = axial_rope_positions(
            cfg.image_size // cfg.patch_size,
            cfg.image_size // cfg.patch_size,
            d,
            dev,
        )
        self.register_buffer("img_cos", ic, persistent=False)
        self.register_buffer("img_sin", is_, persistent=False)
        tc, ts = _rope_cache(torch.arange(cfg.max_text_len), d)
        self.register_buffer("txt_cos", tc, persistent=False)
        self.register_buffer("txt_sin", ts, persistent=False)

        # metrics collection (probe / write-ratio experiments)
        self._collect_hidden: list | None = None
        self._collect_metrics: dict | None = None

    # ------------------------------------------------------------------ helpers

    def _text_cos_sin(self, length: int):
        return (
            self.txt_cos[:length].to(next(self.parameters()).device),
            self.txt_sin[:length].to(next(self.parameters()).device),
        )

    def _img_cos_sin(self):
        dev = next(self.parameters()).device
        return self.img_cos.to(dev), self.img_sin.to(dev)

    def _run_stage(self, blocks, img, txt, img_cos, img_sin, txt_cos, txt_sin, mask, metrics, base_tag):
        for i, blk in enumerate(blocks):
            img, txt = _forward_block(
                blk, img, txt, img_cos, img_sin, txt_cos, txt_sin, mask,
                metrics, f"{base_tag}{i}",
            )
        return img, txt

    def _decode(self, img, txt, attn_mask=None):
        """Shared post-loop stage C: post blocks + norm + zero-init head + unpatchify.
        attn_mask must be the same joint padding mask used by stages A/B: without
        it, image queries could attend to PAD text keys and PAD text would leak
        into the final prediction and every deep-supervision exit."""
        cfg = self.cfg
        img_cos, img_sin = self._img_cos_sin()
        txt_cos, txt_sin = self._text_cos_sin(txt.shape[1])
        img, txt = self._run_stage(
            self.post_blocks, img, txt, img_cos, img_sin, txt_cos, txt_sin,
            attn_mask, None, "c",
        )
        pred = self.head(self.final_norm(img))  # (B, S, p*p*3)
        p = cfg.patch_size
        g = cfg.image_size // p
        b = pred.shape[0]
        pred = pred.view(b, g, g, p, p, 3).permute(0, 5, 1, 3, 2, 4)
        return pred.reshape(b, 3, cfg.image_size, cfg.image_size)

    # ------------------------------------------------------------------ forward

    def forward(
        self,
        x: torch.Tensor,
        text_ids: torch.Tensor,
        text_mask: torch.Tensor | None = None,
        num_loops: int | None = None,
        exit_loops: tuple = (),
        collect_hidden: bool = False,
        collect_metrics: bool = False,
        t: torch.Tensor | None = None,
    ):
        """x: (B, 3, H, W) in [-1, 1]. text_ids: (B, L). text_mask: (B, L) bool,
        True = real token. num_loops overrides cfg.num_loops (depth sweep).
        exit_loops: loop indices r whose state is decoded through C (deep
        supervision / early exits). t: (B,) timestep in [0, 1], required only
        when cfg.use_t_conditioning. Returns (pred, extras) where extras is a
        dict with optional keys "exits" {r: pred_r}, "hidden" [h_1..h_N],
        "metrics" {...}."""
        cfg = self.cfg
        n_loops = num_loops if num_loops is not None else cfg.num_loops
        b, _, hw, _ = x.shape
        assert hw == cfg.image_size
        l = text_ids.shape[1]

        img = self.patch_embed(x)
        if cfg.use_t_conditioning:
            assert t is not None, "use_t_conditioning requires a timestep t"
            img = img + self.t_proj(timestep_embedding(t, cfg.hidden)).unsqueeze(1)
        txt = self.txt_embed(text_ids) + self.txt_pos(torch.arange(l, device=x.device))

        img_cos, img_sin = self._img_cos_sin()
        txt_cos, txt_sin = self._text_cos_sin(l)

        # padding masks (SDPA bool semantics: True = allowed to attend). Padding
        # query rows keep their own position via identity-OR so no row is fully
        # masked (avoids NaNs); PAD columns stay masked for every real query.
        txt_attn_mask = None
        attn_mask = None
        if text_mask is not None:
            tm = text_mask  # (B, L) True = real
            eye_t = torch.eye(l, dtype=torch.bool, device=x.device)
            txt_attn_mask = (
                tm[:, None, None, :].expand(b, 1, l, l) | eye_t[None, None]
            )
            img_ok = torch.ones(b, self.img_tokens, dtype=torch.bool, device=x.device)
            full = torch.cat([tm, img_ok], dim=1)  # (B, L+S)
            eye = torch.eye(l + self.img_tokens, dtype=torch.bool, device=x.device)
            attn_mask = (
                full[:, None, None, :]
                .expand(b, 1, l + self.img_tokens, l + self.img_tokens)
                | eye[None, None]
            )

        # text preamble (masked: PAD positions must not read real-token content)
        for blk in self.preamble:
            txt = blk(txt, txt_cos, txt_sin, txt_attn_mask)

        self._collect_hidden = [] if collect_hidden else None
        self._collect_metrics = {} if collect_metrics else None

        # A stage (pre-loop)
        img, txt = self._run_stage(
            self.pre_blocks, img, txt, img_cos, img_sin, txt_cos, txt_sin,
            attn_mask, self._collect_metrics, "a",
        )

        # B stage: shared loop weights applied n_loops times (or independent
        # slices for the "deeper" baseline, executed once per virtual loop)
        exits = {}
        metrics = self._collect_metrics
        stage = self.loop_stage_len
        for r in range(1, n_loops + 1):
            if self.cfg.share_loop_weights:
                blocks = self.loop_blocks
            else:
                if r * stage > len(self.loop_blocks):
                    raise ValueError(
                        "deeper baseline does not support depth sweep beyond trained depth"
                    )
                blocks = self.loop_blocks[(r - 1) * stage : r * stage]
            for i, blk in enumerate(blocks):
                tag = f"b{r}_{i}"
                img, txt = _forward_block(
                    blk, img, txt, img_cos, img_sin, txt_cos, txt_sin,
                    attn_mask, metrics, tag,
                )
            if self._collect_hidden is not None:
                self._collect_hidden.append(img.detach())
            if r in exit_loops:
                exits[r] = self._decode(img, txt, attn_mask)

        # C stage (post-loop)
        if exit_loops:
            # when exits were requested we already decoded through C above; the
            # final prediction is simply the last exit if requested, else decode
            if n_loops in exits:
                pred = exits[n_loops]
            else:
                pred = self._decode(img, txt, attn_mask)
        else:
            pred = self._decode(img, txt, attn_mask)

        extras = {}
        if exits:
            extras["exits"] = exits
        if self._collect_hidden is not None:
            extras["hidden"] = self._collect_hidden
        if self._collect_metrics:
            extras["metrics"] = self._collect_metrics
        return pred, extras

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())