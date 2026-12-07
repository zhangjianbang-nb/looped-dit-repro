"""Flow-matching diffusion machinery for the Looped-DiT repro.

Faithful to the paper's training setup (Sec. 4 / Appendix):
  - x_t = t * x + (1 - t) * eps,  eps ~ N(0, scale^2 I) with scale = 2.0
  - t ~ LogitNormal(-0.8, 0.8)
  - velocity target v = (x - x_t) / max(1 - t, 0.05), MSE loss
  - NO explicit timestep conditioning (model infers t from noise magnitude)
  - Deep supervision: decode each intermediate loop state through the shared
    post-loop stage and supervise all against the same target.
    final+mean:  L = l_N + mean(l_1 .. l_{N-1})
    exponential: L = sum_r 2^(r-N) l_r   (for N=4: 1/8, 1/4, 1/2, 1)
  - AdamW betas (0.9, 0.95), grad clip 0.1, condition dropout 0.10.
Deviation (disclosed): EMA decay 0.999 instead of 0.99995 (far fewer steps).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


NOISE_SCALE = 2.0
T_LOGIT_MEAN = -0.8
T_LOGIT_STD = 0.8
VEL_T_CLAMP = 0.05


def sample_t(batch: int, device, generator: torch.Generator | None = None) -> torch.Tensor:
    """t ~ LogitNormal(-0.8, 0.8), i.e. sigmoid(N(-0.8, 0.8^2)); t in (0, 1)."""
    z = torch.randn(batch, device=device, generator=generator)
    return torch.sigmoid(T_LOGIT_MEAN + T_LOGIT_STD * z)


def make_noisy(x: torch.Tensor, t: torch.Tensor, generator=None):
    """x_t = t*x + (1-t)*eps with eps ~ N(0, NOISE_SCALE^2). Returns (x_t, eps)."""
    eps = torch.randn(x.shape, device=x.device, generator=generator) * NOISE_SCALE
    t4 = t.view(-1, 1, 1, 1)
    x_t = t4 * x + (1.0 - t4) * eps
    return x_t, eps


def velocity_target(x: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """v = (x - x_t) / max(1 - t, 0.05)."""
    denom = (1.0 - t).clamp(min=VEL_T_CLAMP).view(-1, 1, 1, 1)
    return (x - x_t) / denom


def velocity_mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(pred.float(), target.float())


def deep_supervision_loss(
    final_pred: torch.Tensor,
    exits: dict,
    target: torch.Tensor,
    num_loops: int,
    scheme: str = "final_mean",
) -> tuple[torch.Tensor, dict]:
    """Weighted deep-supervision loss over intermediate loop decodes.

    final_pred: prediction from h(N) through the shared post stage.
    exits: {r: pred_r} for r in 1..N-1 (intermediate loop states decoded).
    scheme: "final" | "final_mean" | "exponential".
    Returns (total_loss, {name: loss_value}) with detached values for logging.
    """
    logs = {}
    l_final = velocity_mse(final_pred, target)
    logs["final"] = l_final.item()

    if scheme == "final" or not exits:
        return l_final, logs

    interior = [exits[r] for r in sorted(exits)]
    assert len(interior) == num_loops - 1, (
        f"expected {num_loops - 1} exits, got {len(interior)}"
    )

    if scheme == "final_mean":
        losses = [velocity_mse(p, target) for p in interior]
        total = l_final + torch.stack(losses).mean()
        for i, l in enumerate(losses, start=1):
            logs[f"exit_{i}"] = l.item()
    elif scheme == "exponential":
        total = l_final  # w_N = 2^(N-N) = 1
        for i, p in enumerate(interior, start=1):
            w = 2.0 ** (i - num_loops)
            l = velocity_mse(p, target)
            total = total + w * l
            logs[f"exit_{i}"] = l.item()
    else:
        raise ValueError(f"unknown scheme {scheme}")

    logs["total"] = total.item()
    return total, logs


class ModelEMA:
    """Exponential moving average of parameters.

    Floating-point state is averaged in fp32; non-floating state (e.g. integer
    buffers) is cloned verbatim - never coerced with .float(), which would
    corrupt dtype and break load_state_dict for models with int buffers.
    """

    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = {
            k: (v.detach().clone().float() if v.dtype.is_floating_point
                else v.detach().clone())
            for k, v in model.state_dict().items()
        }

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        d = self.decay
        for k, v in model.state_dict().items():
            s = self.shadow[k]
            if v.dtype.is_floating_point:
                s.mul_(d).add_(v.detach().float(), alpha=1.0 - d)
            else:
                self.shadow[k] = v.detach().clone()

    def state_dict(self):
        # move to CPU for checkpointing
        return {k: v.cpu() for k, v in self.shadow.items()}

    def copy_to(self, model: torch.nn.Module):
        dev = next(model.parameters()).device
        model.load_state_dict({k: v.to(dev) for k, v in self.shadow.items()})


@torch.no_grad()
def euler_sample(
    model,
    text_ids: torch.Tensor,
    text_mask: torch.Tensor,
    uncond_ids: torch.Tensor,
    uncond_mask: torch.Tensor,
    cfg_scale: float = 1.0,
    steps: int = 50,
    num_loops: int | None = None,
    generator: torch.Generator | None = None,
    pad_id: int = 0,
):
    """Euler integration of the flow ODE from t=0 (noise) to t=1 (data).

    The step is simply x <- x + dt * v(x). CFG batches cond+uncond in one
    forward. The current step's t = i/steps is passed to the model: it is
    used only when cfg.use_t_conditioning is on (disclosed deviation);
    t-free models ignore it (bit-identical output, see tests).
    Returns x clamped to [-1, 1].
    """
    dev = text_ids.device
    b = text_ids.shape[0]
    x = torch.randn(
        (b, 3, model.cfg.image_size, model.cfg.image_size),
        device=dev, generator=generator,
    ) * NOISE_SCALE

    use_cfg = cfg_scale > 1.0
    dt = 1.0 / steps
    for i in range(steps):
        t = torch.full((b,), i / steps, device=dev)
        if use_cfg:
            xx = torch.cat([x, x], dim=0)
            ids = torch.cat([text_ids, uncond_ids], dim=0)
            mask = torch.cat([text_mask, uncond_mask], dim=0)
            tt = torch.cat([t, t], dim=0)
            pred, _ = model(xx, ids, mask, num_loops=num_loops, t=tt)
            p_cond, p_uncond = pred.chunk(2, dim=0)
            v = p_uncond + cfg_scale * (p_cond - p_uncond)
        else:
            pred, _ = model(x, text_ids, text_mask, num_loops=num_loops, t=t)
            v = pred
        x = x + dt * v
    return x.clamp(-1, 1)


def to_unit(x: torch.Tensor) -> torch.Tensor:
    """[-1,1] -> [0,1] uint8-ready float."""
    return ((x + 1.0) * 127.5).clamp(0, 255)