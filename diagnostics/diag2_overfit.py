"""Overfit test: can the mini model memorize a fixed batch of scenes?

Decisive discriminator for the gray-noise failure (see diag1):
  - memorizes  -> the architecture CAN learn the input-dependent velocity
                  field; the real-run plateau (val 3.70 by step 2000) is
                  undertraining / generalization -> train longer or wider.
  - cannot     -> t-free implicit-t estimation is unlearnable at mini scale;
                  need a disclosed deviation (t conditioning) or a bigger model.

Usage (4090):  cd repo && CUDA_VISIBLE_DEVICES=1 python ../diag/diag2_overfit.py \
                   [variant] [steps] [tcond]
    variant : single | deeper | naive | deepsup | full | gated   (default single)
    steps   : training steps                                      (default 4000)
    tcond   : 1 = explicit timestep conditioning, 0 = t-free    (default 0)

Mirrors train.py exactly (AdamW 4e-4 / betas .9,.95 / wd 0 / clip 0.1 /
bf16 / EMA 0.999), but on a FIXED batch of 32 scenes with cond_drop=0
(maximum memorization signal; the real run uses 0.10).
"""
import os
import sys
import time

REPO = os.path.expanduser("~/ai_workspace/looped-dit-repro-20261206/looped-dit-repro")
sys.path.insert(0, REPO)

import torch

from looped_dit_repro.data import make_fixed_batch
from looped_dit_repro.diffusion import (
    ModelEMA,
    deep_supervision_loss,
    make_noisy,
    sample_t,
    velocity_mse,
    velocity_target,
)
from looped_dit_repro.model import LoopedMMDiT
from looped_dit_repro.train import build_model

dev = "cuda"
variant = sys.argv[1] if len(sys.argv) > 1 else "single"
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 4000
tcond = int(sys.argv[3]) if len(sys.argv) > 3 else 0

torch.manual_seed(1206)
b = make_fixed_batch(32, 555001)
x, ids, mask = b["x"].to(dev), b["ids"].to(dev), b["mask"].to(dev)

overrides = {"use_t_conditioning": bool(tcond)} if tcond else {}
model, vmeta = build_model(variant, **overrides)
cfg = model.cfg
exit_loops = tuple(range(1, cfg.num_loops)) if vmeta["deep_sup"] else ()
print(f"[{variant}] params={model.n_params()/1e6:.2f}M steps={steps} tcond={tcond} "
      f"fixed_batch=32 cond_drop=0", flush=True)

opt = torch.optim.AdamW(model.parameters(), lr=4e-4, betas=(0.9, 0.95), weight_decay=0.0)
model.to(dev)
ema = ModelEMA(model, decay=0.999)
eval_model = LoopedMMDiT(cfg).to(dev)

t0 = time.time()
warm = min(500, max(steps // 4, 1))
for step in range(steps):
    lr = 1e-6 + (4e-4 - 1e-6) * step / max(warm, 1) if step < warm else 4e-4
    for g in opt.param_groups:
        g["lr"] = lr
    t = sample_t(x.shape[0], dev)
    x_t, _ = make_noisy(x, t)
    v_tgt = velocity_target(x, x_t, t)
    opt.zero_grad(set_to_none=True)
    with torch.autocast(dev, dtype=torch.bfloat16):
        pred, extras = model(x_t, ids, mask, exit_loops=exit_loops, t=t)
        if vmeta["deep_sup"]:
            loss, logs = deep_supervision_loss(
                pred, extras["exits"], v_tgt, cfg.num_loops, "final_mean")
        else:
            loss = velocity_mse(pred, v_tgt)
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1).item()
    opt.step()
    ema.update(model)
    if step % 500 == 0 or step == steps - 1:
        print(f"step {step:5d} loss {loss.item():.4f} gn {gn:.3f} "
              f"({time.time()-t0:.0f}s)", flush=True)

# ---- per-t MSE on the memorization batch (ema) ---------------------------
ema.copy_to(eval_model)
eval_model.eval()
g = torch.Generator(device=dev).manual_seed(7)
print("\n per-t MSE on memorization batch (ema):")
print("  t      mse_ema   mse_zero   var(tgt)")
for tfix in (0.1, 0.3, 0.5, 0.7, 0.9, 0.99):
    t = torch.full((32,), tfix, device=dev)
    xt, _ = make_noisy(x, t, generator=g)
    tgt = velocity_target(x, xt, t)
    with torch.autocast(dev, dtype=torch.bfloat16):
        pe, _ = eval_model(xt, ids, mask, t=t)
    print(f" {tfix:.2f}  {velocity_mse(pe.float(), tgt):.3f}   "
          f"{velocity_mse(torch.zeros_like(pe).float(), tgt):.3f}   {tgt.var():.3f}")
del pe, xt, tgt
torch.cuda.empty_cache()

# ---- sample the 32 training scenes (their own captions), CFG 2.0, 64 steps
n = 32
uid = torch.zeros_like(ids)
umk = torch.zeros_like(ids, dtype=torch.bool)
xb = torch.randn(n, 3, cfg.image_size, cfg.image_size, device=dev) * 2.0
steps_s, cfg_scale = 64, 2.0
with torch.no_grad():
    for i in range(steps_s):
        tt = torch.full((n,), i / steps_s, device=dev)
        xx = torch.cat([xb, xb], dim=0)
        id2 = torch.cat([ids, uid], dim=0)
        mk2 = torch.cat([mask, umk], dim=0)
        tt2 = torch.cat([tt, tt], dim=0)
        with torch.autocast(dev, dtype=torch.bfloat16):
            pred, _ = eval_model(xx, id2, mk2, t=tt2)
        pred = pred.float()
        pc, pu = pred.chunk(2, dim=0)
        v = pu + cfg_scale * (pc - pu)
        xb = xb + (1.0 / steps_s) * v
samples = xb.clamp(-1, 1)

# memorization score: mean abs deviation from the target scene
mad = (samples - x).abs().mean().item()
print(f"\n sample-vs-target MAD = {mad:.4f}  "
      f"(gray-noise ~0.5+, memorized should be << 0.3)")

# contact sheet: target rows then sample rows, 8 per row
from PIL import Image
import numpy as np
def to_uint8(t):
    a = t.permute(0, 2, 3, 1).detach().float().cpu().numpy()
    return ((a + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
gt_u, sm_u = to_uint8(x), to_uint8(samples)
w = h = cfg.image_size
path = f"/tmp/diag2_overfit_{variant}_t{tcond}.png"
sheet2 = Image.new("RGB", (w * 8, h * 4))
for i in range(n):
    sheet2.paste(Image.fromarray(gt_u[i]), ((i % 8) * w, (i // 8) * h))
sheet3 = Image.new("RGB", (w * 8, h * 4))
for i in range(n):
    sheet3.paste(Image.fromarray(sm_u[i]), ((i % 8) * w, (i // 8) * h))
combo = Image.new("RGB", (w * 8, h * 8))
combo.paste(sheet2, (0, 0))
combo.paste(sheet3, (0, h * 4))
combo.save(path)
print("saved", path, "(top 2 rows = targets, bottom 2 rows = samples)")
for i in range(4):
    print(f"  cap[{i}]: {b['captions'][i]}")