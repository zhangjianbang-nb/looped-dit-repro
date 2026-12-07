"""Probe v2: is the linear-target plateau an optimization issue?

Sweeps lr / grad-clip / precision on the same trivially-learnable target
v = -1.08 * x_t + 0.8. Logs pred std + corr(pred, x_t) over time so we can
see whether the model ever grows the required output variance.

Usage (4090):  CUDA_VISIBLE_DEVICES=1 python diag3b_probe_sweep.py [lr] [clip] [fp32] [steps]
"""
import os
import sys
import time
from contextlib import nullcontext

REPO = os.path.expanduser("~/ai_workspace/looped-dit-repro-20261206/looped-dit-repro")
sys.path.insert(0, REPO)

import torch

from looped_dit_repro.data import make_fixed_batch
from looped_dit_repro.train import build_model

dev = "cuda"
lr = float(sys.argv[1]) if len(sys.argv) > 1 else 2e-3
clip = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
fp32 = int(sys.argv[3]) if len(sys.argv) > 3 else 1
steps = int(sys.argv[4]) if len(sys.argv) > 4 else 8000

torch.manual_seed(1206)
b = make_fixed_batch(32, 555001)
x, ids, mask = b["x"].to(dev), b["ids"].to(dev), b["mask"].to(dev)

model, _ = build_model("single")
model.to(dev)
A, B = -1.08, 0.8
opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.0)

print(f"lr={lr} clip={clip} fp32={fp32} steps={steps}", flush=True)
t0 = time.time()
warm = min(500, steps // 4)
for step in range(steps):
    cur_lr = 1e-6 + (lr - 1e-6) * step / max(warm, 1) if step < warm else lr
    for g in opt.param_groups:
        g["lr"] = cur_lr
    xt = torch.randn_like(x) * 1.8
    tgt = A * xt + B
    opt.zero_grad(set_to_none=True)
    ctx = torch.autocast(dev, dtype=torch.bfloat16) if not fp32 else nullcontext()
    with ctx:
        pred, _ = model(xt, ids, mask)
        loss = torch.nn.functional.mse_loss(pred.float(), tgt)
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), clip).item()
    opt.step()
    if step % 500 == 0 or step == steps - 1:
        with torch.no_grad():
            corr = torch.corrcoef(torch.stack([pred.float().flatten(), xt.flatten()]))[0, 1].item()
        print(f"step {step:5d} loss {loss.item():.5f} gn {gn:.3f} "
              f"pred_std {pred.float().std():.3f} corr {corr:+.3f} ({time.time()-t0:.0f}s)",
              flush=True)

with torch.no_grad():
    xt = torch.randn_like(x) * 1.8
    tgt = A * xt + B
    with torch.autocast(dev, dtype=torch.bfloat16, enabled=not fp32):
        pred, _ = model(xt, ids, mask)
    pred = pred.float()
    mse = torch.nn.functional.mse_loss(pred, tgt).item()
    corr = torch.corrcoef(torch.stack([pred.flatten(), xt.flatten()]))[0, 1].item()
    print(f"\nFINAL MSE {mse:.5f}  corr {corr:+.4f}  "
          f"pred_std {pred.std():.3f} (need {(A*1.8):.3f})")
print("PROBE_EXIT=0")