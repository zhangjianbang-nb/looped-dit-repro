"""Decisive probe: can the architecture learn ANY input-dependent map?

Target v = a * x_t + b (pure function of the model input, zero irreducible
error). If the model plateaus here too, the bottleneck is architecture /
optimization, not the information content of the flow-matching target.

Usage (4090):  CUDA_VISIBLE_DEVICES=1 python diag3_linear_probe.py
"""
import os
import sys
import time

REPO = os.path.expanduser("~/ai_workspace/looped-dit-repro-20261206/looped-dit-repro")
sys.path.insert(0, REPO)

import torch

from looped_dit_repro.data import make_fixed_batch
from looped_dit_repro.model import LoopedMMDiT
from looped_dit_repro.train import build_model

dev = "cuda"
torch.manual_seed(1206)
b = make_fixed_batch(32, 555001)
x, ids, mask = b["x"].to(dev), b["ids"].to(dev), b["mask"].to(dev)

model, _ = build_model("single")
cfg = model.cfg
model.to(dev)

# fixed linear target: v = -1.08 * x_t + 0.8  (the t=0.1 linear-MMSE slope)
A, B = -1.08, 0.8
opt = torch.optim.AdamW(model.parameters(), lr=4e-4, betas=(0.9, 0.95), weight_decay=0.0)

t0 = time.time()
for step in range(4000):
    xt = torch.randn_like(x) * 1.8  # same scale as real x_t at low t
    tgt = A * xt + B
    opt.zero_grad(set_to_none=True)
    with torch.autocast(dev, dtype=torch.bfloat16):
        pred, _ = model(xt, ids, mask)
        loss = torch.nn.functional.mse_loss(pred.float(), tgt)
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1).item()
    opt.step()
    if step % 500 == 0 or step == 3999:
        print(f"step {step:5d} loss {loss.item():.5f} gn {gn:.3f} "
              f"({time.time()-t0:.0f}s)", flush=True)

# how well does it track the line?
with torch.no_grad():
    model.eval()
    xt = torch.randn_like(x) * 1.8
    tgt = A * xt + B
    with torch.autocast(dev, dtype=torch.bfloat16):
        pred, _ = model(xt, ids, mask)
    pred = pred.float()
    mse = torch.nn.functional.mse_loss(pred, tgt).item()
    # correlation of pred with xt over pixels
    corr = torch.corrcoef(torch.stack([pred.flatten(), xt.flatten()]))[0, 1].item()
    print(f"\nfinal MSE vs linear target: {mse:.5f}  (zero-pred MSE = {(tgt**2).mean():.3f})")
    print(f"corr(pred, x_t) over pixels: {corr:.4f}  (should be ~ -1 if learned)")
    print(f"pred mean/std: {pred.mean():.3f} / {pred.std():.4f}   "
          f"target mean/std: {tgt.mean():.3f} / {tgt.std():.4f}")
print("PROBE_EXIT=0")