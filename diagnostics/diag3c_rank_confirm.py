"""Rank-wall confirmation probe.

Same trivial linear target v = -1.08*x_t + 0.8, but with configurable
patch_size / bottleneck. Theory: the per-patch input pathway has rank
<= min(bottleneck, hidden, 3*patch^2); the best rank-k approximation of
the isotropic target leaves MSE = Var(tgt)*(1 - k/768), pred_std =
std(tgt)*sqrt(k/768), |corr| = sqrt(k/768).

Usage (4090): CUDA_VISIBLE_DEVICES=1 python diag3c_rank_confirm.py [patch] [bottleneck] [steps]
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
patch = int(sys.argv[1]) if len(sys.argv) > 1 else 8
bn = int(sys.argv[2]) if len(sys.argv) > 2 else 256
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 4000

torch.manual_seed(1206)
b = make_fixed_batch(32, 555001)
x, ids, mask = b["x"].to(dev), b["ids"].to(dev), b["mask"].to(dev)

model, _ = build_model("single", patch_size=patch, bottleneck=bn)
model.to(dev)
n_par = sum(p.numel() for p in model.parameters())
A, B = -1.08, 0.8
opt = torch.optim.AdamW(model.parameters(), lr=4e-4, betas=(0.9, 0.95), weight_decay=0.0)

print(f"patch={patch} bottleneck={bn} params={n_par} steps={steps}", flush=True)
t0 = time.time()
warm = min(500, steps // 4)
for step in range(steps):
    cur_lr = 1e-6 + (4e-4 - 1e-6) * step / max(warm, 1) if step < warm else 4e-4
    for g in opt.param_groups:
        g["lr"] = cur_lr
    xt = torch.randn_like(x) * 1.8
    tgt = A * xt + B
    opt.zero_grad(set_to_none=True)
    with torch.autocast(dev, dtype=torch.bfloat16):
        pred, _ = model(xt, ids, mask)
        loss = torch.nn.functional.mse_loss(pred.float(), tgt)
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1).item()
    opt.step()
    if step % 500 == 0 or step == steps - 1:
        with torch.no_grad():
            corr = torch.corrcoef(torch.stack([pred.float().flatten(), xt.flatten()]))[0, 1].item()
        print(f"step {step:5d} loss {loss.item():.5f} gn {gn:.3f} "
              f"pred_std {pred.float().std():.3f} corr {corr:+.3f} ({time.time()-t0:.0f}s)",
              flush=True)

with torch.no_grad():
    model.eval()
    xt = torch.randn_like(x) * 1.8
    tgt = A * xt + B
    with torch.autocast(dev, dtype=torch.bfloat16):
        pred, _ = model(xt, ids, mask)
    pred = pred.float()
    mse = torch.nn.functional.mse_loss(pred, tgt).item()
    corr = torch.corrcoef(torch.stack([pred.flatten(), xt.flatten()]))[0, 1].item()
    D = 3 * patch * patch  # per-patch input dim
    k = min(bn, 256, D)    # per-token pathway rank ceiling
    frac = k / D           # fraction of isotropic target variance capturable
    print(f"\nFINAL MSE {mse:.5f} (rank-{k}/{D} theory: {3.78*(1-frac):.3f}; zero-pred 4.415)")
    print(f"corr {corr:+.4f} (theory {-frac**0.5:+.4f})  pred_std {pred.std():.3f} "
          f"(theory {1.944*frac**0.5:.3f})")
print("PROBE_EXIT=0")