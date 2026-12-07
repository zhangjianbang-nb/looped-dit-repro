"""Diagnostic experiments mirroring the paper's analysis figures.

1. Position probe (paper Fig. 3b): ridge regression from each loop's hidden
   state to patch grid coordinates; R^2 on a held-out split per loop depth.
   Naive looping loses spatial precision as depth grows; DS+SMA should hold up.
2. Attention write ratio (paper Fig. 9b): per loop block, ||attention write||
   / ||residual stream||, aggregated per loop index. XSA/gating suppresses the
   write norm growth of naive looping.

Probes run on CLEAN images (x_t = x, i.e. the t=1 end of the flow), which
measures the representational geometry of the loop stack itself.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from .data import make_fixed_batch
from .model import LoopedMMDiT, ModelConfig


def ridge_r2(X_fit, Y_fit, X_test, Y_test, lam=10.0):
    """Standardized ridge regression, returns test R^2 (multi-output)."""
    mu = X_fit.mean(0)
    sd = X_fit.std(0) + 1e-8
    Xf = (X_fit - mu) / sd
    Xt = (X_test - mu) / sd
    Xf = np.concatenate([Xf, np.ones((len(Xf), 1))], 1)
    Xt = np.concatenate([Xt, np.ones((len(Xt), 1))], 1)
    A = Xf.T @ Xf + lam * np.eye(Xf.shape[1])
    W = np.linalg.solve(A, Xf.T @ Y_fit)
    pred = Xt @ W
    ss_res = ((Y_test - pred) ** 2).sum()
    ss_tot = ((Y_test - Y_test.mean(0)) ** 2).sum()
    return float(1.0 - ss_res / ss_tot)


def position_probe(model, batch, device, max_loops=8, fit_n=96):
    """R^2 of (row, col) decoding from hidden state after each loop."""
    x = batch["x"][:fit_n + 32].to(device)
    ids = batch["ids"][:fit_n + 32].to(device)
    mask = batch["mask"][:fit_n + 32].to(device)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        _, extras = model(x, ids, mask, num_loops=max_loops,
                          collect_hidden=True, collect_metrics=True)
    hidden = extras["hidden"]  # list of (B, S, hidden) after loops 1..max_loops

    b, s, _ = hidden[0].shape
    g = int(round(s ** 0.5))
    rows = np.arange(s) // g
    cols = np.arange(s) % g
    Y = np.stack([rows / (g - 1), cols / (g - 1)], 1).astype(np.float64)  # (S, 2)

    out = {}
    for r in range(1, max_loops + 1):
        h = hidden[r - 1].float().cpu().numpy().reshape(b * s, -1).astype(np.float64)
        Yb = np.tile(Y, (b, 1))
        r2 = ridge_r2(h[:fit_n * s], Yb[:fit_n * s], h[fit_n * s:], Yb[fit_n * s:])
        out[r] = round(r2, 4)
    return out, extras.get("metrics", {})


def write_ratio_by_loop(metrics: dict, max_loops: int) -> dict:
    """Aggregate ||attn write|| / ||residual|| per loop index over blocks."""
    out = {}
    for r in range(1, max_loops + 1):
        vals = []
        for key, lst in metrics.items():
            if key.startswith(f"b{r}_") and key.endswith(".write_ratio"):
                vals.extend(lst)
        if vals:
            out[r] = round(float(np.mean(vals)), 5)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-loops", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = torch.device(args.device)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = LoopedMMDiT(ModelConfig(**ckpt["cfg"])).to(device)
    model.load_state_dict(ckpt["ema"])
    model.eval()

    batch = make_fixed_batch(128, 999_001)
    r2, metrics = position_probe(model, batch, device, args.max_loops)
    wr = write_ratio_by_loop(metrics, args.max_loops)

    result = dict(
        ckpt=args.ckpt,
        variant=ckpt.get("vmeta", {}),
        probe_r2=r2,
        write_ratio=wr,
    )
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()