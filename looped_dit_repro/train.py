"""Training script for the Looped-DiT mini repro.

Mirrors the paper's optimizer setup (Sec. 4): AdamW betas (0.9, 0.95),
weight decay 0, lr 4e-4 constant after warmup, grad clip 0.1, condition
dropout 0.10, EMA. Disclosed deviations: EMA decay 0.999 (paper 0.99995,
far fewer steps), warmup 500 steps (paper 5K), bf16 autocast.

Variants (paper Tab. 4 ablation axes):
  single   N=1 single pass, no DS, no SMA          (reference)
  deeper   N=4, independent loop weights, no DS    (depth baseline)
  naive    N=4, shared weights, no DS, no SMA      (naive looping)
  deepsup  N=4, shared weights, DS final+mean      (fix 1)
  full     N=4, shared weights, DS + XSA           (fix 1 + fix 2)
  gated    N=4, shared weights, DS + gated attn    (fix 1 + fix 2 alt)
"""

from __future__ import annotations

import argparse
import json
import queue
import threading
import time
from dataclasses import asdict

import torch

from .data import PAD_ID, make_fixed_batch, render_sample
from .diffusion import (
    ModelEMA,
    deep_supervision_loss,
    make_noisy,
    sample_t,
    velocity_mse,
    velocity_target,
)
from .model import LoopedMMDiT, ModelConfig

VARIANTS = {
    "single": dict(num_loops=1, share_loop_weights=True, use_xsa=False, use_gate=False, deep_sup=False),
    "deeper": dict(num_loops=4, share_loop_weights=False, use_xsa=False, use_gate=False, deep_sup=False),
    "naive": dict(num_loops=4, share_loop_weights=True, use_xsa=False, use_gate=False, deep_sup=False),
    "deepsup": dict(num_loops=4, share_loop_weights=True, use_xsa=False, use_gate=False, deep_sup=True),
    "full": dict(num_loops=4, share_loop_weights=True, use_xsa=True, use_gate=False, deep_sup=True),
    "gated": dict(num_loops=4, share_loop_weights=True, use_xsa=False, use_gate=True, deep_sup=True),
}


def build_model(variant: str, **overrides) -> tuple[LoopedMMDiT, dict]:
    v = dict(VARIANTS[variant])
    deep_sup = v.pop("deep_sup")
    cfg = ModelConfig(**v, **overrides)
    return LoopedMMDiT(cfg), dict(v, deep_sup=deep_sup)


def _render_batch(step: int, batch_size: int, seed_base: int):
    xs, ids, masks = [], [], []
    for j in range(batch_size):
        x, tid, m, _, _ = render_sample(seed_base + step * batch_size + j)
        xs.append(x)
        ids.append(tid)
        masks.append(m)
    return torch.stack(xs), torch.stack(ids), torch.stack(masks)


class BatchPrefetcher:
    """Renders batches on a worker thread so the GPU never waits on PIL."""

    def __init__(self, batch_size: int, seed_base: int):
        self.batch_size = batch_size
        self.seed_base = seed_base
        self.q: queue.Queue = queue.Queue(maxsize=2)
        self._stop = False
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        i = 0
        while not self._stop:
            self.q.put(_render_batch(i, self.batch_size, self.seed_base))
            i += 1

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop = True
        # drain so the thread can exit
        try:
            while True:
                self.q.get_nowait()
        except queue.Empty:
            pass
        self._thread.join(timeout=5)

    def get(self):
        return self.q.get()


VAL_GEN_SEED = 999_002  # fixed (t, eps) for validation: D_val = {(x_i, t_i, eps_i)}


@torch.no_grad()
def evaluate_val(model, val_batch, num_loops: int, device) -> float:
    """Validation velocity-MSE on a STRICTLY fixed validation set: the same
    timesteps and noise realizations on every call (fresh generator seeded with
    VAL_GEN_SEED), so val losses are comparable across calls, variants and
    checkpoints - the only difference is the model itself."""
    model.eval()
    x = val_batch["x"].to(device)
    ids = val_batch["ids"].to(device)
    mask = val_batch["mask"].to(device)
    gen = torch.Generator(device=x.device)
    gen.manual_seed(VAL_GEN_SEED)
    t = sample_t(x.shape[0], device, generator=gen)
    x_t, _ = make_noisy(x, t, generator=gen)
    v_tgt = velocity_target(x, x_t, t)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        pred, _ = model(x_t, ids, mask, num_loops=num_loops)
    return velocity_mse(pred, v_tgt).item()


def train(args) -> dict:
    device = torch.device(args.device)
    torch.manual_seed(args.seed)

    model, vmeta = build_model(args.variant)
    n_params = model.n_params()
    cfg = model.cfg
    exit_loops = tuple(range(1, cfg.num_loops)) if vmeta["deep_sup"] else ()

    print(f"[{args.variant}] params={n_params/1e6:.2f}M variant={vmeta} "
          f"exit_loops={exit_loops}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    model.to(device)
    ema = ModelEMA(model, decay=args.ema_decay)  # shadow must clone on-model-device params

    val_batch = make_fixed_batch(args.val_batch, 999_001)
    eval_model = LoopedMMDiT(cfg).to(device)

    seed_base = args.seed * 1_000_000 + 13
    log_path = f"{args.out}/log.jsonl"
    summary = dict(variant=args.variant, vmeta=vmeta, params=n_params,
                   steps=args.steps, batch_size=args.batch_size, lr=args.lr,
                   seed=args.seed, ema_decay=args.ema_decay, ds_scheme=args.ds_scheme,
                   val_gen_seed=VAL_GEN_SEED)
    t0 = time.time()
    warm = min(args.warmup, max(args.steps // 4, 1))

    with open(log_path, "w") as logf, BatchPrefetcher(args.batch_size, seed_base) as prefetch:
        for step in range(args.steps):
            # lr schedule: linear warmup 1e-6 -> peak, then constant
            if step < warm:
                lr = 1e-6 + (args.lr - 1e-6) * step / max(warm, 1)
            else:
                lr = args.lr
            for g in opt.param_groups:
                g["lr"] = lr

            x, ids, mask = prefetch.get()
            x = x.to(device, non_blocking=True)
            ids = ids.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)

            # condition dropout: replace text with PAD (mask follows ids != PAD)
            drop = torch.rand(x.shape[0], device=device) < args.cond_drop
            ids = torch.where(drop[:, None], torch.zeros_like(ids), ids)
            mask = ids != PAD_ID

            t = sample_t(x.shape[0], device)
            x_t, _ = make_noisy(x, t)
            v_tgt = velocity_target(x, x_t, t)

            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                pred, extras = model(x_t, ids, mask, exit_loops=exit_loops)
                if vmeta["deep_sup"]:
                    loss, logs = deep_supervision_loss(
                        pred, extras["exits"], v_tgt, cfg.num_loops, args.ds_scheme
                    )
                else:
                    loss = velocity_mse(pred, v_tgt)
                    logs = {"final": loss.item()}
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1).item()
            opt.step()
            ema.update(model)

            if step % args.log_every == 0 or step == args.steps - 1:
                rec = dict(step=step, loss=round(loss.item(), 5), lr=lr,
                           grad_norm=round(gn, 4), **{k: round(vv, 5) for k, vv in logs.items()
                                                      if k != "total"})
                logf.write(json.dumps(rec) + "\n")
                logf.flush()
                print(f"step {step:5d} loss {rec['loss']:.4f} gn {gn:.3f} "
                      f"({time.time()-t0:.0f}s)", flush=True)

            if (step + 1) % args.val_every == 0 or step == args.steps - 1:
                ema.copy_to(eval_model)
                val = evaluate_val(eval_model, val_batch, cfg.num_loops, device)
                summary["val_loss"] = val
                logf.write(json.dumps(dict(step=step, val_loss=round(val, 5))) + "\n")
                logf.flush()
                print(f"step {step:5d} VAL {val:.4f}", flush=True)

            if (step + 1) % args.save_every == 0:
                torch.save(dict(model=model.state_dict(), ema=ema.state_dict(),
                                cfg=asdict(cfg), vmeta=vmeta, step=step),
                           f"{args.out}/ckpt_step{step+1}.pt")

    elapsed = time.time() - t0
    summary["seconds"] = round(elapsed, 1)
    summary["sec_per_step"] = round(elapsed / args.steps, 3)
    torch.save(dict(model=model.state_dict(), ema=ema.state_dict(),
                    cfg=asdict(cfg), vmeta=vmeta, step=args.steps - 1),
               f"{args.out}/ckpt_final.pt")
    with open(f"{args.out}/summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[{args.variant}] done in {elapsed:.0f}s, val={summary.get('val_loss')}", flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--seed", type=int, default=1206)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--cond-drop", type=float, default=0.10)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--ds-scheme", default="final_mean",
                    choices=["final", "final_mean", "exponential"])
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--val-batch", type=int, default=128)
    ap.add_argument("--save-every", type=int, default=2000)
    args = ap.parse_args()
    import os
    os.makedirs(args.out, exist_ok=True)
    train(args)


if __name__ == "__main__":
    main()