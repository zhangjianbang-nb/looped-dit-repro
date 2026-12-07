"""Sample from a trained checkpoint and run automatic count/color/shape eval.

Usage:
  python -m looped_dit_repro.sample --ckpt results/full/ckpt_final.pt \
      --out results/samples/full_cfg2 --cfg-scale 2.0 --steps 64 --num-loops 4
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
from PIL import Image

from .data import MAX_TEXT_LEN, PAD_ID, build_prompt_set, to_image_uint8
from .diffusion import euler_sample
from .eval_counts import score_dataset
from .model import LoopedMMDiT, ModelConfig


def load_model(ckpt_path: str, device, use_ema: bool = True):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = LoopedMMDiT(ModelConfig(**ckpt["cfg"])).to(device)
    state = ckpt["ema"] if use_ema else ckpt["model"]
    model.load_state_dict(state)
    model.eval()
    return model, ckpt


def sample_prompts(model, prompts, cfg_scale, steps, num_loops, batch_size, device, seed):
    gen = torch.Generator(device=device).manual_seed(seed)
    images = []
    for i in range(0, len(prompts), batch_size):
        chunk = prompts[i : i + batch_size]
        ids = torch.stack([p["ids"] for p in chunk]).to(device)
        mask = torch.stack([p["mask"] for p in chunk]).to(device)
        uncond_ids = torch.zeros_like(ids)
        uncond_mask = torch.zeros_like(mask)  # rule: mask = ids != PAD
        x = euler_sample(
            model, ids, mask, uncond_ids, uncond_mask,
            cfg_scale=cfg_scale, steps=steps, num_loops=num_loops, generator=gen,
        )
        images.extend(to_image_uint8(xi) for xi in x)
    return images


def contact_sheet(images, path, cols=16, pad=1):
    n = len(images)
    rows = (n + cols - 1) // cols
    w = images[0].shape[1]
    h = images[0].shape[0]
    canvas = Image.new("RGB", (cols * (w + pad) + pad, rows * (h + pad) + pad), (30, 30, 30))
    for i, img in enumerate(images):
        r, c = divmod(i, cols)
        canvas.paste(Image.fromarray(img), (pad + c * (w + pad), pad + r * (h + pad)))
    canvas.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompts", type=int, default=192)
    ap.add_argument("--prompt-seed", type=int, default=777_001)
    ap.add_argument("--cfg-scale", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--num-loops", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-images", action="store_true")
    args = ap.parse_args()

    device = torch.device(args.device)
    os.makedirs(args.out, exist_ok=True)
    model, ckpt = load_model(args.ckpt, device)
    num_loops = args.num_loops or model.cfg.num_loops
    prompts = build_prompt_set(args.prompts, args.prompt_seed)

    images = sample_prompts(
        model, prompts, args.cfg_scale, args.steps, num_loops,
        args.batch_size, device, args.seed,
    )
    metrics = score_dataset(images, prompts)
    metrics.pop("per_prompt", None)
    metrics.update(
        ckpt=args.ckpt, cfg_scale=args.cfg_scale, steps=args.steps,
        num_loops=num_loops, use_ema=True,
    )
    with open(f"{args.out}/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    with open(f"{args.out}/captions.jsonl", "w") as f:
        for p in prompts:
            f.write(json.dumps(dict(caption=p["caption"], gt={f"{k[0]}|{k[1]}": v for k, v in p["gt"].items()})) + "\n")

    if not args.no_images:
        os.makedirs(f"{args.out}/images", exist_ok=True)
        for i, img in enumerate(images):
            Image.fromarray(img).save(f"{args.out}/images/prompt_{i:03d}.png")
        contact_sheet(images, f"{args.out}/contact_sheet.png")

    print(json.dumps({k: v for k, v in metrics.items() if k != "per_prompt"}, indent=2))


if __name__ == "__main__":
    main()