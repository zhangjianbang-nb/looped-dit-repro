"""Aggregate results/ into figures (matplotlib, no seaborn).

fig1_valloss.png      val-loss curves per variant
fig2_depth_sweep.png  strict accuracy vs inference loops (shared-weight variants)
fig3_probe_r2.png     position-probe R^2 vs loop index
fig4_write_ratio.png  attention write ratio vs loop index
fig5_ablation.png     final strict accuracy per variant (bar)

Every figure is skipped (with a printed note) if its inputs are missing,
so figures.py can run on a partially complete results tree.

Usage:
  python -m looped_dit_repro.figures --results results --out results/figures
"""

from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

VARIANT_ORDER = ["single", "deeper", "naive", "deepsup", "full", "gated"]
COLORS = {
    "single": "#888888",
    "deeper": "#c7c7c7",
    "naive": "#e07b39",
    "deepsup": "#3b7dd8",
    "full": "#2a9d4a",
    "gated": "#9b59b6",
}


def _read_json(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def _read_jsonl(path):
    out = []
    if not os.path.exists(path):
        return None
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def fig_valloss(results, out_dir):
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    drew = False
    for v in VARIANT_ORDER:
        rows = _read_jsonl(f"{results}/{v}/log.jsonl")
        if not rows:
            continue
        pts = [(r["step"], r["val_loss"]) for r in rows if "val_loss" in r]
        if len(pts) < 2:
            continue
        xs, ys = zip(*pts)
        ax.plot(xs, ys, label=v, color=COLORS.get(v), lw=1.8)
        drew = True
    if not drew:
        plt.close(fig)
        print("[skip] fig1: no log.jsonl with val_loss found")
        return False
    ax.set_xlabel("step")
    ax.set_ylabel("val velocity-MSE (EMA)")
    ax.set_title("Validation loss by variant")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/fig1_valloss.png", dpi=150)
    plt.close(fig)
    return True


def fig_depth_sweep(results, out_dir):
    """strict_acc vs num_loops, from results/sweep/<variant>_loops<N>/metrics.json."""
    sweep_dir = f"{results}/sweep"
    if not os.path.isdir(sweep_dir):
        print("[skip] fig2: no sweep dir")
        return False
    series = {}
    for name in sorted(os.listdir(sweep_dir)):
        m = _read_json(f"{sweep_dir}/{name}/metrics.json")
        if not m or "num_loops" not in m:
            continue
        variant = name.split("_loops")[0]
        series.setdefault(variant, []).append((m["num_loops"], m["strict_acc"]))
    if not series:
        print("[skip] fig2: no sweep metrics")
        return False
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for variant, pts in series.items():
        pts.sort()
        xs, ys = zip(*pts)
        ax.plot(xs, ys, marker="o", label=variant, color=COLORS.get(variant), lw=1.8)
    ax.set_xlabel("inference loops (shared weights)")
    ax.set_ylabel("strict accuracy")
    ax.set_title("Depth sweep: accuracy vs inference loops")
    ax.set_xticks(range(1, 9))
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/fig2_depth_sweep.png", dpi=150)
    plt.close(fig)
    return True


def fig_probe(results, out_dir):
    probe_dir = f"{results}/probe"
    if not os.path.isdir(probe_dir):
        print("[skip] fig3: no probe dir")
        return False
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    drew = False
    for v in VARIANT_ORDER:
        d = _read_json(f"{probe_dir}/{v}.json")
        if not d or "probe_r2" not in d:
            continue
        pts = sorted((int(k), v2) for k, v2 in d["probe_r2"].items())
        xs, ys = zip(*pts)
        ax.plot(xs, ys, marker="o", label=v, color=COLORS.get(v), lw=1.8)
        drew = True
    if not drew:
        plt.close(fig)
        print("[skip] fig3: no probe results")
        return False
    ax.set_xlabel("loop index (shared block repeated)")
    ax.set_ylabel("position-probe test R^2")
    ax.set_title("Spatial information vs loop depth")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/fig3_probe_r2.png", dpi=150)
    plt.close(fig)
    return True


def fig_write_ratio(results, out_dir):
    probe_dir = f"{results}/probe"
    if not os.path.isdir(probe_dir):
        print("[skip] fig4: no probe dir")
        return False
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    drew = False
    for v in VARIANT_ORDER:
        d = _read_json(f"{probe_dir}/{v}.json")
        if not d or "write_ratio" not in d:
            continue
        pts = sorted((int(k), v2) for k, v2 in d["write_ratio"].items())
        if not pts:
            continue
        xs, ys = zip(*pts)
        ax.plot(xs, ys, marker="o", label=v, color=COLORS.get(v), lw=1.8)
        drew = True
    if not drew:
        plt.close(fig)
        print("[skip] fig4: no write-ratio results")
        return False
    ax.set_xlabel("loop index")
    ax.set_ylabel("mean ||attn write|| / ||residual||")
    ax.set_title("Attention write growth per loop")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/fig4_write_ratio.png", dpi=150)
    plt.close(fig)
    return True


def fig_ablation(results, out_dir):
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    xs, ys, colors = [], [], []
    for i, v in enumerate(VARIANT_ORDER):
        m = _read_json(f"{results}/samples/{v}/metrics.json")
        if not m or "strict_acc" not in m:
            continue
        xs.append(i)
        ys.append(m["strict_acc"])
        colors.append(COLORS.get(v))
    if not xs:
        plt.close(fig)
        print("[skip] fig5: no sample metrics")
        return False
    ax.bar(xs, ys, color=colors, width=0.6)
    ax.set_xticks(xs)
    ax.set_xticklabels(["single", "deeper", "naive", "deepsup", "full", "gated"][: len(xs)])
    ax.set_ylabel("strict accuracy (192 prompts)")
    ax.set_title("Ablation: final strict accuracy")
    for x, y in zip(xs, ys):
        ax.text(x, y + 0.005, f"{y:.3f}", ha="center", fontsize=9)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(f"{out_dir}/fig5_ablation.png", dpi=150)
    plt.close(fig)
    return True


def write_summary(results: str):
    """Machine-readable rollup of everything, for README tables."""
    out = {}
    for v in VARIANT_ORDER:
        entry = {}
        s = _read_json(f"{results}/{v}/summary.json")
        if s:
            entry["train"] = {k: s.get(k) for k in ("params", "val_loss", "seconds", "sec_per_step")}
        m = _read_json(f"{results}/samples/{v}/metrics.json")
        if m:
            entry["sample"] = {k: m.get(k) for k in ("strict_acc", "group_acc", "total_match_acc", "cfg_scale", "steps")}
        p = _read_json(f"{results}/probe/{v}.json")
        if p:
            last = max(p["probe_r2"].items(), key=lambda kv: int(kv[0]))
            entry["probe_r2_last"] = last[1]
            entry["probe_r2_by_loop"] = p["probe_r2"]
        if entry:
            out[v] = entry
    sweep = {}
    sweep_dir = f"{results}/sweep"
    if os.path.isdir(sweep_dir):
        for name in sorted(os.listdir(sweep_dir)):
            m = _read_json(f"{sweep_dir}/{name}/metrics.json")
            if m:
                sweep[name] = {k: m.get(k) for k in ("num_loops", "strict_acc", "group_acc", "total_match_acc")}
    if sweep:
        out["_sweep"] = sweep
    path = f"{results}/summary_all.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"summary written: {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/figures")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    made = [
        fig_valloss(args.results, args.out),
        fig_depth_sweep(args.results, args.out),
        fig_probe(args.results, args.out),
        fig_write_ratio(args.results, args.out),
        fig_ablation(args.results, args.out),
    ]
    write_summary(args.results)
    print(f"figures written: {sum(made)}/5")


if __name__ == "__main__":
    main()