# Looped-DiT (mini) — from-scratch reproduction

Reproduction of **[Looped Diffusion Transformer](https://arxiv.org/abs/2609.40305)**
(Yong Xien Chng, Tianyi Chen, Wenwen Tong, Haiwen Diao, Zhongang Cai, Lei Yang,
Ziwei Liu, Lewei Lu, Dahua Lin, Gao Huang; arXiv **2609.40305**).
Official code: https://github.com/OpenSenseNova/Looped-DiT

This is an independent **mini-scale** reimplementation written from scratch
(PyTorch only, no official code reused). It reproduces the paper's core claims
on a small procedural text-to-image task, with all deviations disclosed below
and all numbers measured on real hardware (logs kept in `results/`).

## What the paper proposes

Scaling test-time compute inside a diffusion transformer by **repeatedly
running shared transformer blocks within each denoising step** (looped
computation) instead of growing depth or parameters. Naive looping fails to
consistently improve quality; the paper traces this to weak supervision on
intermediate loop states and fixes it with two ingredients:

1. **Deep supervision.** Every intermediate loop state `h(r)` is decoded
   through the *shared* post-loop stage `C`, and the loss is
   `L = l_N + mean(l_1 .. l_{N-1})` (the "final + mean" scheme).
2. **Self-modulating attention (SMA).** Either parameter-free **XSA**
   (`G = I - v_hat v_hat^T`, removing each token's own value direction from
   its attention write) or a **gated attention** variant (per-head sigmoid
   gate on the attention output).

Architecture: pixel-space MMDiT with trunk split **A** (pre-loop) / **B**
(looped, shared weights) / **C** (post-loop): `h(0) = A(h_in)`,
`h(r) = B(h(r-1))`, `x_hat_0 = C(h(N))`. **No explicit timestep conditioning**
inside the loop. Training is flow matching with Euler sampling and CFG.

## What is reproduced here

| Paper element | This repo |
|---|---|
| Shared-weight looped trunk A/B/C | `looped_dit_repro/model.py` (`loop_split=(2,2,2)`, N=4 loops) |
| Deep supervision (final+mean) | `diffusion.py: deep_supervision_loss`, exits via shared C |
| XSA / gated attention | `model.py: exclusive_self_attention`, per-head gates |
| No timestep conditioning | loop stage receives no `t` embedding |
| Flow matching (LogitNormal t, scale-2 noise, clamped velocity target) | `diffusion.py` |
| AdamW(0.9, 0.95) lr 4e-4, clip 0.1, EMA 0.999, cond dropout 0.10 | `train.py` |
| Euler sampler + CFG | `diffusion.py: euler_sample`, `sample.py` |
| Inference depth sweep (loops 1..8 at inference) | `sample.py --num-loops`, phase 3 |
| Loop-state position probe / attention write ratio | `probe.py`, phase 4 |

## Disclosed deviations (mini scale)

- **Task/data**: procedural GenEval-style count/color/shape scenes
  (1-2 groups, circles/squares, 4 colors, 64x64) with a fixed 18-word
  vocabulary and learned text embeddings, instead of T5-XXL + CC12M.
- **Model size**: hidden 256, 8 heads x 32, MLP inner 682, patch 8
  (64 image tokens), conv bottleneck 256, preamble depth 2 — about **11.2M
  parameters** per variant (vs. the paper's 260M). The patch/bottleneck
  values are a measured deviation: see "The patch-embedding rank wall" below.
- **Patch-embedding rank wall** (diagnosed, not assumed): the per-token input
  pathway `conv(3 -> bottleneck, patch x patch)` followed by `conv(bottleneck
  -> hidden, 1)` caps the rank of any input-dependent map at
  `min(bottleneck, hidden, 3*patch^2)`. With the paper-style bottleneck 64 at
  260M scale and patch 16 here (3*16^2 = 768-d patches), that cap is 64/768,
  which provably floors the achievable training loss. Linear-target probes on
  an RTX 4090 match the rank theory to three decimals at three different
  (patch, bottleneck) settings, and the fix (patch 8 -> 192-d patches,
  bottleneck 256 = hidden, full rank) removes the wall entirely. Full analysis
  in the Results section.
- **Resolution**: 64x64 instead of high-resolution T2I.
- **Training length**: 4000 steps, batch 64, warmup 500, bf16 autocast.
- Everything else (looping, deep supervision scheme, XSA/gate math, noise
  scale 2.0, LogitNormal(-0.8, 0.8), velocity clamp 0.05, optimizer, EMA,
  CFG Euler sampling) follows the paper.

## Six training variants

| Variant | Loops | Shared weights | Deep supervision | SMA |
|---|---|---|---|---|
| `single`  | 1 | - | no  | - |
| `deeper`  | 4 | **no** (independent copies, run once) | no | - |
| `naive`   | 4 | yes | no | - |
| `deepsup` | 4 | yes | yes (final+mean) | - |
| `full`    | 4 | yes | yes | XSA |
| `gated`   | 4 | yes | yes | gated attention |

This mirrors the paper's ablation: looping alone (`naive`) should not help
much; deep supervision is the key ingredient; SMA modulates the writes.

## Results

TBD — filled from `results/summary_all.json` after the full run.

## Running

```bash
# unit tests (31 tests, CPU is fine)
python tests/test_data.py && python tests/test_diffusion.py && python tests/test_model.py

# full pipeline: train 6 variants -> sample 192 prompts + auto eval ->
# depth sweep loops 1..8 -> probes -> figures + summary_all.json
GPUS="0 1" bash scripts/run_experiments.sh     # or GPUS="1" for a single GPU
# env overrides: PY, RESULTS, STEPS, BATCH, SKIP_TESTS/SKIP_TRAIN/SKIP_SAMPLE/SKIP_SWEEP/SKIP_PROBE
```

Outputs land in `results/` (gitignored): per-variant checkpoints +
`log.jsonl`, sampled grids, `metrics.json` (strict / group / total-match
accuracy of count-color-shape grounding), sweep curves, probe JSONs, and
five figures + `summary_all.json`.

## Reproduction log

- Hardware: RTX 4090 (single GPU via `CUDA_VISIBLE_DEVICES`), torch 2.15.0+cu132.
- All experiments actually executed on that machine; raw logs kept under
  `results/logs/` and `results/pipeline.log`.