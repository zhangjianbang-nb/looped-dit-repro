# Looped-DiT (mini) — from-scratch reproduction

Reproduction of **[Looped Diffusion Transformer](https://arxiv.org/abs/2609.40305)**
(Yong Xien Chng, Tianyi Chen, Wenwen Tong, Haiwen Diao, Zhongang Cai, Lei Yang,
Ziwei Liu, Lewei Lu, Dahua Lin, Gao Huang; arXiv **2609.40305**).
Official code: https://github.com/OpenSenseNova/Looped-DiT

This is an independent **mini-scale** reimplementation written from scratch
(PyTorch only, no official code reused). It reproduces the paper's core claims
on a small procedural text-to-image task, with all deviations disclosed below
and all numbers measured on real hardware (raw artifacts committed under `evidence/`).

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
  parameters** for the five shared-weight variants (the `deeper` control is
  20.6M since it replicates the loop block instead of sharing it; vs. the
  paper's 260M). The patch/bottleneck values are a measured deviation: see
  "The patch-embedding rank wall" below.
- **Patch-embedding rank wall** (diagnosed, not assumed): the per-token input
  pathway `conv(3 -> bottleneck, patch x patch)` followed by `conv(bottleneck
  -> hidden, 1)` caps the rank of any input-dependent map at
  `min(bottleneck, hidden, 3*patch^2)`. The broken first config used a
  bottleneck of 64 (a misreading of the paper: Table 6 actually uses 128) at
  patch 16 here (3*16^2 = 768-d patches), so the cap was 64/768, which
  provably floors the achievable training loss. Linear-target probes on an
  RTX 4090 track the rank theory within ~0.5% (e.g. 3.484 vs 3.465) at three
  different (patch, bottleneck) settings, and the fix (patch 8 -> 192-d patches,
  bottleneck 256 = hidden, full rank) removes the wall entirely. Full analysis
  in the Results section.
- **Resolution**: 64x64 instead of high-resolution T2I.
- **Training length**: 4000 steps, batch 64, warmup 500, bf16 autocast.
- Everything else (looping, deep supervision scheme, XSA/gate math, noise
  scale 2.0, LogitNormal(-0.8, 0.8), velocity clamp 0.05, optimizer, EMA,
  CFG Euler sampling) follows the paper.

## Cross-checks against the official implementation

The official repo (OpenSenseNova/Looped-DiT) was read line-by-line during the
fix round; four semantics were corrected or pinned accordingly:

- **XSA is per-head.** The official code applies `G = I - v_hat v_hat^T` to the
  joint attention output in `(B, heads, T, head_dim)` space, immediately after
  SDPA and before the stream split. Our first round concatenated heads into
  the hidden dim first, which is a different projection (pinned by
  `test_xsa_per_head_differs_from_concatenated`); `model.py` now matches the
  official call order, and `test_xsa_matches_official_formula` compares
  bit-for-bit against the verbatim official one-liner.
- **The gate sits on the normed block input**: official gated attention
  computes `sigmoid(gate(normed_input))` per head; ours previously gated the
  raw stream. Fixed in `_stream_attn`.
- **Padding.** The official T5 path never pads (fixed token budget), so the
  official code has no attention mask anywhere. Ours uses a fixed-length
  vocabulary with PAD, so we mask PAD keys in every stage, including the
  post-loop decode; `test_padding_invariance` pins that predictions are
  invariant to pad length and pad ids.
- **PatchEmbed.** Official is `conv2(conv1(x))` with no activation between the
  convs and `conv1(bias=False)`; our first round had an extra GELU. Removed.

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

All numbers below were produced on the RTX 4090 workstation (torch 2.15.0+cu132,
bf16 autocast), 4000 steps, batch 64, single GPU. Every raw artifact (JSONs,
JSONLs, job logs, probe results, sweep metrics, figures, contact sheets) is
committed under `evidence/`; the five plots and two contact sheets are also
mirrored under `figures/` for quick viewing.

**Fix-round disclosure (2026-12-07).** An external review
(`docs/review_archive.md`, full text archived there) flagged three
correctness issues in the code that produced the numbers below: XSA was
applied in concatenated-hidden space instead of per-head space, the post-loop
decode stage did not receive the text padding mask, and validation resampled
`(t, eps)` instead of using a fixed validation set. All three are fixed in the
current source with dedicated regression tests, plus two official-code
cross-checks (gate on the normed block input; PatchEmbed without the extra
GELU). **Every number in this README and in `evidence/` was measured by the
pre-fix code** and is kept as the historical record of the first measurement
round; a re-run on the fixed code has not happened yet. Until it does, treat
the tables as mechanism-level evidence from one measurement round, not as
properties of the current implementation.

### Training (validation velocity-MSE, EMA)

| Variant | Params | val loss | train time |
|---|---|---|---|
| single  | 11.18M | 0.1725 | 101 s |
| deeper  | 20.62M | 0.1452 | 194 s |
| naive   | 11.18M | 0.1808 | 178 s |
| deepsup | 11.18M | 0.1594 | 247 s |
| full    | 11.18M | 0.1689 | 253 s |
| gated   | 11.19M | 0.1497 | 252 s |

For reference, the first (broken) configuration with patch 16 / bottleneck 64
plateaus at 3.695-3.697 for every variant (see `diagnostics/`): the rank wall
floored the loss ~20x above what these models can actually reach.

![Validation loss by variant](figures/fig1_valloss.png)

### Grounding accuracy (192 prompts, CFG 2.0, 64 Euler steps, EMA weights)

`strict` = the predicted multiset of (color, shape, count) groups equals the
ground-truth multiset exactly; `group` = recall over the ground-truth groups
only (a correctly predicted group counts even if the prediction also emits
extra unwanted groups, so `group` can stay high while `strict` fails);
`total` = fraction of prompts where the total object count matches.

| Variant | strict | group | total |
|---|---|---|---|
| single  | 0.000 | 0.042 | 0.141 |
| deeper  | **0.036** | **0.135** | 0.266 |
| naive   | 0.005 | 0.063 | 0.099 |
| deepsup | 0.005 | 0.078 | 0.203 |
| full    | 0.016 | 0.052 | **0.297** |
| gated   | 0.000 | 0.049 | 0.057 |

![Ablation: strict accuracy](figures/fig5_ablation.png)

### Inference-depth sweep (loops 1..8, 128 prompts)

Noisy at this scale; no clean monotonic test-time-compute gain (honest
disclosure: the paper's depth-scaling claim does not clearly reproduce on
grounding accuracy here). `full` peaks at 4 loops (total 0.320, strict 0.023);
`naive` and `single` *degrade* with more loops; `gated`'s total-match climbs
with depth (0.023 at 1 loop -> 0.117 at 8) but never approaches `full`'s peak,
and its strict accuracy stays 0.000 throughout.

![Depth sweep](figures/fig2_depth_sweep.png)

### Representational probes

Position-probe R^2 of the loop state rises monotonically with loop count for
every shared-weight variant except `gated` (single 0.23->0.87, naive
0.18->0.70, full 0.09->0.47, deepsup 0.16->0.34): repeated application of the
shared block progressively encodes more spatial information, reproducing the
paper's observation that looped depth builds up the prediction. The attention
write-ratio figure shows the SMA variants write less per loop (full ~0.12,
gated ~0.005, i.e. the gate closes almost completely), consistent with their
mechanism.

![Probe R2 vs loop depth](figures/fig3_probe_r2.png)
![Attention write ratio](figures/fig4_write_ratio.png)

### What transfers from the paper, and what does not

- **Naive looping alone does not help** (paper claim 1): `naive` has the worst
  val loss of all six variants (0.1808) and its total-match (0.099) is below
  even `single` (0.141); its sweep accuracy *drops* with more inference loops.
  (The worst final total-match overall is `gated` at 0.057 - a different
  failure mode, see below.) Reproduced.
- **Deep supervision is the key ingredient** (paper claim 2): at identical
  shared weights and parameter count, naive 0.099 -> deepsup 0.203 -> full
  (DS+XSA) 0.297 total-match. Reproduced.
- **XSA helps; the gated variant does not at this scale**: `full` has the best
  total-match, but `gated` is the weakest overall and its gate collapses to
  near-zero writes. Disclosed as a mini-scale failure of one SMA variant, and
  explicitly *not* as evidence that XSA is universally better than gating:
  one seed, one 11M model, one tiny dataset and a 4K-step budget cannot
  support that (the external review made the same point).
- **Shared looping vs simply adding depth**: `deeper` (independent copies, 1.8x
  params) wins strict/group; `full` beats it on total-match with half the
  parameters. The paper's stronger claim (shared looping + DS beats added depth
  at equal compute) is only partially supported at our scale.
- **Test-time depth scaling**: not clearly reproduced (sweep is noisy, strict
  accuracies are 0-2%).

### Sample inspection (visual acceptance, done by eye on all 6 contact sheets)

All six variants generate the learned scene statistics: the four-color palette
on a light background, small colored blobs, cluster-like layouts. The old
gray-noise failure mode is gone. Grounding is coarse: blob counts/shapes often
do not match the prompt (consistent with the low strict scores above), and a
checkerboard/dither residual noise is visible in every variant (a known
weakness of the low-timestep velocity prediction at 64x64). `gated`'s blobs
look visually the crispest while scoring worst on grounding (crisp != correct),
and `full` leaves some cells nearly empty. Committed sample sheets:

![deeper contact sheet](figures/sample_deeper_contact_sheet.jpg)
![full contact sheet](figures/sample_full_contact_sheet.jpg)

### Known weaknesses (disclosed)

- Absolute grounding accuracies are low (strict <= 0.036): 11.2M params, 4K
  steps, batch 64, 18-word vocabulary with learned embeddings, 64x64 images,
  versus the paper's 260M params / 500K steps / batch 1024 / T5-XXL.
- Checkerboard residual noise in samples (low-t velocity prediction).
- The gated SMA variant underperforms and its gate collapses at this scale.
- The depth sweep does not show clean test-time-compute gains at this scale.

## Running

```bash
# unit tests (40 tests; 37 run on CPU, 3 skip without scipy)
python tests/test_data.py && python tests/test_diffusion.py && python tests/test_model.py

# full pipeline: train 6 variants -> sample 192 prompts + auto eval ->
# depth sweep loops 1..8 -> probes -> figures + summary_all.json
GPUS="0 1" bash scripts/run_experiments.sh     # or GPUS="1" for a single GPU
# env overrides: PY, RESULTS, STEPS, BATCH, SKIP_TESTS/SKIP_TRAIN/SKIP_SAMPLE/SKIP_SWEEP/SKIP_PROBE
```

Outputs land in `results/` (gitignored): per-variant checkpoints +
`log.jsonl`, sampled grids, `metrics.json` (strict / group / total-match
accuracy of count-color-shape grounding), sweep curves, probe JSONs, and
five figures + `summary_all.json`. A committed copy of everything except the
checkpoints (~1.6 GB) lives in `evidence/`.

## Reproduction log

- Hardware: RTX 4090 (single GPU via `CUDA_VISIBLE_DEVICES`), torch 2.15.0+cu132.
- Full pipeline (tests -> 6-variant training -> sampling/eval -> depth sweep ->
  probes -> figures) ran to completion on 2026-12-07 (`PIPELINE_EXIT=0`).
- All experiments actually executed on that machine; raw logs and JSONs kept
  under `results/` on the workstation; the committed copy is `evidence/`
  (everything but checkpoints), mirrored for viewing under `figures/`, with
  `diagnostics/` holding the rank-wall evidence.
- 2026-12-07, fix round (external review, `docs/review_archive.md`): XSA
  moved to per-head space (bit-equal to the official formula), padding mask
  threaded through every stage including post-loop decode, validation `(t,
  eps)` pinned by `VAL_GEN_SEED`, gate-on-normed-input and PatchEmbed
  cross-checked against official code; test suite 31 -> 40; figures
  regenerated from the committed results tree. All measurement tables above
  still describe the pre-fix run; see the disclosure in Results.