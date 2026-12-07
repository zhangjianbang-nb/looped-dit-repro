# Diagnostics: the patch-embedding rank wall

This folder documents the one non-trivial debugging episode of this
reproduction, kept as reproducible evidence. All runs below executed on the
RTX 4090 workstation (torch 2.15.0+cu132, bf16 autocast unless noted); raw
logs are in `logs/`, and the broken-config training summaries are in
`oldconfig_training/`.

## The symptom

With the first mini config (patch 16, conv bottleneck 64, hidden 256), all
six variants trained to a validation-loss plateau of **3.695-3.697**
(`oldconfig_training/*_summary.json`) and Euler sampling produced gray noise,
even though the same models memorized nothing and the optimizer was healthy.

## The hypothesis: a rank ceiling in the input pathway

The patch embedding is `conv(3 -> bottleneck, patch x patch)` followed by
`conv(bottleneck -> hidden, 1)`. Any input-dependent map therefore has
per-token output rank at most

```
k = min(bottleneck, hidden, 3 * patch^2)
```

With patch 16 (768-d patches), bottleneck 64, hidden 256: **k = 64, i.e.
1/12 of the input dimension**. For an isotropic target, the best rank-k
approximation leaves

```
MSE      = Var(target) * (1 - k/D)
pred_std = std(target) * sqrt(k/D)
corr     = -sqrt(k/D)          (sign depends on the target's slope)
```

## The probes (trivial linear target, zero irreducible error)

Target `v = -1.08 * x_t + 0.8` with `x_t ~ 1.8 * N(0, I)`
(Var = 3.78, std = 1.944), trained for 4000 steps (8000 for probe A) on a
fixed batch. Scripts: `diag3_linear_probe.py`, `diag3b_probe_sweep.py`,
`diag3c_rank_confirm.py`.

| Probe | Config | Logs | Observed MSE / corr / pred_std | Rank theory |
|---|---|---|---|---|
| diag3 | patch 16, bn 64, bf16, lr 4e-4 | (terminal, superseded by probe A) | 3.458 / -0.2877 / 0.559 | 3.465 / -0.2887 / 0.561 |
| A | patch 16, bn 64, **fp32, lr 2e-3, clip 1.0, 8000 steps** | `logs/probeA.log` | 3.484 / -0.2872 / 0.564 | 3.465 / -0.2887 / 0.561 |
| C | patch 16, **bn 256**, bf16 | `logs/probeC.log` | 2.567 / -0.5649 / 1.093 | 2.520 / -0.5774 / 1.122 (k=256) |
| B | **patch 8**, bn 256, bf16 | `logs/probeB.log` | **0.006 / -0.9992 / 1.936** | 0.000 / -1.0 / 1.944 (k=192=D) |

Probe A rules out optimization: 5x lr, 10x clip, fp32, 2x steps change
nothing, and the grad-norm settles at 0.039 (converged, not stuck). Probes C
and B confirm the ceiling moves exactly where the formula says: raising the
bottleneck to 256 lifts patch-16 to the k=256 theory point, and patch 8
(192-d patches, fully capturable) learns the target essentially exactly.

The real-training plateau also matches: (1 - 64/768) * Var(v) with
Var(v) ~ NOISE_SCALE^2 = 4 gives ~3.67 vs. the observed 3.695-3.697 (the
Var(v) = 4 estimate ignores the x-part of the target and the t-distribution,
so this is an order-of-magnitude check, not an exact identity). The models
were not underfitting; they were sitting at the information-theoretic optimum
of a rank-64 input pathway.

## Ruled out along the way

- **Timestep information**: an optional sinusoidal t-conditioning was added
  and tested (`model.py: use_t_conditioning`, off by default). Overfit runs
  with and without it were identical (`logs/diag2_single.log`,
  `logs/diag2_single_t1.log`), confirming t was never the issue. The flag is
  kept as a disclosed optional extension only.
- **Optimization**: probe A above; also lr/warmup/clip sweeps changed nothing.

## The fix

`ModelConfig` defaults are now **patch_size 8, bottleneck 256** (= hidden, so
the per-patch pathway is full rank: 3*8^2 = 192 <= 256). Token count goes
16 -> 64; parameter count is essentially unchanged (11.18M vs 11.28M).
Overfit verification with the fix (`logs/overfit_fixed.log`,
`diag2_overfit.py single 4000 0`): train loss 4.79 -> **0.034**,
sample-vs-target MAD **0.237** (gray noise was ~0.5+), and the sampled
scenes visually reproduce the memorized targets (colors, shapes, positions).

## Relation to the paper

The paper's own config (Table 6) uses patch-embedding bottleneck **128** at
512x512 with patch 16 or 32, i.e. rank fractions 128/768 = 1/6 (B/16) and
128/3072 = 1/24 (B/32) - the same class of constraint, even tighter. At 260M
parameters, 500K steps and batch 1024 it evidently does not prevent useful
generation on their benchmarks; at our 11M / 4K-step / batch-64 mini scale
with NOISE_SCALE 2.0 (Var(eps) = 4 >> Var(x) ~ 0.77, so the target is almost
pure isotropic noise) it was fatal. We therefore treat patch 8 / bottleneck
256 as a **disclosed mini-scale deviation motivated by measurement**, not as
a correction to the paper's design.