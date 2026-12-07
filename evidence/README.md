# evidence/ - raw experiment artifacts

Everything here was produced by `scripts/run_experiments.sh` on the RTX4090 box
(dual RTX 4090, bf16, 4000 steps, batch 64) and copied verbatim into the repo.
No number in this directory was edited or re-derived by hand.

## Contents

| path | what |
|---|---|
| `<variant>/summary.json` | final training summary per variant (params, val loss, seconds) |
| `<variant>/log.jsonl` | per-eval-point training log (step, loss, val loss, lr, ...) |
| `samples/<variant>/metrics.json` | 192-prompt sampling auto-eval (strict / group / total match) |
| `samples/<variant>/captions.jsonl` | the exact prompt list + per-prompt predicted counts |
| `samples/<variant>/contact_sheet.png` | visual sample grid per variant |
| `sweep/<variant>_loops<N>/` | inference-depth sweep, loops 1..8 (128 prompts each) |
| `probe/<variant>.json` | position-probe R^2 per loop + attention write ratio |
| `logs/*.log` | raw stdout/stderr of every train / sample / sweep / probe job |
| `figures/*.png` | the five paper-style figures (regenerated after the fix round) |
| `summary_all.json` | machine-readable rollup of all of the above |

Variants: `single`, `deeper`, `naive`, `deepsup`, `full` (XSA), `gated`.

## Excluded on purpose

* `ckpt_final.pt` / `ckpt_ema.pt` (~1.6 GB total) - checkpoints are not committed.
  They can be regenerated with `scripts/run_experiments.sh` (phase 1), or are
  kept on the experiment box at `~/ai_workspace/looped-dit-repro-20261206/`.
* Generated per-prompt PNG grids under `samples/` other than the contact sheets.

## IMPORTANT: these numbers predate the fix round

An external review (archived verbatim in `docs/review_archive.md`) flagged three
correctness issues in the code that produced these artifacts:

1. XSA was applied in concatenated-hidden space instead of per-head space;
2. the post-loop decode stage did not receive the text padding mask;
3. validation resampled `(t, eps)` instead of using a fixed validation set.

All three are fixed in the current source, with dedicated regression tests
(`tests/test_model.py`). **The artifacts in this directory were produced by the
pre-fix code** and are kept as the historical record of the first measurement
round, clearly labelled as such. Re-running the pipeline on the fixed code is a
separate, authorized step; until then no number here should be quoted as a
property of the current implementation.

In particular the qualitative findings that survive are the ones the review
agreed are mechanism-level: weight-sharing depth behaves like an inference-time
depth dial, deep supervision helps, and the gated variant writes almost nothing
into the loop state (write ratio ~0.005 vs ~0.12 for XSA). The exact accuracies
will move once the pipeline is re-run on the fixed code.