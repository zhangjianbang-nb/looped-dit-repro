#!/usr/bin/env bash
# Full experiment pipeline for the Looped-DiT mini repro. Run on the RTX4090 box.
#
#   bash scripts/run_experiments.sh
#
# Env overrides: PY (python), RESULTS, STEPS, BATCH, GPUS (space-separated),
# SKIP_TESTS=1, SKIP_TRAIN=1, SKIP_SAMPLE=1, SKIP_SWEEP=1, SKIP_PROBE=1.
#
# Phases:
#   0 unit tests
#   1 train 6 variants (paired across GPUs)
#   2 sample 192 prompts per variant + auto count/color/shape eval
#   3 inference depth sweep (loops 1..8) for shared-weight variants
#   4 position probe + attention write ratio
#   5 figures + summary_all.json
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${PY:-$HOME/vae-train/venv/bin/python}"
RESULTS="${RESULTS:-results}"
STEPS="${STEPS:-4000}"
BATCH="${BATCH:-64}"
GPUS="${GPUS:-0 1}"
read -ra GPU_ARR <<< "$GPUS"
NGPU=${#GPU_ARR[@]}

mkdir -p "$RESULTS"/logs "$RESULTS"/samples "$RESULTS"/sweep "$RESULTS"/probe "$RESULTS"/figures

die() { echo "[FATAL] $*" >&2; exit 1; }

# ---- background job control (round-robin GPUs, failures abort) ----
declare -a PIDS=()
LAUNCH_I=0
cleanup() { # kill any still-running background jobs so a failure never leaves orphans on the GPUs
  local pid
  for pid in "${PIDS[@]:-}"; do
    [ -n "$pid" ] || continue
    kill "$pid" 2>/dev/null
  done
}
trap cleanup EXIT
wait_pids() {
  local pid
  for pid in "${PIDS[@]:-}"; do
    [ -n "$pid" ] || continue
    wait "$pid" || die "background job $pid failed (see $RESULTS/logs)"
  done
  PIDS=()
}
launch() { # cmd ...
  local g=${GPU_ARR[$((LAUNCH_I % NGPU))]}
  CUDA_VISIBLE_DEVICES="$g" "$@" &
  PIDS+=($!)
  LAUNCH_I=$((LAUNCH_I + 1))
  if (( LAUNCH_I % NGPU == 0 )); then wait_pids; fi
}

echo "== preflight =="
"$PY" -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.device_count())" \
  || die "torch import failed"
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader || true
free -g | head -2

run_tests() {
  echo "== phase 0: unit tests =="
  if "$PY" -m pytest tests/ -q; then
    :
  else
    echo "(pytest unavailable or failing, falling back to plain runners)"
    for f in tests/test_*.py; do "$PY" "$f" || die "test $f failed"; done
  fi
}

phase_train() {
  echo "== phase 1: training (steps=$STEPS batch=$BATCH) =="
  LAUNCH_I=0
  local v
  for v in single deeper naive deepsup full gated; do
    launch "$PY" -m looped_dit_repro.train \
      --variant "$v" --steps "$STEPS" --batch-size "$BATCH" \
      --out "$RESULTS/$v" > "$RESULTS/logs/train_$v.log" 2>&1
  done
  wait_pids
  for v in single deeper naive deepsup full gated; do
    [ -f "$RESULTS/$v/ckpt_final.pt" ] || die "missing $RESULTS/$v/ckpt_final.pt"
  done
}

phase_sample() {
  echo "== phase 2: sampling + auto eval (192 prompts, cfg 2.0, 64 steps) =="
  LAUNCH_I=0
  local v
  for v in single deeper naive deepsup full gated; do
    launch "$PY" -m looped_dit_repro.sample \
      --ckpt "$RESULTS/$v/ckpt_final.pt" --out "$RESULTS/samples/$v" \
      --cfg-scale 2.0 --steps 64 --batch-size 32 \
      > "$RESULTS/logs/sample_$v.log" 2>&1
  done
  wait_pids
  for v in single deeper naive deepsup full gated; do
    [ -f "$RESULTS/samples/$v/metrics.json" ] || die "missing $RESULTS/samples/$v/metrics.json"
  done
}

phase_sweep() {
  echo "== phase 3: depth sweep loops 1..8 (shared-weight variants) =="
  LAUNCH_I=0
  local v r
  for v in single naive deepsup full gated; do
    for r in 1 2 3 4 5 6 7 8; do
      launch "$PY" -m looped_dit_repro.sample \
        --ckpt "$RESULTS/$v/ckpt_final.pt" --out "$RESULTS/sweep/${v}_loops${r}" \
        --cfg-scale 2.0 --steps 64 --batch-size 32 --prompts 128 --num-loops "$r" \
        --no-images > "$RESULTS/logs/sweep_${v}_loops${r}.log" 2>&1
    done
  done
  wait_pids
  for v in single naive deepsup full gated; do
    for r in 1 2 3 4 5 6 7 8; do
      [ -f "$RESULTS/sweep/${v}_loops${r}/metrics.json" ] \
        || die "missing sweep ${v}_loops${r}"
    done
  done
}

phase_probe() {
  echo "== phase 4: position probe + write ratio =="
  LAUNCH_I=0
  local v maxl
  for v in single deeper naive deepsup full gated; do
    maxl=8
    [ "$v" = "deeper" ] && maxl=4  # independent weights: cannot exceed trained depth
    echo "[probe] $v (max-loops $maxl)"
    launch "$PY" -m looped_dit_repro.probe \
      --ckpt "$RESULTS/$v/ckpt_final.pt" --out "$RESULTS/probe/$v.json" \
      --max-loops "$maxl" > "$RESULTS/logs/probe_$v.log" 2>&1
  done
  wait_pids
  for v in single deeper naive deepsup full gated; do
    [ -f "$RESULTS/probe/$v.json" ] || die "missing probe $v"
  done
}

phase_figures() {
  echo "== phase 5: figures + summary =="
  "$PY" -m looped_dit_repro.figures --results "$RESULTS" --out "$RESULTS/figures" \
    || die "figures failed"
}

[ "${SKIP_TESTS:-0}" = 1 ] || run_tests
[ "${SKIP_TRAIN:-0}" = 1 ] || phase_train
[ "${SKIP_SAMPLE:-0}" = 1 ] || phase_sample
[ "${SKIP_SWEEP:-0}" = 1 ] || phase_sweep
[ "${SKIP_PROBE:-0}" = 1 ] || phase_probe
phase_figures
echo "== done =="