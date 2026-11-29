#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${OUT:-$ROOT/outputs/ecosystem_confirm}"
CONCURRENCY="${CONCURRENCY:-10}"
SEEDS=( ${SEEDS:-5 6 7 8 9 10 11 12 13 14} )
TRAIN_STEPS="${TRAIN_STEPS:-80000}"
TRAIN_WINDOW="${TRAIN_WINDOW:-2000}"
EVAL_STEPS="${EVAL_STEPS:-300}"
COHORT="${COHORT:-100}"
BLOCKS=( ${BLOCKS:-2000 3000} )
if [[ -e "$OUT" && -n "$(find "$OUT" -mindepth 1 -print -quit 2>/dev/null)" ]]; then
  echo "refusing to reuse non-empty output directory: $OUT" >&2
  exit 2
fi
mkdir -p "$OUT/logs"
export OMP_NUM_THREADS=1
export XLA_FLAGS="${XLA_FLAGS:---xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1}"
run_seed() {
  local seed="$1" dir="$OUT/seed_$1"
  mkdir -p "$dir"
  JAX_PLATFORMS=cpu PYTHONPATH="$ROOT/src" "$ROOT/venv/bin/python" "$ROOT/scripts/run_ecosystem.py" run --seed "$seed" --steps "$TRAIN_STEPS" --window "$TRAIN_WINDOW" --out "$OUT" >"$OUT/logs/seed_${seed}_train.log" 2>&1
  for block in "${BLOCKS[@]}"; do
    local ids=()
    for ((i=0; i<8; i++)); do ids+=("$((block+i))"); done
    JAX_PLATFORMS=cpu PYTHONPATH="$ROOT/src" "$ROOT/venv/bin/python" "$ROOT/scripts/run_ecosystem.py" garden --run "$dir" --world-ids "${ids[@]}" --steps "$EVAL_STEPS" --cohort "$COHORT" >"$OUT/logs/seed_${seed}_garden_${block}.log" 2>&1
  done
}
failed=0
for ((base=0; base<${#SEEDS[@]}; base+=CONCURRENCY)); do
  pids=()
  for ((index=base; index<base+CONCURRENCY && index<${#SEEDS[@]}; index++)); do
    seed="${SEEDS[index]}"
    (run_seed "$seed") & pids+=("$!")
  done
  batch_failed=0
  for pid in "${pids[@]}"; do
    if ! wait "$pid"; then
      failed=$((failed+1))
      batch_failed=$((batch_failed+1))
    fi
  done
  if ((batch_failed > 0)); then
    echo "confirmation stopped: $failed seed jobs failed" >&2
    exit 1
  fi
done
JAX_PLATFORMS=cpu PYTHONPATH="$ROOT/src" "$ROOT/venv/bin/python" "$ROOT/scripts/analyze_ecosystem_confirmation.py" --root "$OUT" --out "$OUT/analysis.json" --seeds "${SEEDS[@]}" --blocks "${BLOCKS[@]}"
