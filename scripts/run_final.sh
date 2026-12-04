#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
MODE="${1:-}"
OUT=reports/final
mkdir -p "$OUT/logs"
run() {
  echo ">>> $*"
  "$@"
}
case "$MODE" in
  check)
    exec > >(tee "$OUT/logs/check.log") 2>&1
    run python scripts/check_gpu.py
    ;;
  smoke)
    exec > >(tee "$OUT/logs/smoke.log") 2>&1
    run python -m src.embeddings --smoke
    run python -m src.transformer --smoke
    ;;
  t0)
    exec > >(tee "$OUT/logs/t0.log") 2>&1
    run python -m src.embeddings
    run python -m src.frozen_ridge
    ;;
  t1)
    exec > >(tee -a "$OUT/logs/t1.log") 2>&1
    run python -m src.transformer
    ;;
  seeds)
    exec > >(tee -a "$OUT/logs/seeds.log") 2>&1
    run python -m src.transformer --seed-study
    ;;
  t1b)
    exec > >(tee -a "$OUT/logs/t1b.log") 2>&1
    run python -m src.transformer --no-dropout
    ;;
  compare)
    exec > >(tee "$OUT/logs/compare.log") 2>&1
    run python -m src.final_compare
    ;;
  all)
    "$0" t0
    "$0" t1
    "$0" compare
    ;;
  *)
    echo "usage: $0 {check|smoke|t0|t1|seeds|t1b|compare|all}"
    exit 1
    ;;
esac
