#!/usr/bin/env bash
# The three arms of PLAN.md, one after another, on the batched GPU engine.
# Run from the repository root:  bash experiments/degree_floor/run_all.sh
set -e
PY=${PY:-python}
OUT=experiments/degree_floor/runs
COMMON="--engine gpu --batch 32 --task rowcount --N 150 --lr 0.005 --trials 600 --plan LEARN:32"
for arm in ${ARMS:-grown-floor grown-legacy fixed grown-floor-cap}; do
  case $arm in
    grown-floor)  FLAGS="--grow --degree-mode floor" ;;
    grown-legacy) FLAGS="--grow --degree-mode legacy_cap" ;;
    fixed)        FLAGS="" ;;
    grown-floor-cap) FLAGS="--grow --degree-mode floor --max-out-degree 50" ;;
  esac
  echo "=== $arm ($(date +%T))"
  $PY experiments/run_pattern_study.py $COMMON $FLAGS --arm $arm --out-dir $OUT/$arm --resume
done
echo "=== done ($(date +%T))"
