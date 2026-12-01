#!/usr/bin/env bash
# The three arms of PLAN.md, one after another, on the batched GPU engine.
# Run from the repository root:  bash experiments/degree_floor/run_all.sh
# The floor's protected pruning was the library default when the first arms ran
# and is off by default since; every floor arm states it explicitly. Likewise
# the out-degree cap: none when these arms ran, 50 by default since.
set -e
PY=${PY:-python}
OUT=experiments/degree_floor/runs
COMMON="--engine gpu --batch 32 --task rowcount --N 150 --lr 0.005 --trials 600 --plan LEARN:32"
for arm in ${ARMS:-grown-floor grown-legacy fixed grown-floor-cap floor-cap-notopup floor-cap-noprotect floor-cap-neither floor-noprotect}; do
  case $arm in
    grown-floor)  FLAGS="--grow --degree-mode floor --max-out-degree none --floor-prune-protect" ;;
    grown-legacy) FLAGS="--grow --degree-mode legacy_cap" ;;
    fixed)        FLAGS="" ;;
    grown-floor-cap) FLAGS="--grow --degree-mode floor --max-out-degree 50 --floor-prune-protect" ;;
    floor-cap-notopup)   FLAGS="--grow --degree-mode floor --max-out-degree 50 --no-floor-topups --floor-prune-protect" ;;
    floor-noprotect)     FLAGS="--grow --degree-mode floor --max-out-degree none --no-floor-prune-protect" ;;
    floor-cap-noprotect) FLAGS="--grow --degree-mode floor --max-out-degree 50 --no-floor-prune-protect" ;;
    floor-cap-neither)   FLAGS="--grow --degree-mode floor --max-out-degree 50 --no-floor-topups --no-floor-prune-protect" ;;
  esac
  echo "=== $arm ($(date +%T))"
  $PY experiments/run_pattern_study.py $COMMON $FLAGS --arm $arm --out-dir $OUT/$arm --resume
done
echo "=== done ($(date +%T))"
