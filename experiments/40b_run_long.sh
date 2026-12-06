#!/bin/bash
# Certified training at d=5 with at least 8 rounds (16,000 steps): does longer training remove the accuracy cost?
cd "$(dirname "$0")/.."
for s in 0 1 2 3 4; do
  f=results/certtrain/d5_certified_min8_s$s/log.json
  if [ -f "$f" ] && grep -q '"done": true' "$f"; then continue; fi
  .venv/bin/python -W ignore experiments/40_certified_train.py --d 5 --arm certified --seed $s --min_rounds 8 >> logs/40_d5_certified_min8_s$s.log 2>&1
done
echo ALLDONE >> logs/40b_run_long.log
