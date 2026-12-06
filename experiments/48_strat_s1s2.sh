#!/bin/bash
# Stratified simulation (44) on pair-certified d=7 seeds 1 and 2, sequential, resumable.
cd "$(dirname "$0")/.."
for s in s1 s2; do
  [ -f results/stratified_d7_cert_$s.json ] || .venv/bin/python -W ignore experiments/44_stratified_certified.py --model results/certtrain/d7_certified_$s/model_final.pt --tag $s >> logs/44_stratified_cert_$s.log 2>&1
done
echo ALLDONE >> logs/48_strat_s1s2.log
