#!/bin/bash
# Phase 4 GPU chain (controls). Sequential, resumable; done jobs skip.
#  - d=5 plain fine-tuning (no hard set), 8 rounds, 5 seeds (same seeds -> same replay data as certified)
#  - d=7 plain fine-tuning, rounds matched to the certified seed (1, 3, 1), + stratified sim (44)
#  - d=5 attack-only training with at least 8 rounds, 5 seeds
cd "$(dirname "$0")/.."
PY=.venv/bin/python
run() { # dir d arm seed extra...
  f=results/certtrain/$1/log.json
  if [ -f "$f" ] && grep -q '"done": true' "$f"; then return; fi
  $PY -W ignore experiments/40_certified_train.py --d $2 --arm $3 --seed $4 "${@:5}" >> logs/40_$1.log 2>&1
}
strat() { # tag model
  [ -f results/stratified_d7_cert_$1.json ] || $PY -W ignore experiments/44_stratified_certified.py --model $2 --tag $1 >> logs/44_stratified_cert_$1.log 2>&1
}
for s in 0 1 2 3 4; do run d5_plain_s$s 5 plain $s --max_rounds 8; done
run d7_plain_s0 7 plain 0 --max_rounds 1
strat plain_s0 results/certtrain/d7_plain_s0/model_final.pt
for s in 0 1 2 3 4; do run d5_attack_min8_s$s 5 attack $s --min_rounds 8; done
run d7_plain_s1 7 plain 1 --max_rounds 3
run d7_plain_s2 7 plain 2 --max_rounds 1
strat plain_s1 results/certtrain/d7_plain_s1/model_final.pt
strat plain_s2 results/certtrain/d7_plain_s2/model_final.pt
echo ALLDONE >> logs/50_phase4_chain.log
