#!/bin/bash
# Phase 3 chain after the coordinator's triple-stage request. Resumable; done steps are skipped.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
until grep -q DONE logs/44_stratified_cert_s0.log; do sleep 30; done
for s in 0 1; do
  grep -q '"done": true' results/triptrain/d7_s$s/log.json 2>/dev/null || $PY -W ignore experiments/47_triple_train_d7.py --seed $s >> logs/47_triple_train_s$s.log 2>&1
done
for s in 0 1; do
  [ -f results/stratified_d7_cert_trip_s$s.json ] || $PY -W ignore experiments/44_stratified_certified.py --model results/triptrain/d7_s$s/model_final.pt --tag trip_s$s >> logs/44_stratified_cert_trip_s$s.log 2>&1
done
$PY -W ignore experiments/46_certified_triples_d7.py >> logs/46_certified_triples_d7.log 2>&1
experiments/40b_run_long.sh
for s in s1 s2; do
  [ -f results/stratified_d7_cert_$s.json ] || $PY -W ignore experiments/44_stratified_certified.py --model results/certtrain/d7_certified_$s/model_final.pt --tag $s >> logs/44_stratified_cert_$s.log 2>&1
done
echo ALLDONE >> logs/47_chain.log
