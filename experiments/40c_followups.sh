#!/bin/bash
# Phase 3 follow-up chain (after 40_run_all.sh): stratified d=7 sim of certified model s0, triple searches,
# long certified training at d=5, then stratified sims of the other certified d=7 seeds. All resumable.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
until grep -q ALLDONE logs/40_run_all.log; do sleep 60; done
st() { f=results/stratified_d7_cert_$1.json; [ -f "$f" ] && return; [ -f results/certtrain/d7_certified_$1/model_final.pt ] || return; \
  $PY -W ignore experiments/44_stratified_certified.py --model results/certtrain/d7_certified_$1/model_final.pt --tag $1 >> logs/44_stratified_cert_$1.log 2>&1; }
st s0
$PY -W ignore experiments/46_certified_triples_d7.py >> logs/46_certified_triples_d7.log 2>&1
experiments/40b_run_long.sh
st s1
st s2
echo ALLDONE >> logs/40c_followups.log
