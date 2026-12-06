#!/bin/bash
# Phase 4: per-network stratified flags (49 --stage model) after the common stage; plain d=7 when their 44 runs exist.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
until grep -q DONE logs/49_common.log; do sleep 60; done
m() { [ -f results/strat_flags/$1.npz ] && $PY -c "import numpy as np,sys;sys.exit(0 if 'checked' in np.load('results/strat_flags/$1.npz') else 1)" && return; $PY -W ignore experiments/49_strat_flags.py --stage model --tag $1 --model $2 >> logs/49_model_$1.log 2>&1; }
for s in 0 1 2; do m s$s results/certtrain/d7_certified_s$s/model_final.pt; done
for s in 0 1; do m trip_s$s results/triptrain/d7_s$s/model_final.pt; done
for s in 0 1 2; do
  until [ -f results/stratified_d7_cert_plain_s$s.json ]; do sleep 120; done
  m plain_s$s results/certtrain/d7_plain_s$s/model_final.pt
done
echo ALLDONE >> logs/56_flags_chain.log
