#!/bin/bash
# Phase 4 NVIDIA chain: certified training of Fast (3 seeds), plain control (rounds matched to certified s0), Accurate (1 seed).
cd "$(dirname "$0")/.."
PY=.venv/bin/python
while pgrep -f "tag _pilot" > /dev/null; do sleep 30; done
run() { f=results/nvtrain/$1/log.json; [ -f $f ] && grep -q '"done": true' $f && return; $PY -W ignore experiments/52_nvidia_certtrain.py "${@:2}" >> logs/52_$1.log 2>&1; }
run fast_certified_s0 --model fast --arm certified --seed 0
R=$($PY -c "import json;print(json.load(open('results/nvtrain/fast_certified_s0/log.json'))['rounds_trained'])")
run fast_plain_s0 --model fast --arm plain --seed 0 --max_rounds $R
run fast_certified_s1 --model fast --arm certified --seed 1
run accurate_certified_s0 --model accurate --arm certified --seed 0
run fast_certified_s2 --model fast --arm certified --seed 2
echo ALLDONE >> logs/54_nv_chain.log
