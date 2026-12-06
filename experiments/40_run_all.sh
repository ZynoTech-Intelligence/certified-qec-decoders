#!/bin/bash
# Runs all phase-3 certified-training jobs in sequence; each job resumes from its checkpoint; done jobs skip.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
run() { # d arm seed extra...
  f=results/certtrain/d$1_$2_s$3/log.json
  if [ -f "$f" ] && grep -q '"done": true' "$f"; then return; fi
  $PY -W ignore experiments/40_certified_train.py --d $1 --arm $2 --seed $3 "${@:4}" >> logs/40_d$1_$2_s$3.log 2>&1
}
for s in 0 1 2 3 4; do run 5 certified $s; run 5 attack $s; done
for s in 0 1 2; do run 7 certified $s --max_rounds 8; done
echo ALLDONE >> logs/40_run_all.log
