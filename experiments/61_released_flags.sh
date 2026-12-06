#!/bin/bash
# v19: per-set flags for the RELEASED d=7 GNN (for released + Guard3 in the payoff table). Waits for the running 49 job.
cd "$(dirname "$0")/.."
while kill -0 258023 2>/dev/null; do sleep 60; done
.venv/bin/python -W ignore experiments/49_strat_flags.py --stage model --tag released --model "$1" >> logs/49_model_released.log 2>&1
echo FINISHED >> logs/49_model_released.log
