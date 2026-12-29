#!/bin/bash
# Needs gemini-3.5-flash-lite: the model the prompt optimiser and the Task 3 matrix used.
cd "$(dirname "$0")/.." || exit 1
export VAIDH_CACHE=off PYTHONUNBUFFERED=1 VAIDH_MODEL=gemini-3.5-flash-lite
PY=.venv/bin/python
$PY -m experiments.task5_prompts final --trials 2 > logs/t5_prompts_final.txt 2>&1
$PY -m experiments.task3 --questions R02 --strategies issue_graph --profiles metadata --phase dev4 > logs/t3_last.txt 2>&1
./experiments/postfix.sh
