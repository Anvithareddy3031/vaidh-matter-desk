#!/bin/bash
# Post-fix reruns and the remaining comparisons on gemini-3.1-flash-lite, one after another, cache off.
cd "$(dirname "$0")/.." || exit 1
export VAIDH_CACHE=off PYTHONUNBUFFERED=1 VAIDH_MODEL=gemini-3.1-flash-lite
PY=.venv/bin/python
{ echo "Code hashes before the post-fix and remaining runs ($(date '+%Y-%m-%d %H:%M %Z'))"; shasum -a 256 agent.py baseline.py story.py vaidh/*.py experiments/*.py experiments/*.json prompts/*.txt; } > results/FREEZE_2.txt
$PY -m experiments.task1 --phase postfix --cases unfamiliar > logs/t1_postfix.txt 2>&1
$PY -m experiments.task2 --phase final > logs/t2_final.txt 2>&1
$PY -m experiments.task2 --phase final --config thinking --strategies typed > logs/t2_thinking.txt 2>&1
$PY -m experiments.task4 --phase postfix --cases listing > logs/t4_postfix_listing.txt 2>&1
$PY -m experiments.ablation_budget ablation --phase final > logs/t5_ablation.txt 2>&1
$PY -m experiments.ablation_budget budget --phase final > logs/t5_budget.txt 2>&1
$PY -m experiments.lesson_transfer --phase final > logs/t2_lesson.txt 2>&1
./experiments/official.sh official_postfix > logs/official_postfix.txt 2>&1
$PY -m experiments.task4 --phase postfix --cases story --workflows adaptive > logs/t4_postfix_story.txt 2>&1
