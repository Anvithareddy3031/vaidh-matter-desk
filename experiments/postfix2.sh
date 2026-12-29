#!/bin/bash
# Second fixes (list comparison in the memory check; repeated reads no longer block a ready answer), measured on gemini-3.5-flash-lite.
cd "$(dirname "$0")/.." || exit 1
export VAIDH_CACHE=off PYTHONUNBUFFERED=1 VAIDH_MODEL=gemini-3.5-flash-lite
PY=$PWD/.venv/bin/python; R=$PWD
{ echo "Code hashes before the second post-fix runs ($(date '+%Y-%m-%d %H:%M %Z'))"; shasum -a 256 agent.py baseline.py story.py vaidh/*.py experiments/*.py experiments/*.json prompts/*.txt; } > results/FREEZE_3.txt
mkdir -p results/stress_full
( cd experiments/cases/stress && for s in agent baseline; do $PY "$R/data/VAIDH_Agentic_AI_Data_230/common/check.py" --cases cases.json --expected expected.json --output "$R/results/stress_full/$s.json" --agent "$PY" "$R/$s.py"; done ) > logs/stress_full.txt 2>&1
$PY -m experiments.lesson_transfer --phase postfix > logs/t2_lesson_postfix.txt 2>&1
./experiments/official.sh official_postfix2 > logs/official_postfix2.txt 2>&1
