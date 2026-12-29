#!/bin/bash
# The 36 required common-case runs. Unchanged supplied checker, cache off, nothing else running.
cd "$(dirname "$0")/.." || exit 1
export VAIDH_MODEL="${VAIDH_MODEL:-gemini-3.1-flash-lite}" VAIDH_CACHE=off
R=$PWD; O=$R/results/${1:-official}; [ -e "$O" ] && { echo "$O already exists; move it first"; exit 1; }; mkdir -p "$O"
cd data/VAIDH_Agentic_AI_Data_230/common || exit 1
PY=$R/.venv/bin/python
for s in baseline agent; do
  n=$([ $s = agent ] && echo proposed || echo baseline)
  $PY check.py --output "$O/$n.json" --agent "$PY" "$R/$s.py"
  $PY check.py --only C10 C12 --repeat 3 --output "$O/${n}_repeat3.json" --agent "$PY" "$R/$s.py"
done
