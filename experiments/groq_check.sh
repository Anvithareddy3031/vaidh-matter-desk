#!/bin/bash
# Second-model check: the 12 common cases on Groq, one matched pair per case, first attempt kept. Cache off.
# Finished cases are never rerun, so the script can be started again after a quota stop.
# Slower pacing (free tier: 8,000 tokens a minute, 100 requests a day) needs a longer checker timeout than the default 180 s.
cd "$(dirname "$0")/.." || exit 1
export VAIDH_PROVIDER=groq VAIDH_MODEL=openai/gpt-oss-120b VAIDH_RPM=3 VAIDH_CACHE=off
R=$PWD; O=$R/results/${1:-groq_check}; mkdir -p "$O"
shasum -a 256 vaidh/*.py agent.py baseline.py prompts/* > "$O/code_hashes_at_run.txt" 2>/dev/null
cd data/VAIDH_Agentic_AI_Data_230/common || exit 1
PY=$R/.venv/bin/python
for i in 01 02 03 04 05 06 07 08 09 10 11 12; do
  for s in agent baseline; do
    n=$([ $s = agent ] && echo proposed || echo baseline)
    [ -e "$O/$n-C$i.json" ] && continue
    $PY check.py --timeout 900 --only C$i --output "$O/$n-C$i.json" --agent "$PY" "$R/$s.py"
    if grep -qi "daily quota" "$O/$n-C$i.json"; then mkdir -p "$O/invalid_quota"; mv "$O/$n-C$i.json" "$O/invalid_quota/$n-C$i-$(date +%s).json"; echo "QUOTA at $n C$i"; exit 2; fi
  done
done
