"""Rescore saved Task 3 reports: strict, paragraph-level and independently judged coverage. No agent runs here.
Paragraph-level and judged coverage were added AFTER the first strict results (0/6) were seen; all three are always reported.
Usage: python -m experiments.rescore_task3 PHASE [--judge]"""
import glob, json, sys
from vaidh.llm import LLM, ModelConfig, ROOT
from . import score_research as ev
from .common import record

phase, rows = sys.argv[1], []
judge = LLM(ModelConfig("groq", "openai/gpt-oss-120b", rpm=4), cache=True) if "--judge" in sys.argv else None
for f in sorted(glob.glob(str(ROOT / f"results/raw/t3-R0*-{phase}-*.json"))):
    d = json.load(open(f)); sc = ev.score(d["question"], d["report"], d["decisions"])
    if judge:
        try:
            sc["judged_finding_coverage"] = ev.judged(d["question"], d["report"], judge)
        except Exception as e:
            print("judge failed", type(e).__name__, e)
    print(d["question"], d["profile"], d["strategy"], {k: f"{a}/{b}" for k, (a, b) in sc.items()}, flush=True)
    for k in ("paragraph_coverage", "judged_finding_coverage"):
        if k in sc:
            n, m = sc[k]
            rows.append(dict(experiment="T3-rescore", task=3, question="Q5,Q6", approach=d["strategy"], changed_component=f"strategy;profile={d['profile']}", case_id=d["question"], trial=1, phase=phase, model="groq/openai/gpt-oss-120b" if "judged" in k else "deterministic", metric=k, value=round(n / m, 4), numerator=n, denominator=m, trace_path=f.split("vaidh-agent/")[1]))
record(rows)
