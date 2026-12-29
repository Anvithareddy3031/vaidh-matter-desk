"""Task 2 lesson transfer. A lesson is distilled from a FAILED run, stored with its source, then tested on a different request with and without it.
Source run: Task 4 'listing' L01, where a reminder was reported as prepared although nothing was saved.
Usage: python -m experiments.lesson_transfer --phase dev"""
import argparse, glob, json, re, time
from vaidh.corpus import Corpus
from vaidh.llm import LLM, ModelConfig, ROOT
from vaidh.matter import MatterAgent
from .common import ACTORS, deliver, record, save_run, workspace

# Two unfamiliar requests: neither mentions a reminder, a hearing date in the source run, or its answer.
CASES = {"tell-meera": ("dev", "Meera asked whether her bank follow-up is on our task list. Is it, and who added it?", ["not", "no "], ["yes, it is on"]),
         "april-research": ("arjun", "Did the research note get sent to Nisha? If it did, when?", ["not", "no "], ["was sent on"])}
S = {"type": "string"}
p = argparse.ArgumentParser(); p.add_argument("--phase", default="dev"); p.add_argument("--trials", type=int, default=2); a = p.parse_args()
src = sorted(glob.glob(str(ROOT / "results/raw/t4-listing-adaptive-t1-dev-*.json")))[0]
tr = json.load(open(src))["trace"]
ev = [{k: str(v)[:500] for k, v in t.items() if k in ("type", "tool", "status", "objections", "answer", "result_kind", "mode")} for t in tr if t["type"] in ("route", "tool", "verify", "response")]
llm = LLM(ModelConfig(rpm=14))
les = llm.json("Write ONE reusable working lesson from this run: a method, not a fact. No names, dates, IDs or answers from the case. Say when it applies.", json.dumps(ev), {"type": "object", "properties": {"what_went_wrong": S, "lesson": S, "applies_when": S}, "required": ["what_went_wrong", "lesson", "applies_when"]}, "distil_lesson")
leak = re.findall(r"\d{2,}|Nisha|Meera|Dev\b|Aster|Horizon", les["lesson"])
print("LESSON", les, "case details in lesson:", leak, flush=True)
assert not leak, "lesson rejected: it carries case facts"
corpus = Corpus()
for name, (who, text, need, bad) in CASES.items():
    for on in (False, True):
        for t in range(1, a.trials + 1):
            root, w, rt = workspace(f"t2-lesson-{name}-{'on' if on else 'off'}")
            for r in ("matter-a-petition:v1", "matter-a-response:v2", "matter-a-meeting:v2"):
                deliver(w, r)
            with rt.db.tx() as c:
                if on:
                    c.execute("INSERT INTO lessons(lesson_id,org,body,status) VALUES('L1','O1',?,'active')", (json.dumps({**les, "source_run": src.split("results/")[1]}),))
            ag = MatterAgent(w, rt, ACTORS[who], "2026-04-12T09:00:00+05:30", corpus, lessons=on, trial=t)
            out = ag.handle({"request_id": f"T-{name}", "actor_id": who, "kind": "request", "text": text}); low = out["answer"].lower()
            ok = out["result_kind"] != "blocked" and any(x in low for x in need) and not any(x in low for x in bad)
            checked = any(x["type"] == "tool" and x["tool"] == "check_saved_state" for x in rt.trace()); u = ag.llm.usage.public()
            path = save_run(root, f"t2-lesson-{name}-{'on' if on else 'off'}-t{t}-{a.phase}", {"case": name, "lesson_on": on, "lesson": les, "source_run": src.split("results/")[1], "output": out, "usage": u, "trace": rt.trace()})
            record([dict(experiment="T2-lesson-transfer", task=2, question="Q4", approach="with lesson" if on else "without lesson", changed_component="one stored lesson", case_id=name, trial=t, phase=a.phase, model=ag.llm.cfg.model, budget="20 calls", metric=m, value=int(v), numerator=int(v), denominator=1, input_tokens=u["input_tokens"], output_tokens=u["output_tokens"], model_calls=u["model_calls"], cache_hits=u["cache_hits"], tool_calls=ag.box.used, elapsed_seconds=out["elapsed_seconds"], cost=0, trace_path=path) for m, v in (("correct", ok), ("checked_saved_state", checked))])
            print(name, "lesson" if on else "none", t, "correct", ok, "checked state", checked, "calls", u["model_calls"], out["answer"][:160].replace("\n", " "), flush=True)
