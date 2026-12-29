"""Task 1: single / sequential / parallel / adaptive on a simple request, S01, the E02 change (S02) and an unfamiliar request.
Usage: python -m experiments.task1 --phase dev [--approaches ..] [--cases ..]"""
import argparse, json, re, time
from concurrent.futures import ThreadPoolExecutor
from vaidh.corpus import DATA, Corpus, jsonl
from vaidh.llm import ROOT
from vaidh.matter import MatterAgent
from .common import ACTORS, deliver, record, save_run, workspace

LAB = json.loads((ROOT / "experiments/labels_task12.json").read_text())["task1"]
REQ = {r["request_id"]: r for r in jsonl(DATA / "story/requests.jsonl")}
SEQ = {"simple": ["simple"], "S01+change": ["S01", "S02"], "unfamiliar": ["unfamiliar"]}
corpus = Corpus()


def one(ap, seq, phase, trial):
    root, w, rt = workspace(f"t1-{seq.replace('+', '_')}-{ap}")
    lines, prior = [], set()
    for name in SEQ[seq]:
        lab = LAB[name]; req = REQ[lab["request"]] if isinstance(lab["request"], str) else lab["request"]
        for r in lab["docs"]:
            deliver(w, r)
        first = len(rt.trace()); t0 = time.time()
        ag = MatterAgent(w, rt, ACTORS[req["actor_id"]], "2026-04-07T10:00:00+05:30", corpus, approach=ap, trial=trial)
        out = ag.handle(req); tr = rt.trace()[first:]
        text = (out["answer"] + " " + " ".join(out["unresolved"])).lower()
        miss = [m for m in lab["must"] if not any(x in text for x in m)] + [["must not: " + x] for x in lab["must_not"] if x in text]
        plan = next((t for t in tr if t["type"] == "plan"), None); tasks = plan["tasks"] if plan else []
        # capability use: planned tasks, or for tool loops the equivalent tools actually called
        used = {t["capability"] for t in tasks} | ({"library_research"} if any(t["type"] == "tool" and t["tool"] == "search_library" for t in tr) else set())
        ok = set(lab["capabilities"]["needed"]) | set(lab["capabilities"]["acceptable"])
        errs = list(plan["defects"]) if plan else []
        errs += [f"{t['id']}: {t['capability']} is not useful for this request" for t in tasks if t["capability"] not in ok]
        errs += [f"needed capability {c} not planned" for c in lab["capabilities"]["needed"] if c not in used]
        done = [t for t in tr if t["type"] == "task"]
        keys = [t["input_key"] for t in done if t["status"] == "completed"]
        rep = sum(k in prior for k in keys) + len(keys) - len(set(keys))
        calls = [json.dumps([t["tool"], t["args"]], sort_keys=True) for t in tr if t["type"] == "tool"]
        rep += len(calls) - len(set(calls)); prior |= set(keys)
        spans = [(t["started"], t["ended"]) for t in done if t["status"] == "completed"]
        overlap = any(a[0] < b[1] and b[0] < a[1] for i, a in enumerate(spans) for b in spans[i + 1:])
        u = ag.llm.usage.public(); secs = round(time.time() - t0, 1)
        sc = {"task_success": (int(not miss), 1), "required_points": (sum(any(x in text for x in m) for m in lab["must"]), len(lab["must"])), "capability_precision": (len(used & ok), len(used)), "capability_recall": (len(used & set(lab["capabilities"]["needed"])), len(lab["capabilities"]["needed"])),
              "plan_errors": (len(errs), max(1, len(tasks))), "repeated_work": (rep, max(1, len(keys) + len(calls)))}
        path = save_run(root, f"t1-{name}-{ap}-t{trial}-{phase}", {"case": name, "approach": ap, "output": out, "scores": sc, "missing": miss, "plan_errors": errs, "parallel_overlap": overlap, "task_spans": done, "usage": u, "trace": tr})
        record([dict(experiment="T1-orchestration", task=1, question="Q1,Q2", approach=ap, changed_component="orchestration", case_id=name, trial=trial, phase=phase, model=ag.llm.cfg.model, budget="20 model / 40 tool calls", metric=k, value=round(a / b, 4) if b else "n/a", numerator=a, denominator=b, input_tokens=u["input_tokens"], output_tokens=u["output_tokens"], model_calls=u["model_calls"], cache_hits=u["cache_hits"], tool_calls=ag.box.used, elapsed_seconds=round(secs - u["wait_seconds"], 1), cost=0, trace_path=path) for k, (a, b) in sc.items()])
        lines.append(f"{name} {ap} " + str({k: f"{a}/{b}" for k, (a, b) in sc.items()}) + f" calls {u['model_calls']} cached {u['cache_hits']} tools {ag.box.used} tok {u['input_tokens']} s {secs} (queue wait {round(u['wait_seconds'], 1)}) overlap {overlap} reused {sum(t['status'] == 'reused' for t in done)} miss {miss} err {errs}")
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--phase", default="dev"); p.add_argument("--cases", nargs="*", default=list(SEQ)); p.add_argument("--approaches", nargs="*", default=["single", "sequential", "parallel", "adaptive"]); p.add_argument("--trial", type=int, default=1); a = p.parse_args()
    for c in a.cases:
        for ap in a.approaches:
            try:
                print(one(ap, c, a.phase, a.trial), flush=True)
            except Exception as e:
                print(c, ap, "FAILED", repr(e)[:300], flush=True)
