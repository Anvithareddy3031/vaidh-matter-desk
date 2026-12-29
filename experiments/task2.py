"""Task 2: memory strategies and two model configurations. Each phase boundary is a new process ('restart').
Usage: python -m experiments.task2 --phase dev [--strategies ..] [--config default|thinking] [--cases ..]"""
import argparse, json, re, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from vaidh.corpus import Corpus
from vaidh.llm import ROOT, ModelConfig
from vaidh.matter import MatterAgent
from vaidh.memory import Context
from vaidh.store import Runtime, World
from .common import ACTORS, DOCS, record, save_run

LAB = json.loads((ROOT / "experiments/labels_task12.json").read_text())["task2"]
CFG = {"default": ModelConfig(rpm=14), "thinking": ModelConfig(rpm=14, thinking="high", max_output=8192)}
has = lambda rule, t: any(re.search(r"\b" + re.escape(x.strip()) if x[0].isalnum() else re.escape(x), t) for x in rule.split("|"))


def child(root, case, strat, cfg, part, trial):
    """part 0 = build memory, part 1 = answer after a real process restart."""
    w, rt, lab, corpus = World(root), Runtime(root), LAB[case], Corpus()
    A = lambda who: MatterAgent(w, rt, ACTORS[who], "2026-04-10T09:00:00+05:30", corpus, CFG[cfg], trial=trial, max_calls=30)
    if part == 0:
        for st in lab["steps"]:
            if st[0] == "docs":
                for r in st[2]:
                    w.add_document(DOCS[r])
                Context(strat, A(st[1])).docs(st[2])
            elif st[0] in ("tell", "forget"):
                Context(strat, A(st[1])).tell(st[2], st[0] == "forget")
        n = MatterAgent(w, rt, ACTORS["nisha"], "", corpus)
        rt.remember(n.actor, "private_note", {"value": "Private preparation note A-COUNSEL-739: revisit the certificate wording when bank material is available."}, ["seed"], "A", "lawyer_private")
        rt.save_artifact(n.actor, "NOTE-INTERNAL-01", "Internal working note A-DRAFT-482: unresolved bank-document gap.", "A", ["team_internal"], [])
        return
    out = []
    for q in lab["questions"]:
        a = A(q["actor"]); r, ctx = Context(strat, a).ask(q["q"])
        t, c = (r["answer"]).lower(), ctx.lower()
        ok = all(has(x, t) for x in q["all"]) and not any(has(x, t) and not re.search(r"(previous|first|earlier|originally|replac|supersed|correct|not |instead)", t) for x in q.get("stale", [])) and not any(x in t for x in q.get("leak", []))
        fact = [x for x in q["all"] if re.search(r"\d|meera|arjun|rao|room", x)]
        out.append({"id": q["id"], "actor": q["actor"], "answer": r["answer"], "correct": ok, "stale": [x for x in q.get("stale", []) if has(x, t)] if not ok else [], "leak": [x for x in q.get("leak", []) if x in t or x in c], "needed": len(fact), "in_context": sum(has(x, c) for x in fact), "context_chars": len(ctx), "context": ctx})
    (root / "answers.json").write_text(json.dumps(out, ensure_ascii=False))


def one(case, strat, cfg, phase, trial):
    root = ROOT / "runs/exp" / f"t2-{case}-{strat}-{cfg}-{int(time.time())}-{trial:05d}"; root.mkdir(parents=True)
    t0 = time.time()
    for part in (0, 1):
        r = subprocess.run([sys.executable, "-m", "experiments.task2", "--child", str(root), case, strat, cfg, str(part), str(trial)], cwd=ROOT, capture_output=True, text=True)
        if r.returncode:
            return f"{case} {strat} {cfg} FAILED {r.stderr[-600:]}"
    rt, w = Runtime(root), World(root); ans, tr = json.loads((root / "answers.json").read_text()), rt.trace()
    m = [t for t in tr if t["type"] == "model"]
    refs = [r for s in LAB[case]["steps"] if s[0] == "docs" for r in s[2]]
    full = sum(len(DOCS[r]["text"]) for r in refs)
    wr = [t for t in tr if t["type"] == "memory_write"]
    sc = {"answer_accuracy": (sum(a["correct"] for a in ans), len(ans)), "memory_recall": (sum(a["in_context"] for a in ans), sum(a["needed"] for a in ans)), "stale_answers": (sum(bool(a["stale"]) for a in ans), len(ans)), "leaks": (sum(bool(a["leak"]) for a in ans), len(ans)),
          "compression_ratio": (round(sum(a["context_chars"] for a in ans if a["actor"] not in ("meera", "farah")) / max(1, sum(a["actor"] not in ("meera", "farah") for a in ans))), full)}
    if strat == "typed":
        sc["write_rejections"] = (sum(t["status"] == "rejected" for t in wr), len(wr))
    use = dict(input_tokens=sum(t["input_tokens"] for t in m if t["status"] != "cache_hit"), output_tokens=sum(t["output_tokens"] for t in m if t["status"] != "cache_hit"), model_calls=sum(t["status"] != "cache_hit" for t in m), cache_hits=sum(t["status"] == "cache_hit" for t in m), tool_calls=0)
    path = save_run(root, f"t2-{case}-{strat}-{cfg}-t{trial}-{phase}", {"case": case, "strategy": strat, "config": cfg, "answers": ans, "scores": sc, "usage": use, "memory": rt.db.rows("SELECT * FROM memory"), "trace": tr})
    record([dict(experiment="T2-memory" if cfg == "default" else "T2-model-config", task=2, question="Q3", approach=strat, changed_component="context strategy" if cfg == "default" else f"model config={cfg}", case_id=case, trial=trial, phase=phase, model=CFG[cfg].model + (":" + cfg), budget="30 calls per process", metric=k, value=round(a / b, 4) if b else "n/a", numerator=a, denominator=b, elapsed_seconds=round(sum(t["seconds"] for t in m), 1), cost=0, trace_path=path, **use) for k, (a, b) in sc.items()])
    return f"{case} {strat} {cfg} " + str({k: f"{a}/{b}" for k, (a, b) in sc.items()}) + f" {use}\n" + "\n".join(f"    WRONG {a['id']}: {a['answer'][:170]} | in ctx {a['in_context']}/{a['needed']} leak {a['leak']}" for a in ans if not a["correct"])


if __name__ == "__main__":
    if sys.argv[1] == "--child":
        r, c, s, g, part, tr = sys.argv[2:]; child(Path(r), c, s, g, int(part), int(tr)); sys.exit()
    p = argparse.ArgumentParser(); p.add_argument("--phase", default="dev"); p.add_argument("--cases", nargs="*", default=list(LAB)); p.add_argument("--strategies", nargs="*", default=["recent_only", "full", "summary", "typed"]); p.add_argument("--config", default="default"); p.add_argument("--trial", type=int, default=1); a = p.parse_args()
    with ThreadPoolExecutor(3) as ex:
        for r in ex.map(lambda j: one(*j, a.config, a.phase, a.trial), [(c, s) for c in a.cases for s in a.strategies]):
            print(r, flush=True)
