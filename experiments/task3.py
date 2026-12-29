"""Task 3 comparison. Usage: python -m experiments.task3 [--strategies ..] [--questions R01 R02] [--profiles plain] [--phase dev]"""
import argparse
from vaidh.corpus import DATA, Corpus, jsonl
from vaidh.llm import LLM, ModelConfig
from vaidh.research import Investigator
from .common import ACTORS, deliver, record, save_run, workspace

p = argparse.ArgumentParser()
p.add_argument("--strategies", nargs="*", default=["single_pass", "iterative", "adversarial", "issue_graph"])
p.add_argument("--questions", nargs="*", default=["R01", "R02"]); p.add_argument("--profiles", nargs="*", default=["plain"])
p.add_argument("--phase", default="dev"); p.add_argument("--trial", type=int, default=1); p.add_argument("--unavailable", nargs="*", default=[])
a = p.parse_args()
QUESTIONS = {q["question_id"]: q for q in jsonl(DATA / "research/questions.jsonl")}
corpus, LIMIT = Corpus(a.unavailable), 14

for qid in a.questions:
    q = QUESTIONS[qid]
    for prof in a.profiles:
        for st in a.strategies:
            root, w, rt = workspace(f"t3-{qid}-{st}-{prof}")
            for ref in q["context_versions"]:
                deliver(w, ref)
            llm = LLM(ModelConfig(rpm=14), LIMIT, log=rt.log, trial=a.trial)
            inv = Investigator(w, rt, ACTORS[q["actor_id"]], llm, corpus, q["context_versions"], prof)
            rep = inv.investigate(st, q["question"], q.get("offered_passage"))
            use, tools = llm.usage.public(), inv.box.used  # cost of the investigation, before the scoring probe
            from . import score_research as ev  # imported only after the agent has finished
            dec = inv.judge_claims(st, ev.claims_for(qid), rep["evidence"])
            sc = ev.score(qid, rep, dec)
            path = save_run(root, f"t3-{qid}-{st}-{prof}-t{a.trial}-{a.phase}", {"question": qid, "strategy": st, "profile": prof, "report": rep, "decisions": dec, "scores": sc, "usage": use, "trace": rt.trace()})
            net = round(rep["elapsed_seconds"] - use["wait_seconds"], 2)
            base = dict(experiment="T3-investigation", task=3, question="Q5,Q6", approach=st, changed_component=f"strategy;profile={prof}", case_id=qid, trial=a.trial, phase=a.phase, model=llm.cfg.model, budget=f"{LIMIT} calls",
                        input_tokens=use["input_tokens"], output_tokens=use["output_tokens"], model_calls=use["model_calls"], cache_hits=use["cache_hits"], tool_calls=tools, elapsed_seconds=net, cost=0, trace_path=path)
            record([{**base, "metric": k, "value": round(n / d, 4) if d else "n/a", "numerator": n, "denominator": d} for k, (n, d) in sc.items()])
            print(qid, prof, st, {k: f"{n}/{d}" for k, (n, d) in sc.items()}, "calls", use["model_calls"], "cached", use["cache_hits"], "tools", tools, "tok", use["input_tokens"], use["output_tokens"], "s", net, rep["uncertainty"][:80] if not rep["claims"] else "", flush=True)
