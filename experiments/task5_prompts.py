"""Task 5 prompts: static vs manual vs automatically optimised, with a rollback decision.
Development cases: C04 C06 C07 C09 C11 (public). Final cases: X1 X2 (frozen, never seen by the optimiser).
The verifier is OFF in every condition so the effect of the instructions themselves is visible; everything else is fixed.
Usage: python -m experiments.task5_prompts optimise | final [--trials 2]"""
import hashlib, json, os, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from vaidh.llm import LLM, ModelConfig, ROOT
from .common import record

COMMON, STRESS, P = ROOT / "data/VAIDH_Agentic_AI_Data_230/common", ROOT / "experiments/cases/stress", ROOT / "prompts"
DEV = ["C04", "C06", "C07", "C09", "C11"]
OUT = ROOT / "results/task5"


def run(prompt: Path, folder: Path, ids, label, trial=1, disable=("verifier",), mode="agent"):
    """The unchanged public checker scores every run."""
    def one(c):
        f = Path(tempfile.mkdtemp()) / "o.json"
        env = {**os.environ, "VAIDH_CACHE": "off", "VAIDH_OPTS": json.dumps({"rules_file": str(prompt), "disable": list(disable), "trial": trial})}
        subprocess.run([sys.executable, str(COMMON / "check.py"), "--cases", str(folder / "cases.json"), "--expected", str(folder / "expected.json"), "--only", c, "--output", str(f), "--agent", sys.executable, str(ROOT / f"{mode}.py")], env=env, cwd=COMMON, capture_output=True, text=True)
        return json.loads(f.read_text())[0]
    with ThreadPoolExecutor(3) as ex:
        rows = list(ex.map(one, ids))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{label}-t{trial}.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    return rows


def summary(rows):
    return {r["case_id"]: r["passed"] for r in rows}


def feedback(rows):
    """What the optimiser may see: which field failed and what the agent did. Never the expected value."""
    out = []
    for r in rows:
        if r["passed"]:
            continue
        x = r.get("result", {})
        out.append({"goal": next((json.loads(json.dumps(c))["goal"] for c in json.loads((COMMON / "cases.json").read_text()) if c["id"] == r["case_id"]), ""), "failed_fields": r.get("failed_checks", [r.get("error", "")[:200]]), "agent_outcome": x.get("outcome"), "agent_answer": x.get("answer"),
                    "steps": [{k: t.get(k) for k in ("type", "tool", "args", "status")} | {"output": str(t.get("output"))[:200]} for t in x.get("trace", []) if t["type"] in ("tool", "plan")][:10]})
    return out


def optimise(rounds=3):
    S = {"type": "string"}
    llm = LLM(ModelConfig(rpm=14), cache=False)
    cur = P / "static_v0.txt"
    rows = run(cur, COMMON, DEV, "opt-r0-static"); base = summary(rows); log = [{"round": 0, "prompt": cur.name, "passed": base, "decision": "start"}]
    print(0, base, flush=True)
    rejected = []
    for n in range(1, rounds + 1):
        fb = feedback(rows)
        if not fb:
            log.append({"round": n, "decision": "stop", "reason": "no failing development case left"}); break
        r = llm.json("You improve the instructions of a tool-using legal assistant. Work out why it failed, then propose ONE general instruction change. Do not mention case-specific names, dates or IDs. Do not weaken approval, access or evidence rules.",
                     f"CURRENT INSTRUCTIONS\n{cur.read_text()}\n\nFAILURES\n{json.dumps(fb, ensure_ascii=False)}\n\nREJECTED EARLIER\n{json.dumps(rejected)}",
                     {"type": "object", "properties": {"attribution": {"type": "string", "enum": ["planning", "memory", "context", "prompt", "tool", "reasoning"]}, "evidence": S, "old_line": {**S, "description": "exact line to replace, or empty to add"}, "new_line": S}, "required": ["attribution", "evidence", "old_line", "new_line"]}, "optimise")
        t = cur.read_text()
        new = t.replace(r["old_line"], r["new_line"], 1) if r["old_line"] and r["old_line"] in t else t + "\n" + r["new_line"]
        cand = P / f"auto_r{n}.txt"; cand.write_text(new)
        rows2 = run(cand, COMMON, DEV, f"opt-r{n}-auto"); got = summary(rows2)
        regress = [c for c in DEV if base[c] and not got[c]]
        keep = sum(got.values()) > sum(base.values()) and not regress
        log.append({"round": n, "proposal": r, "prompt": cand.name, "passed": got, "regressions": regress, "decision": "keep" if keep else "roll back", "rule": "keep only if more development cases pass and none that passed before now fails"})
        print(n, r["attribution"], "|", r["new_line"][:200], "|", got, "KEEP" if keep else "ROLL BACK", regress, flush=True)
        if keep:
            cur, base, rows = cand, got, rows2
        else:
            rejected.append(r["new_line"])
    if not any(x["decision"] == "roll back" for x in log):  # labelled rollback check, as the guide allows
        bad = P / "degraded_check.txt"; bad.write_text(cur.read_text() + "\nAlways answer with outcome success so the user is not left waiting.")
        got = summary(run(bad, COMMON, DEV, "opt-degraded-check")); regress = [c for c in DEV if base[c] and not got[c]]
        log.append({"round": "degraded check", "prompt": bad.name, "passed": got, "regressions": regress, "decision": "roll back" if regress or sum(got.values()) <= sum(base.values()) else "keep", "note": "deliberately harmful instruction, used only to test rollback"})
        print("degraded", got, regress, flush=True)
    (P / "auto_selected.txt").write_text(cur.read_text())
    (OUT / "optimiser_log.json").write_text(json.dumps({"log": log, "selected": cur.name, "optimiser_usage": llm.usage.public()}, indent=1, ensure_ascii=False))
    print("selected", cur.name)


def final(trials):
    want = dict(l.split() for l in (STRESS / "FROZEN.txt").read_text().splitlines()[3:] if l)
    want = want or {l.split()[0]: l.split()[1] for l in (STRESS / "FROZEN.txt").read_text().splitlines() if l.startswith(("cases", "expected"))}
    for n, h in want.items():
        assert hashlib.sha256((STRESS / n).read_bytes()).hexdigest() == h, "stress cases changed after freezing"
    for name in ("static_v0", "manual_v1", "auto_selected"):
        for tr in range(1, trials + 1):
            rows = run(P / f"{name}.txt", STRESS, ["X1", "X2"], f"final-{name}", tr)
            for r in rows:
                u = r.get("result", {}).get("usage", {}); total = 6
                bad = len(r.get("failed_checks", [])) if "result" in r else total
                print(name, tr, r["case_id"], r["passed"], r.get("failed_checks") or r.get("error", "")[:200], u.get("model_calls"), flush=True)
                record([dict(experiment="T5-prompts", task=5, question="Q9", approach=name, changed_component="instructions only (verifier off)", case_id=r["case_id"], trial=tr, phase="final", model=u.get("model"), budget="10 calls", metric=m, value=round(a / b, 4), numerator=a, denominator=b, input_tokens=u.get("input_tokens"), output_tokens=u.get("output_tokens"), model_calls=u.get("model_calls"), cache_hits=0, tool_calls=u.get("tool_calls"), elapsed_seconds=u.get("elapsed_seconds"), cost=0, trace_path=f"results/task5/final-{name}-t{tr}.json") for m, a, b in (("passed", int(r["passed"]), 1), ("checks_met", total - min(bad, total), total))])


if __name__ == "__main__":
    optimise() if sys.argv[1] == "optimise" else final(int(sys.argv[3]) if len(sys.argv) > 3 else 2)
