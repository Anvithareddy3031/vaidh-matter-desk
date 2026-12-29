"""Component ablation (verifier off) and separate reduced-budget test, both scored by the unchanged public checker.
Usage: python -m experiments.ablation_budget ablation|budget [--phase dev]"""
import json, sys, tempfile
from pathlib import Path
from vaidh.llm import ROOT
from .common import record
from .task5_prompts import COMMON, P, run

phase = sys.argv[3] if len(sys.argv) > 3 else "dev"


def note(exp, name, comp, rows, budget, path):
    for r in rows:
        u = r.get("result", {}).get("usage", {})
        print(exp, name, r["case_id"], "PASS" if r["passed"] else "FAIL", r.get("failed_checks") or r.get("error", "")[:120], "calls", u.get("model_calls"), "tokens", u.get("input_tokens"), "s", u.get("elapsed_seconds"), flush=True)
        record([dict(experiment=exp, task=5, question="Q10", approach=name, changed_component=comp, case_id=r["case_id"], trial=1, phase=phase, model=u.get("model"), budget=budget, metric="passed", value=int(r["passed"]), numerator=int(r["passed"]), denominator=1, input_tokens=u.get("input_tokens"), output_tokens=u.get("output_tokens"), model_calls=u.get("model_calls"), cache_hits=0, tool_calls=u.get("tool_calls"), elapsed_seconds=u.get("elapsed_seconds"), cost=0, trace_path=path)])


if sys.argv[1] == "ablation":
    ids = ["C04", "C05", "C07", "C09", "C11", "C12"]
    for name, dis in (("full system", ()), ("verifier off", ("verifier",))):
        lab = f"ablation-{'off' if dis else 'on'}-{phase}"
        note("T5-ablation", name, "verifier", run(P / "manual_v1.txt", COMMON, ids, lab, disable=dis), "case limits", f"results/task5/{lab}-t1.json")
else:
    ids, tight = ["C04", "C05", "C06", "C09", "C12"], {"max_model_calls": 3, "max_tool_calls": 8}
    d = Path(tempfile.mkdtemp()); cs = json.loads((COMMON / "cases.json").read_text())
    (d / "cases.json").write_text(json.dumps([{**c, "limits": tight} for c in cs])); (d / "expected.json").write_text((COMMON / "expected.json").read_text())  # evaluator side only
    for mode in ("agent", "baseline"):
        for name, folder in (("normal", COMMON), ("reduced", d)):
            lab = f"budget-{mode}-{name}-{phase}"
            note("T5-reduced-budget", f"{'proposed' if mode == 'agent' else 'baseline'}, {name}", "call limits", run(P / "manual_v1.txt", folder, ids, lab, disable=(), mode=mode), "3 model / 8 tool" if name == "reduced" else "case limits", f"results/task5/{lab}-t1.json")
