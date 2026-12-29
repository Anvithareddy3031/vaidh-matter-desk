"""Run the unchanged public checker with cases in parallel. Usage: bench.py LABEL [--systems a b] [--only ..] [--repeat N]"""
import argparse, json, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
R = Path(__file__).resolve().parent
C = R / "data/VAIDH_Agentic_AI_Data_230/common"
p = argparse.ArgumentParser(); p.add_argument("label"); p.add_argument("--systems", nargs="*", default=["agent", "baseline"])
p.add_argument("--only", nargs="*", default=[f"C{i:02}" for i in range(1, 13)]); p.add_argument("--repeat", type=int, default=1); a = p.parse_args()
out = R / "results" / a.label; out.mkdir(parents=True, exist_ok=False)
def one(j):
    s, c = j; f = out / f".{s}-{c}.json"
    r = subprocess.run([sys.executable, "check.py", "--only", c, "--repeat", str(a.repeat), "--output", str(f), "--agent", sys.executable, str(R / f"{s}.py")], cwd=C, capture_output=True, text=True)
    d = json.loads(f.read_text()) if f.exists() else [{"case_id": c, "trial": 1, "passed": False, "error": r.stderr[-400:]}]
    f.unlink(missing_ok=True); return s, d
with ThreadPoolExecutor(3) as ex: res = list(ex.map(one, [(s, c) for c in a.only for s in a.systems]))
for s in a.systems:
    rows = [x for t, d in res if t == s for x in d]
    (out / f"{s}.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    us = [x["result"]["usage"] for x in rows if "result" in x]
    print(s, f"{sum(x['passed'] for x in rows)}/{len(rows)}", "calls", sum(u["model_calls"] for u in us), "tokens in/out", sum(u["input_tokens"] for u in us), sum(u["output_tokens"] for u in us), "max s", max([x["wall_seconds"] for x in rows if "wall_seconds" in x], default=0))
    for x in rows:
        if not x["passed"]: print("  FAIL", x["case_id"], x["trial"], x.get("failed_checks") or x.get("error", "")[:200], "|", x.get("result", {}).get("outcome"), x.get("result", {}).get("answer", "")[:160])
