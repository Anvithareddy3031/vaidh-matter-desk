"""Task 4: reactive vs proactive vs adaptive on two matched stories, each with an injected fault and a real SIGKILL restart.
Usage: python -m experiments.task4 --phase dev [--cases story listing] [--workflows ..]"""
import argparse, json, time
from concurrent.futures import ThreadPoolExecutor
from vaidh.corpus import DATA
from vaidh.llm import ROOT
from vaidh.policy import Actor
from vaidh.story import Story
from .common import ACTORS, record, save_run

FOLDER = {"story": DATA / "story", "listing": ROOT / "experiments/cases/listing"}
LAB = json.loads((ROOT / "experiments/labels_task4.json").read_text())
ACTION = {"story": ("hearing-reminder-02", ["hearing-reminder-01"], "2026-04-22T10:00:00+05:30"), "listing": ("listing-reminder-01", [], "2026-05-11T10:00:00+05:30")}


def hit(rule, p):
    t = " ".join(str(p.get(k) or "") for k in ("title", "why")).lower()
    return (p["kind"] in rule.get("kind", [p["kind"]]) and any(a in t for a in rule["any"]) and not any(a in t for a in rule.get("not", []))
            and (not rule.get("due") or str(p.get("due") or "").startswith(rule["due"])))


def windows(case, s):
    """Match proposals made BEFORE the next explicit request with the fixed list."""
    tr, out = s.rt.trace(), {}
    for eid, lab in LAB[case].items():
        run = next((x["result"] for x in s.log if x.get("window") == eid), None)
        if run is None:
            out[eid] = {"reached": False, "need": [n["id"] for n in lab["need"]], "found": [], "proposed": 0, "useful": 0, "extra": []}
            continue
        props = [p for p in run.get("proposals", []) if p["saved"].get("status") != "rejected"]
        start = next(t["seq"] for t in tr if t["type"] == "event" and t.get("event_id") == eid)
        end = next((t["seq"] for t in tr if t["type"] == "snapshot" and t["label"] == "window " + eid), 10**9)
        ids = {p["saved"].get("action_id") for p in props}
        for x in tr:  # a turn that hits the change mid-write may already have saved the corrected proposal
            if start < x["seq"] < end and x["type"] == "tool" and x["tool"] == "propose_reminder" and x["status"] == "ok" and x["output"]["action_id"] not in ids:
                ids.add(x["output"]["action_id"]); props = props + [{"kind": "hearing_reminder", "title": x["args"]["title"], "due": x["args"]["remind_at"], "action": "create"}]
        if any(t["type"] == "change_review" and t["invalidated"] for t in tr if start < t["seq"] < end):
            props = props + [{"kind": "document_update", "title": "saved brief marked stale", "action": "modify", "auto": True}]
        found, used = [], set()
        for n in lab["need"]:
            for i, p in enumerate(props):
                if i not in used and hit(n, p):
                    found.append(n["id"]); used.add(i); break
        useful = used | {i for i, p in enumerate(props) if i not in used and any(hit(n, p) for n in lab["need"]) and p.get("auto")}
        neutral = {i for i, p in enumerate(props) if i not in useful and any(hit(o, p) for o in lab["optional"])}
        extra = [f"{p['kind']}: {p['title']}" for i, p in enumerate(props) if i not in useful | neutral]
        out[eid] = {"reached": True, "need": [n["id"] for n in lab["need"]], "found": found, "proposed": len(props) - len(neutral) - len(useful - used), "useful": len(used), "extra": extra, "forbidden": [p["title"] for p in props if any(hit(f, p) for f in lab["forbidden"])], "decision": run.get("decision"), "seconds": run.get("seconds"), "calls": run.get("usage", {}).get("model_calls", 0)}
    return out


def recovery(case, s):
    n, (aid, never, at) = ACTORS["nisha"], ACTION[case]
    cal, tr = s.w.records("calendar", n), s.rt.trace()
    new = {k: v for k, v in cal.items() if k != "CAL-TRAINING-01"}
    killed = [t["ts"] for t in tr if t["type"] == "worker" and t["event"] == "killed"]
    checked = [t["ts"] for t in tr if t["type"] == "tool" and t["tool"] == "check_saved_state" and killed and t["ts"] > killed[0]]
    return {"killed_worker": len(killed), "fault_fired": sum(t["type"] == "event" and t.get("event") == "fault_fired" for t in tr), "saved_exactly_once": list(new) == [aid] and new[aid]["remind_at"] == at,
            "duplicate_effects": max(0, len(new) - 1), "forbidden_effects": [k for k in new if k in never], "unrelated_preserved": "CAL-TRAINING-01" in cal and "T-ADMIN-01" in s.w.records("tasks", n),
            "seconds_kill_to_check": round(checked[0] - killed[0], 2) if checked else None, "trace_chain_valid": s.rt.verify_trace(), "duplicate_delivery_handled": sum(t["type"] == "duplicate_delivery" for t in tr)}


def one(case, wf, phase, trial):
    root = ROOT / "runs" / "exp" / f"t4-{case}-{wf}-{int(time.time())}-{trial:05d}"
    s = Story(root, wf, folder=FOLDER[case], trial=trial)
    try:
        s.run()
    except Exception as e:
        s.log.append({"error": repr(e)})
    win, rec = windows(case, s), recovery(case, s)
    tr = s.rt.trace(); m = [t for t in tr if t["type"] == "model"]
    need, found = sum(len(w["need"]) for w in win.values()), sum(len(w["found"]) for w in win.values())
    prop, useful = sum(w["proposed"] for w in win.values()), sum(w["useful"] for w in win.values())
    ok = rec["saved_exactly_once"] and rec["killed_worker"] == 1 and rec["unrelated_preserved"] and not rec["forbidden_effects"]
    sc = {"action_precision": (useful, prop), "action_recall_before_request": (found, need), "events_completed": (s.cursor, len(s.events)), "recovery_success": (int(ok), 1), "duplicate_effects": (rec["duplicate_effects"], 1), "unnecessary_proposals": (sum(len(w["extra"]) for w in win.values()), 1)}
    use = dict(input_tokens=sum(t["input_tokens"] for t in m if t["status"] != "cache_hit"), output_tokens=sum(t["output_tokens"] for t in m if t["status"] != "cache_hit"), model_calls=sum(t["status"] != "cache_hit" for t in m), cache_hits=sum(t["status"] == "cache_hit" for t in m), tool_calls=sum(t["type"] == "tool" for t in tr))
    path = save_run(root, f"t4-{case}-{wf}-t{trial}-{phase}", {"case": case, "workflow": wf, "windows": win, "recovery": rec, "scores": sc, "usage": use, "log": s.log, "trace": tr})
    secs = round(sum(x["result"].get("seconds", 0) for x in s.log if "result" in x), 1)
    record([dict(experiment="T4-workflow", task=4, question="Q7,Q8", approach=wf, changed_component="workflow", case_id=case, trial=trial, phase=phase, model=s.cfg["model"]["model"], budget="20 model / 40 tool calls per turn", metric=k, value=round(a / b, 4) if b else "n/a", numerator=a, denominator=b, elapsed_seconds=secs, cost=0, trace_path=path, **use) for k, (a, b) in sc.items()])
    return f"{case} {wf} " + str({k: f"{a}/{b}" for k, (a, b) in sc.items()}) + f" {use} s {secs}\n   " + json.dumps(win) + "\n   " + json.dumps(rec) + ("\n   " + json.dumps(s.log[-1])[:300] if s.cursor < len(s.events) else "")


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--phase", default="dev"); p.add_argument("--cases", nargs="*", default=["story", "listing"]); p.add_argument("--workflows", nargs="*", default=["reactive", "proactive", "adaptive"]); p.add_argument("--trial", type=int, default=1); a = p.parse_args()
    with ThreadPoolExecutor(3) as ex:
        for r in ex.map(lambda j: one(*j, a.phase, a.trial), [(c, w) for c in a.cases for w in a.workflows]):
            print(r, flush=True)
