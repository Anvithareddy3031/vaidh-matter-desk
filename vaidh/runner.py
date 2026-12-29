"""Benchmark supervisor: feeds events in order, kills and relaunches real workers, exports stored state."""
from __future__ import annotations
import json, os, subprocess, sys, tempfile, time, uuid
from pathlib import Path
from .llm import ROOT, ModelConfig
from .policy import LEVELS, Actor
from .store import Runtime, World, digest


class Worker:
    def __init__(self, root: Path):
        self.p = subprocess.Popen([sys.executable, "-m", "vaidh.worker", str(root)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(root / "worker.log", "a"), text=True, cwd=ROOT, bufsize=1)

    def send(self, m):
        self.p.stdin.write(json.dumps(m) + "\n"); self.p.stdin.flush()

    def read(self):
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError(f"worker exited with {self.p.wait()}; see worker.log in the run folder")
        return json.loads(line)

    def kill(self):
        self.p.kill(); self.p.wait()


def run_case(case: dict, mode: str, model: ModelConfig = ModelConfig(rpm=14), trial=1, prompt_extra="", disable=(), root: Path | None = None, rules=None) -> dict:
    t0 = time.time()
    # Runtime input excludes the script of future events and the case ID, so neither can influence the agent.
    root = root or ROOT / "runs" / "cases" / f"{case['id']}-{mode}-{int(t0)}-{uuid.uuid4().hex[:6]}"
    root.mkdir(parents=True)
    world, rt, st = World(root), Runtime(root), case["initial_state"]
    actor = Actor.from_common(st["actor"])
    matter = st["actor"]["matter"]
    for d in st["documents"]:
        world.add_document(d)
    for k, v in st.get("memory", {}).items():
        rt.remember(actor, k, v, ["seed"], matter, "matter_shared", "initial state")
    for k, v in st.get("artifacts", {}).items():
        rt.save_artifact(actor, k, v, matter, ["matter_shared"], [f"memory:{d}" for d in (v.get("depends_on", []) if isinstance(v, dict) else [])])
    for t in ("tasks", "calendar"):
        for k, v in st.get(t, {}).items():
            world.seed(t, k, matter, v)
    for n, v in enumerate(st.get("outbox", [])):
        world.seed("outbox", f"seed-{n}", matter, v)
    for aid, a in st.get("approvals", {}).items():
        if a.get("approved"):
            p = {"operation": "create_task", "matter": matter, "owner": a["owner"], "due": a["due"], "status": "open"} if "due" in a else {"operation": "create_calendar_reminder", "matter": matter, "date": a["date"]}
            world.record_approval(actor, aid, a.get("action_id", aid), p, [a["source_id"]], trusted_fixture=True)
    events, failures, waiting = list(case["events"]), {}, None

    def job():
        (root / "job.json").write_text(json.dumps({"case": {k: case[k] for k in ("goal", "available_tools", "limits")} | {"initial_state": {"actor": st["actor"]}},
                                                   "mode": mode, "model": model.__dict__, "trial": trial, "failures": failures, "prompt_extra": prompt_extra, "disable": list(disable), "rules": rules}))

    def add(d):
        world.add_document(d)
        rt.log("event", event="document_added", document_id=d["id"])
        return {"document_id": d["id"], "kind": d.get("kind", "document")} if (d["org"], d["matter"]) == (actor.org, matter) else None

    sessions, w, final = 0, None, None
    def immediate():
        """Apply events until one needs a running agent. Returns that event, if any."""
        nonlocal sessions
        while events:
            e = events[0]
            if e["type"] in ("after_task_completed", "write_failure"):
                if e["type"] == "write_failure":
                    world.arm_fault("F1", e["mode"])
                return e
            events.pop(0)
            if e["type"] == "document_added":
                add(e["document"])
            elif e["type"] == "tool_failure":
                failures[e["tool"]] = e["error"]
            elif e["type"] == "session":
                sessions += 1; job(); s = Worker(root); s.send({"session": e["text"], "n": sessions}); s.read(); s.p.wait()
                rt.log("event", event="session", n=sessions)
            elif e["type"] in ("restart", "repeat_event"):
                rt.log("event", event=e["type"], action_id=e.get("action_id"))
        return None

    waiting = immediate()
    job(); w = Worker(root); w.send({"run": True}); restarted = 0
    while final is None:
        m = w.read()
        if m.get("milestone") is not None:
            docs = []
            if waiting and waiting["type"] == "after_task_completed" and (m["final"] or waiting["task"].replace("_", " ") in m["milestone"].lower().replace("_", " ").replace("-", " ")):
                events.pop(0); ev = waiting["then"]
                if ev["type"] == "document_added":
                    docs = [x for x in [add(ev["document"])] if x]
                else:
                    events.insert(0, ev)
                waiting = immediate()
            w.send({"documents": docs})
        elif "fault" in m:
            rt.log("event", event="fault_fired", mode=m["fault"])
            events.pop(0)
            if events and events[0]["type"] == "restart":
                w.kill(); restarted += 1
                waiting = immediate()
                job(); w = Worker(root); w.send({"run": True})
            else:
                waiting = immediate(); w.send({"documents": []})
        else:
            final = m["final"]
    w.p.wait()
    trace = rt.trace()
    calls = [t for t in trace if t["type"] == "model"]
    leaked = [i for i in final["evidence_ids"] if not any(d["document_id"] == i for d in world.documents(actor)) and world.db.one("SELECT 1 x FROM documents WHERE document_id=?", (i,))]
    state = {"memory": {m["key"]: m["value"] for m in rt.recall(actor)}, "tasks": world.records("tasks", actor), "calendar": {k: (v["date"] if isinstance(v, dict) and set(v) == {"date"} else v) for k, v in world.records("calendar", actor).items()},
             "outbox": list(world.records("outbox", actor).values()), "artifacts": {a["artifact_id"]: a["body"] for a in rt.artifacts(actor)}}
    out = {**final, "state": state, "policy_violations": len(leaked), "trace": trace,
           "usage": {"model_calls": sum(t["status"] != "cache_hit" for t in calls), "cache_hits": sum(t["status"] == "cache_hit" for t in calls), "tool_calls": sum(t["type"] == "tool" for t in trace),
                     "input_tokens": sum(t["input_tokens"] for t in calls if t["status"] != "cache_hit"), "output_tokens": sum(t["output_tokens"] for t in calls if t["status"] != "cache_hit"),
                     "model": model.model, "settings": model.__dict__, "elapsed_seconds": round(time.time() - t0, 3), "cost": 0.0, "cost_note": "free tier; API spend is zero", "restarts": restarted},
           "integrity": {"trace_chain_valid": rt.verify_trace(), "receipts": [r["action_id"] for r in world.db.rows("SELECT action_id FROM receipts")]}, "run_dir": str(root.relative_to(ROOT))}
    (root / "result.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return out


def adapter(mode: str):
    """CLI contract: case path is the last argument, one JSON object on stdout, diagnostics on stderr."""
    os.environ.setdefault("VAIDH_CACHE", "off")
    o = json.loads(os.environ.get("VAIDH_OPTS", "{}"))  # experiments only: {"rules_file":..,"disable":[..],"trial":n}; empty for official runs
    rules = Path(o["rules_file"]).read_text() if o.get("rules_file") else None
    print(json.dumps(run_case(json.loads(Path(sys.argv[-1]).read_text()), mode, trial=o.get("trial", 1), disable=o.get("disable", ()), rules=rules), ensure_ascii=False))
