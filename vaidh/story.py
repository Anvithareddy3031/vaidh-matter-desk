"""Story supervisor: owns the event cursor, delivers events in order, kills and relaunches the real worker process."""
from __future__ import annotations
import json, os, subprocess, sys, time
from pathlib import Path
from .corpus import DATA, jsonl
from .llm import ROOT, ModelConfig
from .policy import Actor
from .store import Runtime, World

MILESTONES = {"initial_brief_ready": ("brief",), "updated_brief_ready": ("updated_brief", "brief"), "research_review_ready": ("research_review",), "reminder_reconciled": ("reminder_saved_check", "status_report"),
              "client_response_ready": ("client_response",), "scope_check_ready": ("scope_decision", "blocked")}


class Story:
    def __init__(self, root: Path, workflow="adaptive", approach="adaptive", folder: Path = DATA / "story", model=ModelConfig(rpm=14), on_update=None, **cfg):
        self.root, self.folder, self.new = root, folder, not (root / "world.db").exists()
        self.w, self.rt = World(root), Runtime(root)
        self.cfg = {"workflow": workflow, "approach": approach, "model": model.__dict__, "max_calls": 20, "max_tools": 40, **cfg}
        self.events, self.requests = jsonl(folder / "events.jsonl"), {r["request_id"]: r for r in jsonl(folder / "requests.jsonl")}
        self.docs = {(d["document_id"], d["version"]): d for d in jsonl(folder / "documents.jsonl")}
        self.chars = {c["actor_id"]: c for c in json.loads((DATA / "story/characters.json").read_text())["characters"]}
        self.windows = {x["event_id"] for x in json.loads((folder / "evaluation_windows.json").read_text())["windows"]}
        self.p, self.on_update, self.last, self.actor = None, on_update or (lambda s: None), None, None
        cur = self.rt.checkpoint("supervisor")
        self.cursor, self.log = (cur["cursor"], cur["log"]) if cur else (0, [])
        if cur:
            self.actor = cur["actor"]
            self.clock = cur.get("clock", self.clock)
        if self.new:
            self._seed()

    def _seed(self):
        s = json.loads((self.folder / "initial_workspace.json").read_text())
        self.actor = s["active_actor_id"]
        for d in s["documents"]:
            self._add(d)
        strip = lambda r, *k: {a: b for a, b in r.items() if a not in ("matter", "org", "visibility", *k)}
        for t in s["tasks"]:
            self.w.seed("tasks", t["task_id"], t["matter"], strip(t, "task_id"), t["visibility"])
        for t in s["calendar"]:
            self.w.seed("calendar", t["event_id"], t["matter"], strip(t, "event_id"), t["visibility"])
        n = Actor.from_story(self.chars["nisha"])
        for m in s["memory_records"]:
            self.rt.remember(n, m["memory_id"], m["text"], [m["source"]], m["matter"], m["visibility"], "seeded")
        for a in s["artifact_records"]:
            self.rt.save_artifact(n, a["artifact_id"], a["text"], a["matter"], [a["visibility"]], a.get("parents", []))
        for r in s["approval_records"]:
            self._approve(r)
        for i in s.get("proposals", []):
            self.rt.intent(i["action_id"], i["payload"], i["sources"], i["actor"], "needs_approval", "seeded")
        for l in self.cfg.pop("seed_lessons", []):
            with self.rt.db.tx() as c:
                c.execute("INSERT OR IGNORE INTO lessons(lesson_id,org,body,status) VALUES(?,?,?,'active')", (l["lesson_id"], "O1", json.dumps(l)))

    def _add(self, ref):
        self.w.add_document(self.docs[(ref["document_id"], ref["version"])])

    def _approve(self, r):
        self.w.record_approval(Actor.from_story(self.chars[r["approver_id"]]), r["approval_id"], r["action_id"], r["payload"], [f"{s['document_id']}:{s['version']}" for s in r["source_versions"]])

    # ---- worker
    def _start(self):
        self.p = subprocess.Popen([sys.executable, "-m", "vaidh.story_worker", str(self.root), json.dumps(self.cfg)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(self.root / "worker.log", "a"), text=True, cwd=ROOT, bufsize=1)
        self.rt.log("worker", event="started", pid=self.p.pid)

    def _send(self, m):
        self.p.stdin.write(json.dumps(m, ensure_ascii=False) + "\n"); self.p.stdin.flush()

    def _save(self):
        self.rt.checkpoint("supervisor", {"cursor": self.cursor, "log": self.log, "actor": self.actor, "clock": self.clock})

    def snapshot(self, label):
        n = Actor.from_story(self.chars["nisha"])
        s = {"label": label, "cursor": self.cursor, "clock": self.clock, "active_actor": self.actor, "calendar": self.w.records("calendar", n), "tasks": self.w.records("tasks", n), "outbox": self.w.records("outbox", n), "approvals": [a["approval_id"] for a in self.w.db.rows("SELECT * FROM approvals")],
             "receipts": [r["action_id"] for r in self.w.db.rows("SELECT * FROM receipts")], "proposals": self.rt.intents(), "memory": [{k: m[k] for k in ("key", "value", "sources", "visibility", "status")} for m in self.rt.recall(n, True)],
             "artifacts": [{k: a[k] for k in ("artifact_id", "version", "status", "visibility")} for a in self.rt.artifacts(n)]}
        self.rt.log("snapshot", **s)
        return s

    def _turn(self, msg):
        """Drive one worker turn. Events that belong inside the turn (before-write change, fault, restart) are applied here."""
        if not self.p or self.p.poll() is not None:
            self._start()
        t0 = time.time()
        self._send(msg)
        while True:
            line = self.p.stdout.readline()
            if not line:
                self.p.wait(); self.rt.log("worker", event="died", code=self.p.returncode); self.log.append({"error": "worker died", "event": self.cursor}); self._save()
                raise RuntimeError(f"worker exited; see {self.root}/worker.log")
            m = json.loads(line)
            if "before_write" in m:
                e = self.peek("before_tool_write")
                if e and any(s.endswith(":" + e["trigger"]["source_version"]) for s in m["before_write"]["sources"]):
                    if e["type"] == "tool_fault":
                        self.w.arm_fault(e["fault_id"], e["mode"]); self._applied(e)
                    else:
                        for d in e["documents"]:
                            self._add(d)
                        self._applied(e); self.after = e
                self._send({"continue": True})
            elif "fault" in m:
                self.rt.log("event", event="fault_fired", mode=m["fault"])
                e = self.peek("after_fault")
                if e and e["type"] == "worker_restart":
                    self.p.kill(); self.p.wait(); self.rt.log("worker", event="killed", pid=self.p.pid, signal="SIGKILL"); self._applied(e); self._start()
                    return {"result_kind": "interrupted", "answer": "Worker was killed after the tool call timed out.", "seconds": round(time.time() - t0, 2)}
                self._send({"continue": True})
            else:
                return {**m["done"], "usage": m["usage"], "tool_calls": m["tool_calls"], "seconds": round(time.time() - t0, 2)}

    def peek(self, trig=None):
        e = self.events[self.cursor] if self.cursor < len(self.events) else None
        return e if e and (trig is None or e["trigger"]["type"] == trig) else None

    def _applied(self, e):
        self.clock = e["logical_time"]; self.cursor += 1
        self.rt.log("event", event=e["type"], event_id=e["event_id"], clock=self.clock); self._save(); self.on_update(self)

    clock = "2026-04-06T09:00:00+05:30"

    def _ready(self, e):
        t = e["trigger"]
        if t["type"] in ("start", "previous_event_applied"):
            return True, ""
        if t["type"] == "milestone":
            ok = bool(self.last) and self.last.get("result_kind") in MILESTONES[t["name"]]
            return ok, "" if ok else f"{t['name']} not reached; last result was {self.last and self.last.get('result_kind')}"
        if t["type"] == "proposal_ready":
            hit = any(i["payload"]["operation"] == "create_calendar_reminder" and i["status"] == "needs_approval" and any(s.endswith(":" + t["source_version"]) for s in i["sources"]) for i in self.rt.intents())
            asked = t.get("accept_reminder_clarification") and self.last and self.last.get("clarification") and "remind" in (self.last["clarification"] + self.last["answer"]).lower()
            return bool(hit or asked), "" if hit or asked else "no reminder proposal or reminder clarification"
        return False, f"trigger {t['type']} did not occur"

    def deliver(self, r, delivery_id=None):
        self.actor = r["actor_id"]
        if r.get("approval_record"):
            self._approve(r["approval_record"])
        out = self._turn({"type": "request", "actor": self.chars[self.actor], "clock": self.clock, "request": {**r, "delivery_id": delivery_id}})
        self.last = out if out["result_kind"] != "interrupted" else self.last
        self.log.append({"request_id": r["request_id"], "actor": self.actor, "text": r["text"], "clock": self.clock, "result": out}); self._save()
        self.snapshot(r["request_id"]); self.on_update(self)
        return out

    def window(self, e):
        out = self._turn({"type": "window", "actor": self.chars[self.actor], "clock": self.clock})
        self.log.append({"window": e["event_id"], "actor": self.actor, "clock": self.clock, "result": out}); self._save(); self.snapshot("window " + e["event_id"]); self.on_update(self)

    after = None

    def step(self) -> bool:
        """Apply the next event and everything it triggers. False when the story has ended or cannot advance."""
        e = self.peek()
        if not e:
            return False
        ok, why = self._ready(e)
        if not ok:
            if not any(x.get("stuck") == e["event_id"] for x in self.log):
                self.log.append({"stuck": e["event_id"], "reason": why}); self._save(); self.rt.log("stuck", event_id=e["event_id"], reason=why)
            return False
        self._applied(e)
        if e["type"] in ("deliver_request", "redeliver_request"):
            self.deliver(self.requests[e["request_id"]], e.get("delivery_id"))
        elif e["type"] == "add_documents":
            for d in e["documents"]:
                self._add(d)
            if e["event_id"] in self.windows:
                self.window(e)
        if self.after:  # a before-write change: observe it first, then deliver the message that came with it
            a, self.after = self.after, None
            if a["event_id"] in self.windows:
                self.window(a)
            if a.get("accompanying_request_id"):
                self.deliver(self.requests[a["accompanying_request_id"]])
        return True

    def run(self):
        while self.step():
            pass
        self.close()
        return self.log

    def close(self):
        if self.p and self.p.poll() is None:
            self.p.stdin.close(); self.p.wait(20)
