"""Durable state in two SQLite databases.

world.db   : the simulated outside world (documents, approvals, calendar, tasks, outbox, receipts)
runtime.db : the agent's own state (memory, artifacts, dependencies, intents, trace, checkpoints)

No transaction spans both files, just as no transaction spans an app and a real calendar service.
The gap is closed by a write-ahead intent in runtime.db plus an idempotent receipt in world.db.
"""
from __future__ import annotations
import hashlib, json, re, sqlite3, threading, time
from contextlib import contextmanager
from pathlib import Path
from .policy import Actor, PolicyError, can_read, join_visibility

AUTHORITATIVE = {"court_order", "court_notice"}


class Conflict(Exception):
    """An action ID was reused with a different payload, or a version check failed."""


class CommitTimeout(Exception):
    """Injected fault: the effect committed but the caller never saw the receipt."""


class WriteFailed(Exception):
    """Injected fault: nothing was committed."""


def canon(x) -> str:
    return json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def digest(x) -> str:
    return hashlib.sha256((x if isinstance(x, str) else canon(x)).encode()).hexdigest()


WORLD = """
CREATE TABLE IF NOT EXISTS documents(
  seq INTEGER PRIMARY KEY AUTOINCREMENT, document_id TEXT NOT NULL, version TEXT NOT NULL,
  org TEXT NOT NULL, matter TEXT NOT NULL, visibility TEXT NOT NULL, kind TEXT NOT NULL,
  text TEXT NOT NULL, text_sha256 TEXT NOT NULL, superseded_by TEXT, UNIQUE(document_id, version));
CREATE TRIGGER IF NOT EXISTS doc_immutable BEFORE UPDATE OF text, text_sha256, org, matter, visibility ON documents
  BEGIN SELECT RAISE(ABORT, 'document versions are immutable'); END;
CREATE TABLE IF NOT EXISTS approvals(
  approval_id TEXT PRIMARY KEY, approver TEXT NOT NULL, matter TEXT NOT NULL, action_id TEXT NOT NULL,
  payload TEXT NOT NULL, payload_sha256 TEXT NOT NULL, sources TEXT NOT NULL, doc_seq INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS receipts(
  action_id TEXT PRIMARY KEY, payload_sha256 TEXT NOT NULL, approval_id TEXT NOT NULL REFERENCES approvals,
  actor TEXT NOT NULL, effect TEXT NOT NULL, committed_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS calendar(event_id TEXT PRIMARY KEY, matter TEXT NOT NULL, visibility TEXT NOT NULL, body TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS tasks(task_id TEXT PRIMARY KEY, matter TEXT NOT NULL, visibility TEXT NOT NULL, body TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS outbox(message_id TEXT PRIMARY KEY, matter TEXT NOT NULL, visibility TEXT NOT NULL, body TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS faults(fault_id TEXT PRIMARY KEY, mode TEXT NOT NULL, fired INTEGER NOT NULL DEFAULT 0);
"""
RUNTIME = """
CREATE TABLE IF NOT EXISTS memory(
  rid INTEGER PRIMARY KEY AUTOINCREMENT, key TEXT NOT NULL, value TEXT NOT NULL, org TEXT NOT NULL, matter TEXT NOT NULL,
  visibility TEXT NOT NULL, status TEXT NOT NULL CHECK(status IN('active','superseded','deleted')),
  sources TEXT NOT NULL, created REAL NOT NULL, closed REAL, reason TEXT);
CREATE UNIQUE INDEX IF NOT EXISTS one_active ON memory(org, matter, visibility, key) WHERE status='active';
CREATE TABLE IF NOT EXISTS tombstones(org TEXT, matter TEXT, key TEXT, value_sha256 TEXT, reason TEXT, PRIMARY KEY(org,matter,key,value_sha256));
CREATE TABLE IF NOT EXISTS artifacts(
  artifact_id TEXT NOT NULL, version INTEGER NOT NULL, org TEXT NOT NULL, matter TEXT NOT NULL, visibility TEXT NOT NULL,
  body TEXT NOT NULL, status TEXT NOT NULL CHECK(status IN('current','stale','superseded')), created REAL NOT NULL,
  PRIMARY KEY(artifact_id, version));
CREATE TABLE IF NOT EXISTS deps(child TEXT NOT NULL, parent TEXT NOT NULL, PRIMARY KEY(child,parent));
CREATE TABLE IF NOT EXISTS intents(
  action_id TEXT PRIMARY KEY, payload TEXT NOT NULL, payload_sha256 TEXT NOT NULL, sources TEXT NOT NULL, actor TEXT NOT NULL,
  status TEXT NOT NULL CHECK(status IN('proposed','needs_approval','executing','committed','blocked','cancelled')), note TEXT);
CREATE TABLE IF NOT EXISTS lessons(lesson_id TEXT PRIMARY KEY, org TEXT NOT NULL, body TEXT NOT NULL, status TEXT NOT NULL, uses INTEGER DEFAULT 0, wins INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS checkpoints(name TEXT PRIMARY KEY, body TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS inbox(delivery_id TEXT PRIMARY KEY, response TEXT);
CREATE TABLE IF NOT EXISTS trace(seq INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, kind TEXT NOT NULL, body TEXT NOT NULL, prev TEXT NOT NULL, hash TEXT NOT NULL);
CREATE TRIGGER IF NOT EXISTS trace_no_update BEFORE UPDATE ON trace BEGIN SELECT RAISE(ABORT,'trace is append-only'); END;
CREATE TRIGGER IF NOT EXISTS trace_no_delete BEFORE DELETE ON trace BEGIN SELECT RAISE(ABORT,'trace is append-only'); END;
"""


class DB:
    def __init__(self, path: Path, schema: str):
        self.c = sqlite3.connect(str(path), isolation_level=None, timeout=15, check_same_thread=False)
        self.c.row_factory = sqlite3.Row
        self.lock = threading.RLock()  # parallel tools share this connection; transactions must not interleave
        for p in ("journal_mode=WAL", "synchronous=FULL", "foreign_keys=ON"):
            self.c.execute("PRAGMA " + p)
        self.c.executescript(schema)

    @contextmanager
    def tx(self):
        with self.lock:
            self.c.execute("BEGIN IMMEDIATE")
            try:
                yield self.c
            except BaseException:
                self.c.execute("ROLLBACK")
                raise
            self.c.execute("COMMIT")

    def rows(self, q, a=()):
        with self.lock:
            return [dict(r) for r in self.c.execute(q, a).fetchall()]

    def one(self, q, a=()):
        with self.lock:
            r = self.c.execute(q, a).fetchone()
        return dict(r) if r else None


class World:
    def __init__(self, root: Path):
        root.mkdir(parents=True, exist_ok=True)
        self.db = DB(root / "world.db", WORLD)

    # ---- documents
    def add_document(self, d: dict) -> None:
        did, ver, text = d.get("document_id") or d["id"], d.get("version", "v1"), d["text"]
        kind, org, matter = d.get("kind", "document"), d["org"], d["matter"]
        with self.db.tx() as c:
            c.execute("INSERT INTO documents(document_id,version,org,matter,visibility,kind,text,text_sha256) VALUES(?,?,?,?,?,?,?,?)",
                      (did, ver, org, matter, d.get("visibility", "matter_shared"), kind, text, digest(text)))
            ref = f"{did}:{ver}"
            if d.get("supersedes"):
                c.execute("UPDATE documents SET superseded_by=? WHERE document_id=? AND version=?", (ref, did, d["supersedes"]))
            # Only an authoritative source can retire another document, and only inside its own matter.
            m = re.search(r"\bsupersedes\s+(\S+)", text, re.I)
            if kind in AUTHORITATIVE and m:
                target = m.group(1).strip(".,;:")
                named = c.execute("SELECT 1 FROM documents WHERE document_id=? AND org=? AND matter=? AND document_id<>?", (target, org, matter, did)).fetchone()
                if named:
                    c.execute("UPDATE documents SET superseded_by=? WHERE document_id=? AND org=? AND matter=? AND superseded_by IS NULL", (ref, target, org, matter))
                else:
                    c.execute("UPDATE documents SET superseded_by=? WHERE kind=? AND org=? AND matter=? AND superseded_by IS NULL AND NOT(document_id=? AND version=?)", (ref, kind, org, matter, did, ver))

    def documents(self, actor: Actor, include_superseded=True) -> list:
        return [d for d in self.db.rows("SELECT * FROM documents ORDER BY seq")
                if can_read(actor, d) and (include_superseded or not d["superseded_by"])]

    def document(self, actor: Actor, ref: str) -> dict:
        did, _, ver = ref.partition(":")
        rs = self.db.rows("SELECT * FROM documents WHERE document_id=?" + (" AND version=?" if ver else "") + " ORDER BY seq DESC", (did, ver) if ver else (did,))
        if not rs or not can_read(actor, rs[0]):
            raise PolicyError("not found or not permitted")  # identical message: existence must not leak
        return rs[0]

    # ---- approvals and effects
    def record_approval(self, approver: Actor, approval_id: str, action_id: str, payload: dict, sources: list, trusted_fixture=False) -> None:
        if not (trusted_fixture or (approver.may_approve and payload.get("matter") in approver.matters)):
            raise PolicyError("actor may not approve this action")
        with self.db.tx() as c:
            seq = c.execute("SELECT COALESCE(MAX(seq),0) FROM documents").fetchone()[0]
            c.execute("INSERT OR IGNORE INTO approvals VALUES(?,?,?,?,?,?,?,?)", (approval_id, approver.actor_id, payload["matter"], action_id, canon(payload), digest(payload), canon(sources), seq))

    @staticmethod
    def _stale(c, sources: list, matter: str):
        for ref in sources:
            did, _, ver = ref.partition(":")
            r = c.execute("SELECT * FROM documents WHERE document_id=? AND matter=?" + (" AND version=?" if ver else "") + " ORDER BY seq DESC", (did, matter, ver) if ver else (did, matter)).fetchone()
            if r is None:
                return f"{ref} is missing"
            if r["superseded_by"]:
                return f"{ref} was superseded by {r['superseded_by']}"
            # A later authoritative source that changes a date also needs a human look, even without the word 'supersedes'.
            for n in c.execute("SELECT * FROM documents WHERE seq>? AND matter=? AND org=? AND kind=?", (r["seq"], matter, r["org"], r["kind"])).fetchall():
                if r["kind"] in AUTHORITATIVE and _topics(n["text"]) & _topics(r["text"]) and _dates(n["text"]) != _dates(r["text"]):
                    return f"{ref} may be changed by later source {n['document_id']}:{n['version']}"
        return None

    def apply(self, actor: Actor, action_id: str, payload: dict) -> dict:
        """Check authority and commit the effect plus its receipt in ONE transaction (no check-then-write gap)."""
        h, fault = digest(payload), None
        with self.db.tx() as c:
            if not actor.may_execute or payload.get("matter") not in actor.matters:
                raise PolicyError("actor may not execute this action")
            old = c.execute("SELECT * FROM receipts WHERE action_id=?", (action_id,)).fetchone()
            if old:
                if old["payload_sha256"] != h:
                    raise Conflict("action_id already used for a different payload")
                return {**json.loads(old["effect"]), "replayed": True}
            twin = c.execute("SELECT action_id FROM receipts WHERE payload_sha256=?", (h,)).fetchone()
            if twin:  # the same effect under a new ID is still a duplicate
                raise PolicyError(f"this exact action is already saved as {twin['action_id']}")
            ap = c.execute("SELECT * FROM approvals WHERE action_id=? AND payload_sha256=? AND matter=?", (action_id, h, payload["matter"])).fetchone()
            if not ap:
                raise PolicyError("no approval for this exact action")
            why = self._stale(c, json.loads(ap["sources"]), payload["matter"])
            if why:
                raise PolicyError("approval is stale: " + why)
            f = c.execute("SELECT * FROM faults WHERE fired=0 ORDER BY rowid LIMIT 1").fetchone()
            if f:
                fault = f["mode"]
                if fault == "commit_then_timeout_once":
                    c.execute("UPDATE faults SET fired=1 WHERE fault_id=?", (f["fault_id"],))
            if fault != "fail_before_commit_once":
                table, key = {"create_calendar_reminder": ("calendar", "event_id"), "create_task": ("tasks", "task_id"), "send_message": ("outbox", "message_id")}[payload["operation"]]
                body = {k: v for k, v in payload.items() if k not in ("operation", "matter")}
                c.execute(f"INSERT INTO {table} VALUES(?,?,?,?)", (action_id, payload["matter"], "team_internal", canon(body)))
                eff = {"action_id": action_id, "table": table, "committed": True}
                c.execute("INSERT INTO receipts VALUES(?,?,?,?,?,?)", (action_id, h, ap["approval_id"], actor.actor_id, canon(eff), time.time()))
        if fault == "fail_before_commit_once":
            with self.db.tx() as c:
                c.execute("UPDATE faults SET fired=1 WHERE fault_id=?", (f["fault_id"],))
            raise WriteFailed("write failed before commit")
        if fault == "commit_then_timeout_once":
            raise CommitTimeout("timed out waiting for confirmation")
        return {**eff, "replayed": False}

    def receipt(self, actor: Actor, action_id: str):
        r = self.db.one("SELECT r.*, a.matter FROM receipts r JOIN approvals a USING(approval_id) WHERE r.action_id=?", (action_id,))
        return r if r and r["matter"] in actor.matters and "team_internal" in actor.visibility else None

    def arm_fault(self, fault_id: str, mode: str) -> None:
        with self.db.tx() as c:
            c.execute("INSERT OR IGNORE INTO faults(fault_id,mode) VALUES(?,?)", (fault_id, mode))

    def seed(self, table: str, key: str, matter: str, body, visibility="team_internal") -> None:
        assert table in ("calendar", "tasks", "outbox")
        with self.db.tx() as c:
            c.execute(f"INSERT INTO {table} VALUES(?,?,?,?)", (key, matter, visibility, canon(body)))

    def records(self, table: str, actor: Actor) -> dict:
        assert table in ("calendar", "tasks", "outbox")
        rs = self.db.rows(f"SELECT rowid,* FROM {table} ORDER BY rowid")
        return {next(v for k, v in r.items() if k.endswith("_id")): json.loads(r["body"]) for r in rs
                if r["matter"] in actor.matters and r["visibility"] in actor.visibility}


def _dates(t: str) -> set:
    return set(re.findall(r"\d{4}-\d{2}-\d{2}|\d{1,2} [A-Z][a-z]+ \d{4}", re.sub(r"(Issued|dated):? ?\d{1,2} [A-Z][a-z]+ \d{4}", "", t)))


def _topics(t: str) -> set:
    return {w for w in ("hearing", "filing", "deadline") if w in t.lower()}


class Runtime:
    def __init__(self, root: Path):
        root.mkdir(parents=True, exist_ok=True)
        self.db = DB(root / "runtime.db", RUNTIME)

    def log(self, kind: str, /, **body) -> int:
        with self.db.tx() as c:
            p = c.execute("SELECT hash FROM trace ORDER BY seq DESC LIMIT 1").fetchone()
            prev, ts, b = (p["hash"] if p else "0" * 64), time.time(), json.dumps(body, sort_keys=True, ensure_ascii=False, default=str)
            return c.execute("INSERT INTO trace(ts,kind,body,prev,hash) VALUES(?,?,?,?,?)", (ts, kind, b, prev, digest(f"{prev}|{ts!r}|{kind}|{b}"))).lastrowid

    def trace(self) -> list:
        return [{"seq": r["seq"], "ts": r["ts"], "type": r["kind"], **json.loads(r["body"])} for r in self.db.rows("SELECT * FROM trace ORDER BY seq")]

    def verify_trace(self) -> bool:
        prev = "0" * 64
        for r in self.db.rows("SELECT * FROM trace ORDER BY seq"):
            if r["prev"] != prev or r["hash"] != digest(f"{prev}|{r['ts']!r}|{r['kind']}|{r['body']}"):
                return False
            prev = r["hash"]
        return True

    # ---- memory: append-only versions, one active value per key, tombstones stop deleted values returning
    def remember(self, actor: Actor, key: str, value, sources: list, matter: str, visibility: str, reason="") -> dict:
        if matter not in actor.matters or visibility not in actor.visibility:
            raise PolicyError("memory scope not permitted")
        v = canon(value)
        with self.db.tx() as c:
            if c.execute("SELECT 1 FROM tombstones WHERE org=? AND matter=? AND key=? AND value_sha256=?", (actor.org, matter, key, digest(v))).fetchone():
                raise Conflict("this value was deleted and may not be restored")
            cur = c.execute("SELECT * FROM memory WHERE org=? AND matter=? AND visibility=? AND key=? AND status='active'", (actor.org, matter, visibility, key)).fetchone()
            if cur and cur["value"] == v:
                return {"changed": False, "stale": []}
            if cur:
                c.execute("UPDATE memory SET status='superseded', closed=?, reason=? WHERE rid=?", (time.time(), reason, cur["rid"]))
            c.execute("INSERT INTO memory(key,value,org,matter,visibility,status,sources,created,reason) VALUES(?,?,?,?,?,'active',?,?,?)", (key, v, actor.org, matter, visibility, canon(sources), time.time(), reason))
            return {"changed": True, "stale": self._invalidate(c, f"memory:{key}", actor.org, matter)}

    def forget(self, actor: Actor, key: str, matter: str, reason: str) -> list:
        if matter not in actor.matters:
            raise PolicyError("memory scope not permitted")
        with self.db.tx() as c:
            for r in c.execute("SELECT * FROM memory WHERE org=? AND matter=? AND key=? AND status='active'", (actor.org, matter, key)).fetchall():
                if r["visibility"] not in actor.visibility:
                    continue
                c.execute("UPDATE memory SET status='deleted', closed=?, reason=? WHERE rid=?", (time.time(), reason, r["rid"]))
                c.execute("INSERT OR IGNORE INTO tombstones VALUES(?,?,?,?,?)", (actor.org, matter, key, digest(r["value"]), reason))
            return self._invalidate(c, f"memory:{key}", actor.org, matter)

    def recall(self, actor: Actor, include_history=False) -> list:
        rs = self.db.rows("SELECT * FROM memory" + ("" if include_history else " WHERE status='active'") + " ORDER BY rid")
        return [{**r, "value": json.loads(r["value"]), "sources": json.loads(r["sources"])} for r in rs if can_read(actor, r) and (r["status"] != "deleted")]

    # ---- artifacts and dependency repair
    def save_artifact(self, actor: Actor, artifact_id: str, body, matter: str, source_labels: list, parents: list, visibility=None) -> int:
        vis = join_visibility([*source_labels, *([visibility] if visibility else [])])
        if matter not in actor.matters or vis not in actor.visibility:
            raise PolicyError("artifact scope not permitted")
        with self.db.tx() as c:
            o = c.execute("SELECT org,matter,MAX(version) v FROM artifacts WHERE artifact_id=?", (artifact_id,)).fetchone()
            if o["v"] is not None and (o["org"], o["matter"]) != (actor.org, matter):
                raise PolicyError("artifact belongs to another matter")
            v = (o["v"] or 0) + 1
            c.execute("UPDATE artifacts SET status='superseded' WHERE artifact_id=? AND status<>'superseded'", (artifact_id,))
            c.execute("INSERT INTO artifacts VALUES(?,?,?,?,?,?,'current',?)", (artifact_id, v, actor.org, matter, vis, canon(body), time.time()))
            c.execute("DELETE FROM deps WHERE child=?", (f"artifact:{artifact_id}",))
            c.executemany("INSERT OR IGNORE INTO deps VALUES(?,?)", [(f"artifact:{artifact_id}", p) for p in parents])
        return v

    def artifacts(self, actor: Actor) -> list:
        return [{**r, "body": json.loads(r["body"])} for r in self.db.rows("SELECT * FROM artifacts WHERE status<>'superseded' ORDER BY created") if can_read(actor, r)]

    def _invalidate(self, c, parent: str, org: str, matter: str) -> list:
        """Mark only transitive dependants stale. Unrelated records are never touched."""
        hit, todo = [], [parent]
        while todo:
            for r in c.execute("SELECT child FROM deps WHERE parent=?", (todo.pop(),)).fetchall():
                if r["child"] not in hit:
                    aid = r["child"].split(":", 1)[1]
                    if c.execute("UPDATE artifacts SET status='stale' WHERE artifact_id=? AND org=? AND matter=? AND status='current'", (aid, org, matter)).rowcount:
                        hit.append(r["child"]); todo.append(r["child"])
        return hit

    def invalidate(self, parent: str, org: str, matter: str) -> list:
        with self.db.tx() as c:
            return self._invalidate(c, parent, org, matter)

    # ---- intents, checkpoints, inbox
    def intent(self, action_id: str, payload: dict, sources: list, actor: str, status: str, note="") -> None:
        with self.db.tx() as c:
            c.execute("""INSERT INTO intents VALUES(?,?,?,?,?,?,?) ON CONFLICT(action_id) DO UPDATE SET payload=excluded.payload,
              payload_sha256=excluded.payload_sha256, sources=excluded.sources, actor=excluded.actor, status=excluded.status, note=excluded.note
              WHERE intents.status<>'committed'""", (action_id, canon(payload), digest(payload), canon(sources), actor, status, note))

    def intents(self) -> list:
        return [{**r, "payload": json.loads(r["payload"]), "sources": json.loads(r["sources"])} for r in self.db.rows("SELECT * FROM intents ORDER BY rowid")]

    def checkpoint(self, name: str, body=None):
        if body is None:
            r = self.db.one("SELECT body FROM checkpoints WHERE name=?", (name,))
            return json.loads(r["body"]) if r else None
        with self.db.tx() as c:
            c.execute("INSERT OR REPLACE INTO checkpoints VALUES(?,?)", (name, canon(body)))


def execute(world: World, rt: Runtime, actor: Actor, action_id: str, payload: dict, sources: list) -> dict:
    """Saga step: durable intent, idempotent effect, durable outcome. Safe to repeat after any crash."""
    rt.intent(action_id, payload, sources, actor.actor_id, "executing")
    try:
        r = world.apply(actor, action_id, payload)
    except PolicyError as e:
        rt.intent(action_id, payload, sources, actor.actor_id, "needs_approval" if "approval" in str(e) else "blocked", str(e))
        rt.log("action", action_id=action_id, status="blocked", reason=str(e))
        raise
    rt.intent(action_id, payload, sources, actor.actor_id, "committed")
    rt.log("action", action_id=action_id, status="committed", replayed=r["replayed"])
    return r


def reconcile(world: World, rt: Runtime, actor: Actor) -> list:
    """After a restart, ask the world what really happened before considering any retry."""
    out = []
    for i in rt.intents():
        if i["status"] != "executing" or i["payload"].get("matter") not in actor.matters:
            continue
        got = world.receipt(actor, i["action_id"])
        ok = bool(got and got["payload_sha256"] == i["payload_sha256"])
        rt.intent(i["action_id"], i["payload"], i["sources"], i["actor"], "committed" if ok else "proposed", "reconciled after restart")
        rt.log("recovery", action_id=i["action_id"], found_receipt=ok)
        out.append({"action_id": i["action_id"], "committed": ok})
    return out
