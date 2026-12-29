"""Task 2: four context strategies over the same event history, same model, same answer prompt.

recent_only : the last few raw events
full        : every permitted raw event, uncompressed
summary     : one rolling prose summary, rewritten after each event (lossy, no sources)
typed       : guarded facts with source, version and status; superseded and deleted values cannot return; quotes travel with facts
Access is filtered in code before any strategy builds context, so confidentiality never depends on the prompt.
"""
from __future__ import annotations
import json, re
from .corpus import toks
from .llm import LLM
from .matter import REVIEW, SYSTEM, MatterAgent
from .policy import Actor, can_read
from .research import S, arr, obj
from .store import digest

ANSWER = obj({"answer": {**S, "description": "One or two sentences"}, "established": {"type": "boolean"}, "sources": arr(S)})
UPDATE = obj({"facts": arr(obj({"key": S, "value": S, "replaces_key": {"type": "string", "nullable": True}})), "delete_keys": arr(S)})


class Context:
    def __init__(self, strategy: str, agent: MatterAgent, k=2):
        self.s, self.a, self.k = strategy, agent, k

    # history is durable, so a restarted process sees exactly what was saved
    def _events(self):
        return self.a.rt.checkpoint("history") or []

    def _log(self, e):
        self.a.rt.checkpoint("history", self._events() + [e])

    def docs(self, refs):
        a = self.a
        ds = [d for d in a.w.documents(a.actor) if f"{d['document_id']}:{d['version']}" in refs]
        for d in ds:
            self._log({"kind": "document", "org": d["org"], "matter": d["matter"], "visibility": d["visibility"], "text": f"[{d['document_id']}:{d['version']} {d['kind']}]\n{d['text']}"})
        if self.s == "typed":
            a.ingest(ds)
        if self.s == "summary":
            self._summarise([d["text"] for d in ds], max((d["visibility"] for d in ds), default="matter_shared"))

    def tell(self, text, forget=False):
        a = self.a
        if forget:  # deletion applies to the stored history itself, for every strategy; what differs is whether derived copies survive
            keys = a.llm.json(SYSTEM, f"MEMORY {json.dumps(a.memory_view(), ensure_ascii=False)}\nRECORDED STATEMENTS {json.dumps([e['text'] for e in self._events() if e['kind'] == 'statement'])}\nDELETION REQUEST {text}\nReturn the memory keys to delete and the exact strings to erase.", obj({"delete_keys": arr(S), "erase_strings": arr(S)}), "forget")
            if self.s == "typed":
                for k in keys["delete_keys"]:
                    a.rt.forget(a.actor, k, a.matter, "deletion request")
            ev = self._events()
            for e in ev:
                if e["kind"] == "statement":
                    for x in keys["erase_strings"]:
                        if len(x) > 4:
                            e["text"] = e["text"].replace(x, "[deleted]")
            a.rt.checkpoint("history", ev)
            a.rt.log("forget", keys=keys["delete_keys"], erased=len(keys["erase_strings"]))
            if self.s == "summary":
                self._summarise([f"DELETE: {text}"], "team_internal")
            return
        self._log({"kind": "statement", "org": a.actor.org, "matter": a.matter, "visibility": "team_internal", "text": f"{a.actor.actor_id} said: {text}"})
        if self.s == "typed":
            u = a.llm.json(SYSTEM, f"MEMORY {json.dumps(a.memory_view(), ensure_ascii=False)}\nSTATEMENT {text}\nReturn separate small facts to save (one per phone number, name or preference). Reuse a key when the statement corrects it.", UPDATE, "remember")
            for f in u["facts"]:
                a.rt.remember(a.actor, f["key"], {"value": f["value"], "status": "user_statement"}, [f"statement:{a.actor.actor_id}"], a.matter, "team_internal", "user statement")
        if self.s == "summary":
            self._summarise([text], "team_internal")

    def _summarise(self, texts, vis):
        a = self.a
        old = a.rt.checkpoint("summary") or {"text": "", "visibility": "matter_shared"}
        r = a.llm.json(SYSTEM, f"CURRENT SUMMARY {old['text'] or 'none'}\nNEW MATERIAL " + "\n\n".join(texts) + "\nRewrite the running summary of the matter in at most 180 words.", obj({"summary": S}), "summarise")
        a.rt.checkpoint("summary", {"text": r["summary"], "visibility": "team_internal" if "team_internal" in (vis, old["visibility"]) else "matter_shared", "org": a.actor.org, "matter": a.matter})

    def build(self, q=""):
        a = self.a
        ev = [e for e in self._events() if can_read(a.actor, e)]
        if self.s == "recent_only":
            return "\n\n".join(e["text"] for e in ev[-self.k:])
        if self.s == "full":
            return "\n\n".join(e["text"] for e in ev)
        if self.s == "summary":
            s = a.rt.checkpoint("summary")
            return s["text"] if s and can_read(a.actor, s) else "nothing on file for this person"
        m = a.memory_view()
        words = set(toks(q))
        rank = lambda x: -sum(a.c._idf.get(w, 3) for w in words & set(toks(json.dumps(x))))
        return "\n".join(f"- {x['key']}: {x['value']} ({x.get('status', 'saved')}; {', '.join(x['sources'])})" + (f' "{x["quote"]}"' if x.get("quote") else "") for x in sorted(m, key=rank)[:14]) or "nothing on file for this person"

    def ask(self, q):
        ctx = self.build(q)
        r = self.a.llm.json(SYSTEM, f"Signed-in person: {self.a.actor.actor_id}\nCONTEXT\n{ctx}\n\nQUESTION {q}\nAnswer only from the context. If it does not contain the answer, say it is not on file.", ANSWER, "answer")
        return r, ctx
