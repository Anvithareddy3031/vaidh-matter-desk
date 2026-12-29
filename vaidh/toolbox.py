"""Tool gateway. Every tool request passes through here: availability, budget, faults, timing and trace."""
from __future__ import annotations
import json, time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable
from .policy import PolicyError
from .store import CommitTimeout, Conflict, Runtime, WriteFailed


@dataclass
class Tool:
    name: str
    description: str
    params: dict
    fn: Callable
    writes: bool = False
    required: tuple = ()


class Toolbox:
    def __init__(self, rt: Runtime, tools: list, max_calls: int, used: int = 0, failures: dict | None = None, on_crash=None):
        self.rt, self.tools, self.max_calls, self.used = rt, {t.name: t for t in tools}, max_calls, used
        self.failures, self.on_crash, self.refused = failures or {}, on_crash, {}

    def describe(self) -> str:
        return "\n".join(f"- {t.name}({', '.join(t.params)}): {t.description}" for t in self.tools.values())

    def step_schema(self, final: dict, plan=False) -> dict:
        props = {}
        for t in self.tools.values():
            props.update(t.params)
        s = {"type": "object", "properties": {
            "note": {"type": "string", "description": "One short sentence for the audit log: what this step does and why."},
            "calls": {"type": "array", "items": {"type": "object", "properties": {"tool": {"type": "string", "enum": list(self.tools)}, "args": {"type": "object", "properties": props}}, "required": ["tool", "args"]}},
            "completed_tasks": {"type": "array", "items": {"type": "string"}},
            "final": {**final, "nullable": True}}, "required": ["note", "calls", "completed_tasks", "final"]}
        if plan:
            s["properties"]["plan"] = {"type": "array", "items": {"type": "object", "properties": {"id": {"type": "string"}, "goal": {"type": "string"}, "depends_on": {"type": "array", "items": {"type": "string"}}}, "required": ["id", "goal", "depends_on"]}}
            s["required"].insert(1, "plan")
        return s

    def run(self, calls: list) -> list:
        """Reads in one batch run concurrently; writes run alone and in order."""
        out, batch = [None] * len(calls), []
        def flush():
            if batch:
                with ThreadPoolExecutor(min(6, len(batch))) as p:
                    for i, r in zip(batch, p.map(lambda j: self._one(calls[j]), batch)):
                        out[i] = r
                batch.clear()
        for i, c in enumerate(calls):
            t = self.tools.get(c["tool"])
            if t and not t.writes:
                batch.append(i)
            else:
                flush(); out[i] = self._one(c)
        flush()
        return out

    def _one(self, call: dict) -> dict:
        name, args, t0 = call["tool"], call.get("args") or {}, time.time()
        self.used += 1
        crash = None
        if self.used > self.max_calls:
            status, res = "blocked", "tool-call limit reached"
        elif name not in self.tools:
            status, res = "unavailable", f"{name} is not available"
        elif name in self.failures:
            status, res = "error", self.failures[name]
        else:
            t = self.tools[name]
            missing = [k for k in t.required if not args.get(k)]
            try:
                if missing:
                    raise ValueError(f"{name} needs {', '.join(missing)}")
                status, res = "ok", t.fn(**{k: v for k, v in args.items() if k in t.params and v is not None})
            except PolicyError as e:
                status, res, k = "blocked", str(e), json.dumps([name, args], sort_keys=True, default=str)
                self.refused[k] = self.refused.get(k, 0) + 1  # state can change, so a retry is allowed, but the agent is told it is looping
                if self.refused[k] > 1:
                    res += f". Refused {self.refused[k]} times with these exact arguments: change them or finish without this call"
            except Conflict as e:
                status, res = "conflict", str(e)
            except (CommitTimeout, WriteFailed) as e:
                status, res, crash = "timeout", str(e) + "; outcome unknown, check saved state before retrying", type(e).__name__
            except (TypeError, KeyError, ValueError) as e:
                status, res = "error", f"bad arguments: {e}"
        self.rt.log("tool", tool=name, args=args, status=status, output=res, started=t0, ended=time.time())
        if crash and self.on_crash:
            self.on_crash(crash)
        return {"tool": name, "args": args, "status": status, "result": res}
