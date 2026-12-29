"""Shared experiment plumbing: isolated workspaces and one long-format results table."""
import csv, json, time, uuid
from pathlib import Path
from vaidh.corpus import DATA, jsonl
from vaidh.llm import ROOT
from vaidh.policy import Actor
from vaidh.store import Runtime, World

ACTORS = {c["actor_id"]: Actor.from_story(c) for c in json.loads((DATA / "story/characters.json").read_text())["characters"]}
DOCS = {f"{d['document_id']}:{d['version']}": d for d in jsonl(DATA / "story/documents.jsonl")}
FIELDS = ["experiment", "task", "question", "approach", "changed_component", "case_id", "trial", "phase", "model", "budget", "metric", "value", "numerator", "denominator",
          "input_tokens", "output_tokens", "model_calls", "cache_hits", "tool_calls", "elapsed_seconds", "cost", "trace_path"]


def workspace(label: str):
    root = ROOT / "runs" / "exp" / f"{label}-{int(time.time())}-{uuid.uuid4().hex[:5]}"
    return root, World(root), Runtime(root)


def deliver(world: World, ref: str):
    world.add_document(DOCS[ref])


def record(rows: list, path="results/results.csv"):
    p = ROOT / path
    for r in rows:  # a run cut short by the free quota measures the quota, not the approach
        f = ROOT / str(r.get("trace_path") or "none")
        if f.is_file() and "daily quota reached" in f.read_text():
            r["phase"] = "invalid_quota"
    new = not p.exists()
    with p.open("a", newline="") as f:
        w = csv.DictWriter(f, FIELDS, restval="")
        if new:
            w.writeheader()
        w.writerows(rows)


def save_run(root: Path, name: str, body: dict) -> str:
    """Raw evidence goes in results/raw so it ships with the submission."""
    p = ROOT / "results" / "raw" / f"{name}-{uuid.uuid4().hex[:6]}.json"  # unique: a later run must never overwrite earlier evidence
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(body, indent=1, ensure_ascii=False, default=str))
    return str(p.relative_to(ROOT))
