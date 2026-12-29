"""Change review with a scripted model: what the code does with the model's answer, no API calls."""
from vaidh.matter import MatterAgent
from vaidh.store import Runtime, World



def make(tmp_path, reply):
    from experiments.common import ACTORS
    w, rt = World(tmp_path), Runtime(tmp_path)
    a = MatterAgent(w, rt, ACTORS["nisha"], "2026-05-08T09:00:00+05:30", None)
    a.llm.json = lambda *_: reply
    rt.save_artifact(a.actor, "matter-brief", {"result_kind": "brief", "answer": "x"}, "A", ["team_internal"], ["doc:pet:v1"])
    rt.save_artifact(a.actor, "other-note", {"result_kind": "brief", "answer": "y"}, "A", ["team_internal"], ["doc:pet:v1"])
    w.add_document({"document_id": "bank", "version": "v1", "kind": "client_document", "org": "O1", "matter": "A", "visibility": "matter_shared", "text": "27 March: credit INR 80,000."})
    return a, rt


def reply(material):
    return {"facts": [{"key": "credit", "value": "INR 80,000", "source": "bank:v1", "quote": "credit INR 80,000", "status": "court_confirmed"}],
            "changes": [{"what": "bank entry", "material": material, "affected": ["matter-brief"]}], "proposals": []}


def test_material_change_marks_only_the_named_work_stale(tmp_path):
    a, rt = make(tmp_path, reply(True)); a.window()
    assert {x["artifact_id"]: x["status"] for x in rt.artifacts(a.actor)} == {"matter-brief": "stale", "other-note": "current"}


def test_immaterial_change_leaves_work_alone(tmp_path):
    a, rt = make(tmp_path, reply(False)); a.window()
    assert all(x["status"] == "current" for x in rt.artifacts(a.actor))


def test_overclaimed_status_is_lowered_not_lost(tmp_path):
    a, rt = make(tmp_path, reply(True)); a.window()
    m = rt.recall(a.actor); assert m[0]["value"]["status"] == "party_assertion" and m[0]["value"]["value"] == "INR 80,000"


def test_empty_search_is_reworded_once_and_never_called_proof_of_absence(tmp_path):
    a, rt = make(tmp_path, None)
    a.w, seen = a.w, []
    class C:
        judgments = {}
        def search(self, q, *x): seen.append(q); return [{"document_id": f"d{len(seen)}", "title": "t", "text": "x"}]
        def find_in(self, d, q): return []
    a.c = C(); a.llm.json = lambda *_: {"claims": [], "gap": "none", "better_query": "wrong district complaint returned"}
    a.box.tools["search_library"].fn = lambda query: a.c.search(query)
    r = a.do_library_research({"id": "1", "goal": "g", "query": "place of suing"}, [], {})
    assert seen == ["place of suing", "wrong district complaint returned"] and "does not show" in r["note"]


def test_repeating_the_same_read_does_not_block_a_ready_answer(tmp_path):
    a, rt = make(tmp_path, None); a.request, n = {"text": "Was it sent?", "request_id": "r"}, []
    f = {"result_kind": "status_report", "answer": "Not sent.", "sources": [], "unresolved": [], "clarification": None}
    a.llm.json = lambda *_: n.append(1) or {"calls": [{"tool": "check_saved_state", "args": {}}], "final": dict(f), "completed_tasks": [], "note": ""}
    a.verify = lambda _: []
    assert a.solo()["answer"] == "Not sent." and len(n) == 2
    assert sum(t["type"] == "tool" for t in rt.trace()) == 1
