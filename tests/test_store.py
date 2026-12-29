import os, signal, subprocess, sys, textwrap
from pathlib import Path
import pytest
from vaidh.policy import Actor, PolicyError, join_visibility
from vaidh.store import *

ALL = frozenset(("matter_shared", "team_internal", "lawyer_private"))
N = Actor("nisha", "O1", frozenset("A"), ALL, True, True)
D = Actor("dev", "O1", frozenset("A"), frozenset(("matter_shared", "team_internal")), False, True)
M = Actor("meera", "O1", frozenset("A"), frozenset(("matter_shared",)))
F = Actor("farah", "O1", frozenset("B"), ALL)
P = {"operation": "create_calendar_reminder", "matter": "A", "date": "2026-04-19"}


def doc(i, text, **k):
    return {"id": i, "text": text, "org": "O1", "matter": "A", "kind": "court_order", **k}


@pytest.fixture
def w(tmp_path):
    x = World(tmp_path); x.add_document(doc("n", "Hearing 2026-04-20")); return x


@pytest.fixture
def rt(tmp_path):
    return Runtime(tmp_path)


def test_unapproved_and_altered_payload_blocked(w):
    with pytest.raises(PolicyError): w.apply(D, "r", P)
    w.record_approval(N, "ap", "r", P, ["n:v1"])
    with pytest.raises(PolicyError): w.apply(D, "r", {**P, "date": "2026-04-18"})
    assert w.records("calendar", D) == {}


def test_only_approver_approves_and_client_cannot_execute(w):
    with pytest.raises(PolicyError): w.record_approval(D, "ap", "r", P, ["n"])
    w.record_approval(N, "ap", "r", P, ["n"])
    for a in (M, F):
        with pytest.raises(PolicyError): w.apply(a, "r", P)


@pytest.mark.parametrize("text", ["Hearing 2026-04-23; supersedes n.", "Hearing moved to 2026-04-23"])
def test_changed_source_blocks_old_approval(w, text):
    w.record_approval(N, "ap", "r", P, ["n:v1"]); w.add_document(doc("n2", text))
    with pytest.raises(PolicyError, match="stale"): w.apply(D, "r", P)


def test_informal_message_cannot_retire_court_source(w):
    w.record_approval(N, "ap", "r", P, ["n:v1"])
    w.add_document(doc("mail", "Hearing 2026-04-18 supersedes n", kind="client_email"))
    assert w.apply(D, "r", P)["committed"]


def test_timeout_then_retry_has_one_effect(w, rt):
    w.record_approval(N, "ap", "r", P, ["n"]); w.arm_fault("f", "commit_then_timeout_once")
    with pytest.raises(CommitTimeout): execute(w, rt, D, "r", P, ["n"])
    assert reconcile(w, rt, D) == [{"action_id": "r", "committed": True}]
    assert execute(w, rt, D, "r", P, ["n"])["replayed"] and len(w.records("calendar", D)) == 1
    with pytest.raises(Conflict): w.apply(D, "r", {**P, "date": "x"})


def test_fail_before_commit_leaves_nothing(w, rt):
    w.record_approval(N, "ap", "r", P, ["n"]); w.arm_fault("f", "fail_before_commit_once")
    with pytest.raises(WriteFailed): execute(w, rt, D, "r", P, ["n"])
    assert not w.records("calendar", D) and not reconcile(w, rt, D)[0]["committed"]
    assert not execute(w, rt, D, "r", P, ["n"])["replayed"]


def test_isolation_and_no_existence_leak(w):
    w.add_document(doc("b", "secret", matter="B"))
    msgs = []
    for ref in ("b", "missing"):
        with pytest.raises(PolicyError) as e: w.document(N, ref)
        msgs.append(str(e.value))
    assert msgs[0] == msgs[1] and [d["document_id"] for d in w.documents(F)] == ["b"]


def test_repair_is_selective_and_delete_survives_reopen(rt, tmp_path):
    rt.remember(N, "hearing", "old", ["n"], "A", "matter_shared"); rt.remember(N, "fee", "5", ["x"], "A", "matter_shared")
    rt.save_artifact(N, "summary", {"h": 1}, "A", ["matter_shared"], ["memory:hearing"]); rt.save_artifact(N, "list", {}, "A", ["matter_shared"], ["memory:fee"])
    assert rt.remember(N, "hearing", "new", ["n2"], "A", "matter_shared")["stale"] == ["artifact:summary"]
    assert {a["artifact_id"]: a["status"] for a in rt.artifacts(N)} == {"summary": "stale", "list": "current"}
    rt.forget(N, "fee", "A", "client request")
    r2 = Runtime(tmp_path)
    assert [m["key"] for m in r2.recall(N)] == ["hearing"]
    with pytest.raises(Conflict): r2.remember(N, "fee", "5", ["x"], "A", "matter_shared")


def test_derived_data_keeps_strictest_label(rt):
    rt.save_artifact(N, "a", "x", "A", ["matter_shared", "lawyer_private"], [])
    assert not rt.artifacts(M) and not rt.artifacts(D) and rt.artifacts(N)
    assert join_visibility([]) == "team_internal"


def test_trace_is_append_only_and_tamper_evident(rt):
    rt.log("a", x=1); rt.log("b", y="é"); assert rt.verify_trace()
    with pytest.raises(Exception): rt.db.c.execute("DELETE FROM trace")
    rt.db.c.execute("DROP TRIGGER trace_no_update"); rt.db.c.execute("UPDATE trace SET body='{}' WHERE seq=1")
    assert not rt.verify_trace()


def test_sigkill_inside_transaction_rolls_back(tmp_path):
    code = f"""
        import os,signal
        from pathlib import Path
        from vaidh.store import World
        w=World(Path({str(tmp_path)!r}))
        with w.db.tx() as c:
            c.execute("INSERT INTO calendar VALUES('x','A','team_internal','{{}}')"); os.kill(os.getpid(), signal.SIGKILL)"""
    p = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], cwd=Path(__file__).parents[1])
    assert p.returncode == -signal.SIGKILL and World(tmp_path).records("calendar", N) == {}


def test_parallel_threads_share_one_connection_safely(w, rt):
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(8) as p:
        list(p.map(lambda n: (rt.log("t", n=n), w.documents(N)), range(200)))
    assert len(rt.trace()) == 200 and rt.verify_trace()


def test_log_accepts_a_field_named_kind(rt):
    rt.log("event", kind="court_order"); assert rt.trace()[0]["kind"] == "court_order" and rt.trace()[0]["type"] == "event"


def test_same_effect_under_a_new_id_is_blocked(w):
    for a in ("r1", "r2"): w.record_approval(N, "ap-" + a, a, P, ["n:v1"])
    assert w.apply(D, "r1", P)["committed"]
    with pytest.raises(PolicyError, match="already saved"): w.apply(D, "r2", P)
    assert len(w.records("calendar", D)) == 1
