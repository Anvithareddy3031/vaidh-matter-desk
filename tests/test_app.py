"""The UI layer: stopping the worker in the middle of a turn, and what the page may show."""
import pytest
import app
from vaidh.story import Story


def ui(monkeypatch, crashes):
    s, calls = app.UIStory.__new__(app.UIStory), []
    def deliver(self, r, delivery_id=None):
        calls.append((r["request_id"], delivery_id))
        if len(calls) <= crashes:
            raise RuntimeError("worker exited")
        return "done"
    monkeypatch.setattr(Story, "deliver", deliver)
    return s, calls


def test_stopped_turn_is_delivered_again_with_the_same_id(monkeypatch):
    s, calls = ui(monkeypatch, 1); s.stopped = True
    assert s.deliver({"request_id": "S01"}, "D1") == "done"
    assert calls == [("S01", "D1")] * 2 and not s.stopped


def test_a_crash_nobody_asked_for_is_not_hidden(monkeypatch):
    s, calls = ui(monkeypatch, 1)
    with pytest.raises(RuntimeError):
        s.deliver({"request_id": "S01"})
    assert len(calls) == 1


def test_only_one_extra_try(monkeypatch):
    s, calls = ui(monkeypatch, 5); s.stopped = True
    with pytest.raises(RuntimeError):
        s.deliver({"request_id": "S01"})
    assert len(calls) == 2


def test_steps_name_the_refusal_and_the_receipt():
    t = app.steps([{"type": "action", "status": "blocked", "reason": "approval is stale"}, {"type": "worker", "event": "killed"}, {"type": "recovery", "found_receipt": True}])
    assert [x["tone"] for x in t] == ["bad", "bad", "ok"] and all(x["key"] for x in t) and "did not write again" in t[2]["text"]


def test_receipt_wording_changes_when_nothing_was_saved():
    assert "nothing had been saved" in app.steps([{"type": "recovery", "found_receipt": False}])[0]["text"]


def test_turns_follow_snapshots():
    assert [len(x) for x in app.turns([{"type": "event"}, {"type": "snapshot"}, {"type": "route"}, {"type": "verify"}, {"type": "snapshot"}])] == [1, 2]
