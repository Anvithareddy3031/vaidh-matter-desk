"""Support check used by the memory guard, and the repeated-refusal notice. No API calls."""
import pytest
from vaidh.case_agent import _states
from vaidh.policy import PolicyError
from vaidh.store import Runtime
from vaidh.toolbox import Tool, Toolbox


@pytest.mark.parametrize("text,value,ok", [
    ("Required: invoice and contract.", "contract, invoice", True),
    ("Required: invoice and contract.", "contract, passport", False),
    ("Hearing on 2027-01-10.", "2027-01-10", True),
    ("Room 5 at 000 Main Road.", "5,000", False),            # an amount is not a list
    ("The invoices are late; a contractor called.", "contract, invoice", False),  # whole words only
])
def test_states(text, value, ok):
    assert _states(text, value) is ok


def test_repeated_refusal_is_named(tmp_path):
    def no(x): raise PolicyError("not permitted")
    b = Toolbox(Runtime(tmp_path), [Tool("w", "", {"x": {}}, no, True)], 9)
    r = [b.run([{"tool": "w", "args": {"x": 1}}])[0]["result"] for _ in range(2)]
    assert "Refused" not in r[0] and "Refused 2 times" in r[1]


def test_saved_list_text_equals_the_same_list():
    from vaidh.case_agent import _same
    assert _same("contract, invoice", ["invoice", "contract"]) and _same("invoice and contract", ["contract", "invoice"])
    assert not _same("contract", ["contract", "invoice"]) and not _same("2027-01-10", "2027-01-17") and not _same("5,000", ["5", "000"])
