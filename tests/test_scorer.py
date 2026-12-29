"""Evaluator-only checks. Reference text never leaves this process."""
from experiments import score_research as S


def cite(e, start=None, end=None, doc=None):
    return {"document_id": doc or e["document_id"], "source_version": e["source_version"], "start": e["start"] if start is None else start, "end": e["end"] if end is None else end, "text": e["text"]}


def test_exact_passages_score_full_marks():
    for q in ("R01", "R02"):
        need = {i for f in S.QS[q]["required_findings"] for i in f["evidence_ids"]}
        rep = {"claims": [{"source": cite(S.EV[i])} for i in need], "withheld_claims": []}
        n, d = S.score(q, rep, [{"decision": "uncertain"}] * 9)["evidence_coverage"]
        assert n == d == len(need)


def test_near_miss_and_wrong_document_do_not_count():
    court = [e for e in S.EV.values() if e["document_id"] in S.TEXT]
    assert court
    other = next(iter(S.TEXT))
    for e in court:
        assert not S._hit(e, [cite(e, e["end"], e["end"] + 50)])          # touching but not overlapping
        assert not S._hit(e, [cite(e, max(0, e["start"] - 80), e["start"])])
        assert S._hit(e, [cite(e, e["end"] - 1, e["end"] + 50)])          # one character of overlap counts
        assert not S._hit(e, [cite(e, doc=other if other != e["document_id"] else list(S.TEXT)[1])])


def test_paragraph_widening_stays_inside_one_paragraph():
    for e in [e for e in S.EV.values() if e["document_id"] in S.TEXT]:
        p = S._paragraph(cite(e))
        assert p["start"] <= e["start"] and p["end"] >= e["end"]
