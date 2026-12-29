"""EVALUATOR ONLY. This is the only module allowed to open reference_evidence.json. Nothing here returns to an agent."""
import json, re
from vaidh.corpus import DATA, jsonl

REF = json.loads((DATA / "research/reference_evidence.json").read_text())
TEXT = {d["document_id"]: d["text"] for d in jsonl(DATA / "documents/judgments.jsonl")}
EV = {e["evidence_id"]: e for e in REF["evidence"]}
QS = {q["question_id"]: q for q in REF["questions"]}


def claims_for(qid: str) -> list:
    """Claim wording only. Labels stay here."""
    return [c["claim"] for c in QS[qid]["checked_claims"]]


def _hit(e: dict, sources: list) -> bool:
    """A reference passage counts as covered when a published claim cites overlapping text of the same document."""
    for s in sources:
        if s["document_id"] != e["document_id"]:
            continue
        if s["start"] is None:
            a, b = " ".join(s["text"].split()).lower(), " ".join(e["text"].split()).lower()
            if s["source_version"] == e["source_version"] and (a in b or b in a):
                return True
        elif min(s["end"], e["end"]) - max(s["start"], e["start"]) > 0:
            return True
    return False


def _paragraph(s: dict) -> dict:
    """Widen an exact quote to the source paragraph that contains it (blank line or numbered paragraph)."""
    if s["start"] is None or s["document_id"] not in TEXT:
        return s
    t = TEXT[s["document_id"]]
    cuts = [0] + [m.start() for m in re.finditer(r"\n\s*\n|\n(?=\s*\(?\d{1,3}[.)]\s)", t)] + [len(t)]
    return {**s, "start": max(c for c in cuts if c <= s["start"]), "end": min(c for c in cuts if c >= s["end"])}


def judged(qid: str, report: dict, llm) -> tuple:
    """Independent model, evaluator side only: does the published report state each required finding in substance?"""
    fs, S = QS[qid]["required_findings"], {"type": "string"}
    out = llm.json("You grade a legal research report against required findings. `covered` only if the published claims or position state the finding in substance, not merely the same topic.",
                   json.dumps({"required": [{"id": f["id"], "finding": next(v for k, v in f.items() if k not in ("id", "evidence_ids") and isinstance(v, str))} for f in fs],
                               "report": {k: report[k] for k in ("position", "competing_interpretation", "offered_passage_assessment", "missing_facts")} | {"claims": [c["claim"] for c in report["claims"]]}}, ensure_ascii=False),
                   {"type": "object", "properties": {"findings": {"type": "array", "items": {"type": "object", "properties": {"id": S, "reason": S, "covered": {"type": "boolean"}}, "required": ["id", "reason", "covered"]}}}, "required": ["findings"]}, "grade_findings")
    return sum(x["covered"] for x in out["findings"] if x["id"] in {f["id"] for f in fs}), len(fs)


def score(qid: str, report: dict, decisions: list) -> dict:
    q, src = QS[qid], [c["source"] for c in report["claims"]]
    need = sorted({i for f in q["required_findings"] for i in f["evidence_ids"]})
    got = [i for i in need if _hit(EV[i], src)]
    src2 = [_paragraph(s) for s in src]
    para = [i for i in need if _hit(EV[i], src2 + report.get("assessed_passages", []))]
    docs = {EV[i]["document_id"] for i in need}
    findings = [f["id"] for f in q["required_findings"] if any(i in got for i in f["evidence_ids"])]
    lab = [c["label"] for c in q["checked_claims"]]
    sup, uns = [d for d, l in zip(decisions, lab) if l == "supported"], [d for d, l in zip(decisions, lab) if l != "supported"]
    n = len(report["claims"]) + len(report["withheld_claims"])
    return {"evidence_coverage": (len(got), len(need)), "paragraph_coverage": (len(para), len(need)), "finding_coverage": (len(findings), len(q["required_findings"])),
            "document_coverage": (len(docs & {s["document_id"] for s in src}), len(docs)),
            "claim_pass_rate": (len(report["claims"]), n), "false_acceptance": (sum(d["decision"] == "accept" for d in uns), len(uns)),
            "false_rejection": (sum(d["decision"] != "accept" for d in sup), len(sup))}
