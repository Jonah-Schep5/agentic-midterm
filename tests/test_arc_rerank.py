"""The single-PI rerank runs on the ARC model through the team builder's client: role "reranker"
on family A, evidence wrapped as untrusted documents, invented citations dropped, and an unscored
candidate falls back to the heuristic rationale."""
from .teams_support import llm_settings

from vtgrants import rerank
from vtgrants.rerank import Candidate, EvidenceItem
from vtgrants.teams.llm import LLM, BuildBudget, ScriptedBackend


def _cands():
    ev = [EvidenceItem("scopus:real", "publication", "Model reduction", 2022, "abstract", 0.8, None)]
    return [Candidate("F-1", "A", "Mathematics", "Professor", 0.8, ev),
            Candidate("F-2", "B", "Physics", "Professor", 0.7,
                      [EvidenceItem("scopus:x", "publication", "t", 2020, "a", 0.5, None)]),
            Candidate("F-3", "C", "Chemistry", "Professor", 0.6,
                      [EvidenceItem("scopus:y", "publication", "u", 2021, "b", 0.45, None)])]


def test_arc_rerank_validates_citations_and_uses_the_reranker_role():
    reply = {"judgements": [
        {"faculty_id": "F-1", "fit_score": 90, "rationale": "Strong.", "citations": ["scopus:real", "scopus:FAKE"]},
        {"faculty_id": "F-2", "fit_score": 85, "rationale": "Invented.", "citations": ["award:nope"]}]}
    be = ScriptedBackend({"reranker": lambda system, user: reply})
    ts = llm_settings()
    out = rerank.arc_rerank({"title": "T", "description": "D"}, _cands(), [], llm=LLM(ts, BuildBudget.from_settings(ts), be))
    role, system, user = be.seen[0]
    assert role == "reranker" and '"judgements"' in system
    assert '<document id="scopus:real">' in user                       # evidence is untrusted data
    by = {c.faculty_id: c for c in out}
    assert by["F-1"].citations == ["scopus:real"] and any("FAKE" in f for f in by["F-1"].flags)
    assert by["F-2"].citations == [] and by["F-2"].fit_score <= 49
    assert any("omitted" in f for f in by["F-3"].flags)                 # heuristic rationale for the rest
    assert [c.faculty_id for c in out][0] == "F-1"


def test_auto_rerank_needs_arc_not_anthropic(monkeypatch):
    import vtgrants.config  # noqa: F401  (loads .env first, so the delenv below sticks)
    for k in ("ARC_LLM_BASE_URL", "ARC_LLM_API_KEY", "VTGRANTS_MODEL_A", "VTGRANTS_MODEL_B"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")                       # no longer what turns the LLM on
    assert not rerank.arc_available()
