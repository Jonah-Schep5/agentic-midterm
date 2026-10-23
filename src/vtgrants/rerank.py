"""Rerank the top retrieved faculty for one opportunity.

LLM mode reads the solicitation plus each candidate's evidence and returns a fit score, a 2-3
sentence rationale, and citations. It runs on the ARC-hosted model the team builder uses
(`arc_rerank`, role "reranker" on family A, JSON validated against `RerankOutput`). The older
Anthropic path (`llm_rerank`) is kept only as an explicit opt-in (`--rerank claude`).
Either way, citations are validated against the evidence IDs we supplied; anything else is
dropped and flagged, so the model can never introduce evidence that is not in the database.

Heuristic mode (no LLM configured) produces an extractive rationale from the same evidence.
"""
from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

log = logging.getLogger(__name__)


@dataclass
class EvidenceItem:
    item_id: str       # pub_id or award_id
    kind: str          # publication | funded award
    title: str
    year: int | None
    text: str          # abstract excerpt
    sim: float
    url: str | None
    keywords: str = ""


@dataclass
class Candidate:
    faculty_id: str
    name: str
    department: str
    rank: str
    sim_score: float
    evidence: list[EvidenceItem]
    honors: list[str] = field(default_factory=list)
    fit_score: float | None = None
    rationale: str | None = None
    citations: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)


class Judgement(BaseModel):
    faculty_id: str
    fit_score: int = Field(description="0-100 fit of this person as PI for the solicitation")
    rationale: str = Field(description="2-3 sentences grounded only in the cited evidence")
    citations: list[str] = Field(description="evidence item IDs (exactly as given) that support the rationale")


class RerankOutput(BaseModel):
    judgements: list[Judgement]


SYSTEM = """You help a university research office identify candidate principal investigators for a funding solicitation.
For each candidate you receive their evidence: publications and funded awards stored in our database, each with an ID.
Rules:
- Judge scientific fit between the solicitation's research focus and the candidate's evidence. Do not reward seniority, citation counts or honors beyond a tie-breaker.
- The rationale must be 2-3 sentences and refer only to the listed evidence. Never mention papers, awards, skills or facts that are not in the evidence.
- citations must contain only evidence IDs copied exactly from that candidate's list (1-3 IDs). If nothing is relevant, give a low score and an empty list.
- fit_score: 80-100 strong direct match; 50-79 related/adjacent; below 50 weak.
- Return one judgement per candidate, using the candidate's faculty_id."""

RERANK_VERSION = "rerank-v1"
# the ARC models are not schema-constrained, so the reply shape is spelled out
ARC_FORMAT = ('Return {"judgements": [{"faculty_id": str, "fit_score": int 0-100, "rationale": str, '
              '"citations": [evidence id, ...]}]}.')


def _format(opp: dict, cands: list[Candidate], flags: list[str], wrap=None) -> str:
    """The user prompt. `wrap(id, text)` marks evidence as untrusted data (the ARC path)."""
    parts = [f"SOLICITATION: {opp['title']}\nAgency: {opp.get('agency')}  Program: {opp.get('program') or ''}",
             f"Description:\n{(opp.get('description') or '')[:6000]}"]
    if opp.get("eligibility_text"):
        parts.append(f"Eligibility:\n{opp['eligibility_text'][:1500]}")
    if flags:
        parts.append("Notes: " + "; ".join(flags))
    parts.append("\nCANDIDATES:")
    for c in cands:
        ev = "\n".join(f"  [{e.item_id}] ({e.kind}, {e.year}) " + (wrap(e.item_id, f"{e.title} :: {e.text[:500]}")
                       if wrap else f"{e.title} :: {e.text[:500]}") for e in c.evidence)
        parts.append(f"faculty_id={c.faculty_id} | {c.name} | {c.rank}, {c.department}"
                     + (f" | honors: {', '.join(c.honors[:3])}" if c.honors else "") + f"\n{ev}")
    return "\n\n".join(parts)


def arc_available() -> bool:
    """True when the ARC endpoint and models are configured (the same check the team builder uses)."""
    from .teams.settings import get_team_settings
    return not get_team_settings().llm_problems()


def arc_model() -> str:
    from .teams.llm import ROLE_SLOT
    from .teams.settings import get_team_settings
    ts = get_team_settings()
    return (ts.model_a if ROLE_SLOT["reranker"] == "A" else ts.model_b).model


def arc_rerank(opp: dict, cands: list[Candidate], flags: list[str], llm=None) -> list[Candidate]:
    """Rerank on ARC through the team builder's client, which budgets, logs and validates the call."""
    from .teams.llm import LLM, BuildBudget, untrusted
    from .teams.settings import get_team_settings
    if llm is None:
        ts = get_team_settings()
        llm = LLM(ts, BuildBudget.from_settings(ts))
    out = llm.json_call("reranker", RERANK_VERSION, f"{SYSTEM}\n{ARC_FORMAT}",
                        _format(opp, cands, flags, wrap=untrusted), RerankOutput)
    return _apply(opp, cands, out.judgements)


def claude_available() -> bool:
    try:
        import anthropic  # noqa: F401
    except ImportError:
        return False
    return bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN") or os.getenv("ANTHROPIC_PROFILE"))


def llm_rerank(opp: dict, cands: list[Candidate], model: str, flags: list[str]) -> list[Candidate]:
    """Opt-in Anthropic path (`--rerank claude`); the default LLM path is `arc_rerank`."""
    import anthropic
    client = anthropic.Anthropic()
    resp = client.messages.parse(
        model=model, max_tokens=16000, system=SYSTEM,
        output_config={"effort": "medium"},
        messages=[{"role": "user", "content": _format(opp, cands, flags)}],
        output_format=RerankOutput,
    )
    if resp.stop_reason == "refusal" or resp.parsed_output is None:
        raise RuntimeError(f"LLM rerank returned no parsed output (stop_reason={resp.stop_reason})")
    return _apply(opp, cands, resp.parsed_output.judgements)


def _apply(opp: dict, cands: list[Candidate], judgements: list[Judgement]) -> list[Candidate]:
    """Attach the model's judgements, keeping only citations from each candidate's own evidence."""
    by_id = {j.faculty_id: j for j in judgements}
    for c in cands:
        j = by_id.get(c.faculty_id)
        if j is None:
            heuristic_rerank(opp, [c])
            c.flags.append("LLM omitted this candidate; heuristic rationale used")
            continue
        valid = {e.item_id for e in c.evidence}
        cites = [x for x in j.citations if x in valid]
        dropped = [x for x in j.citations if x not in valid]
        if dropped:
            c.flags.append(f"dropped {len(dropped)} citation(s) not in evidence: {dropped}")
        c.fit_score = float(max(0, min(100, j.fit_score)))
        c.rationale = j.rationale.strip()
        c.citations = cites
        if not cites and c.fit_score >= 50:
            c.flags.append("rationale has no valid citation; treat with caution")
            c.fit_score = min(c.fit_score, 49.0)
    return sorted(cands, key=lambda c: (-(c.fit_score or 0), -c.sim_score))


STOP = set("""a an the and or of for to in on with by from at as is are be this that these those we our their its
using use based study studies research project new novel approach approaches analysis data model models
program programs proposal proposals support funding award awards investigator investigators will can may
""".split())


def _terms(s: str) -> set[str]:
    return {t for t in re.findall(r"[a-z][a-z\-]{3,}", s.lower()) if t not in STOP}


def heuristic_rerank(opp: dict, cands: list[Candidate]) -> list[Candidate]:
    grant_terms = _terms(f"{opp['title']} {opp.get('description') or ''}")
    for c in cands:
        top = c.evidence[:3]
        c.citations = [e.item_id for e in top[:2]]
        kw = []
        for e in top:
            for k in re.split(r";\s*", e.keywords or ""):
                k = k.strip()
                if k and _terms(k) and _terms(k) <= grant_terms and k.lower() not in (x.lower() for x in kw):
                    kw.append(k)
        if not kw:
            shared = _terms(" ".join(e.title for e in top)) & grant_terms
            kw = sorted(shared, key=len, reverse=True)[:4]
        ev = "; ".join(f"\"{e.title}\" ({e.kind}, {e.year})" for e in top[:2])
        # linear map of the blended similarity; 0.40 ~ unrelated, 0.70 ~ near-identical topic
        c.fit_score = round(100 * max(0.0, min(1.0, (c.sim_score - 0.40) / 0.30)), 1)
        c.rationale = (f"Closest evidence: {ev}. "
                       + (f"Overlapping topics: {', '.join(kw[:5])}. " if kw else "")
                       + "Score is embedding similarity only (no LLM review).")
    return sorted(cands, key=lambda c: -c.sim_score)
