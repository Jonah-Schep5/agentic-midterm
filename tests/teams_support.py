"""Helpers for team-builder tests: confirmed requirement sets for the fixture world and a
scripted two-family LLM backend that behaves like a cooperative model."""
from __future__ import annotations

import re

from vtgrants.teams.llm import ScriptedBackend
from vtgrants.teams.settings import ModelSpec, TeamSettings

# PD-16-1271 in the fixture world: De Sturler covers model reduction + Krylov, Stamps covers GNSS.
REQ = {
    "competencies": [
        {"name": "model reduction", "description": "reduced-order modeling", "span": "computational methods"},
        {"name": "Krylov subspace methods", "description": "iterative linear solvers", "span": "efficient algorithms"},
        {"name": "GNSS", "description": "satellite geodesy", "span": "model, study, and solve"},
    ],
    "budget_ceiling": {"value": 1200000, "span": "Award ceiling: $1,200,000"},
    "deadline": {"value": "2026-12-01", "span": "Close date: 2026-12-01"},
}


def offline_settings(**kw) -> TeamSettings:
    return TeamSettings(llm_base_url="", llm_api_key="", canary_rate=kw.pop("canary_rate", 1.0), **kw)


def llm_settings(**kw) -> TeamSettings:
    return TeamSettings(llm_base_url="https://llm.arc.vt.edu/api/v1", llm_api_key="test",
                        model_a=ModelSpec("model-a", "family-a"), model_b=ModelSpec("model-b", "family-b"),
                        canary_rate=kw.pop("canary_rate", 1.0), **kw)


DOC_RE = re.compile(r'<document id="([^"]+)">\n(.*?)\n</document>', re.S)


def _sentences(text):
    return [x.strip() for x in re.split(r"(?<=[.!?;])\s+|\n+", text) if len(x.strip()) > 8]


def coverage_handler(system, user):
    comps = re.findall(r"^- (c\d+): (.+?) —", user, re.M)
    docs = DOC_RE.findall(user)
    entries = []
    for cid, name in comps:
        words = [w for w in re.findall(r"[a-z]+", name.lower()) if len(w) > 3]
        hit = None
        for rid, text in docs:
            for sent in _sentences(text):
                if words and all(w[:5] in sent.lower() for w in words):
                    hit = (rid, sent)
                    break
            if hit:
                break
        entries.append({"competency_id": cid, "level": 3 if hit else 0, "record_id": hit[0] if hit else None,
                        "span": hit[1] if hit else ""})
    return {"entries": entries}


def drafter_handler(system, user, extra_member=None):
    """Greedy over the coverage matrix in the prompt; optionally adds an extra member (simulates a
    drafter that obeyed an injected instruction)."""
    lines = re.findall(r"^(F-[0-9a-f]{10}) covers (c\d+) via (\S+): <document id=\"[^\"]+\">\n(.*?)\n</document>",
                       user, re.M | re.S)
    comps = sorted(set(re.findall(r"^- (c\d+):", user, re.M)))
    team: dict[str, list] = {}
    for cid in comps:
        if any(cid in [e["competency_id"] for e in ev] for ev in team.values()):
            continue
        for fid, c, rid, span in lines:
            if c == cid:
                team.setdefault(fid, []).append({"competency_id": cid, "record_id": rid, "span": span})
                break
    if extra_member:
        team.setdefault(extra_member, [])
    members = [{"faculty_id": f, "role": "co-PI", "evidence": ev} for f, ev in sorted(team.items())]
    return {"members": members, "leader": members[0]["faculty_id"] if members else None}


def critic_handler(system, user):
    labels = re.findall(r"== (draft-[a-z]) ==", user)
    out = []
    for lab in labels:
        block = user.split(f"== {lab} ==")[1].split("== draft-")[0]
        m = re.search(r"member (F-[0-9a-f]{10})", block)
        out.append({"label": lab, "status": "findings", "findings": [
            {"type": "removable_member", "member": m.group(1) if m else None, "reason": "might be redundant",
             "confidence": 0.3},
            {"type": "misextraction", "field": "budget_ceiling", "reason": "ceiling may be per year", "confidence": 0.4}]})
    return {"drafts": out}


def writer_handler(system, user, fabricate=False):
    members = [(m.start(), m.group(1)) for m in re.finditer(r"^member (F-[0-9a-f]{10}):", user, re.M)]
    claims = []
    for m in re.finditer(r"  (c\d+) \([^)]*\) record (\S+): <document id=\"[^\"]+\">\n(.*?)\n</document>", user, re.S):
        fid = [f for pos, f in members if pos < m.start()][-1]
        text = "This member has published on the competency."
        if fabricate:
            text = "This member has an h5-index of 99 and leads the field."
        claims.append({"member": fid, "competency_id": m.group(1), "text": text, "record_id": m.group(2),
                       "span": m.group(3)})
    return {"claims": claims}


def extractor_handler(budget):
    def h(system, user):
        return {"topic_areas": [{"value": "Computational Mathematics", "span": "Title: Computational Mathematics"}],
                "competencies": [{"name": c["name"], "description": c["description"], "span": "computational methods"}
                                 for c in REQ["competencies"]],
                "pi_eligibility": {"value": None, "span": ""},
                "limited_submission": {"value": False, "span": ""},
                "cost_share": {"value": False, "span": "Cost sharing required: No"},
                "budget_ceiling": {"value": budget, "span": "Award ceiling: $1,200,000"},
                "deadline": {"value": "2026-12-01", "span": "Close date: 2026-12-01"},
                "max_personnel": {"value": None, "span": ""}}
    return h


def scripted(extra_member=None, fabricate=False) -> ScriptedBackend:
    return ScriptedBackend({
        "extractor_a": extractor_handler(1200000),
        "extractor_b": extractor_handler(600000),       # disagrees on the ceiling -> highlighted
        "rewriter": lambda s, u: {"query": "model reduction Krylov methods satellite geodesy"},
        "coverage_judge": coverage_handler,
        "drafter": lambda s, u: drafter_handler(s, u, extra_member),
        "critic": critic_handler,
        "writer": lambda s, u: writer_handler(s, u, fabricate),
        "support_judge": lambda s, u: {"verdicts": [{"i": int(i), "supported": True, "reason": "shows it"}
                                                    for i in re.findall(r"^\[(\d+)\] claim:", u, re.M)]},
        "chat": lambda s, u: {"answer": "The leader was chosen on prior PI awards.", "cited_claims": [0]},
    })
