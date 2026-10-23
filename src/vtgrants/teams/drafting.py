"""Independent drafts and their anonymization (R36, R37).

Each drafter gets the same requirement set, coverage matrix and candidate pool and never sees
another drafter's output. Every draft uses one schema (members + (competency, record, span)
triples). Before critique, drafts are rendered through one template that drops roles and the
leader (both are decided in code later) and labeled draft-a, draft-b, ... by a shuffle seeded
on the build id; only the orchestrator keeps the label-to-source map.
"""
from __future__ import annotations

import json
import random
from typing import Optional

from pydantic import BaseModel, Field

from .constraints import Problem
from .graph import Graph
from .llm import LLM, BuildBudget, untrusted
from .retrieval import query_publications
from .schemas import Competency, CoverageEntry, Draft, DraftMember, Evidence

DRAFT_VERSION = "draft-v2"


def evidence_for(fid: str, matrix: dict[str, dict[str, CoverageEntry]]) -> list[Evidence]:
    return [Evidence(competency_id=c, record_id=e.record_id, span=e.span)
            for c, e in sorted(matrix.get(fid, {}).items()) if e.covered]


def draft_from_team(team: list[str], matrix: dict[str, dict[str, CoverageEntry]]) -> Draft:
    return Draft(members=[DraftMember(faculty_id=f, evidence=evidence_for(f, matrix)) for f in sorted(team)])


def greedy_draft(p: Problem) -> Draft | None:
    """Fallback second drafter when no LLM is available: greedy set cover, then pruning.
    A different algorithm from CP-SAT, so it fails in different ways."""
    team = sorted(p.pinned & set(p.pool))
    pool = [f for f in p.pool if f not in p.excluded]
    while p.uncovered(set(team)) or not set(team) & p.pi_eligible:
        need = set(p.uncovered(set(team)))
        # pick whoever covers the most still-missing competencies; ties go to a PI-eligible
        # member while there is none, then to the higher value, then to the earlier id
        best = max((f for f in pool if f not in team),
                   key=lambda f: (len(p.cover.get(f, set()) & need), not (set(team) & p.pi_eligible) and f in p.pi_eligible,
                                  p.value(f), [-ord(ch) for ch in f]), default=None)
        if best is None or (not p.cover.get(best, set()) & need and set(team) & p.pi_eligible):
            return None
        team.append(best)
    for f in sorted(team, key=lambda f: (p.value(f), f)):  # prune: drop the weakest member whose removal keeps the team acceptable
        if f not in p.pinned and not p.check([g for g in team if g != f]):
            team.remove(f)
    return Draft(members=[DraftMember(faculty_id=f) for f in sorted(team)])


class DrafterReply(BaseModel):
    tool: Optional[str] = None
    faculty_id: Optional[str] = None
    contains: str = ""
    members: list[DraftMember] = Field(default_factory=list)
    leader: Optional[str] = None


DRAFT_SYSTEM = """You draft a grant team from a candidate pool of university faculty.
Goal: the SMALLEST team that (1) covers every required competency at least once, counting only coverage-matrix entries listed for that member (competencies marked with the same any-of group are alternatives: covering ONE of them covers the group), (2) includes at least one member marked PI-eligible, (3) has no more members than the size limit, (4) includes every retained member and no removed member. Among equally small teams prefer stronger, more recent evidence.
Do not add anyone who does not cover a competency that no other member covers.
Reply with JSON, either a draft:
{"members": [{"faculty_id": str, "role": "PI"|"co-PI"|"senior personnel", "evidence": [{"competency_id": str, "record_id": str, "span": str}]}], "leader": faculty_id}
where every evidence triple is copied from the coverage matrix (or from records you retrieved), or, to read more of a candidate's publications first (at most twice):
{"tool": "query_publications", "faculty_id": str, "contains": str}
No prose outside the JSON."""


def _pool_table(p: Problem, metrics: dict[str, dict]) -> str:
    rows = ["faculty_id | name | department | career stage | PI-eligible | h5 | recency | top-quartile % | prior PI awards | active awards"]
    for f in p.pool:
        m = metrics[f]
        rows.append(f"{f} | {m['name']} | {m['department']} | {m['career_stage']} | "
                    f"{'yes' if f in p.pi_eligible else 'no'} | {m.get('h5_index')} | {m.get('recency')} | "
                    f"{m.get('top_quartile_pct')} | {m['pi_awards']} | {m['active_awards']}")
    return "\n".join(rows)


def _matrix_text(p: Problem, matrix: dict[str, dict[str, CoverageEntry]]) -> str:
    lines = []
    for f in p.pool:
        ents = [e for _, e in sorted(matrix.get(f, {}).items()) if e.covered]
        for e in ents:
            lines.append(f"{f} covers {e.competency_id} via {e.record_id}: " + untrusted(e.record_id, e.span))
    return "\n".join(lines) or "(no covered entries)"


def llm_draft(llm: LLM, graph: Graph, budget: BuildBudget, comps: list[Competency], p: Problem,
              matrix: dict[str, dict[str, CoverageEntry]], metrics: dict[str, dict], narrative: str,
              feedback: list[str] | None = None, tool_log: list | None = None) -> Draft:
    comp_txt = "\n".join(f"- {c.id}: {c.name}" + (f" [any-of group: {c.group}]" if c.group else "") for c in comps)
    user = (f"Required competencies:\n{comp_txt}\n\nSize limit: {p.max_size}. Retained members: "
            f"{sorted(p.pinned) or 'none'}. Removed members: {sorted(p.excluded) or 'none'}.\n\n"
            f"Candidate pool (canonical order):\n{_pool_table(p, metrics)}\n\n"
            f"Coverage matrix (verified entries only):\n{_matrix_text(p, matrix)}\n\n"
            f"Collaboration context:\n{narrative}")
    if feedback:
        user += "\n\nYour previous draft failed verification. Findings (source not disclosed):\n- " + "\n- ".join(feedback)
    extra = ""
    for _ in range(3):  # at most two tool calls, then a draft must be returned
        r = llm.json_call("drafter", DRAFT_VERSION, DRAFT_SYSTEM, user + extra, DrafterReply)
        if r.tool == "query_publications" and r.faculty_id and tool_log is not None and len(tool_log) < 2:
            res = query_publications(graph, budget, r.faculty_id, set(p.pool), contains=r.contains)
            tool_log.append({"faculty_id": r.faculty_id, "contains": r.contains, "returned": [x["record_id"] for x in res]})
            extra += f"\n\nquery_publications({r.faculty_id!r}, {r.contains!r}) returned:\n" + "\n".join(
                untrusted(x["record_id"], f"{x['title']} ({x['year']})\n{x['abstract']}") for x in res)
            continue
        if r.members:
            return Draft(members=r.members, leader=r.leader)
        extra += "\n\nReturn a draft now (tool budget exhausted)."
    raise ValueError("drafter returned no draft")


# ------------------------------------------------------------------ anonymization (R37)
def render(d: Draft) -> dict:
    """The common template: members and evidence in canonical order; no roles, no leader."""
    return {"members": [{"faculty_id": m.faculty_id,
                         "evidence": sorted([e.model_dump() for e in m.evidence],
                                            key=lambda e: (e["competency_id"], e["record_id"] or ""))}
                        for m in sorted(d.members, key=lambda m: m.faculty_id)]}


def anonymize(drafts: dict[str, Draft], build_id: str, round_no: int) -> tuple[dict[str, dict], dict[str, str]]:
    sources = sorted(drafts)
    # seeded on the build and round: the label order is reproducible, yet the critic cannot learn
    # that draft-a is always the optimizer's
    random.Random(f"{build_id}:{round_no}").shuffle(sources)
    mapping = {f"draft-{chr(97 + i)}": src for i, src in enumerate(sources)}
    return {lab: render(drafts[src]) for lab, src in mapping.items()}, mapping


def narrative_context(graph: Graph, pool: list[str]) -> str:
    ps = set(pool)
    lines = []
    for f in pool:
        co = graph.coauthors(f, ps)
        if co:
            lines.append(f"{f} has co-authored with " + ", ".join(f"{g} ({n} papers)" for g, n in sorted(co.items())))
    return "\n".join(lines) or "(no co-authorship ties within the pool)"


def draft_json(d: Draft) -> str:
    return json.dumps(render(d), sort_keys=True)
