"""Justification writer and provenance validator (R24, R25, R40).

Prose is written only after the verifier picks a team. Every claim is a (member, text,
record id, quoted span) tuple. Numbers shown to the user are templated from the database, not
written by a model; any number that does appear in a claim must match the member's stored
metrics or the cited span. A failed check blocks the output.

Held-out checks (never described in any agent prompt): the cited record must be linked in the
graph to the member it is cited for, and a fresh-context judge on the other model family
decides whether each span supports its claim.
"""
from __future__ import annotations

import re

from .coverage import check_provenance
from .graph import Graph
from .llm import LLM, looks_injected, untrusted
from .review import support_judge
from .schemas import Claim, Competency, CoverageEntry, Justification

WRITER_VERSION = "writer-v2"
WRITER_SYSTEM = """Write the justification for a grant team as a list of short claims, one or more per member.
Each claim says what a member's published work (a publication) or funded work (a funded award) shows about one required competency, and must cite the record_id and copy the span exactly as given in the evidence list.
Do not write any numbers (metrics are shown separately from the database). Do not mention anything not in the evidence.
Return {"claims": [{"member": faculty_id, "competency_id": str, "text": str, "record_id": str, "span": str}]}."""

NUM_RE = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")


def is_publication(record_id: str) -> bool:
    return record_id.startswith(("scopus:", "openalex:"))  # everything else is an award (Graph.record)


def template_justification(team: list[str], matrix: dict[str, dict[str, CoverageEntry]],
                           comps: list[Competency], metrics: dict[str, dict]) -> Justification:
    names = {c.id: c.name for c in comps}
    claims = []
    for f in sorted(team):
        for cid, e in sorted(matrix.get(f, {}).items()):
            if e.covered:
                work = "published" if is_publication(e.record_id) else "funded"
                claims.append(Claim(member=f, competency_id=cid, record_id=e.record_id, span=e.span,
                                    text=f"{metrics[f]['name']}'s {work} work addresses {names.get(cid, cid)}."))
    return Justification(claims=claims)


def llm_justification(llm: LLM, team: list[str], matrix: dict[str, dict[str, CoverageEntry]],
                      comps: list[Competency], metrics: dict[str, dict], roles: dict[str, str],
                      leader_reason: str) -> Justification:
    names = {c.id: c.name for c in comps}
    lines = [f"Team leader: {leader_reason}"]
    for f in sorted(team):
        lines.append(f"\nmember {f}: {metrics[f]['name']}, {roles.get(f)}, {metrics[f]['department']}")
        for cid, e in sorted(matrix.get(f, {}).items()):
            if e.covered:
                kind = "publication" if is_publication(e.record_id) else "funded award"
                lines.append(f"  {cid} ({names.get(cid)}) {kind} {e.record_id}: " + untrusted(e.record_id, e.span))
    return llm.json_call("writer", WRITER_VERSION, WRITER_SYSTEM, "\n".join(lines), Justification)


def metric_values(m: dict) -> set[str]:
    vals = set()
    for k in ("h5_index", "h_index", "citation_count", "pi_awards", "copi_awards", "active_awards", "last_pub_year"):
        v = m.get(k)
        if v is not None:
            vals.add(str(int(v)))
    if m.get("top_quartile_pct") is not None:
        vals.add(f"{m['top_quartile_pct']:.0f}")
    return vals


def validate(j: Justification, team: list[str], graph: Graph, metrics: dict[str, dict],
             llm: LLM | None, writer_family: str | None,
             drop_unsupported: bool = False) -> tuple[list[str], list[dict]]:
    """Returns (blocking failures, per-claim check log).

    drop_unsupported: for the template justification, whose claims restate coverage entries code
    already verified, a claim the support judge rejects is marked `dropped` in the check log instead
    of blocking the output; the output still blocks if a member is left with no supported claim."""
    failures, checks = [], []
    t = set(team)
    covered_members = set()
    for i, c in enumerate(j.claims):  # deterministic checks first; the first failing check is recorded
        why = None
        if c.member not in t:
            why = f"claim about {c.member}, who is not on the team"
        else:
            # span must occur verbatim in the record, and the record must be linked to this member
            why = check_provenance(graph, c.member, c.record_id, c.span)
        if not why and looks_injected(c.text):
            why = "claim text contains instruction-like content"
        if not why:
            # any number in the prose must be a stored metric of this member or appear in the quoted span
            allowed = metric_values(metrics[c.member]) | set(NUM_RE.findall(c.span))
            bad = [n.replace(",", "") for n in NUM_RE.findall(c.text) if n.replace(",", "") not in
                   {a.replace(",", "") for a in allowed}]
            if bad:
                why = f"number(s) {bad} in generated text do not match the database or the cited span"
        checks.append({"i": i, "member": c.member, "record_id": c.record_id, "ok": why is None, "check": why or "ok"})
        if why:
            failures.append(f"claim {i} ({c.member}, {c.record_id}): {why}")
        else:
            covered_members.add(c.member)
    # held-out support judgment, on a family other than the writer's
    if llm is not None and llm.available and not failures:
        judge_family = llm.spec("support_judge").family
        if writer_family is not None and judge_family == writer_family:
            failures.append("support judge would share the writer's model family (R27)")
        else:
            pairs = [(c.text, c.span, (graph.record(c.record_id) or {}).get("title", "")) for c in j.claims]
            for (ok, reason), chk in zip(support_judge(llm, pairs), checks):
                chk["support"] = {"supported": ok, "reason": reason}
                if not ok and drop_unsupported:
                    chk["dropped"] = True
                elif not ok:
                    failures.append(f"claim {chk['i']} ({chk['member']}): span does not support claim: {reason}")
            # a member counts as justified when at least one of their claims passed every check
            covered_members = {chk["member"] for chk in checks
                               if chk["ok"] and chk.get("support", {}).get("supported", True)}
    missing = sorted(t - covered_members)  # every member needs at least one claim that survived
    if missing:
        failures.append(f"members without a validated claim: {missing}")
    return failures, checks
