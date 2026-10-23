"""Falsifying critique (R38), the held-out support judge (R40) and the verifier (R39).

The critic is asked to break each anonymized draft, not to review it. Each finding must name a
member, record or field so code can check it. Code confirms what it can; only confirmed
findings change anything. The verifier, never agent agreement, decides release.
"""
from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
import sqlite3
from datetime import datetime

from pydantic import BaseModel, Field

from .constraints import Problem
from .coverage import check_provenance
from .graph import Graph
from .llm import LLM, untrusted
from .schemas import Critique, CoverageEntry, Draft, DraftCritique, Finding, RequirementSet

CRITIC_VERSION = "critic-v3"
SUPPORT_VERSION = "support-v5"

CRITIC_SYSTEM = """You are a skeptic. Your job is to FALSIFY each draft grant team, not to review or approve it.
For each draft, try to find:
(a) weakest_evidence: the member whose competency evidence is weakest, with the record_id that shows it;
(b) removable_member: any member whose removal still leaves every competency covered and a PI-eligible member (competencies sharing an any_of_group are alternatives: one of them covered is enough);
(c) misextraction: a requirement field whose value contradicts the solicitation text it was read from (shown as
    "<field>_source"; give the field name). Judge only against that text and today's date, never by how plausible
    the value seems: program announcements commonly stay open for up to three years;
(d) unsupported_span: any cited span that does not actually show the competency it is cited for (give member, record_id, competency_id).
Every finding must reference a member id, record id or field name. Give your confidence (0-1).
If you find nothing, say so with status "no_falsifying_evidence"; if you cannot judge, use status "abstain" with a reason. Neither is approval.
Return {"drafts": [{"label": str, "status": "findings"|"no_falsifying_evidence"|"abstain", "abstain_reason": str,
  "findings": [{"type": str, "member": str|null, "record_id": str|null, "field": str|null, "competency_id": str|null, "reason": str, "confidence": number}]}]}"""


def critique(llm: LLM, graph: Graph, rs: RequirementSet, labeled: dict[str, dict], metrics: dict[str, dict]) -> Critique:
    """One fresh critic context per round: requirement set + current anonymized drafts only."""
    req = {"competencies": [{"id": c.id, "name": c.name, "span": c.span, **({"any_of_group": c.group} if c.group else {})}
                            for c in rs.competencies],
           "pi_eligibility": rs.pi_eligibility.value, "pi_allowed_stages": rs.pi_allowed_stages,
           "max_personnel": rs.max_personnel.value, "budget_ceiling": rs.budget_ceiling.value,
           "deadline": rs.deadline.value, "limited_submission": rs.limited_submission.value,
           "cost_share": rs.cost_share.value}
    for f in ("pi_eligibility", "max_personnel", "budget_ceiling", "deadline", "limited_submission", "cost_share"):
        if getattr(rs, f).span:
            req[f"{f}_source"] = getattr(rs, f).span
    parts = [f"Today is {graph.today.isoformat()}.\nRequirement set:\n{req}"]
    for lab in sorted(labeled):
        d = labeled[lab]
        lines = [f"== {lab} =="]
        for m in d["members"]:
            mm = metrics.get(m["faculty_id"], {})
            lines.append(f"member {m['faculty_id']} ({mm.get('career_stage')}, {mm.get('department')})")
            for e in m["evidence"]:
                r = graph.record(e["record_id"]) or {"title": "?", "abstract": ""}
                lines.append(f"  {e['competency_id']} <- {e['record_id']} \"{r['title']}\" cited span: "
                             + untrusted(e["record_id"], e["span"]))
        parts.append("\n".join(lines))
    return llm.json_call("critic", CRITIC_VERSION, CRITIC_SYSTEM, "\n\n".join(parts), Critique)


# ------------------------------------------------------------------ support judge (held out of agent prompts)
class _Verdict(BaseModel):
    i: int
    supported: bool
    reason: str = ""


class _Verdicts(BaseModel):
    verdicts: list[_Verdict] = Field(default_factory=list)


SUPPORT_SYSTEM = """For each numbered pair, decide whether the quoted span, taken from the named record, actually supports the claim.
A span supports a claim only if a careful reader of the span alone would accept the claim. Topical overlap is not support.
When the claim names a research field followed by the settings or examples that field spans (e.g. "magnetized plasmas in the laboratory, space, and astrophysical environments"), that list describes the field's scope, not conditions: the span supports the claim if it shows the work is in that field.
When the claim names an area as a list of parts joined by "and" or commas (e.g. "data collection, analysis, and interpretation", "stellar astronomy and astrophysics", "augmentative and alternative communication and signed languages", "computational plasma physics and AI/ML methods"), a team covers that area jointly: the span supports the claim if it shows substantive work in at least one listed part. A qualifier shared by the parts still applies to each part: "astronomical instrumentation and tools" needs instrumentation or tools for astronomy (a particle-physics detector is not enough), and "data collection, analysis, and interpretation" needs work on data.
Every other part of the claim must be supported.
Return {"verdicts": [{"i": int, "supported": bool, "reason": str}]}."""


class SupportCache:
    """Persisted support-judge verdicts (table support_cache). A (claim, span, record) is judged once
    per judge and prompt version; later rounds and later builds reuse the verdict, so the same
    evidence is withdrawn (or kept) on every run instead of depending on a fresh model call."""

    def __init__(self, con: sqlite3.Connection | None, llm: LLM | None):
        self.con = con
        self.judge = (f"{llm.spec('support_judge').model}:{SUPPORT_VERSION}:{llm.thinking('support_judge')}"
                      f":v{max(1, llm.s.support_votes)}" if llm is not None and llm.available else None)

    def key(self, claim: str, span: str, title: str) -> str:
        return hashlib.sha1(json.dumps([self.judge, claim, span, title]).encode()).hexdigest()

    def get(self, claim: str, span: str, title: str) -> tuple[bool, str] | None:
        if self.con is None or self.judge is None:
            return None
        row = self.con.execute("SELECT supported, reason FROM support_cache WHERE key=?",
                               (self.key(claim, span, title),)).fetchone()
        return (bool(row[0]), row[1]) if row else None

    def put(self, claim: str, span: str, title: str, verdict: tuple[bool, str]) -> None:
        if self.con is None or self.judge is None:
            return
        self.con.execute("INSERT INTO support_cache VALUES (?,?,?,?,?) ON CONFLICT DO NOTHING",
                         (self.key(claim, span, title), self.judge, int(verdict[0]), verdict[1],
                          datetime.now().isoformat(timespec="seconds")))
        self.con.commit()


def span_claim(comp_names: dict[str, str], competency_id: str) -> str:
    return f"The author's work addresses {comp_names.get(competency_id, competency_id)}."


def support_judge(llm: LLM, pairs: list[tuple[str, str, str]], cache: SupportCache | None = None) -> list[tuple[bool, str]]:
    """pairs: (claim, span, record title). Runs in a fresh context on the family that did not
    write the claims. Cached verdicts are reused; only uncached pairs reach the model."""
    if not pairs:
        return []
    out: dict[int, tuple[bool, str]] = {}
    for i, pr in enumerate(pairs):
        hit = cache.get(*pr) if cache else None
        if hit is not None:
            out[i] = hit
    todo = [i for i in range(len(pairs)) if i not in out]
    if todo:
        votes = max(1, llm.s.support_votes)
        ballots = _support_votes(llm, pairs, todo, votes)
        for i in todo:
            got = ballots.get(i, [])
            if not got:  # not cached: a missing verdict is a judge failure, not a judgment
                out[i] = (False, "judge returned no verdict")
                continue
            yes = [r for ok, r in got if ok]
            no = [r for ok, r in got if not ok]
            side = yes if len(yes) > len(no) else no  # a tie is not support
            out[i] = (side is yes, side[0] if votes == 1 else f"{side[0]} ({len(side)} of {len(got)} votes)")
            if cache and len(side) > votes // 2:  # only a majority of the configured votes is final
                cache.put(*pairs[i], out[i])
    return [out[i] for i in range(len(pairs))]


def _support_votes(llm: LLM, pairs: list[tuple[str, str, str]], todo: list[int],
                   votes: int) -> dict[int, list[tuple[bool, str]]]:
    """Each vote is one judge call over all `todo` pairs, in the same order. Vote k uses seed + k;
    vote 0 runs at the LLM's own temperature, the others at support_vote_temperature. Votes run
    concurrently, and a vote that fails is skipped unless every vote fails."""
    user = "\n\n".join(f"[{j}] claim: {pairs[i][0]}\nrecord: {pairs[i][2]}\nspan: " + untrusted(f"span-{j}", pairs[i][1])
                       for j, i in enumerate(todo))

    def one(k: int) -> dict[int, tuple[bool, str]]:
        got = llm.json_call("support_judge", SUPPORT_VERSION, SUPPORT_SYSTEM, user, _Verdicts,
                            temperature=None if k == 0 else llm.s.support_vote_temperature, seed=llm.s.seed + k)
        by = {v.i: v for v in got.verdicts}
        return {i: (by[j].supported, by[j].reason) for j, i in enumerate(todo) if j in by}

    if votes == 1:
        results: list = [one(0)]
    else:
        with ThreadPoolExecutor(max_workers=votes) as ex:
            futs = [ex.submit(one, k) for k in range(votes)]
        results = []
        for f in futs:
            try:
                results.append(f.result())
            except Exception as e:  # noqa: BLE001 - a failed vote is skipped below
                results.append(e)
        if all(isinstance(r, Exception) for r in results):
            raise results[0]
    ballots: dict[int, list[tuple[bool, str]]] = {}
    for r in results:
        if not isinstance(r, Exception):
            for i, v in r.items():
                ballots.setdefault(i, []).append(v)
    return ballots


# ------------------------------------------------------------------ code checks of findings
def check_findings(c: Critique, labeled: dict[str, dict], p: Problem, graph: Graph, llm: LLM | None,
                   comp_names: dict[str, str], cache: SupportCache | None = None) -> Critique:
    c = c.model_copy(deep=True)
    for dc in c.drafts:
        d = labeled.get(dc.label)
        if d is None:
            dc.status, dc.abstain_reason = "abstain", f"unknown label {dc.label}"
            continue
        team = [m["faculty_id"] for m in d["members"]]
        cited = {(m["faculty_id"], e["record_id"], e["competency_id"]): e["span"]
                 for m in d["members"] for e in m["evidence"]}
        for f in dc.findings:
            if not (f.member or f.record_id or f.field):
                f.confirmed, f.check = False, "finding references no member, record or field; cannot be checked"
            elif f.type == "removable_member":
                if f.member not in team:
                    f.confirmed, f.check = False, f"{f.member} is not in {dc.label}"
                else:
                    v = p.check([x for x in team if x != f.member])
                    f.confirmed = not v
                    f.check = "team remains acceptable without this member" if not v else f"removal breaks: {v}"
            elif f.type == "unsupported_span":
                key = next((k for k in cited if k[0] == f.member and k[1] == f.record_id
                            and (f.competency_id is None or k[2] == f.competency_id)), None)
                if key is None:
                    f.confirmed, f.check = False, "no such citation in the draft"
                    continue
                f.competency_id = key[2]
                why = check_provenance(graph, key[0], key[1], cited[key])
                if why:
                    f.confirmed, f.check = True, why
                elif llm is not None and llm.available:
                    title = (graph.record(key[1]) or {}).get("title", "")
                    (ok, reason), = support_judge(llm, [(span_claim(comp_names, key[2]), cited[key], title)], cache)
                    f.confirmed, f.check = (not ok), f"support judge: {reason}"
                else:
                    f.confirmed, f.check = None, "span is verbatim and author-linked; support not judged (no judge)"
            elif f.type == "weakest_evidence":
                key = next((k for k in cited if k[0] == f.member and k[1] == f.record_id), None)
                why = check_provenance(graph, key[0], key[1], cited[key]) if key else None
                if f.member not in team:
                    f.confirmed, f.check = False, f"{f.member} is not in {dc.label}"
                elif why:
                    f.confirmed, f.check = True, why
                else:
                    f.confirmed, f.check = None, "relative judgment; kept in the dissent record"
            else:  # misextraction: a model judgment about the requirement set; humans decide
                f.confirmed, f.check = None, "requirement fields are confirmed by the user; kept in the dissent record"
    return c


def evidence_review(labeled: dict[str, dict], graph: Graph, llm: LLM, comp_names: dict[str, str],
                    cache: SupportCache | None = None,
                    reason: str = "critic unavailable; evidence review by code and support judge") -> Critique:
    """The part of the critic's review that code can confirm, applied to every cited span of every
    draft alike: run every round next to the critic (so which spans get judged does not depend on
    what the critic happens to flag) and alone when the critic fails. Each (member, record,
    competency) is checked for provenance and then, in one batched call, by the support judge;
    only confirmed problems become findings."""
    # keyed on the span too: two drafts may cite different spans of one record for one competency,
    # and each draft is judged on the span it cites
    cited: list[tuple[str, str, str, str]] = []
    for lab in sorted(labeled):
        for m in labeled[lab]["members"]:
            for e in m["evidence"]:
                k = (m["faculty_id"], e["record_id"], e["competency_id"], e["span"])
                if k not in cited:
                    cited.append(k)
    bad: dict[tuple[str, str, str, str], str] = {}
    to_judge = []
    for k in cited:
        why = check_provenance(graph, k[0], k[1], k[3])
        if why:
            bad[k] = why
        else:
            to_judge.append(k)
    pairs = [(span_claim(comp_names, k[2]), k[3], (graph.record(k[1]) or {}).get("title", "")) for k in to_judge]
    for k, (ok, why) in zip(to_judge, support_judge(llm, pairs, cache)):
        if not ok:
            bad[k] = f"support judge: {why}"
    out = Critique()
    for lab in sorted(labeled):
        d = labeled[lab]
        found = [Finding(type="unsupported_span", member=m["faculty_id"], record_id=e["record_id"],
                         competency_id=e["competency_id"], reason=reason, confidence=1.0, confirmed=True,
                         check=bad[(m["faculty_id"], e["record_id"], e["competency_id"], e["span"])])
                 for m in d["members"] for e in m["evidence"]
                 if (m["faculty_id"], e["record_id"], e["competency_id"], e["span"]) in bad]
        out.drafts.append(DraftCritique(label=lab, status="findings" if found else "no_falsifying_evidence",
                                        findings=found))
    return out


def merge_reviews(crit: Critique, review: Critique) -> Critique:
    """The critic's findings plus the evidence review's confirmed span problems it did not report."""
    out = crit.model_copy(deep=True)
    by = {dc.label: dc for dc in out.drafts}
    for rd in review.drafts:
        dc = by.get(rd.label)
        if dc is None:
            out.drafts.append(rd.model_copy(deep=True))
            continue
        have = {(f.member, f.record_id, f.competency_id) for f in dc.findings if f.type == "unsupported_span" and f.confirmed}
        extra = [f for f in rd.findings if (f.member, f.record_id, f.competency_id) not in have]
        if extra:
            dc.findings.extend(extra)
            if dc.status == "no_falsifying_evidence":
                dc.status = "findings"
    return out


def apply_confirmed(c: Critique, mapping: dict[str, str], matrix: dict[str, dict[str, CoverageEntry]],
                    labeled: dict[str, dict] | None = None) -> list[str]:
    """Confirmed unsupported spans withdraw the coverage entry they rest on. Returns a log.
    With `labeled`, only a finding on the matrix entry's own span withdraws it: a draft that cites
    a different (bad) span of the same record fails verification, but the matrix evidence stands or
    falls on its own span, so the reviewed matrix does not depend on what an LLM drafter wrote."""
    cited = {(lab, m["faculty_id"], e["record_id"], e["competency_id"]): e["span"]
             for lab, d in (labeled or {}).items() for m in d["members"] for e in m["evidence"]}
    changes = []
    for dc in c.drafts:
        for f in dc.findings:
            if f.type == "unsupported_span" and f.confirmed and f.member in matrix and f.competency_id:
                e = matrix[f.member].get(f.competency_id)
                if not (e and e.covered and e.record_id == f.record_id):
                    continue
                span = cited.get((dc.label, f.member, f.record_id, f.competency_id))
                if labeled is not None and span is not None and span.strip() != (e.span or "").strip():
                    continue
                e.covered, e.check = False, f"withdrawn after confirmed critique: {f.check}"
                changes.append(f"{f.member}/{f.competency_id} withdrawn ({f.check})")
    return changes


def prereview(matrix: dict[str, dict[str, CoverageEntry]], graph: Graph, cache: SupportCache,
              comp_names: dict[str, str]) -> list[str]:
    """Before round 1, withdraw every covered entry whose own span the support judge already
    rejected in an earlier build (cache lookups only, no model calls). Repeat builds of a grant then
    start from the reviewed matrix earlier builds reached, so the optimum repeats."""
    changes = []
    for fid in sorted(matrix):
        for cid in sorted(matrix[fid]):
            e = matrix[fid][cid]
            if not (e.covered and e.record_id):
                continue
            hit = cache.get(span_claim(comp_names, cid), e.span, (graph.record(e.record_id) or {}).get("title", ""))
            if hit is not None and not hit[0]:
                e.covered, e.check = False, f"withdrawn: support judge rejected this span in an earlier build: {hit[1]}"
                changes.append(f"{fid}/{cid} withdrawn (cached support verdict: {hit[1]})")
    return changes


# ------------------------------------------------------------------ verifier (R39)
def verify_draft(label: str, d: dict, p: Problem, graph: Graph, findings: list[Finding]) -> dict:
    team = [m["faculty_id"] for m in d["members"]]
    reasons = list(p.check(team))
    if not reasons:
        rem = p.removable(team)
        if rem:
            reasons.append(f"not minimal: removable members {rem}")
    for m in d["members"]:
        for e in m["evidence"]:
            why = check_provenance(graph, m["faculty_id"], e["record_id"], e["span"])
            if why:
                reasons.append(f"provenance: {m['faculty_id']}/{e['competency_id']}: {why}")
    for f in findings:
        if f.confirmed:
            reasons.append(f"confirmed finding ({f.type}): {f.member or f.record_id or f.field}: {f.check}")
    return {"label": label, "team": sorted(team), "passed": not reasons, "reasons": reasons}


def decide(results: list[dict], p: Problem) -> dict | None:
    """Winner among passing drafts by the configured scoring in code; never by critic approval."""
    passing = [r for r in results if r["passed"]]
    return min(passing, key=lambda r: p.quality(r["team"])) if passing else None
