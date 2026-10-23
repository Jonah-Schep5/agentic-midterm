"""Competency coverage matrix (R35): which candidate evidences which required competency.

The judge sees one candidate at a time, in a fresh context, with a fixed rubric and only that
candidate's retrieved records. It never sees a draft team. Code then accepts an entry as
covered only if: level >= 2, the record was one the judge was shown, the quoted span occurs
verbatim in that record, the record is linked to that faculty member in the graph, and the
span carries no injected instruction. An entry without a verified citation counts as uncovered.

Results are cached per (solicitation version, requirement hash, faculty, judge).
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

from typing import Optional

from pydantic import BaseModel, Field

from .extract import span_in
from .graph import Graph
from .llm import LLM, BudgetExceeded, looks_injected, untrusted
from .schemas import Competency, CoverageEntry

PROMPT_VERSION = "coverage-v2"
RULES_VERSION = "2"
RUBRIC = """Rubric (score each competency independently):
0 = the records show no work on this competency
1 = tangential: the competency is mentioned or used in passing
2 = substantial: at least one record reports research centered on this competency
3 = primary focus: several records, including recent ones, center on this competency"""
SYSTEM = f"""You judge whether one faculty member's published records evidence each required competency for a grant team.
{RUBRIC}
Return {{"entries": [{{"competency_id": str, "level": 0-3, "record_id": str|null, "span": str}}]}} with one entry per competency.
For level >= 1 you must give the record_id of the single best record and copy a short span (one sentence or less) verbatim from that record that shows the competency.
Each record begins with a bracketed [year kind] line that is metadata, not record text: never copy it into a span.
The lines after it are the title, the abstract and the keywords, exactly as stored.
Judge only from the records shown. Do not consider anything else about the person."""


class _JudgeEntry(BaseModel):
    """What the model is asked for. faculty_id, covered and check are filled in by code, never by the model."""
    competency_id: str
    level: int = 0
    record_id: Optional[str] = None
    span: Optional[str] = ""   # models write null for "no quote"; treated as empty


class _Out(BaseModel):
    entries: list[_JudgeEntry] = Field(default_factory=list)


def check_provenance(graph: Graph, faculty_id: str, record_id: str | None, span: str) -> str | None:
    """None when the citation holds; otherwise the reason it fails. Used for coverage entries,
    draft evidence and justification claims alike."""
    if not record_id:
        return "no record cited"
    if graph.record(record_id) is None:
        return f"record {record_id} does not exist"
    if not span_in(span, graph.record_text(record_id)):
        return f"span not found verbatim in {record_id}"
    if not graph.is_author(record_id, faculty_id):
        return f"{record_id} is not linked to {faculty_id} in the graph"
    if looks_injected(span):
        return "span contains instruction-like text (possible prompt injection)"
    return None


def verify(entry: CoverageEntry, graph: Graph, shown: set[str]) -> CoverageEntry:
    e = entry.model_copy()
    if e.level < 2:
        e.covered, e.check = False, f"rubric level {e.level} < 2"
    elif e.record_id not in shown:
        e.covered, e.check = False, f"{e.record_id} was not among the records shown to the judge"
    else:
        why = check_provenance(graph, e.faculty_id, e.record_id, e.span)
        e.covered, e.check = why is None, why or "verified: span verbatim, author linked"
    return e


# ------------------------------------------------------------------ rules judge (no LLM)
def _words(s: str) -> set[str]:
    from .extract import BOILERPLATE
    return {w for w in re.findall(r"[a-z]{3,}", s.lower()) if w not in BOILERPLATE
            and w not in {"the", "and", "for", "with", "using", "based", "expertise"}}


def _same_word(c: str, w: str) -> bool:
    """Inflection-tolerant match: 'reduction' ~ 'reduced', but 'transducer' !~ 'transmission'."""
    if c == w:
        return True
    n = 0
    for x, y in zip(c, w):
        if x != y:
            break
        n += 1
    return n >= max(5, min(len(c), len(w)) - 3)


def _covers(need: set[str], sentence: str) -> bool:
    have = _words(sentence)
    return bool(need) and all(any(_same_word(c, w) for w in have) for c in need)


def _sentences(text: str) -> list[str]:
    return [x.strip() for x in re.split(r"(?<=[.!?;])\s+|\n+", text or "") if len(x.strip()) > 8]


def rules_judge(graph: Graph, fid: str, comps: list[Competency], records: list[str]) -> list[CoverageEntry]:
    out = []
    for c in comps:
        need = _words(c.name)
        hits = []  # (in_title_or_keywords, record_id, sentence)
        for rid in records:
            r = graph.record(rid)
            if not r or not need:
                continue
            for part, strong in ((r["title"], True), (r["keywords"], True), (r["abstract"], False)):
                for sent in _sentences(part):
                    if _covers(need, sent):
                        hits.append((strong, rid, sent[:400]))
                        break
                else:
                    continue
                break
        n = len({h[1] for h in hits})
        strong = any(h[0] for h in hits)
        level = 3 if n >= 3 and strong else 2 if (strong or n >= 2) else 1 if n else 0
        best = sorted(hits, key=lambda h: (not h[0], h[1]))[0] if hits else None
        out.append(CoverageEntry(faculty_id=fid, competency_id=c.id, level=level,
                                 record_id=best[1] if best else None, span=best[2] if best else "",
                                 judge=f"rules:{RULES_VERSION}"))
    return out


# ------------------------------------------------------------------ LLM judge
def judge_prompt(graph: Graph, comps: list[Competency], records: list[str]) -> str:
    docs = []
    for rid in records:
        r = graph.record(rid)
        if r:
            # every line after the metadata is verbatim record text, so a span copied from any of
            # them (title and keywords included) passes the provenance check
            body = "\n".join(x for x in (r["title"], (r["abstract"] or "")[:1500], r["keywords"]) if x)
            docs.append(untrusted(rid, f"[{r['year']} {r['kind']}]\n{body}"))
    comp_txt = "\n".join(f"- {c.id}: {c.name} — {c.description}" for c in comps)
    return f"Required competencies:\n{comp_txt}\n\nRecords of this faculty member:\n" + "\n".join(docs)


def _judge_call(llm: LLM, fid: str, comps: list[Competency], user: str) -> list[CoverageEntry]:
    """The model call alone: safe on a worker thread (no database access)."""
    out = llm.json_call("coverage_judge", PROMPT_VERSION, SYSTEM, user, _Out)
    by_c = {e.competency_id: e for e in out.entries}
    spec = llm.spec("coverage_judge")
    res = []
    for c in comps:
        e = by_c.get(c.id) or _JudgeEntry(competency_id=c.id)
        res.append(CoverageEntry(faculty_id=fid, competency_id=c.id, level=max(0, min(3, e.level)),
                                 record_id=e.record_id, span=e.span or "", judge=f"{spec.model} ({spec.family})"))
    return res


def llm_judge(llm: LLM, graph: Graph, fid: str, comps: list[Competency], records: list[str]) -> list[CoverageEntry]:
    return _judge_call(llm, fid, comps, judge_prompt(graph, comps, records))


def _run_judges(llm: LLM, comps: list[Competency], todo: list[tuple[str, str]]
                ) -> dict[str, list[CoverageEntry] | Exception]:
    """Judge candidates concurrently. Each candidate is judged in its own context, so the order
    calls finish in cannot change any result; results are consumed in canonical order."""
    out: dict[str, list[CoverageEntry] | Exception] = {}
    with ThreadPoolExecutor(max(1, min(llm.s.judge_workers, len(todo))), thread_name_prefix="judge") as ex:
        futs = {ex.submit(_judge_call, llm, fid, comps, user): fid for fid, user in todo}
        for f in as_completed(futs):
            try:
                out[futs[f]] = f.result()
            except Exception as e:
                out[futs[f]] = e
                if isinstance(e, BudgetExceeded):  # stop starting new calls; running ones finish
                    for g in futs:
                        g.cancel()
    return out


def req_hash(comps: list[Competency], records: list[str]) -> str:
    raw = json.dumps([[c.id, c.name, c.description] for c in comps] + [sorted(records)], sort_keys=True)
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


def coverage_matrix(con: sqlite3.Connection, graph: Graph, llm: LLM, rec: dict, comps: list[Competency],
                    pool: list[str], evidence: dict[str, list[str]], use_cache: bool = True,
                    failures: list[str] | None = None) -> tuple[dict[str, dict[str, CoverageEntry]], str, int]:
    """Returns matrix[faculty][competency] (verified), the judge name, and the cache-hit count.

    LLM judge calls for uncached candidates run concurrently (settings.judge_workers). If the
    judge fails for one candidate, that candidate alone is judged by the rules judge (not cached
    under the LLM judge's key) and the failure is appended to `failures`."""
    # the judge id carries the prompt / rules version and thinking mode, so a changed judge never
    # reuses stale cache entries
    if llm.available:
        judge = f"{llm.spec('coverage_judge').model}:{PROMPT_VERSION}"
        if "coverage_judge" in llm.s.no_thinking_roles:
            judge += ":nothink"
    else:
        judge = f"rules:{RULES_VERSION}"
    keys: dict[str, tuple] = {}
    raw: dict[str, list[CoverageEntry]] = {}
    fresh: set[str] = set()  # judged now by the configured judge: cache these
    todo: list[tuple[str, str]] = []
    hits = 0
    for fid in pool:  # canonical order
        records = evidence.get(fid, [])
        keys[fid] = key = (rec["number"], rec["version"], req_hash(comps, records), fid, judge)
        row = con.execute("SELECT entries FROM coverage_cache WHERE opp_number=? AND opp_version=? AND req_hash=? "
                          "AND faculty_id=? AND judge=?", key).fetchone() if use_cache else None
        if row:
            raw[fid] = [CoverageEntry.model_validate(x) for x in json.loads(row[0])]
            hits += 1
        elif llm.available:
            todo.append((fid, judge_prompt(graph, comps, records)))
        else:
            raw[fid] = rules_judge(graph, fid, comps, records)
            fresh.add(fid)
    if todo:
        results = _run_judges(llm, comps, todo)
        over = next((e for e in results.values() if isinstance(e, BudgetExceeded)), None)
        if over:
            raise over
        for fid, _ in todo:  # canonical order
            res = results[fid]
            if isinstance(res, Exception):
                if failures is None:
                    raise res
                failures.append(f"{fid}: {type(res).__name__}: {str(res)[:200]}")
                raw[fid] = rules_judge(graph, fid, comps, evidence.get(fid, []))
            else:
                raw[fid] = res
                fresh.add(fid)
    for fid in pool:
        if fid in fresh:
            con.execute("INSERT INTO coverage_cache VALUES (?,?,?,?,?,?,?) ON CONFLICT DO UPDATE SET "
                        "entries=excluded.entries, created_at=excluded.created_at",
                        (*keys[fid], json.dumps([e.model_dump() for e in raw[fid]]),
                         datetime.now().isoformat(timespec="seconds")))
    con.commit()
    matrix = {fid: {e.competency_id: verify(e, graph, set(evidence.get(fid, []))) for e in raw[fid]}
              for fid in pool}
    return matrix, judge, hits


def covered_sets(matrix: dict[str, dict[str, CoverageEntry]]) -> dict[str, set[str]]:
    return {f: {c for c, e in row.items() if e.covered} for f, row in matrix.items()}
