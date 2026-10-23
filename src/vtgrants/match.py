"""Match pipeline for one opportunity: hard filters -> retrieval -> rerank -> co-PIs."""
from __future__ import annotations

import csv
import json
import logging
import re
import sqlite3
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from .config import Settings
from .db import upsert
from .eligibility import faculty_exclusion, opportunity_rules
from .embed import embed_query, opp_text, research_focus, stored_name
from .genre import is_edu_solicitation
from .index import FacultyIndex, HybridIndex
from .rerank import (Candidate, EvidenceItem, arc_available, arc_model, arc_rerank, claude_available,
                     heuristic_rerank, llm_rerank)

log = logging.getLogger(__name__)
MULTIDISCIPLINARY = ("interdisciplinary", "multidisciplinary", "convergence", "transdisciplinary", "team science",
                     "cross-disciplinary", "interface of", "at the interface", "collaborative", "center", "institute",
                     "teams of", "integrat")
_INDEX_CACHE: dict[tuple[str, str], FacultyIndex] = {}


def get_index(con: sqlite3.Connection, s: Settings):
    """Dense index, blended with the lexical channel when its embeddings exist."""
    key = (str(s.db_path), s.embed_model, s.lexical_model, s.lexical_weight)
    if key not in _INDEX_CACHE:
        dense_name = stored_name(s.embed_model)
        has = lambda m: con.execute("SELECT 1 FROM embedding WHERE model=? LIMIT 1", (m,)).fetchone() is not None
        has_lex = bool(s.lexical_model) and s.lexical_weight > 0 and has(s.lexical_model)
        if not has(dense_name) and has_lex:
            # Degrade to the lexical channel rather than score everyone against an empty index.
            log.warning("no stored vectors for %s; using %s only. Run `vtgrants embed`.", dense_name, s.lexical_model)
            _INDEX_CACHE[key] = FacultyIndex(con, s.lexical_model)
        else:
            dense = FacultyIndex(con, dense_name)
            _INDEX_CACHE[key] = HybridIndex([(dense, 1 - s.lexical_weight),
                                             (FacultyIndex(con, s.lexical_model), s.lexical_weight)]) if has_lex else dense
    return _INDEX_CACHE[key]


@dataclass
class MatchResult:
    run_id: str
    opp: dict
    method: str
    candidates: list[Candidate]
    exclusions: dict[str, str]
    opp_flags: list[str]
    copis: list[dict] = field(default_factory=list)

    def to_csv(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["rank", "faculty_id", "name", "department", "rank_title", "fit_score", "sim_score",
                        "rationale", "evidence", "evidence_links", "flags", "opportunity", "opportunity_flags", "method"])
            for i, c in enumerate(self.candidates, 1):
                ev = {e.item_id: e for e in c.evidence}
                cited = [ev[x] for x in c.citations if x in ev]
                w.writerow([i, c.faculty_id, c.name, c.department, c.rank, c.fit_score, round(c.sim_score, 4),
                            c.rationale, " | ".join(f"{e.title} ({e.year})" for e in cited),
                            " ".join(e.url or e.item_id for e in cited), "; ".join(c.flags),
                            f"{self.opp['opp_id']} {self.opp['title']}", "; ".join(self.opp_flags), self.method])

    def summary(self, n: int = 10) -> str:
        o = self.opp
        lines = [f"{o['opp_id']}  {o.get('number') or ''}  {o['title']}",
                 f"agency={o.get('agency')}  close={o.get('close_date') or o.get('close_date_text') or 'n/a'}  method={self.method}"]
        lines += [f"  ! {f}" for f in self.opp_flags]
        lines.append(f"excluded: {len(self.exclusions)} faculty ("
                     + ", ".join(f"{k}: {v}" for k, v in _reason_counts(self.exclusions).items()) + ")")
        for i, c in enumerate(self.candidates[:n], 1):
            lines.append(f"{i:>2}. {c.name:<28} {c.department:<22} fit={c.fit_score!s:<5} sim={c.sim_score:.3f}")
            lines.append(f"      {c.rationale}")
            if c.flags:
                lines.append(f"      flags: {'; '.join(c.flags)}")
        if self.copis:
            lines.append("suggested co-PI pairings:")
            for p in self.copis:
                lines.append(f"  {p['lead']} + {p['copi']} ({p['copi_department']}): {p['why']}")
        return "\n".join(lines)


def _reason_counts(ex: dict[str, str]) -> dict[str, int]:
    out: dict[str, int] = defaultdict(int)
    for r in ex.values():
        out[r.split(";")[0].split("(")[0].strip()[:60]] += 1
    return dict(out)


def find_opportunity(con: sqlite3.Connection, grant: str) -> dict:
    r = con.execute("SELECT * FROM opportunity WHERE opp_id=? OR number=? OR opp_id=?",
                    (grant, grant, f"grantsgov:{grant}")).fetchone()
    if not r:
        raise SystemExit(f"opportunity {grant!r} not found; run `vtgrants collect grantsgov` or `vtgrants opportunities`")
    return dict(r)


def build_evidence(con: sqlite3.Connection, idx, fid: str, q, k: int = 5,
                   as_of: str | None = None, edu_query: bool = False) -> list[EvidenceItem]:
    out = []
    for item_id, sim in idx.evidence(fid, q, k, as_of, edu_query):
        if item_id.startswith(("scopus:", "openalex:")):
            p = con.execute("SELECT title, year, abstract, url, doi, author_keywords FROM publication WHERE pub_id=?", (item_id,)).fetchone()
            out.append(EvidenceItem(item_id, "publication", p["title"], p["year"], (p["abstract"] or "")[:800], sim,
                                    f"https://doi.org/{p['doi']}" if p["doi"] else p["url"], p["author_keywords"] or ""))
        else:
            a = con.execute("SELECT title, start_date, abstract, url FROM award WHERE award_id=?", (item_id,)).fetchone()
            out.append(EvidenceItem(item_id, "funded award", a["title"], int(a["start_date"][:4]) if a["start_date"] else None,
                                    (a["abstract"] or "")[:800], sim, a["url"]))
    return out


def run_match(con: sqlite3.Connection, s: Settings, grant: str, top_n: int = 20, rerank: str = "auto",
              suggest_copis: str = "auto", retrieve_n: int = 100, persist: bool = True) -> MatchResult:
    """suggest_copis: 'auto' (only for multidisciplinary calls), 'always', or 'never'."""
    opp = find_opportunity(con, grant)
    rules = opportunity_rules(opp, s.today)
    idx = get_index(con, s)
    exclusions: dict[str, str] = {}
    for fid, f in idx.faculty.items():
        why = faculty_exclusion(f, rules)
        if why:
            exclusions[fid] = why
    if re.search(r"\bCAREER\b", opp["title"]) and "Faculty Early Career" in opp["title"]:
        # NSF CAREER can be received once: exclude prior recipients (linked awards + honors table)
        for r in con.execute("""SELECT ap.faculty_id, MIN(w.start_date) d FROM award_person ap JOIN award w USING (award_id)
                                WHERE w.title LIKE 'CAREER:%' AND ap.role='PI' AND ap.match_status IN ('auto','confirmed')
                                GROUP BY 1
                                UNION SELECT faculty_id, MIN(year) FROM honor WHERE award_name LIKE '%(CAREER)%' GROUP BY 1"""):
            if r["faculty_id"] not in exclusions:
                exclusions[r["faculty_id"]] = f"already received NSF CAREER ({str(r['d'])[:4]})"
    q = {m: embed_query(con, m, "opp", opp["opp_id"], opp_text(opp)) for m in idx.models}
    edu = is_edu_solicitation(opp["title"], research_focus(opp.get("description")))
    sc = idx.score(q, s.today.year, edu_query=edu)
    order = np.argsort(-sc.total)
    shortlist = []
    for i in order:
        fid = sc.faculty_ids[i]
        if fid in exclusions:
            continue
        if not sc.has_evidence[i]:
            exclusions[fid] = "no publication/award evidence in database"
            continue
        shortlist.append((fid, float(sc.total[i])))
        if len(shortlist) >= retrieve_n:
            break
    for i in order:  # log evidence-less faculty that were never reached in the loop above
        fid = sc.faculty_ids[i]
        if not sc.has_evidence[i] and fid not in exclusions:
            exclusions[fid] = "no publication/award evidence in database"

    honors = defaultdict(list)
    for r in con.execute("SELECT faculty_id, award_name, year FROM honor"):
        honors[r["faculty_id"]].append(f"{r['award_name']} ({r['year']})" if r["year"] else r["award_name"])
    cands = []
    for fid, score in shortlist[:top_n]:
        f = idx.faculty[fid]
        cands.append(Candidate(fid, f["display_name"], f["department"] or "", f["rank"] or "", score,
                               build_evidence(con, idx, fid, q, edu_query=edu), honors.get(fid, [])))
    method = "heuristic"
    if rerank in ("auto", "llm") and cands:  # LLM rerank on the ARC model; heuristic when ARC is not configured
        if arc_available():
            try:
                cands = arc_rerank(opp, cands, rules.flags)
                method = f"llm:arc:{arc_model()}"
            except Exception as e:
                if rerank == "llm":
                    raise
                log.warning("ARC rerank failed (%s); using heuristic", e)
                cands = heuristic_rerank(opp, cands)
        elif rerank == "llm":
            raise SystemExit("rerank=llm but ARC is not configured (set ARC_LLM_BASE_URL, ARC_LLM_API_KEY, "
                             "VTGRANTS_MODEL_A[_FAMILY], VTGRANTS_MODEL_B[_FAMILY])")
        else:
            cands = heuristic_rerank(opp, cands)
    elif rerank == "claude" and cands:  # opt-in only: the Anthropic API
        if not claude_available():
            raise SystemExit("rerank=claude needs the llm extra (anthropic) and ANTHROPIC_API_KEY")
        cands = llm_rerank(opp, cands, s.anthropic_model, rules.flags)
        method = f"llm:{s.anthropic_model}"
    elif cands:
        cands = heuristic_rerank(opp, cands) if rerank != "none" else cands
    if rules.allowed_stages is not None:
        for c in cands:
            c.flags.append(f"career-stage rule applied: {rules.stage_basis}")

    res = MatchResult(uuid.uuid4().hex[:12], opp, method, cands, exclusions, rules.flags)
    text = f"{opp['title']} {opp.get('description') or ''}".lower()
    if cands and (suggest_copis == "always" or suggest_copis == "auto" and any(k in text for k in MULTIDISCIPLINARY)):
        res.copis = suggest_copis_for(con, idx, sc, cands[:5], exclusions)
    if persist:
        _persist(con, res)
    return res


def suggest_copis_for(con: sqlite3.Connection, idx: FacultyIndex, sc, leads: list[Candidate],
                      exclusions: dict[str, str], per_lead: int = 2) -> list[dict]:
    """Co-authors of a lead candidate, in a different department, who also score well."""
    rank = {sc.faculty_ids[i]: r for r, i in enumerate(np.argsort(-sc.total))}
    score = dict(zip(sc.faculty_ids, sc.total))
    out = []
    for lead in leads:
        rows = con.execute("""SELECT b.faculty_id, COUNT(DISTINCT a.pub_id) n FROM authorship a
                              JOIN authorship b ON a.pub_id=b.pub_id AND b.faculty_id IS NOT NULL AND b.faculty_id<>a.faculty_id
                              WHERE a.faculty_id=? GROUP BY 1""", (lead.faculty_id,)).fetchall()
        picks = []
        for r in rows:
            f = idx.faculty[r["faculty_id"]]
            if r["faculty_id"] in exclusions or f["department"] == lead.department or rank.get(r["faculty_id"], 999) > 60:
                continue
            picks.append((score[r["faculty_id"]], r["faculty_id"], r["n"]))
        for s_, fid, n in sorted(picks, reverse=True)[:per_lead]:
            f = idx.faculty[fid]
            out.append({"lead": lead.name, "copi": f["display_name"], "copi_id": fid, "copi_department": f["department"],
                        "why": f"{n} joint publication(s); co-PI's own fit rank #{rank[fid] + 1} (sim {s_:.3f})"})
    return out


def _persist(con: sqlite3.Connection, res: MatchResult) -> None:
    upsert(con, "match_run", [{"run_id": res.run_id, "opp_id": res.opp["opp_id"],
                               "created_at": datetime.now().isoformat(timespec="seconds"), "method": res.method,
                               "params": json.dumps({"copis": res.copis, "opp_flags": res.opp_flags})}], ["run_id"])
    upsert(con, "match_result", [{"run_id": res.run_id, "faculty_id": c.faculty_id, "rank": i, "sim_score": c.sim_score,
                                  "fit_score": c.fit_score, "rationale": c.rationale, "citations": json.dumps(c.citations),
                                  "flags": json.dumps(c.flags)} for i, c in enumerate(res.candidates, 1)],
           ["run_id", "faculty_id"])
    upsert(con, "match_exclusion", [{"run_id": res.run_id, "faculty_id": f, "reason": r}
                                    for f, r in res.exclusions.items()], ["run_id", "faculty_id"])
    con.commit()
