"""Read-only graph view over the author/publication/award relationships (R5, R8).

Nodes: faculty (canonical `faculty_id`, owned by the roster), publications, funded awards,
keywords. Edges: authorship (faculty -> publication, only when resolved to a canonical id),
award roles (faculty -> award, only for auto-linked or human-confirmed matches) and
publication -> keyword (each tagged with who assigned it; see keywords.py). The edges live in
SQLite tables; this module is the only code that walks them for team building.

`is_author` is the held-out provenance check (R40): a cited record must be linked in the
graph to the canonical id of the faculty member it is cited for.
"""
from __future__ import annotations

import math
import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from functools import lru_cache

from .settings import TeamSettings

LINKED = ("auto", "confirmed")
STAGE_SENIORITY = {"senior": 5, "mid": 4, "research": 3, "early": 2, "admin": 2, "instructional": 1,
                   "postdoc": 0, "other": 0}


@dataclass
class KeywordIndex:
    postings: dict[str, set[str]]     # kw_id -> publications carrying it
    by_pub: dict[str, set[str]]       # publication -> kw_ids
    display: dict[str, str]           # kw_id -> surface form
    n_pubs: int                       # publications with at least one keyword

    def idf(self, kw_id: str) -> float:
        return math.log((self.n_pubs + 1) / (len(self.postings.get(kw_id, ())) + 1))


class Graph:
    def __init__(self, con: sqlite3.Connection, today: date, settings: TeamSettings):
        self.con = con
        self.today = today
        self.s = settings
        self.faculty = {r["faculty_id"]: dict(r) for r in con.execute("SELECT * FROM faculty")}
        self._metrics: dict[str, dict] = {}
        self._record = lru_cache(maxsize=4096)(self._record_uncached)
        self._kw: KeywordIndex | None = None

    # ------------------------------------------------------------------ edges
    def is_author(self, record_id: str, faculty_id: str) -> bool:
        if record_id.startswith(("scopus:", "openalex:")):
            return self.con.execute("SELECT 1 FROM authorship WHERE pub_id=? AND faculty_id=? LIMIT 1",
                                    (record_id, faculty_id)).fetchone() is not None
        return self.con.execute(f"SELECT 1 FROM award_person WHERE award_id=? AND faculty_id=? AND match_status IN "
                                f"{LINKED} LIMIT 1", (record_id, faculty_id)).fetchone() is not None

    def coauthors(self, faculty_id: str, among: set[str] | None = None) -> dict[str, int]:
        rows = self.con.execute("""SELECT b.faculty_id, COUNT(DISTINCT a.pub_id) n FROM authorship a
                                   JOIN authorship b ON a.pub_id=b.pub_id AND b.faculty_id IS NOT NULL
                                        AND b.faculty_id<>a.faculty_id
                                   WHERE a.faculty_id=? GROUP BY 1""", (faculty_id,)).fetchall()
        return {r[0]: r[1] for r in rows if among is None or r[0] in among}

    def pubs_of(self, faculty_id: str) -> list[str]:
        return [r[0] for r in self.con.execute("SELECT DISTINCT pub_id FROM authorship WHERE faculty_id=?",
                                               (faculty_id,))]

    # ------------------------------------------------------------------ keyword layer
    def keywords(self) -> "KeywordIndex":
        """Keyword -> publication edges over faculty publications, loaded once per graph.
        Classifier keywords below settings.keyword_min_score are left out."""
        if self._kw is None:
            postings: dict[str, set[str]] = defaultdict(set)
            by_pub: dict[str, set[str]] = defaultdict(set)
            display: dict[str, str] = {}
            for r in self.con.execute(
                    """SELECT pk.pub_id, pk.kw_id, k.display FROM publication_keyword pk JOIN keyword k USING (kw_id)
                       WHERE (pk.score IS NULL OR pk.score >= ?)
                         AND pk.pub_id IN (SELECT pub_id FROM authorship WHERE faculty_id IS NOT NULL)""",
                    (self.s.keyword_min_score,)):
                postings[r[1]].add(r[0])
                by_pub[r[0]].add(r[1])
                display.setdefault(r[1], r[2])
            self._kw = KeywordIndex(dict(postings), dict(by_pub), display, len(by_pub))
        return self._kw

    def record_keywords(self, record_id: str) -> list[dict]:
        """Every keyword on a publication with who assigned it (author:* = chosen by the authors)."""
        return [{"keyword": r[0], "source": r[1], "score": r[2]} for r in self.con.execute(
            "SELECT k.display, pk.source, pk.score FROM publication_keyword pk JOIN keyword k USING (kw_id) "
            "WHERE pk.pub_id=? ORDER BY pk.source, COALESCE(pk.score, 1) DESC, k.display", (record_id,))]

    # ------------------------------------------------------------------ nodes
    def _record_uncached(self, record_id: str) -> dict | None:
        if record_id.startswith(("scopus:", "openalex:")):
            r = self.con.execute("SELECT pub_id, title, year, venue, abstract, author_keywords, doi, url "
                                 "FROM publication WHERE pub_id=?", (record_id,)).fetchone()
            if not r:
                return None
            return {"record_id": r["pub_id"], "kind": "publication", "title": r["title"], "year": r["year"],
                    "venue": r["venue"], "abstract": r["abstract"] or "", "keywords": r["author_keywords"] or "",
                    "url": f"https://doi.org/{r['doi']}" if r["doi"] else r["url"]}
        r = self.con.execute("SELECT award_id, title, start_date, abstract, url, agency, program FROM award "
                             "WHERE award_id=?", (record_id,)).fetchone()
        if not r:
            return None
        return {"record_id": r["award_id"], "kind": "funded award", "title": r["title"] or "",
                "year": int(r["start_date"][:4]) if r["start_date"] else None, "venue": r["agency"],
                "abstract": r["abstract"] or "", "keywords": r["program"] or "", "url": r["url"]}

    def record(self, record_id: str) -> dict | None:
        return self._record(record_id)

    def record_text(self, record_id: str) -> str:
        r = self.record(record_id)
        return "" if r is None else f"{r['title']}\n{r['abstract']}\n{r['keywords']}"

    # ------------------------------------------------------------------ metrics (R6, R20, R21, R22)
    def metrics(self, faculty_id: str) -> dict:
        if faculty_id in self._metrics:
            return self._metrics[faculty_id]
        f = self.faculty[faculty_id]
        last = self.con.execute("""SELECT MAX(p.year) FROM authorship a JOIN publication p USING (pub_id)
                                   WHERE a.faculty_id=? AND p.doc_type NOT IN ('Erratum','Retracted')""",
                                (faculty_id,)).fetchone()[0]
        roles = defaultdict(int)
        active = 0
        today = self.today.isoformat()
        for r in self.con.execute(f"""SELECT ap.role, w.end_date FROM award_person ap JOIN award w USING (award_id)
                                      WHERE ap.faculty_id=? AND ap.match_status IN {LINKED}""", (faculty_id,)):
            roles[r["role"]] += 1
            if r["end_date"] and r["end_date"] >= today:
                active += 1
        m = {
            "faculty_id": faculty_id, "name": f["display_name"], "department": f["department"],
            "rank": f["rank"], "career_stage": f["career_stage"] or "other", "hire_date": f["hire_date"],
            "h5_index": f.get("h5_index"), "h_index": f["h_index"], "citation_count": f["citation_count"],
            "top_quartile_pct": f.get("top_quartile_pct"), "last_pub_year": last,
            "pi_awards": roles["PI"], "copi_awards": roles["coPI"], "active_awards": active,
            "metrics_refreshed_at": f.get("metrics_refreshed_at"),
        }
        m["recency"] = round(math.exp(-max(0, self.today.year - last) / self.s.recency_tau), 4) if last else 0.0
        self._metrics[faculty_id] = m
        return m

    def unavailable(self, faculty_id: str, on: date | None = None) -> str | None:
        """R20: recorded unavailability or a current award load above the configured ceiling."""
        on_s = (on or self.today).isoformat()
        r = self.con.execute("SELECT reason, end_date FROM faculty_unavailability WHERE faculty_id=? AND "
                             "start_date<=? AND end_date>=?", (faculty_id, on_s, on_s)).fetchone()
        if r:
            return f"recorded unavailable until {r['end_date']}: {r['reason']}"
        m = self.metrics(faculty_id)
        if m["active_awards"] > self.s.max_active_awards:
            return (f"current award load {m['active_awards']} active awards exceeds the configured ceiling "
                    f"({self.s.max_active_awards})")
        return None
