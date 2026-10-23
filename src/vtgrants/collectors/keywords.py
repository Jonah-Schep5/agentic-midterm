"""Keyword backfill for faculty publications (see keywords.py for what each source means).

The Scopus export has author keywords for about half of the faculty publications. Most of the
rest come from journals that print no keyword section (APS, ACS, Nature, Science, PLOS), so
there is nothing to scrape; page scraping is also blocked by publishers and against their terms.
These collectors use documented APIs instead:

  europepmc  Europe PMC REST search (free, no key), 25 DOIs per request: author keywords as
             printed in the article (author:europepmc) and MeSH headings (mesh:europepmc).
             Biomedical literature only.
  elsevier   ScienceDirect Article Retrieval (ELSEVIER_API_KEY), one DOI per request, Elsevier
             DOIs only: author keywords (author:elsevier). Needs institutional entitlement (VT
             network or ELSEVIER_INSTTOKEN); without it every request is refused with 403.
  openalex   OpenAlex works by DOI, 50 per request: classifier keywords and topics with scores
             (openalex:keyword, openalex:topic), for every publication with a DOI.

Each publication looked up is recorded in keyword_lookup (found or not), so a run that stops at
its call budget resumes where it left off and never asks a source twice about the same paper.
"""
from __future__ import annotations

import logging
import sqlite3
from collections import Counter
from datetime import datetime

import httpx

from ..http import CachedClient
from ..keywords import add_edges, fill_author_keywords

log = logging.getLogger(__name__)

EUROPEPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
ELSEVIER_ARTICLE = "https://api.elsevier.com/content/article/doi/{}"
OPENALEX_WORKS = "https://api.openalex.org/works"
EPMC_BATCH = 25
OPENALEX_BATCH = 50


def _targets(con: sqlite3.Connection, source: str, where: str = "") -> list[sqlite3.Row]:
    """Faculty publications with a DOI that `source` has not been asked about yet."""
    return con.execute(f"""SELECT p.pub_id, lower(p.doi) AS doi FROM publication p
                           WHERE p.doi IS NOT NULL AND p.doi <> ''
                             AND p.pub_id IN (SELECT pub_id FROM authorship WHERE faculty_id IS NOT NULL)
                             AND p.pub_id NOT IN (SELECT pub_id FROM keyword_lookup WHERE source=?)
                             {where}
                           ORDER BY p.pub_id""", (source,)).fetchall()


def _looked_up(con: sqlite3.Connection, pub_id: str, source: str, found: bool) -> None:
    con.execute("INSERT INTO keyword_lookup (pub_id, source, found, looked_up_at) VALUES (?,?,?,?) "
                "ON CONFLICT (pub_id, source) DO UPDATE SET found=excluded.found, looked_up_at=excluded.looked_up_at",
                (pub_id, source, int(found), datetime.now().isoformat(timespec="seconds")))


def _doi(raw: str | None) -> str:
    return (raw or "").lower().replace("https://doi.org/", "").strip()


# ------------------------------------------------------------------ Europe PMC
def backfill_europepmc(con: sqlite3.Connection, http: CachedClient, max_calls: int = 400) -> dict:
    """Publications still without author keywords: author keywords and MeSH headings."""
    rows = [r for r in _targets(con, "europepmc", "AND p.author_keywords IS NULL")
            if '"' not in r["doi"] and " " not in r["doi"]]
    stats: Counter = Counter()
    for i in range(0, len(rows), EPMC_BATCH):
        if stats["calls"] >= max_calls:
            log.warning("Europe PMC call budget (%d) reached; re-run to continue", max_calls)
            break
        chunk = rows[i:i + EPMC_BATCH]
        by_doi = {r["doi"]: r["pub_id"] for r in chunk}
        data = http.get_json(EUROPEPMC, {"query": " OR ".join(f'DOI:"{d}"' for d in by_doi),
                                         "resultType": "core", "format": "json", "pageSize": 100})
        stats["calls"] += 1
        found = set()
        for x in (data.get("resultList") or {}).get("result") or []:
            pid = by_doi.get(_doi(x.get("doi")))
            if not pid:
                continue
            found.add(pid)
            kws = (x.get("keywordList") or {}).get("keyword") or []
            if fill_author_keywords(con, pid, kws, "europepmc"):
                stats["author_keywords_filled"] += 1
            mesh = [m.get("descriptorName") or "" for m in (x.get("meshHeadingList") or {}).get("meshHeading") or []]
            stats["mesh_edges"] += add_edges(con, pid, [(m, "mesh:europepmc", None) for m in mesh],
                                             replace_sources=["mesh:europepmc"])
        for r in chunk:
            _looked_up(con, r["pub_id"], "europepmc", r["pub_id"] in found)
        stats["looked_up"] += len(chunk)
        stats["found"] += len(found)
        con.commit()
    stats["remaining"] = max(0, len(rows) - stats["looked_up"])
    return dict(stats)


# ------------------------------------------------------------------ Elsevier (ScienceDirect)
def _subjects(coredata: dict) -> list[str]:
    subj = coredata.get("dcterms:subject") or []
    if isinstance(subj, dict):
        subj = [subj]
    return [s.get("$", "") if isinstance(s, dict) else str(s) for s in subj]


def backfill_elsevier(con: sqlite3.Connection, http: CachedClient, max_calls: int = 200) -> dict:
    """Elsevier articles still without author keywords. Stops at the first refusal (401/403):
    the key lacks ScienceDirect entitlement, so every further request would be refused too."""
    from .elsevier import _headers
    headers = _headers()
    rows = _targets(con, "elsevier", "AND p.author_keywords IS NULL AND lower(p.doi) LIKE '10.1016/%'")
    stats: Counter = Counter()
    for r in rows:
        if stats["calls"] >= max_calls:
            log.warning("Elsevier call budget (%d) reached; re-run to continue", max_calls)
            break
        stats["calls"] += 1
        try:
            data = http.get_json(ELSEVIER_ARTICLE.format(r["doi"]), {"view": "META"}, headers=headers)
        except httpx.HTTPStatusError as e:
            code = e.response.status_code
            if code in (401, 403):
                stats["refused"] += 1
                stats["stopped"] = (f"Elsevier refused the request ({code}): the API key has no ScienceDirect "
                                    "entitlement from here. Run on the VT network or set ELSEVIER_INSTTOKEN.")
                break
            if code == 404:
                _looked_up(con, r["pub_id"], "elsevier", False)
                continue
            raise
        core = (data.get("full-text-retrieval-response") or {}).get("coredata") or {}
        kws = _subjects(core)
        _looked_up(con, r["pub_id"], "elsevier", bool(kws))
        if fill_author_keywords(con, r["pub_id"], kws, "elsevier"):
            stats["author_keywords_filled"] += 1
        stats["looked_up"] += 1
        con.commit()
    stats["remaining"] = max(0, len(rows) - stats["looked_up"])
    return dict(stats)


# ------------------------------------------------------------------ OpenAlex
def backfill_openalex(con: sqlite3.Connection, http: CachedClient, max_calls: int = 400) -> dict:
    """Every faculty publication with a DOI: OpenAlex keywords and topics, with their scores."""
    from .openalex import _params
    rows = [r for r in _targets(con, "openalex") if "," not in r["doi"] and "|" not in r["doi"]]
    stats: Counter = Counter()
    for i in range(0, len(rows), OPENALEX_BATCH):
        if stats["calls"] >= max_calls:
            log.warning("OpenAlex call budget (%d) reached; re-run to continue", max_calls)
            break
        chunk = rows[i:i + OPENALEX_BATCH]
        by_doi = {r["doi"]: r["pub_id"] for r in chunk}
        data = http.get_json(OPENALEX_WORKS, _params(http, filter="doi:" + "|".join(by_doi),
                                                     select="id,doi,keywords,topics",
                                                     **{"per-page": OPENALEX_BATCH}))
        stats["calls"] += 1
        found = set()
        for w in data.get("results") or []:
            pid = by_doi.get(_doi(w.get("doi")))
            if not pid:
                continue
            found.add(pid)
            stats["keyword_edges"] += add_edges(
                con, pid, [(k.get("display_name") or "", "openalex:keyword", k.get("score")) for k in w.get("keywords") or []],
                replace_sources=["openalex:keyword"])
            stats["topic_edges"] += add_edges(
                con, pid, [(t.get("display_name") or "", "openalex:topic", t.get("score")) for t in w.get("topics") or []],
                replace_sources=["openalex:topic"])
        for r in chunk:
            _looked_up(con, r["pub_id"], "openalex", r["pub_id"] in found)
        stats["looked_up"] += len(chunk)
        stats["found"] += len(found)
        con.commit()
    stats["remaining"] = max(0, len(rows) - stats["looked_up"])
    return dict(stats)
