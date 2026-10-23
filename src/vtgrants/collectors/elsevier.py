"""Elsevier Scopus APIs: refresh faculty publications and metrics (R5, R6, R9).

- Scopus Search API  GET https://api.elsevier.com/content/search/scopus?query=AU-ID(<id>)
- Author Retrieval   GET https://api.elsevier.com/content/author/author_id/<id>?view=METRICS

The key is read from ELSEVIER_API_KEY (and optional ELSEVIER_INSTTOKEN) and sent as a header,
so it never appears in a URL, a log line or the HTTP cache. Requests are spaced per host
(see http.HOST_INTERVALS) and capped per run (`max_calls`) to stay inside Elsevier's weekly
quotas. Scopus data stays in the local stores; exports carry only citation-length quotes.

NOT verified against live responses: no Elsevier key was available when this was written.
Field names follow Elsevier's published API documentation. Run with a small `--max-calls`
first and compare with a record from the Scopus export.
"""
from __future__ import annotations

import logging
import os
import sqlite3
from datetime import date

from ..db import upsert
from ..http import CachedClient

log = logging.getLogger(__name__)
SEARCH = "https://api.elsevier.com/content/search/scopus"
AUTHOR = "https://api.elsevier.com/content/author/author_id/{}"


def _headers() -> dict:
    key = os.getenv("ELSEVIER_API_KEY", "")
    if not key:
        raise RuntimeError("ELSEVIER_API_KEY is not set (.env); the Elsevier collector cannot run")
    h = {"X-ELS-APIKey": key, "Accept": "application/json"}
    if os.getenv("ELSEVIER_INSTTOKEN"):
        h["X-ELS-Insttoken"] = os.environ["ELSEVIER_INSTTOKEN"]
    return h


def parse_entry(e: dict) -> tuple[dict, list[dict]]:
    eid = e.get("eid") or ""
    year = (e.get("prism:coverDate") or "")[:4]
    pub = {"pub_id": f"scopus:{eid}", "doi": (e.get("prism:doi") or "").lower() or None,
           "title": e.get("dc:title") or "", "year": int(year) if year.isdigit() else None,
           "venue": e.get("prism:publicationName"), "abstract": e.get("dc:description"),
           "author_keywords": "; ".join(k.strip() for k in (e.get("authkeywords") or "").split("|") if k.strip()) or None,
           "index_keywords": None, "doc_type": e.get("subtypeDescription"),
           "cited_by": int(e.get("citedby-count") or 0), "url": e.get("prism:url"), "source": "scopus_api"}
    authors = []
    for a in e.get("author") or []:
        seq = int(a.get("@seq") or len(authors) + 1) - 1
        authors.append({"pub_id": pub["pub_id"], "position": seq, "author_name": a.get("authname") or "",
                        "author_ext_id": f"scopus:{a['authid']}" if a.get("authid") else None})
    return pub, authors


def refresh_faculty(con: sqlite3.Connection, http: CachedClient, since_year: int, max_calls: int = 200,
                    today: date | None = None) -> dict:
    headers = _headers()
    today = today or date.today()
    fac = con.execute("SELECT faculty_id, scopus_id FROM faculty WHERE scopus_id IS NOT NULL AND scopus_id_shared=0 "
                      "ORDER BY COALESCE(metrics_refreshed_at, '') , faculty_id").fetchall()
    by_sid = {f["scopus_id"]: f["faculty_id"] for f in fac}
    calls = pubs = refreshed = 0
    for f in fac:
        if calls >= max_calls:
            break
        start, total = 0, None
        while total is None or start < total:
            if calls >= max_calls:
                break
            data = http.request_json("GET", SEARCH, headers=headers, use_cache=False, params={
                "query": f"AU-ID({f['scopus_id']}) AND PUBYEAR > {since_year - 1}", "view": "COMPLETE",
                "start": start, "count": 25})
            calls += 1
            res = data.get("search-results") or {}
            total = int(res.get("opensearch:totalResults") or 0)
            entries = [e for e in res.get("entry") or [] if e.get("eid")]
            if not entries:
                break
            for e in entries:
                pub, authors = parse_entry(e)
                for a in authors:
                    sid = (a["author_ext_id"] or "").removeprefix("scopus:")
                    a["faculty_id"] = by_sid.get(sid)
                upsert(con, "publication", [pub], ["pub_id"])
                upsert(con, "authorship", authors, ["pub_id", "position"])
                pubs += 1
            start += len(entries)
        if calls < max_calls:
            m = http.request_json("GET", AUTHOR.format(f["scopus_id"]), headers=headers, use_cache=False,
                                  params={"view": "METRICS"})
            calls += 1
            core = ((m.get("author-retrieval-response") or [{}])[0])
            h = core.get("h-index")
            cites = (core.get("coredata") or {}).get("citation-count")
            con.execute("UPDATE faculty SET h_index=COALESCE(?, h_index), citation_count=COALESCE(?, citation_count), "
                        "metrics_refreshed_at=? WHERE faculty_id=?",
                        (int(h) if h else None, int(cites) if cites else None, today.isoformat(), f["faculty_id"]))
            refreshed += 1
        con.commit()
    return {"api_calls": calls, "publications_upserted": pubs, "faculty_refreshed": refreshed}
