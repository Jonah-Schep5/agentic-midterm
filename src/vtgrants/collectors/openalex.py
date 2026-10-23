"""OpenAlex: assign OpenAlex author IDs and ORCID iDs to roster faculty, and (optionally)
pull recent works with abstracts.

OpenAlex now meters usage in USD per day (x-ratelimit-*-usd headers; list queries cost
~$0.001 without a key). To stay inside the free allowance we resolve identities by
batching DOIs we already hold from the Scopus export (50 DOIs per request) instead of
searching author-by-author.
"""
from __future__ import annotations

import json
import logging
import sqlite3
from collections import Counter, defaultdict

from ..db import set_state, upsert
from ..http import CachedClient
from ..names import name_similarity, parse_name

log = logging.getLogger(__name__)

API = "https://api.openalex.org"
VT_INSTITUTION = "I859038795"  # verified: /institutions?search=virginia tech -> Virginia Tech, ROR 02smfhw86
DOI_BATCH = 50


def _params(http: CachedClient, **p) -> dict:
    if http.s.openalex_api_key:
        p["api_key"] = http.s.openalex_api_key
    if http.s.contact_email:
        p["mailto"] = http.s.contact_email  # polite pool
    return p


def reconstruct_abstract(inv: dict[str, list[int]] | None) -> str | None:
    if not inv:
        return None
    pos: dict[int, str] = {}
    for word, idxs in inv.items():
        for i in idxs:
            pos[i] = word
    return " ".join(pos[i] for i in sorted(pos)) or None


def resolve_author_ids(con: sqlite3.Connection, http: CachedClient, dois_per_faculty: int = 4) -> dict:
    fac = con.execute("SELECT faculty_id, display_name FROM faculty").fetchall()
    names = {f["faculty_id"]: parse_name(f["display_name"]) for f in fac}
    # most recent DOIs per faculty member
    want: dict[str, list[str]] = defaultdict(list)
    for r in con.execute("""SELECT a.faculty_id, p.doi FROM authorship a JOIN publication p USING (pub_id)
                            WHERE a.faculty_id IS NOT NULL AND p.doi IS NOT NULL
                            ORDER BY p.year DESC, p.pub_id"""):
        if len(want[r["faculty_id"]]) < dois_per_faculty:
            want[r["faculty_id"]].append(r["doi"])
    all_dois = sorted({d for ds in want.values() for d in ds})
    works: dict[str, dict] = {}
    for i in range(0, len(all_dois), DOI_BATCH):
        chunk = all_dois[i:i + DOI_BATCH]
        data = http.get_json(f"{API}/works", _params(
            http, filter="doi:" + "|".join(chunk), select="id,doi,authorships", **{"per-page": DOI_BATCH}))
        for w in data.get("results") or []:
            works[(w.get("doi") or "").lower().replace("https://doi.org/", "")] = w
    stats = Counter()
    for fid, dois in want.items():
        votes: Counter = Counter()
        orcids: dict[str, str] = {}
        for d in dois:
            w = works.get(d)
            if not w:
                continue
            best = None
            for au in w.get("authorships") or []:
                a = au.get("author") or {}
                cand = parse_name(au.get("raw_author_name") or a.get("display_name") or "", order="first_last")
                score, _ = name_similarity(names[fid], cand)
                if score >= 0.7 and (best is None or score > best[0]):
                    best = (score, a)
            if best and best[1].get("id"):
                votes[best[1]["id"]] += 1
                if best[1].get("orcid"):
                    orcids[best[1]["id"]] = best[1]["orcid"]
        if not votes:
            stats["no_match"] += 1
            continue
        aid, n = votes.most_common(1)[0]
        conf = n / max(1, len([d for d in dois if d in works]))
        row = {"faculty_id": fid, "openalex_id": aid, "openalex_confidence": round(conf, 2)}
        if conf >= 0.5:
            con.execute("UPDATE faculty SET openalex_id=?, openalex_confidence=?, orcid=COALESCE(?, orcid) "
                        "WHERE faculty_id=?", (aid, row["openalex_confidence"], orcids.get(aid), fid))
            stats["assigned"] += 1
            stats["with_orcid"] += int(aid in orcids)
        else:
            upsert(con, "review_queue", [{
                "item_type": "openalex_author", "item_key": aid, "person_name": names[fid].last,
                "candidate_faculty_id": fid, "confidence": conf,
                "reasons": json.dumps([f"{n}/{len(dois)} DOIs agree", "split OpenAlex author profiles?"])}],
                ["item_type", "item_key", "candidate_faculty_id"])
            stats["review"] += 1
    set_state(con, "openalex", "resolve_author_ids", json.dumps(stats))
    con.commit()
    return dict(stats)


def collect_recent_works(con: sqlite3.Connection, http: CachedClient, since_year: int, max_calls: int = 40) -> int:
    """Add works newer than the Scopus export (cursor paging per author). Budget-capped."""
    calls, added = 0, 0
    for f in con.execute("SELECT faculty_id, openalex_id FROM faculty WHERE openalex_id IS NOT NULL "
                         "ORDER BY faculty_id").fetchall():
        cursor = "*"
        while cursor and calls < max_calls:
            data = http.get_json(f"{API}/works", _params(
                http, filter=f"author.id:{f['openalex_id'].rsplit('/', 1)[-1]},from_publication_date:{since_year}-01-01",
                select="id,doi,title,publication_year,primary_location,abstract_inverted_index,authorships,cited_by_count,type",
                cursor=cursor, **{"per-page": 100}))
            calls += 1
            for w in data.get("results") or []:
                doi = (w.get("doi") or "").lower().replace("https://doi.org/", "") or None
                if doi and con.execute("SELECT 1 FROM publication WHERE doi=?", (doi,)).fetchone():
                    continue  # already have it from Scopus
                pid = f"openalex:{w['id'].rsplit('/', 1)[-1]}"
                src = ((w.get("primary_location") or {}).get("source") or {}).get("display_name")
                upsert(con, "publication", [{
                    "pub_id": pid, "doi": doi, "title": w.get("title") or "", "year": w.get("publication_year"),
                    "venue": src, "abstract": reconstruct_abstract(w.get("abstract_inverted_index")),
                    "doc_type": w.get("type"), "cited_by": w.get("cited_by_count") or 0,
                    "url": w["id"], "source": "openalex"}], ["pub_id"])
                for pos, au in enumerate(w.get("authorships") or []):
                    a = au.get("author") or {}
                    upsert(con, "authorship", [{
                        "pub_id": pid, "position": pos, "author_name": a.get("display_name") or "",
                        "author_ext_id": a.get("id"),
                        "faculty_id": f["faculty_id"] if a.get("id") == f["openalex_id"] else None}],
                        ["pub_id", "position"])
                added += 1
            cursor = (data.get("meta") or {}).get("next_cursor")
        if calls >= max_calls:
            log.warning("OpenAlex call budget (%d) reached; re-run to continue (cached pages are free)", max_calls)
            break
    con.commit()
    return added
