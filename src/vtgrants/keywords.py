"""Keyword nodes and publication -> keyword edges (the keyword layer of the graph).

Every edge records who assigned the keyword:

  author:scopus     author keywords in the Scopus export      chosen by the paper's authors
  author:europepmc  author keywords from Europe PMC           chosen by the paper's authors
  author:elsevier   author keywords from ScienceDirect        chosen by the paper's authors
  index:scopus      Scopus index keywords (EMTREE, MeSH...)   assigned by an indexer
  mesh:europepmc    MeSH headings from Europe PMC             assigned by an indexer
  openalex:keyword  OpenAlex keywords (scored)                assigned by OpenAlex's classifier
  openalex:topic    OpenAlex topics (scored)                  assigned by OpenAlex's classifier

Author keywords are part of the publication's own text (`publication.author_keywords`), so the
coverage judge may quote them as evidence. Every other source is used only to find and connect
publications (retrieval, query expansion), never as quoted evidence.
"""
from __future__ import annotations

import re
import sqlite3
from typing import Iterable

AUTHOR_PREFIX = "author:"
_TOK = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-]*")


def _sing(t: str) -> str:
    """Crude singular. It only has to map the forms of one word to one key, consistently."""
    if len(t) > 4 and t.endswith("ies"):
        return t[:-3] + "y"                      # studies -> study
    if len(t) > 5 and t.endswith(("sses", "xes", "ches", "shes")):
        return t[:-2]                            # processes -> process, approaches -> approach
    if len(t) > 4 and t.endswith("s") and not t.endswith(("ss", "us", "is")):
        return t[:-1]                            # cancers -> cancer; virus, analysis unchanged
    return t


def tokens(s: str) -> list[str]:
    """Normalized word tokens (lowercase, singular); the units keyword ids are built from."""
    return [t for t in (_sing(t.lower().strip("-")) for t in _TOK.findall(s or "")) if t]


def norm_keyword(s: str) -> str:
    """'Quality-of-Life Assessments' -> 'quality-of-life assessment'. Empty when not a usable phrase."""
    toks = tokens(s)
    key = " ".join(toks)
    return key if 1 <= len(toks) <= 8 and len(key) >= 3 else ""


def split_keywords(raw: str | None) -> list[str]:
    return [k.strip() for k in re.split(r"[;|]", raw or "") if k.strip()]


def add_edges(con: sqlite3.Connection, pub_id: str, items: Iterable[tuple[str, str, float | None]],
              replace_sources: Iterable[str] = ()) -> int:
    """items: (surface phrase, source, score). This publication's existing edges from
    `replace_sources` are dropped first, so a re-run never leaves stale keywords behind."""
    for src in replace_sources:
        con.execute("DELETE FROM publication_keyword WHERE pub_id=? AND source=?", (pub_id, src))
    n = 0
    for display, source, score in items:
        kid = norm_keyword(display)
        if not kid:
            continue
        con.execute("INSERT INTO keyword (kw_id, display) VALUES (?, ?) ON CONFLICT (kw_id) DO NOTHING",
                    (kid, display.strip()[:200]))
        con.execute("INSERT INTO publication_keyword (pub_id, kw_id, source, score) VALUES (?, ?, ?, ?) "
                    "ON CONFLICT (pub_id, kw_id, source) DO UPDATE SET score=excluded.score",
                    (pub_id, kid, source, score))
        n += 1
    return n


def sync_from_columns(con: sqlite3.Connection, pub_ids: Iterable[str] | None = None) -> dict:
    """(Re)build the author:* and index:scopus edges from publication.author_keywords and
    publication.index_keywords. With no pub_ids, every publication is rebuilt."""
    sql = "SELECT pub_id, author_keywords, author_keywords_source, index_keywords FROM publication"
    if pub_ids is None:
        # a reload of the Scopus export can blank keywords that a backfill had filled: forget
        # those lookups so the next backfill asks again
        con.execute("DELETE FROM keyword_lookup WHERE source IN ('europepmc','elsevier') AND pub_id IN "
                    "(SELECT pub_id FROM publication WHERE author_keywords IS NULL AND author_keywords_source IS NOT NULL)")
        con.execute("UPDATE publication SET author_keywords_source=NULL WHERE author_keywords IS NULL")
        con.execute("DELETE FROM publication_keyword WHERE source LIKE 'author:%' OR source='index:scopus'")
        rows = con.execute(sql).fetchall()
    else:
        rows = [r for p in pub_ids for r in con.execute(sql + " WHERE pub_id=?", (p,))]
    stats = {"publications": 0, "author_edges": 0, "index_edges": 0}
    for r in rows:
        src = AUTHOR_PREFIX + (r["author_keywords_source"] or "scopus")
        if pub_ids is not None:
            con.execute("DELETE FROM publication_keyword WHERE pub_id=? AND (source LIKE 'author:%' OR "
                        "source='index:scopus')", (r["pub_id"],))
        a = add_edges(con, r["pub_id"], [(k, src, None) for k in split_keywords(r["author_keywords"])])
        i = add_edges(con, r["pub_id"], [(k, "index:scopus", None) for k in split_keywords(r["index_keywords"])])
        stats["publications"] += 1
        stats["author_edges"] += a
        stats["index_edges"] += i
    con.commit()
    return stats


def fill_author_keywords(con: sqlite3.Connection, pub_id: str, keywords: list[str], source: str) -> bool:
    """Fill a publication's missing author keywords from a publisher or repository record.
    Never overwrites keywords that are already there."""
    kws = [k.strip() for k in keywords if k and k.strip()]
    if not kws:
        return False
    cur = con.execute("UPDATE publication SET author_keywords=?, author_keywords_source=? "
                      "WHERE pub_id=? AND author_keywords IS NULL", ("; ".join(kws), source, pub_id))
    if cur.rowcount:
        sync_from_columns(con, [pub_id])
    return bool(cur.rowcount)


def summary(con: sqlite3.Connection) -> dict:
    """Keyword coverage of faculty publications, per source."""
    fac = "pub_id IN (SELECT pub_id FROM authorship WHERE faculty_id IS NOT NULL)"
    total = con.execute(f"SELECT COUNT(*) FROM publication WHERE {fac}").fetchone()[0]
    out = {"faculty_publications": total, "keywords": con.execute("SELECT COUNT(*) FROM keyword").fetchone()[0]}
    for src, n_pub, n_edge in con.execute(f"SELECT source, COUNT(DISTINCT pub_id), COUNT(*) FROM publication_keyword "
                                          f"WHERE {fac} GROUP BY source ORDER BY source"):
        out[src] = {"publications": n_pub, "edges": n_edge}
    out["with_author_keywords"] = con.execute(
        f"SELECT COUNT(*) FROM publication WHERE {fac} AND author_keywords IS NOT NULL").fetchone()[0]
    out["with_any_keyword"] = con.execute(
        f"SELECT COUNT(DISTINCT pub_id) FROM publication_keyword WHERE {fac}").fetchone()[0]
    return out
