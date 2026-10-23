"""Loaders for the local exports supplied with the project:

- authors.csv                  : VT College of Science roster (SciVal/HR export, one row per person)
- publications.csv(.zip)       : Scopus export of those authors' publications
- faculty_awards_matched.csv   : honors already matched by match_awards.py (VT prestigious
                                 awards table + National Academies list, NRC crosswalk)

The roster stands in for Phase 1 (public directory scraping); see README 'Known gaps'.
"""
from __future__ import annotations

import csv
import hashlib
import io
import logging
import re
import sqlite3
import zipfile
from datetime import date
from pathlib import Path

from ..db import upsert
from ..names import given_compat, parse_name

log = logging.getLogger(__name__)


def faculty_id_for(scopus_id: str, display_name: str) -> str:
    n = parse_name(display_name)
    raw = f"{scopus_id.strip()}|{n.last}|{' '.join(n.given)}"
    return "F-" + hashlib.sha1(raw.encode()).hexdigest()[:10]


def career_stage(rank: str, appt: str) -> str:
    r, a = (rank or "").lower(), (appt or "").lower()
    if "postdoc" in r:
        return "postdoc"
    if a.startswith("e-") or r.startswith("research") or "research" in r and "professor" in r:
        return "research"
    if "instructor" in r or "lecturer" in r or "collegiate" in r or "of practice" in r or a.startswith("c-"):
        return "instructional"
    if "administrative" in r or a.startswith(("g-", "h-", "i-")):
        return "admin"
    if "assistant professor" in r:
        return "early"
    if "associate professor" in r:
        return "mid"
    if r == "professor" or "professor" in r:
        return "senior"
    return "other"


def _float(v: str | None) -> float | None:
    try:
        return float(v) if v not in (None, "") else None
    except ValueError:
        return None


def _int(v: str | None) -> int | None:
    try:
        return int(float(v)) if v not in (None, "") else None
    except ValueError:
        return None


def load_roster(con: sqlite3.Connection, path: Path, refreshed_at: str | None = None) -> int:
    """Upsert the roster. refreshed_at (default: the file's modification date) is recorded per
    faculty member as the date its metrics were last refreshed, and shown beside every metric."""
    refreshed_at = refreshed_at or date.fromtimestamp(path.stat().st_mtime).isoformat()
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    scopus_counts: dict[str, int] = {}
    for r in rows:
        scopus_counts[r["Scopus ID"]] = scopus_counts.get(r["Scopus ID"], 0) + 1
    out = []
    for r in rows:
        n = parse_name(r["Author"])
        sid = (r.get("Scopus ID") or "").strip()
        out.append({
            "faculty_id": faculty_id_for(sid, r["Author"]),
            "display_name": r["Author"].strip(),
            "last_name": n.last, "given_names": " ".join(n.given),
            "functional_title": r.get("Functional Title") or None,
            "rank": r.get("Rank"), "appointment_type": r.get("Appointment Type"),
            "tenure": r.get("Tenure"), "career_stage": career_stage(r.get("Rank", ""), r.get("Appointment Type", "")),
            "department": r.get("Department"), "college": r.get("College"),
            "hire_date": r.get("Hire Date") or None,
            "scopus_id": sid or None, "scopus_id_shared": int(scopus_counts.get(sid, 0) > 1),
            "h_index": _int(r.get("H-Index")), "h5_index": _int(r.get("H5 Index")),
            "top_quartile_pct": _float(r.get("Top Journal Quartile %")),
            "scholarly_output": _int(r.get("Scholarly Output")),
            "citation_count": _int(r.get("Citation Count")), "metrics_refreshed_at": refreshed_at,
            "roster_source": path.name,
        })
        # Deliberately NOT loaded: Gender and collaboration percentages. Gender is personal
        # data outside the plan's allowed fields and must not influence matching.
    shared = [o["display_name"] for o in out if o["scopus_id_shared"]]
    if shared:
        log.warning("Roster assigns one Scopus ID to several people: %s (authorships will be "
                    "disambiguated by name)", shared)
    n = upsert(con, "faculty", out, ["faculty_id"])
    con.commit()
    return n


AUTHOR_RE = re.compile(r"^(.*)\s\((\d+)\)$")


def _open_pubs(path: Path) -> io.TextIOBase:
    if path.suffix == ".zip":
        z = zipfile.ZipFile(path)
        name = next(n for n in z.namelist() if n.endswith(".csv"))
        return io.TextIOWrapper(z.open(name), encoding="utf-8-sig")
    return open(path, encoding="utf-8-sig")


def load_scopus_publications(con: sqlite3.Connection, path: Path) -> tuple[int, int]:
    fac = con.execute("SELECT faculty_id, scopus_id, last_name, given_names FROM faculty").fetchall()
    by_sid: dict[str, list[sqlite3.Row]] = {}
    for f in fac:
        by_sid.setdefault(f["scopus_id"], []).append(f)

    pubs, auths, variants = [], [], set()
    for r in csv.DictReader(_open_pubs(path)):
        eid = r.get("EID") or ""
        if not eid:
            continue
        pid = f"scopus:{eid}"
        pubs.append({
            "pub_id": pid, "doi": (r.get("DOI") or "").lower() or None, "title": r.get("Title") or "",
            "year": _int(r.get("Year")), "venue": r.get("Source title") or None,
            "abstract": _clean_abstract(r.get("Abstract")),
            "author_keywords": r.get("Author Keywords") or None, "index_keywords": r.get("Index Keywords") or None,
            "doc_type": r.get("Document Type") or None, "cited_by": _int(r.get("Cited by")) or 0,
            "url": r.get("Link") or None, "source": "scopus_export",
        })
        for pos, entry in enumerate([e.strip() for e in (r.get("Author full names") or "").split(";") if e.strip()]):
            m = AUTHOR_RE.match(entry)
            name, sid = (m.group(1), m.group(2)) if m else (entry, None)
            fid = None
            cands = by_sid.get(sid, []) if sid else []
            if len(cands) == 1:
                fid = cands[0]["faculty_id"]
            elif len(cands) > 1:  # shared Scopus ID in roster: pick the name-compatible person
                pn = parse_name(name)
                ok = [c for c in cands if c["last_name"] == pn.last
                      and given_compat(pn.given, tuple(c["given_names"].split()))[0]]
                fid = ok[0]["faculty_id"] if len(ok) == 1 else None
            if fid:
                variants.add((fid, name, "scopus_export"))
            auths.append({"pub_id": pid, "position": pos, "author_name": name,
                          "author_ext_id": f"scopus:{sid}" if sid else None, "faculty_id": fid})
    upsert(con, "publication", pubs, ["pub_id"])
    upsert(con, "authorship", auths, ["pub_id", "position"])
    upsert(con, "faculty_name_variant",
           [{"faculty_id": f, "variant": v, "source": s} for f, v, s in variants],
           ["faculty_id", "variant", "source"])
    con.commit()
    return len(pubs), sum(1 for a in auths if a["faculty_id"])


def _clean_abstract(a: str | None) -> str | None:
    if not a or a.strip().lower() in ("[no abstract available]", ""):
        return None
    # Scopus appends publisher copyright lines
    return re.sub(r"\s*(©|\(c\)|Copyright ©).*$", "", a.strip(), flags=re.I | re.S) or None


def load_honors(con: sqlite3.Connection, path: Path) -> int:
    by_sid_name = {(f["scopus_id"], f["display_name"]): f["faculty_id"]
                   for f in con.execute("SELECT faculty_id, scopus_id, display_name FROM faculty")}
    out = []
    for r in csv.DictReader(open(path, encoding="utf-8-sig")):
        fid = by_sid_name.get((r["Scopus ID"], r["Author"]))
        if not fid:
            log.warning("honor row for unknown faculty %s", r["Author"])
            continue
        out.append({"faculty_id": fid, "award_name": r["Award"], "year": r.get("Year") or "",
                    "source": r["Source"], "designation": r.get("VT Designation") or None,
                    "nrc_award": r.get("NRC Award") or None, "nrc_designation": r.get("NRC Designation") or None})
    upsert(con, "honor", out, ["faculty_id", "award_name", "year", "source"])
    con.commit()
    return len(out)
