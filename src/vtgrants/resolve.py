"""Entity resolution: link award PIs/co-PIs to roster faculty.

Order of evidence (plan Phase 3):
  1. ORCID: the faculty member's public ORCID fundings list this award's grant number.
  2. Name (+ Scopus name variants) with department, hire-date, co-author and topic checks.

Confidence >= AUTO is linked; [REVIEW, AUTO) goes to review_queue with the reasons and is
NOT linked; below REVIEW is recorded as rejected. Human decisions (status 'confirmed' or
'rejected_manual') are never overwritten by a re-run.
"""
from __future__ import annotations

import json
import logging
import re
import sqlite3
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, timedelta

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .db import get_state, upsert
from .names import PersonName, given_compat, name_similarity, parse_name

log = logging.getLogger(__name__)

AUTO, REVIEW = 0.85, 0.5
HUMAN_STATUSES = ("confirmed", "rejected_manual")

# NSF directorate/division -> roster departments that plausibly hold such awards
NSF_DEPT = {
    "MPS/DMS": {"Mathematics", "Statistics", "Academy of Data Science"},
    "MPS/CHE": {"Chemistry"}, "MPS/PHY": {"Physics"}, "MPS/AST": {"Physics"},
    "MPS/DMR": {"Physics", "Chemistry"}, "MPS": {"Mathematics", "Statistics", "Chemistry", "Physics"},
    "BIO": {"Biological Sciences", "School of Neuroscience", "Chemistry"},
    "GEO": {"Geosciences", "Biological Sciences", "Chemistry", "Physics"},
    "SBE": {"Psychology", "Economics", "School of Neuroscience"},
    "CISE": {"Mathematics", "Statistics", "Physics", "Academy of Data Science"},
}
NEUTRAL_DIRS = {"EDU", "EHR", "ENG", "TIP", "OD", "O/D", "OIA", "OPP", "BFA", "IIA"}
NIH_DEPT = {"Biological Sciences", "School of Neuroscience", "Psychology", "Chemistry", "Statistics",
            "Mathematics", "Physics", "Academy of Data Science"}


def dept_compat(award: dict, dept: str) -> int:
    """+1 compatible, 0 unknown/neutral, -1 incompatible."""
    if award["source"] == "nih":
        return 1 if dept in NIH_DEPT else 0
    if award["source"] != "nsf" or not award.get("sub_agency"):
        return 0
    sa = award["sub_agency"]
    d = sa.split("/")[0]
    if d in NEUTRAL_DIRS or dept in ("Dean of Science",):
        return 0
    allowed = NSF_DEPT.get(sa) or NSF_DEPT.get(d)
    if allowed is None:
        return 0
    return 1 if dept in allowed else -1


@dataclass
class Candidate:
    faculty_id: str
    confidence: float
    reasons: list[str] = field(default_factory=list)
    orcid: bool = False


class Resolver:
    def __init__(self, con: sqlite3.Connection):
        self.con = con
        self.fac = {r["faculty_id"]: dict(r) for r in con.execute("SELECT * FROM faculty")}
        self.names: dict[str, list[PersonName]] = defaultdict(list)
        self.by_last: dict[str, set[str]] = defaultdict(set)
        for fid, f in self.fac.items():
            self._add_name(fid, parse_name(f["display_name"]))
        for r in con.execute("SELECT faculty_id, variant FROM faculty_name_variant"):
            self._add_name(r["faculty_id"], parse_name(r["variant"]))
        self._build_coauthors()
        self._build_topics()
        self._build_orcid_index()

    def _add_name(self, fid: str, n: PersonName) -> None:
        if n.last and n not in self.names[fid]:
            self.names[fid].append(n)
            for p in n.last_parts:
                self.by_last[p].add(fid)

    def _build_coauthors(self) -> None:
        self.coauthors: dict[str, set[str]] = defaultdict(set)
        rows = self.con.execute("""SELECT a.faculty_id, b.author_name FROM authorship a
                                   JOIN authorship b ON a.pub_id=b.pub_id AND a.position<>b.position
                                   WHERE a.faculty_id IS NOT NULL""")
        for r in rows:
            self.coauthors[r["faculty_id"]].add(parse_name(r["author_name"]).key())
        # name commonness: distinct author IDs sharing 'last|first-initial' across all authorships
        self.commonness: dict[str, int] = defaultdict(int)
        seen = set()
        for r in self.con.execute("SELECT author_name, author_ext_id FROM authorship WHERE author_ext_id IS NOT NULL"):
            k = parse_name(r["author_name"]).key()
            if (k, r["author_ext_id"]) not in seen:
                seen.add((k, r["author_ext_id"]))
                self.commonness[k] += 1

    def _build_topics(self) -> None:
        docs: dict[str, list[str]] = defaultdict(list)
        for r in self.con.execute("""SELECT a.faculty_id, p.title, p.author_keywords FROM authorship a
                                     JOIN publication p USING (pub_id) WHERE a.faculty_id IS NOT NULL"""):
            docs[r["faculty_id"]].append(f"{r['title']} {r['author_keywords'] or ''}")
        self.topic_ids = list(docs)
        self.topic_row = {fid: i for i, fid in enumerate(self.topic_ids)}
        if not docs:
            self.tfidf = None
            return
        self.tfidf = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=2, max_features=50000)
        self.topic_mat = normalize(self.tfidf.fit_transform([" ".join(docs[f]) for f in self.topic_ids]))

    def _build_orcid_index(self) -> None:
        self.orcid_grants: dict[str, set[str]] = defaultdict(set)
        for fid in self.fac:
            raw = get_state(self.con, "orcid", f"fundings:{fid}")
            for fnd in json.loads(raw) if raw else []:
                for g in fnd.get("grant_numbers") or []:
                    self.orcid_grants[_norm_grant(g)].add(fid)

    def topic_sim(self, fid: str, text: str) -> float | None:
        if self.tfidf is None or fid not in self.topic_row or not text:
            return None
        v = normalize(self.tfidf.transform([text]))
        return float((self.topic_mat[self.topic_row[fid]] @ v.T).toarray()[0, 0])

    def candidates(self, award: dict, person: dict, others: list[str]) -> list[Candidate]:
        native = award["award_id"].split(":", 1)[1]
        by_orcid = self.orcid_grants.get(_norm_grant(native), set())
        pn = parse_name(person["name_raw"], order="first_last")
        pool: set[str] = set()
        for p in pn.last_parts:
            pool |= self.by_last.get(p, set())
        scored: list[Candidate] = []
        for fid in pool:
            primary = self.names[fid][0]  # roster spelling
            usable = self.names[fid]
            if len(primary.first) > 1 and len(pn.first) > 1 and not given_compat(pn.given, primary.given)[0]:
                # Full first names conflict with the roster. Only full-name variants from the person's own
                # Scopus profile may bridge it ('Leman, Scotland C.'); an initials-only variant
                # ('Das, S.') would match any S. Das and must not.
                usable = [n for n in usable[1:] if len(n.first) > 1]
            if not usable:
                continue
            s, basis = max((name_similarity(pn, n) for n in usable), key=lambda x: x[0])
            if s <= 0:
                continue
            if fid in by_orcid:
                scored.append(Candidate(fid, 1.0, ["ORCID funding record lists this grant number", basis], orcid=True))
                continue
            scored.append(Candidate(fid, s, [f"{basis} ({s:.2f})"]))
        name_matches = [c for c in scored if not c.orcid]  # ORCID evidence is decisive; names get checked
        for c in name_matches:
            f = self.fac[c.faculty_id]
            if any(o.orcid for o in scored):
                c.confidence -= 0.5
                c.reasons.append("another roster member's ORCID record claims this grant")
            elif len(scored) > 1:
                c.confidence -= 0.25
                c.reasons.append(f"ambiguous: {len(scored)} roster members share this name")
            if self.commonness.get(pn.key(), 0) > 3:
                c.confidence -= 0.05
                c.reasons.append("common name in publication data")
            if award.get("start_date") and f.get("hire_date"):
                if date.fromisoformat(award["start_date"][:10]) < date.fromisoformat(f["hire_date"]) - timedelta(days=365):
                    c.confidence -= 0.25
                    c.reasons.append(f"award starts {award['start_date'][:10]}, >1y before VT hire {f['hire_date']}")
            dc = dept_compat(award, f["department"] or "")
            if dc:
                c.confidence += 0.05 if dc > 0 else -0.15
                c.reasons.append(f"{award.get('sub_agency') or award['source']} vs {f['department']}: "
                                 + ("compatible" if dc > 0 else "unusual"))
            if person.get("email") and not person["email"].endswith("vt.edu"):
                c.confidence -= 0.1
                c.reasons.append(f"non-VT email {person['email']}")
            overlap = [o for o in others if parse_name(o, order="first_last").key() in self.coauthors[c.faculty_id]]
            if overlap:
                c.confidence += 0.1
                c.reasons.append(f"co-investigator(s) {overlap} are co-authors")
            ts = self.topic_sim(c.faculty_id, f"{award.get('title') or ''} {award.get('abstract') or ''}")
            if ts is not None:
                if ts >= 0.12:
                    c.confidence += 0.1
                    c.reasons.append(f"topic match with publications (tfidf {ts:.2f})")
                elif ts < 0.04:
                    c.confidence -= 0.15
                    c.reasons.append(f"weak topic match with publications (tfidf {ts:.2f})")
            c.confidence = round(max(0.0, min(1.0, c.confidence)), 3)
        return sorted(scored, key=lambda c: -c.confidence)


def _norm_grant(g: str) -> str:
    """Canonical grant key: NIH core project number (R01GM123456) or NSF 7-digit award id."""
    g = g.upper().replace(" ", "")
    m = re.search(r"[A-Z]\d{2}[A-Z]{2}\d{6}", g)       # NIH: '5R01GM123456-03' -> 'R01GM123456'
    if m:
        return m.group(0)
    m = re.search(r"(?<!\d)(\d{7})(?!\d)", g)          # NSF: 'DMS-1923221' -> '1923221'
    return m.group(1) if m else g.replace("-", "")


def resolve_awards(con: sqlite3.Connection, only_pending: bool = False) -> dict:
    r = Resolver(con)
    awards = {a["award_id"]: dict(a) for a in con.execute(
        "SELECT award_id, source, sub_agency, title, abstract, start_date FROM award WHERE source IN ('nsf','nih')")}
    people = defaultdict(list)
    for p in con.execute("SELECT * FROM award_person"):
        people[p["award_id"]].append(dict(p))
    stats: dict[str, int] = defaultdict(int)
    for aid, plist in people.items():
        award = awards.get(aid)
        if not award:
            continue
        for p in plist:
            if p["match_status"] in HUMAN_STATUSES or (only_pending and p["match_status"] != "pending"):
                stats["kept"] += 1
                continue
            others = [o["name_raw"] for o in plist if o["name_raw"] != p["name_raw"]]
            cands = r.candidates(award, p, others)
            key = f"{aid}|{p['role']}|{p['name_raw']}"
            con.execute("DELETE FROM review_queue WHERE item_type='award_person' AND item_key=? AND status='open'", (key,))
            if not cands:
                status, fid, conf, basis = "no_candidate", None, None, None
            else:
                best = cands[0]
                conf, basis = best.confidence, json.dumps(best.reasons)
                if conf >= AUTO and (len(cands) == 1 or cands[1].confidence < REVIEW):
                    status, fid = "auto", best.faculty_id
                elif conf >= REVIEW:
                    status, fid = "review", None
                else:
                    status, fid = "rejected", None
                for c in cands:
                    if c.confidence >= REVIEW and status == "review":
                        upsert(con, "review_queue", [{
                            "item_type": "award_person", "item_key": key, "person_name": p["name_raw"],
                            "candidate_faculty_id": c.faculty_id, "confidence": c.confidence,
                            "reasons": json.dumps(c.reasons)}], ["item_type", "item_key", "candidate_faculty_id"])
            con.execute("UPDATE award_person SET faculty_id=?, match_confidence=?, match_status=?, match_basis=? "
                        "WHERE award_id=? AND role=? AND name_raw=?",
                        (fid, conf, status, basis, aid, p["role"], p["name_raw"]))
            stats[status] += 1
    con.commit()
    return dict(stats)


def decide(con: sqlite3.Connection, item_key: str, faculty_id: str | None) -> None:
    """Human decision from the review queue. faculty_id=None rejects all candidates."""
    aid, role, name = item_key.split("|", 2)
    if faculty_id:
        con.execute("UPDATE award_person SET faculty_id=?, match_status='confirmed' WHERE award_id=? AND role=? AND name_raw=?",
                    (faculty_id, aid, role, name))
        con.execute("UPDATE review_queue SET status=CASE WHEN candidate_faculty_id=? THEN 'accepted' ELSE 'rejected' END "
                    "WHERE item_type='award_person' AND item_key=?", (faculty_id, item_key))
    else:
        con.execute("UPDATE award_person SET faculty_id=NULL, match_status='rejected_manual' WHERE award_id=? AND role=? AND name_raw=?",
                    (aid, role, name))
        con.execute("UPDATE review_queue SET status='rejected' WHERE item_type='award_person' AND item_key=?", (item_key,))
    con.commit()
