"""Funded-award collectors: NSF Award Search, NIH RePORTER, USAspending.

Every collector pages through a bounded window (a year / fiscal year), records the
finished window in collector_state, and reads pages through the disk cache, so a
re-run is cheap and never double-inserts (upserts on natural keys).

Field names verified against live responses on 2026-09-23 (see README).
"""
from __future__ import annotations

import json
import logging
import re
import sqlite3
from collections import defaultdict
from datetime import datetime
from typing import Any, Iterator

from ..db import get_state, set_state, upsert
from ..http import CachedClient

log = logging.getLogger(__name__)

# ---------------------------------------------------------------- NSF
NSF_URL = "https://api.nsf.gov/services/v1/awards.json"
NSF_AWARDEE = "Virginia Polytechnic Institute and State University"
NSF_FIELDS = ("id,title,abstractText,agency,awardeeName,startDate,expDate,estimatedTotalAmt,"
              "fundsObligatedAmt,fundProgramName,program,dirAbbr,divAbbr,orgLongName,orgLongName2,"
              "pdPIName,piFirstName,piLastName,piEmail,coPDPI,pi,transType,cfdaNumber")
NSF_RPP = 25


def _nsf_date(s: str | None) -> str | None:
    if not s:
        return None
    try:
        return datetime.strptime(s, "%m/%d/%Y").date().isoformat()
    except ValueError:
        return None


def _split_name_email(entry: str) -> tuple[str, str | None]:
    """NSF coPDPI entries look like 'Prahalada Rao prahalad@vt.edu'."""
    parts = entry.strip().split()
    if parts and "@" in parts[-1]:
        return " ".join(parts[:-1]), parts[-1].lower()
    return entry.strip(), None


def parse_nsf_award(a: dict[str, Any]) -> tuple[dict, list[dict]]:
    aid = f"nsf:{a['id']}"
    amount = a.get("estimatedTotalAmt") or a.get("fundsObligatedAmt")
    award = {
        "award_id": aid, "source": "nsf", "agency": "NSF",
        "sub_agency": "/".join(x for x in (a.get("dirAbbr"), a.get("divAbbr")) if x) or None,
        "program": a.get("fundProgramName"), "title": a.get("title"),
        "abstract": (a.get("abstractText") or "").replace("\r\n", "\n").strip() or None,
        "start_date": _nsf_date(a.get("startDate")), "end_date": _nsf_date(a.get("expDate")),
        "amount": float(amount) if amount else None,
        "url": f"https://www.nsf.gov/awardsearch/showAward?AWD_ID={a['id']}",
        "raw_json": json.dumps({k: a.get(k) for k in ("program", "orgLongName", "orgLongName2", "transType", "cfdaNumber")}),
    }
    people = []
    pi_name = a.get("pdPIName") or " ".join(x for x in (a.get("piFirstName"), a.get("piLastName")) if x)
    if pi_name:
        people.append({"award_id": aid, "role": "PI", "name_raw": pi_name.strip(),
                       "email": (a.get("piEmail") or "").lower() or None})
    for entry in a.get("coPDPI") or []:
        name, email = _split_name_email(entry)
        if name and name != pi_name:
            people.append({"award_id": aid, "role": "coPI", "name_raw": name, "email": email})
    return award, people


def collect_nsf(con: sqlite3.Connection, http: CachedClient, start_year: int, end_year: int) -> int:
    total = 0
    for year in range(start_year, end_year + 1):
        done = get_state(con, "nsf", f"year:{year}")
        offset = 1  # NSF offsets are 1-based
        n_year = 0
        while True:
            params = {"awardeeName": f'"{NSF_AWARDEE}"', "printFields": NSF_FIELDS, "rpp": NSF_RPP,
                      "offset": offset, "startDateStart": f"01/01/{year}", "startDateEnd": f"12/31/{year}"}
            data = http.get_json(NSF_URL, params, use_cache=True)
            awards = (data.get("response") or {}).get("award") or []
            for a in awards:
                # awardeeName is a phrase search; keep exact VT awardee only
                if "virginia polytechnic" not in (a.get("awardeeName") or "").lower():
                    continue
                award, people = parse_nsf_award(a)
                upsert(con, "award", [award], ["award_id"])
                _upsert_people(con, people)
                n_year += 1
            if len(awards) < NSF_RPP:
                break
            offset += NSF_RPP
        con.commit()
        set_state(con, "nsf", f"year:{year}", str(n_year))
        con.commit()
        log.info("NSF %s: %d awards%s", year, n_year, " (cached)" if done else "")
        total += n_year
    return total


def _upsert_people(con: sqlite3.Connection, people: list[dict]) -> None:
    # never clobber a resolution that already happened: only insert new rows / refresh email
    for p in people:
        con.execute("INSERT INTO award_person (award_id, role, name_raw, email) VALUES (?,?,?,?) "
                    "ON CONFLICT (award_id, role, name_raw) DO UPDATE SET email=excluded.email",
                    (p["award_id"], p["role"], p["name_raw"], p.get("email")))


# ---------------------------------------------------------------- NIH RePORTER
NIH_URL = "https://api.reporter.nih.gov/v2/projects/search"
NIH_ORG = "VIRGINIA POLYTECHNIC INST AND ST UNIV"
NIH_LIMIT = 500


def _nih_pages(http: CachedClient, fy: int) -> Iterator[dict]:
    offset = 0
    while True:
        body = {"criteria": {"org_names": [NIH_ORG], "fiscal_years": [fy]},
                "include_fields": ["ApplId", "CoreProjectNum", "ProjectNum", "FiscalYear", "ProjectTitle",
                                   "AbstractText", "PrincipalInvestigators", "Organization", "AgencyIcAdmin",
                                   "ActivityCode", "AwardAmount", "ProjectStartDate", "ProjectEndDate",
                                   "OpportunityNumber", "ProjectDetailUrl", "PrefTerms"],
                "offset": offset, "limit": NIH_LIMIT, "sort_field": "appl_id", "sort_order": "asc"}
        data = http.post_json(NIH_URL, body)
        results = data.get("results") or []
        yield from results
        offset += NIH_LIMIT
        if len(results) < NIH_LIMIT or offset >= (data.get("meta") or {}).get("total", 0):
            break


def parse_nih_projects(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Group fiscal-year records into one award per core project number."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        core = r.get("core_project_num") or r.get("project_num")
        if core:
            groups[core].append(r)
    awards, people = [], []
    for core, recs in groups.items():
        recs.sort(key=lambda r: r.get("fiscal_year") or 0)
        last = recs[-1]
        aid = f"nih:{core}"
        ic = (last.get("agency_ic_admin") or {}).get("abbreviation")
        awards.append({
            "award_id": aid, "source": "nih", "agency": "NIH", "sub_agency": ic,
            "program": " ".join(x for x in (ic, last.get("activity_code")) if x) or None,
            "title": last.get("project_title"), "abstract": (last.get("abstract_text") or "").strip() or None,
            "start_date": (last.get("project_start_date") or "")[:10] or None,
            "end_date": (last.get("project_end_date") or "")[:10] or None,
            "amount": float(sum(r.get("award_amount") or 0 for r in recs)) or None,
            "url": last.get("project_detail_url"),
            "raw_json": json.dumps({"fiscal_years": [r.get("fiscal_year") for r in recs],
                                    "opportunity_number": last.get("opportunity_number"),
                                    "activity_code": last.get("activity_code")}),
        })
        seen = set()
        for r in reversed(recs):
            for pi in r.get("principal_investigators") or []:
                name = " ".join(x for x in (pi.get("first_name"), pi.get("middle_name"), pi.get("last_name")) if x)
                if not name or name in seen:
                    continue
                seen.add(name)
                people.append({"award_id": aid, "role": "PI" if pi.get("is_contact_pi") else "coPI",
                               "name_raw": name, "email": None})
    return awards, people


def collect_nih(con: sqlite3.Connection, http: CachedClient, start_fy: int, end_fy: int) -> int:
    rows = []
    for fy in range(start_fy, end_fy + 1):
        n0 = len(rows)
        rows.extend(_nih_pages(http, fy))
        set_state(con, "nih", f"fy:{fy}", str(len(rows) - n0))
        log.info("NIH FY%s: %d project-years", fy, len(rows) - n0)
    awards, people = parse_nih_projects(rows)
    upsert(con, "award", awards, ["award_id"])
    _upsert_people(con, people)
    con.commit()
    return len(awards)


# ---------------------------------------------------------------- USAspending
USA_URL = "https://api.usaspending.gov/api/v2/search/spending_by_award/"
USA_FIELDS = ["Award ID", "Recipient Name", "Awarding Agency", "Awarding Sub Agency", "Award Amount",
              "Description", "Start Date", "End Date", "generated_internal_id", "CFDA Number"]


def collect_usaspending(con: sqlite3.Connection, http: CachedClient, start_fy: int, end_fy: int,
                        max_pages_per_fy: int = 50) -> int:
    """Federal assistance (grant) awards to VT from agencies other than NSF/NIH.

    USAspending does not publish PI names, so these awards cannot be linked to faculty
    from public data alone (flagged in README as needing internal sponsored-programs data).
    """
    total = 0
    for fy in range(start_fy, end_fy + 1):
        page = 1
        while page <= max_pages_per_fy:
            body = {"filters": {"award_type_codes": ["02", "03", "04", "05"],
                                "recipient_search_text": ["Virginia Polytechnic Institute"],
                                "time_period": [{"start_date": f"{fy - 1}-10-01", "end_date": f"{fy}-09-30"}]},
                    "fields": USA_FIELDS, "limit": 100, "page": page, "sort": "Award Amount", "order": "desc"}
            data = http.post_json(USA_URL, body)
            out = []
            for r in data.get("results") or []:
                agency, sub = r.get("Awarding Agency") or "", r.get("Awarding Sub Agency") or ""
                if agency == "National Science Foundation" or "National Institutes of Health" in sub:
                    continue  # covered with PI data by the NSF / NIH collectors
                if "virginia polytechnic" not in (r.get("Recipient Name") or "").lower():
                    continue
                out.append({
                    "award_id": f"usaspending:{r['generated_internal_id']}", "source": "usaspending",
                    "agency": agency, "sub_agency": sub or None, "program": r.get("CFDA Number"),
                    "title": (r.get("Description") or "")[:300] or None, "abstract": r.get("Description"),
                    "start_date": r.get("Start Date"), "end_date": r.get("End Date"),
                    "amount": r.get("Award Amount"),
                    "url": f"https://www.usaspending.gov/award/{r['generated_internal_id']}", "raw_json": None,
                })
            upsert(con, "award", out, ["award_id"])
            con.commit()  # per page: USAspending is slow (~30 s/page); don't hold the write lock
            total += len(out)
            if not (data.get("page_metadata") or {}).get("hasNext"):
                break
            page += 1
        con.commit()
        pages = min(page, max_pages_per_fy)
        set_state(con, "usaspending", f"fy:{fy}", str(pages))
        log.info("USAspending FY%s: %d page(s)%s", fy, pages, " (cap reached)" if page > max_pages_per_fy else "")
    return total


# ---------------------------------------------------------------- ORCID
ORCID_URL = "https://pub.orcid.org/v3.0/{orcid}/activities"


def parse_orcid_fundings(orcid: str, data: dict) -> list[dict]:
    out = []
    for g in ((data.get("fundings") or {}).get("group") or []):
        for s in g.get("funding-summary") or []:
            ext = [e.get("external-id-value") for e in ((s.get("external-ids") or {}).get("external-id") or [])
                   if e.get("external-id-type") == "grant_number"]
            start = ((s.get("start-date") or {}).get("year") or {}).get("value")
            out.append({"orcid": orcid, "title": ((s.get("title") or {}).get("title") or {}).get("value"),
                        "funder": (s.get("organization") or {}).get("name"), "type": s.get("type"),
                        "grant_numbers": [re.sub(r"\s+", "", x) for x in ext if x], "start_year": start})
    return out


def collect_orcid(con: sqlite3.Connection, http: CachedClient) -> int:
    """Pull ORCID fundings for faculty with an ORCID iD. Fundings carrying NSF/NIH grant
    numbers are stored as evidence used by entity resolution (ORCID-first matching)."""
    n = 0
    for f in con.execute("SELECT faculty_id, orcid FROM faculty WHERE orcid IS NOT NULL").fetchall():
        oid = f["orcid"].rsplit("/", 1)[-1]
        data = http.get_json(ORCID_URL.format(orcid=oid))
        fundings = parse_orcid_fundings(oid, data)
        set_state(con, "orcid", f"fundings:{f['faculty_id']}", json.dumps(fundings))
        con.commit()  # short transactions: other collectors may be writing concurrently
        n += len(fundings)
    return n
