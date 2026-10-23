"""Grants.gov public REST API (no key required for search2 / fetchOpportunity).

Verified 2026-09-23: POST https://api.grants.gov/v1/api/search2 and
POST https://api.grants.gov/v1/api/fetchOpportunity. The Simpler.Grants.gov API
(api.simpler.grants.gov) needs an API key; a SimplerGrantsSource can be added behind
the same interface once a key is provisioned.
"""
from __future__ import annotations

import html
import json
import logging
import re
from datetime import date, datetime
from typing import Iterator

from ..http import CachedClient
from .base import Opportunity, OpportunitySource

log = logging.getLogger(__name__)

SEARCH = "https://api.grants.gov/v1/api/search2"
FETCH = "https://api.grants.gov/v1/api/fetchOpportunity"
# 06 = public/state institutions of higher education, 25 = others (see text), 99 = unrestricted
VT_ELIGIBILITY_CODES = "06|25|99"


def strip_html(s: str | None) -> str | None:
    if not s:
        return None
    s = re.sub(r"<br\s*/?>|</p>|</li>", "\n", s, flags=re.I)
    s = re.sub(r"<[^>]+>", " ", s)
    s = html.unescape(s)
    return re.sub(r"[ \t]+", " ", re.sub(r"\n\s*\n+", "\n\n", s)).strip() or None


def _gg_date(s: str | None) -> date | None:
    """'Nov 17, 2026 12:00:00 AM EST' or '2026-11-17-00-00-00' or '11/17/2026'."""
    if not s:
        return None
    for fmt, part in (("%Y-%m-%d", s[:10]), ("%m/%d/%Y", s[:10]), ("%b %d, %Y", s[:12].strip())):
        try:
            return datetime.strptime(part, fmt).date()
        except ValueError:
            pass
    return None


def _num(v) -> float | None:
    try:
        f = float(str(v).replace(",", ""))
        return f if f > 0 else None
    except (TypeError, ValueError):
        return None


def parse_fetch(data: dict) -> Opportunity:
    d = data["data"] if "data" in data else data
    syn = d.get("synopsis") or {}
    fc = d.get("forecast") or {}
    s = syn or fc
    is_fc = not syn
    close = _gg_date(s.get("responseDateStr") or s.get("responseDate")) if not is_fc else \
        _gg_date(s.get("estApplicationResponseDateStr") or s.get("estApplicationResponseDate"))
    cfdas = [c.get("programTitle") for c in d.get("cfdas") or [] if c.get("programTitle")]
    desc = strip_html(s.get("synopsisDesc") or s.get("forecastDesc"))
    links = [x for x in (s.get("fundingDescLinkUrl"),) if x]
    agency = (s.get("agencyDetails") or {}).get("agencyName") or s.get("agencyName")
    return Opportunity(
        opp_id=f"grantsgov:{d['id']}", source="grantsgov", number=d.get("opportunityNumber"),
        title=d.get("opportunityTitle") or "", agency_code=d.get("owningAgencyCode") or s.get("agencyCode"),
        agency=agency, program="; ".join(dict.fromkeys(cfdas)) or None, description=desc,
        eligibility_text=strip_html(s.get("applicantEligibilityDesc")),
        applicant_types=[{"id": a.get("id"), "description": a.get("description")} for a in s.get("applicantTypes") or []],
        status="forecasted" if is_fc else "posted",
        open_date=_gg_date(s.get("postingDateStr") or s.get("postingDate")),
        close_date=close,
        close_date_text=(s.get("responseDateDesc") if not is_fc else s.get("estApplicationResponseDateDesc")) or None,
        award_ceiling=_num(s.get("awardCeiling")), award_floor=_num(s.get("awardFloor")),
        estimated_funding=_num(s.get("estimatedFunding")), num_awards=int(_num(s.get("numberOfAwards")) or 0) or None,
        url=f"https://www.grants.gov/search-results-detail/{d['id']}",
        raw_json=json.dumps({"links": links, "categories": s.get("fundingActivityCategories"),
                             "instruments": s.get("fundingInstruments"), "cost_sharing": s.get("costSharing")}),
    )


class GrantsGovSource(OpportunitySource):
    name = "grantsgov"

    def __init__(self, http: CachedClient):
        self.http = http

    def search(self, statuses: str = "posted", agencies: str = "", keyword: str = "", rows: int = 1000) -> list[dict]:
        hits, start = [], 0
        while True:
            body = {"oppStatuses": statuses, "eligibilities": VT_ELIGIBILITY_CODES, "agencies": agencies,
                    "keyword": keyword, "rows": rows, "startRecordNum": start}
            data = self._search(body)
            page = (data.get("data") or {}).get("oppHits") or []
            hits.extend(page)
            start += len(page)
            if not page or start >= (data.get("data") or {}).get("hitCount", 0):
                break
        return hits

    def _search(self, body: dict) -> dict:
        # Search results change daily. The as-of date goes in a query param the server ignores,
        # so the disk cache is scoped per day: same-day re-runs are free, tomorrow refetches.
        return self.http.request_json("POST", SEARCH, params={"asof": self.http.s.today.isoformat()}, body=body)

    def iter_opportunities(self, statuses: str = "posted", agencies: str = "", keyword: str = "",
                           limit: int | None = None) -> Iterator[Opportunity]:
        hits = self.search(statuses, agencies, keyword)
        log.info("grants.gov search: %d hits", len(hits))
        for i, h in enumerate(hits[:limit] if limit else hits):
            try:
                data = self.http.post_json(FETCH, {"opportunityId": int(h["id"])})
                yield parse_fetch(data)
            except Exception as e:  # one bad record must not stop the run
                log.warning("grants.gov %s: %s", h.get("id"), e)
            if i and i % 100 == 0:
                log.info("grants.gov details: %d/%d", i, len(hits))


SOURCES = {"grantsgov": GrantsGovSource}
