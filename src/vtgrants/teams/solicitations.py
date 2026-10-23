"""Local JSON databases of grants.gov solicitations (R1-R4).

- Two stores: open solicitations and closed (archived) ones. Record identity is
  (opportunity number, version); an amendment is stored as a new record and the prior
  version is kept, marked `superseded_by`.
- A refresh never re-fetches a record already held in either store. A held solicitation is
  re-fetched only when its search hit shows a changed close date or title, which is how an
  amendment shows up without a version field in the search results.
- A refresh is all-or-nothing: both stores are written as a new generation and published by
  replacing one pointer file, so a failure partway through leaves both stores as they were.
"""
from __future__ import annotations

import json
import logging
import os
import sqlite3
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable

from ..http import CachedClient
from ..opportunities.grantsgov import FETCH, GrantsGovSource, _gg_date, _num, parse_fetch, strip_html

log = logging.getLogger(__name__)


def rkey(number: str, version: int) -> str:
    return f"{number}|v{int(version)}"


def record_from_fetch(data: dict, fetched_at: str) -> dict:
    d = data["data"] if "data" in data else data
    syn = d.get("synopsis") or {}
    fc = d.get("forecast") or {}
    s = syn or fc
    is_fc = not syn
    opp = parse_fetch(data)
    return {
        "number": d.get("opportunityNumber"),
        "version": int(s.get("version") or d.get("revision") or 1),
        "opportunity_id": d["id"],
        "title": opp.title,
        "agency": opp.agency,
        "agency_code": opp.agency_code,
        "program": opp.program,
        "cfda_numbers": [c.get("cfdaNumber") for c in d.get("cfdas") or [] if c.get("cfdaNumber")],
        "description": opp.description,
        "eligibility_text": opp.eligibility_text,
        "applicant_types": opp.applicant_types,
        "status": "forecasted" if is_fc else "posted",
        "open_date": opp.open_date.isoformat() if opp.open_date else None,
        "close_date": opp.close_date.isoformat() if opp.close_date else None,
        "close_date_text": opp.close_date_text,
        "award_ceiling": opp.award_ceiling,
        "award_floor": opp.award_floor,
        "estimated_funding": opp.estimated_funding,
        "num_awards": opp.num_awards,
        "cost_sharing": bool(s.get("costSharing")),
        "last_updated": s.get("lastUpdatedDate"),
        "mod_comments": strip_html(s.get("modComments")),
        "url": opp.url,
        "fetched_at": fetched_at,
        "superseded_by": None,
    }


class RefreshFailed(RuntimeError):
    pass


@dataclass
class RefreshReport:
    added: int = 0
    amended: int = 0
    archived: int = 0
    unchanged: int = 0
    fetched: int = 0
    amended_numbers: list[str] = field(default_factory=list)
    generation: str | None = None

    def as_dict(self) -> dict:
        return self.__dict__.copy()


class SolicitationStore:
    def __init__(self, root: Path):
        self.root = Path(root)

    # -- generations ---------------------------------------------------------------------
    @property
    def pointer(self) -> Path:
        return self.root / "CURRENT"

    def generation(self) -> str | None:
        return self.pointer.read_text().strip() if self.pointer.exists() else None

    def load(self) -> tuple[dict[str, dict], dict[str, dict]]:
        g = self.generation()
        if not g:
            return {}, {}
        rd = lambda n: json.loads((self.root / f"{n}.{g}.json").read_text(encoding="utf-8"))["records"]
        return rd("open"), rd("closed")

    def commit(self, open_: dict, closed: dict) -> str:
        """Write a new generation, then publish it by atomically replacing the pointer."""
        self.root.mkdir(parents=True, exist_ok=True)
        old = self.generation()
        g = f"{int(old or 0) + 1:06d}"
        stamp = datetime.now().isoformat(timespec="seconds")
        for name, recs in (("open", open_), ("closed", closed)):
            p = self.root / f"{name}.{g}.json"
            p.write_text(json.dumps({"generation": g, "written_at": stamp, "records": recs}, indent=1),
                         encoding="utf-8")
        tmp = self.root / "CURRENT.tmp"
        tmp.write_text(g)
        os.replace(tmp, self.pointer)
        for f in self.root.glob("*.json"):  # keep the previous generation for inspection
            parts = f.name.split(".")
            if len(parts) == 3 and parts[1] not in (g, old):
                f.unlink(missing_ok=True)
        return g

    # -- reads -----------------------------------------------------------------------------
    def all_records(self) -> list[tuple[str, dict]]:
        o, c = self.load()
        return [("open", r) for r in o.values()] + [("closed", r) for r in c.values()]

    def get(self, number: str, version: int | None = None) -> dict | None:
        recs = [r for _, r in self.all_records() if r["number"] == number or str(r["opportunity_id"]) == number]
        if version is not None:
            recs = [r for r in recs if r["version"] == int(version)]
        return max(recs, key=lambda r: r["version"]) if recs else None

    def latest_version(self, number: str) -> int | None:
        r = self.get(number)
        return r["version"] if r else None

    def search(self, *, q: str = "", agency: str = "", program: str = "", due_from: str | None = None,
               due_to: str | None = None, min_amount: float | None = None, max_amount: float | None = None,
               include_closed: bool = False, include_superseded: bool = False, limit: int = 200) -> list[dict]:
        """User-controlled filters (R12): due date, agency, award amount, program area, keyword."""
        out = []
        for store, r in self.all_records():
            if store == "closed" and not include_closed:
                continue
            if r.get("superseded_by") and not include_superseded:
                continue
            if q and q.lower() not in f"{r['title']} {r['number']} {r.get('description') or ''}".lower():
                continue
            if agency and agency.lower() not in f"{r.get('agency') or ''} {r.get('agency_code') or ''}".lower():
                continue
            if program and program.lower() not in f"{r.get('program') or ''} {r['title']}".lower():
                continue
            cd = r.get("close_date")
            if due_from and (not cd or cd < due_from):
                continue
            if due_to and (not cd or cd > due_to):
                continue
            amt = award_size(r)
            if min_amount is not None and (amt is None or amt < min_amount):
                continue
            if max_amount is not None and (amt is None or amt > max_amount):
                continue
            out.append({**r, "store": store})
        out.sort(key=lambda r: (r.get("close_date") or "9999", r["number"], r["version"]))
        return out[:limit]


def award_size(r: dict) -> float | None:
    """Size of one award, for the award-amount filters: the ceiling when stated, otherwise the
    program's total funding spread over its expected number of awards. Total funding alone is a
    program budget, not an award, so it is used only when the number of awards is unknown."""
    if r.get("award_ceiling"):
        return r["award_ceiling"]
    total, n = r.get("estimated_funding"), r.get("num_awards")
    if total and n:
        return total / n
    return total


def mark_superseded(*stores: dict[str, dict]) -> None:
    """Every version but the latest of a number points at the latest (prior versions are kept)."""
    latest: dict[str, int] = {}
    for recs in stores:
        for r in recs.values():
            latest[r["number"]] = max(latest.get(r["number"], 0), r["version"])
    for recs in stores:
        for r in recs.values():
            r["superseded_by"] = None if r["version"] == latest[r["number"]] else rkey(r["number"], latest[r["number"]])


def _hit_close(hit: dict) -> str | None:
    d = _gg_date(hit.get("closeDate"))
    return d.isoformat() if d else None


def refresh(store: SolicitationStore, http: CachedClient, today: date, con: sqlite3.Connection | None = None,
            limit: int | None = None, check_amendments: bool = True, hits: Iterable[dict] | None = None) -> RefreshReport:
    """Harvest grants.gov into the JSON stores. Raises RefreshFailed (stores untouched) on any error."""
    open_, closed = store.load()
    open_, closed = dict(open_), dict(closed)
    rep = RefreshReport()
    fetched_at = datetime.now().isoformat(timespec="seconds")
    by_number: dict[str, list[dict]] = {}
    for recs in (open_, closed):
        for r in recs.values():
            by_number.setdefault(r["number"], []).append(r)
    mirror_rows = []
    try:
        hits = list(hits) if hits is not None else GrantsGovSource(http).search()
        by_id = {str(r["opportunity_id"]): r["number"] for recs in (open_, closed) for r in recs.values()}
        for h in hits[:limit] if limit else hits:
            number = h.get("number") or by_id.get(str(h.get("id")))
            held = by_number.get(number) if number else None
            if held:
                cur = max(held, key=lambda r: r["version"])
                changed = _hit_close(h) != cur.get("close_date") or (h.get("title") or "") != cur["title"]
                if not (changed and check_amendments and not http.s.offline):
                    rep.unchanged += 1
                    continue
                data = http.request_json("POST", FETCH, body={"opportunityId": int(h["id"])}, use_cache=False)
                rep.fetched += 1
                rec = record_from_fetch(data, fetched_at)
                if rec["version"] <= cur["version"]:
                    rep.unchanged += 1
                    continue
                rep.amended += 1
                rep.amended_numbers.append(number)
            else:
                data = http.post_json(FETCH, {"opportunityId": int(h["id"])})
                rep.fetched += 1
                rec = record_from_fetch(data, fetched_at)
                rep.added += 1
            open_[rkey(rec["number"], rec["version"])] = rec
            by_number.setdefault(rec["number"], []).append(rec)
            mirror_rows.append(parse_fetch(data).to_row(fetched_at))
        # R2: archive solicitations whose close date has passed
        for k in [k for k, r in open_.items() if r.get("close_date") and r["close_date"] < today.isoformat()]:
            closed[k] = open_.pop(k)
            rep.archived += 1
        mark_superseded(open_, closed)
    except Exception as e:
        raise RefreshFailed(f"harvest failed after {rep.fetched} fetches; both stores left unchanged: "
                            f"{type(e).__name__}: {e}") from e
    if con is not None:  # SQLite mirror used by the embedding index; staged in the same transaction
        from ..db import upsert
        upsert(con, "opportunity", mirror_rows, ["opp_id"])
    try:
        rep.generation = store.commit(open_, closed)
    except Exception:
        if con is not None:
            con.rollback()
        raise
    if con is not None:
        for n in rep.amended_numbers:  # R13: builds for an older version become stale
            v = max(r["version"] for r in by_number[n])
            con.execute("UPDATE team_build SET stale=1 WHERE opp_number=? AND opp_version<?", (n, v))
        con.commit()
    return rep


def seed_from_cache(store: SolicitationStore, cache_dir: Path, today: date) -> RefreshReport:
    """Build the stores from fetchOpportunity responses already in the HTTP cache (offline)."""
    open_, closed = store.load()
    open_, closed = dict(open_), dict(closed)
    rep = RefreshReport()
    held = {k for k in (*open_, *closed)}
    for p in sorted((cache_dir / "api.grants.gov").glob("*/*.json")):
        j: dict[str, Any] = json.loads(p.read_text(encoding="utf-8"))
        if not j["url"].endswith("fetchOpportunity"):
            continue
        try:
            rec = record_from_fetch(j["data"], j.get("fetched_at") or "")
        except Exception as e:
            log.warning("skipping cached %s: %s", p.name, e)
            continue
        k = rkey(rec["number"], rec["version"])
        if k in held:
            rep.unchanged += 1
            continue
        held.add(k)
        (closed if rec.get("close_date") and rec["close_date"] < today.isoformat() else open_)[k] = rec
        rep.added += 1
    mark_superseded(open_, closed)
    rep.generation = store.commit(open_, closed)
    return rep
