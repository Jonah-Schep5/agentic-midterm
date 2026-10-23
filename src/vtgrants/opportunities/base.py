"""Source-adapter interface for grant opportunities. Add NSF/NIH guide/DOE/DARPA/foundation
sources by subclassing OpportunitySource and registering it in SOURCES."""
from __future__ import annotations

import abc
import sqlite3
from datetime import date
from typing import Iterator, Optional

from pydantic import BaseModel, Field

from ..db import upsert
from ..eligibility import parse_career_stage, parse_limited_submission


class Opportunity(BaseModel):
    opp_id: str
    source: str
    number: Optional[str] = None
    title: str
    agency_code: Optional[str] = None
    agency: Optional[str] = None
    program: Optional[str] = None
    description: Optional[str] = None
    eligibility_text: Optional[str] = None
    applicant_types: list[dict] = Field(default_factory=list)
    status: Optional[str] = None
    open_date: Optional[date] = None
    close_date: Optional[date] = None
    close_date_text: Optional[str] = None
    award_ceiling: Optional[float] = None
    award_floor: Optional[float] = None
    estimated_funding: Optional[float] = None
    num_awards: Optional[int] = None
    url: Optional[str] = None
    raw_json: Optional[str] = None

    def to_row(self, fetched_at: str) -> dict:
        text = " ".join(x for x in (self.title, self.description, self.eligibility_text) if x)
        ls, note = parse_limited_submission(text)
        d = self.model_dump()
        d.update(open_date=self.open_date.isoformat() if self.open_date else None,
                 close_date=self.close_date.isoformat() if self.close_date else None,
                 career_stage=parse_career_stage(text, self.title), limited_submission=int(ls),
                 limited_submission_note=note, fetched_at=fetched_at)
        return d


def reparse(con: sqlite3.Connection) -> int:
    """Recompute parsed rule columns from stored text (after changing eligibility rules)."""
    rows = con.execute("SELECT opp_id, title, description, eligibility_text FROM opportunity").fetchall()
    for r in rows:
        text = " ".join(x for x in (r["title"], r["description"], r["eligibility_text"]) if x)
        ls, note = parse_limited_submission(text)
        con.execute("UPDATE opportunity SET career_stage=?, limited_submission=?, limited_submission_note=? WHERE opp_id=?",
                    (parse_career_stage(text, r["title"]), int(ls), note, r["opp_id"]))
    con.commit()
    return len(rows)


class OpportunitySource(abc.ABC):
    name: str

    @abc.abstractmethod
    def iter_opportunities(self, **kw) -> Iterator[Opportunity]:
        ...

    def collect(self, con: sqlite3.Connection, fetched_at: str, **kw) -> int:
        n = 0
        for opp in self.iter_opportunities(**kw):
            upsert(con, "opportunity", [opp.to_row(fetched_at)], ["opp_id"])
            n += 1
            if n % 50 == 0:
                con.commit()
        con.commit()
        return n
