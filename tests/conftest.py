import json
from datetime import date
from pathlib import Path

import pytest

from vtgrants.config import Settings

FIX = Path(__file__).parent / "fixtures"


class FakeHTTP:
    """Serves recorded API responses by URL; raises on anything unexpected (no network)."""

    def __init__(self, settings: Settings):
        self.s = settings
        self.fetches = self.hits = 0
        self.nsf = json.load(open(FIX / "nsf_awards.json"))["response"]["award"]
        self.nih = json.load(open(FIX / "nih_projects.json"))["results"]
        self.gg = {d["data"]["id"]: d for d in json.load(open(FIX / "grantsgov_fetch.json"))}
        self.orcid = json.load(open(FIX / "orcid_activities.json"))

    def get_json(self, url, params=None, **kw):
        params = params or {}
        if "api.nsf.gov" in url:
            if params.get("offset", 1) != 1:
                return {"response": {"award": []}}
            y = params["startDateStart"][-4:]
            return {"response": {"award": [a for a in self.nsf if a["startDate"].endswith(y)]}}
        if "pub.orcid.org" in url:
            return self.orcid if "0000-0003-4564-5999" in url else {"fundings": {"group": []}}
        raise AssertionError(f"unexpected GET {url}")

    def post_json(self, url, body, **kw):
        return self.request_json("POST", url, body=body)

    def request_json(self, method, url, params=None, body=None, **kw):
        if "reporter.nih.gov" in url:
            fy = body["criteria"]["fiscal_years"][0]
            return {"meta": {"total": 1}, "results": [r for r in self.nih if r["fiscal_year"] == fy]}
        if url.endswith("search2"):
            hits = [{"id": str(i)} for i in self.gg]
            return {"data": {"hitCount": len(hits), "oppHits": hits if body["startRecordNum"] == 0 else []}}
        if url.endswith("fetchOpportunity"):
            return self.gg[body["opportunityId"]]
        raise AssertionError(f"unexpected {method} {url}")

    def close(self):
        pass


class _WorldSettings(Settings):
    @property
    def db_path(self):  # pinned, so other tests' VTGRANTS_DB never redirects the shared world
        return self.data_dir / "world.sqlite"


@pytest.fixture(scope="session")
def team_world(tmp_path_factory):
    """Fixture DB (11 faculty, recorded awards, 5 grants.gov solicitations) with embeddings and
    the JSON solicitation store, shared by the team-builder tests."""
    from vtgrants.embed import embed_all
    from vtgrants.resolve import resolve_awards
    from vtgrants.teams.solicitations import SolicitationStore, refresh

    from .test_integration import build
    tmp = tmp_path_factory.mktemp("world")
    s = _WorldSettings(data_dir=tmp, input_dir=FIX, offline=True, today=date(2026, 9, 23),
                       embed_model="hashing-2048", lexical_weight=0.0, contact_email="test@example.edu")
    con = build(s)
    resolve_awards(con)
    embed_all(con, s, "hashing-2048", since_year=2015)
    store = SolicitationStore(tmp / "solicitations")
    refresh(store, FakeHTTP(s), s.today, con)
    return s, store


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("VTGRANTS_EMBED_MODEL", "hashing-2048")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    s = Settings(data_dir=tmp_path, input_dir=FIX, offline=True, today=date(2026, 9, 23),
                 embed_model="hashing-2048", contact_email="test@example.edu")
    monkeypatch.setenv("VTGRANTS_DB", str(tmp_path / "t.sqlite"))
    return s
