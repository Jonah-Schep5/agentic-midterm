import json

import httpx
import pytest

from vtgrants.collectors.awards import parse_nih_projects, parse_nsf_award, parse_orcid_fundings
from vtgrants.collectors.openalex import reconstruct_abstract
from vtgrants.http import CachedClient, OfflineCacheMiss
from vtgrants.opportunities.grantsgov import parse_fetch, strip_html
from vtgrants.resolve import _norm_grant

from .conftest import FIX


def test_reconstruct_abstract():
    inv = {"Model": [0], "reduction": [1], "is": [2, 5], "fun": [3], "it": [4], "useful": [6]}
    assert reconstruct_abstract(inv) == "Model reduction is fun it is useful"
    assert reconstruct_abstract(None) is None


def test_parse_nsf_award_people_and_dates():
    a = next(x for x in json.load(open(FIX / "nsf_awards.json"))["response"]["award"] if x.get("coPDPI"))
    award, people = parse_nsf_award(a)
    assert award["award_id"] == f"nsf:{a['id']}" and award["start_date"][4] == "-"
    assert people[0]["role"] == "PI" and all("@" not in p["name_raw"] for p in people)
    assert any(p["role"] == "coPI" for p in people)


def test_parse_nih_groups_fiscal_years():
    rows = json.load(open(FIX / "nih_projects.json"))["results"]
    dup = rows + [dict(rows[0], fiscal_year=rows[0]["fiscal_year"] - 1, award_amount=10)]
    awards, people = parse_nih_projects(dup)
    assert len(awards) == len({r["core_project_num"] for r in rows})
    a0 = next(a for a in awards if a["award_id"] == f"nih:{rows[0]['core_project_num']}")
    n_rows = sum(r["core_project_num"] == rows[0]["core_project_num"] for r in dup)
    assert len(json.loads(a0["raw_json"])["fiscal_years"]) == n_rows >= 2
    assert any(p["role"] == "PI" for p in people)


def test_parse_grantsgov_fetch():
    docs = {d["data"]["id"]: d for d in json.load(open(FIX / "grantsgov_fetch.json"))}
    o = parse_fetch(docs[339594])
    assert o.opp_id == "grantsgov:339594" and "CAREER" in o.title
    assert o.close_date is not None and o.description and "<" not in o.description
    assert any(t["id"] == "25" for t in o.applicant_types) or o.applicant_types


def test_strip_html():
    assert strip_html("<p>A &amp; B<br/>C</p>") == "A & B\nC"


def test_orcid_fundings():
    data = {"fundings": {"group": [{"funding-summary": [{
        "title": {"title": {"value": "Model reduction"}}, "organization": {"name": "National Science Foundation"},
        "type": "grant", "start-date": {"year": {"value": "2019"}},
        "external-ids": {"external-id": [{"external-id-type": "grant_number", "external-id-value": "DMS-1923221"}]}}]}]}}
    f = parse_orcid_fundings("0000", data)[0]
    assert f["grant_numbers"] == ["DMS-1923221"] and _norm_grant(f["grant_numbers"][0]) != ""
    assert _norm_grant("DMS-1923221") == "1923221" == _norm_grant("1923221")
    assert _norm_grant("5R01GM123456-03") == "R01GM123456"


def test_cached_client_caches_and_offline(settings, tmp_path):
    calls = []

    def handler(req):
        calls.append(req.url)
        assert "mailto:test@example.edu" in req.headers["user-agent"]
        return httpx.Response(200, json={"ok": len(calls)})

    c = CachedClient(settings, cache_dir=tmp_path / "c")
    settings.offline = False
    c._client = httpx.Client(transport=httpx.MockTransport(handler), headers={"User-Agent": settings.user_agent})
    assert c.get_json("https://api.nsf.gov/x", {"a": 1}) == {"ok": 1}
    assert c.get_json("https://api.nsf.gov/x", {"a": 1}) == {"ok": 1}  # from disk
    assert len(calls) == 1 and c.hits == 1
    settings.offline = True
    with pytest.raises(OfflineCacheMiss):
        c.get_json("https://api.nsf.gov/x", {"a": 2})
