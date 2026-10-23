"""End-to-end on recorded fixtures: load -> collect (fake HTTP) -> resolve -> embed -> match -> evaluate."""
import csv
import json

from vtgrants.collectors.awards import collect_nih, collect_nsf, collect_orcid
from vtgrants.collectors.local import load_roster, load_scopus_publications
from vtgrants.db import connect
from vtgrants.embed import embed_all
from vtgrants.evaluate import backtest
from vtgrants.match import _INDEX_CACHE, run_match
from vtgrants.opportunities.grantsgov import GrantsGovSource
from vtgrants.resolve import resolve_awards

from .conftest import FIX, FakeHTTP


def build(settings):
    _INDEX_CACHE.clear()
    con = connect(settings.db_path)
    http = FakeHTTP(settings)
    assert load_roster(con, FIX / "authors.csv") == 11
    n_pubs, linked = load_scopus_publications(con, FIX / "publications.csv")
    assert n_pubs > 50 and linked > 50
    collect_nsf(con, http, 2012, 2026)
    collect_nih(con, http, 2012, 2026)
    con.execute("UPDATE faculty SET orcid='https://orcid.org/0000-0003-4564-5999' WHERE display_name='Gugercin, Serkan'")
    collect_orcid(con, http)
    assert GrantsGovSource(http).collect(con, "2026-09-23T00:00:00") == 5
    return con


def test_pipeline_end_to_end(settings, tmp_path):
    con = build(settings)
    stats = resolve_awards(con)
    assert stats["auto"] >= 10
    # the non-College-of-Science PI in the fixture must not be linked to anyone
    assert con.execute("SELECT match_status FROM award_person WHERE name_raw='Sourav Saha'").fetchone()[0] == "no_candidate"
    # goes-by-middle/alternate first name, resolved through the person's own Scopus name variant
    r = con.execute("""SELECT f.display_name, ap.match_status FROM award_person ap JOIN faculty f USING (faculty_id)
                       WHERE ap.name_raw LIKE 'Stanca%Ciupe'""").fetchone()
    assert r and r[0] == "Ciupe, Mihaela S." and r[1] == "auto"
    # shared Scopus ID in roster: authorships under that ID are split by author name, never by ID alone
    assert con.execute("SELECT SUM(scopus_id_shared) FROM faculty").fetchone()[0] == 2
    rows = con.execute("""SELECT a.author_name, f.display_name FROM authorship a JOIN faculty f USING (faculty_id)
                          WHERE f.scopus_id_shared=1""").fetchall()
    assert rows and all(r[0].split(",")[0] == r[1].split(",")[0] for r in rows)

    embed_all(con, settings, settings.embed_model, since_year=2015)

    # Computational Mathematics: a math faculty member must rank first; postdoc excluded by default rule
    res = run_match(con, settings, "grantsgov:278447", top_n=5, rerank="heuristic")
    assert res.candidates, res.summary()
    assert res.candidates[0].department in ("Mathematics", "Statistics")
    postdoc = con.execute("SELECT faculty_id FROM faculty WHERE career_stage='postdoc'").fetchone()[0]
    assert "PI-eligible" in res.exclusions[postdoc]
    # every citation must be an item in the database
    for c in res.candidates:
        assert c.citations and c.rationale
        for cid in c.citations:
            assert con.execute("SELECT 1 FROM publication WHERE pub_id=? UNION SELECT 1 FROM award WHERE award_id=?",
                               (cid, cid)).fetchone()
    out = tmp_path / "m.csv"
    res.to_csv(out)
    rows = list(csv.DictReader(open(out)))
    assert rows[0]["rank"] == "1" and rows[0]["evidence_links"]

    # CAREER: only early-career (assistant professor) faculty may remain
    career = run_match(con, settings, "grantsgov:339594", top_n=10, rerank="heuristic")
    stages = {con.execute("SELECT career_stage FROM faculty WHERE faculty_id=?", (c.faculty_id,)).fetchone()[0]
              for c in career.candidates}
    assert stages <= {"early"}

    # HBCU-only solicitation: everyone excluded with a logged reason
    hbcu = run_match(con, settings, "grantsgov:348599", top_n=5, rerank="heuristic")
    assert not hbcu.candidates and all("institution type" in r for r in hbcu.exclusions.values())
    assert con.execute("SELECT COUNT(*) FROM match_exclusion WHERE run_id=?", (hbcu.run_id,)).fetchone()[0] == 11

    rep = backtest(con, settings, [5, 10], min_year=2012, max_awards=50, mode="abstract")
    assert rep["modes"]["abstract"]["n"] > 0
    assert rep["modes"]["abstract"]["recall@10"] == 1.0  # pool is only ~10 people


def test_llm_rerank_drops_invented_citations(settings, monkeypatch):
    """The LLM path must drop citations not present in the evidence list."""
    from vtgrants import rerank
    from vtgrants.rerank import Candidate, EvidenceItem, Judgement, RerankOutput

    class Resp:
        stop_reason = "end_turn"
        parsed_output = RerankOutput(judgements=[
            Judgement(faculty_id="F-1", fit_score=90, rationale="Strong.", citations=["scopus:real", "scopus:FAKE"]),
            Judgement(faculty_id="F-2", fit_score=85, rationale="Invented.", citations=["award:nope"]),
        ])

    class FakeClient:
        class messages:
            @staticmethod
            def parse(**kw):
                assert "scopus:real" in kw["messages"][0]["content"]
                return Resp()

    import types
    monkeypatch.setitem(__import__("sys").modules, "anthropic", types.SimpleNamespace(Anthropic=lambda: FakeClient()))
    ev = [EvidenceItem("scopus:real", "publication", "Model reduction", 2022, "abstract", 0.8, None)]
    cands = [Candidate("F-1", "A", "Mathematics", "Professor", 0.8, ev),
             Candidate("F-2", "B", "Physics", "Professor", 0.7, [EvidenceItem("scopus:x", "publication", "t", 2020, "a", 0.5, None)])]
    out = rerank.llm_rerank({"title": "T", "description": "D"}, cands, "claude-opus-5", [])
    a, b = out
    assert a.citations == ["scopus:real"] and any("FAKE" in f for f in a.flags)
    assert b.citations == [] and b.fit_score <= 49 and any("no valid citation" in f for f in b.flags)
