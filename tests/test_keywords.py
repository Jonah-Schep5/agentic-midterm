"""Keyword layer: normalization, graph edges with provenance, backfill bookkeeping, query
expansion, rank fusion, and the research/process competency split."""
from vtgrants.db import connect
from vtgrants.keywords import fill_author_keywords, norm_keyword, sync_from_columns
from vtgrants.teams.coverage import _Out
from vtgrants.teams.extract import diff_and_merge
from vtgrants.teams.graph import KeywordIndex
from vtgrants.teams.retrieval import expansion_terms, keyword_scores, rrf
from vtgrants.teams.schemas import Competency, RequirementSet


def test_norm_keyword():
    assert norm_keyword("Quality-of-Life  Assessments") == "quality-of-life assessment"
    assert norm_keyword("Gaussian process") == "gaussian process"   # 'ss' is not a plural
    assert norm_keyword(" ; ") == "" and norm_keyword("a b c d e f g h i") == ""


def _db(tmp_path):
    con = connect(tmp_path / "k.sqlite")
    con.execute("INSERT INTO publication (pub_id, title, author_keywords, index_keywords, source) VALUES "
                "('scopus:1', 't1', 'Machine learning; Gaussian processes', 'Humans', 'scopus'),"
                "('scopus:2', 't2', NULL, NULL, 'scopus')")
    return con


def test_sync_records_who_assigned_each_keyword(tmp_path):
    con = _db(tmp_path)
    sync_from_columns(con)
    edges = {(r[0], r[1], r[2]) for r in con.execute("SELECT pub_id, kw_id, source FROM publication_keyword")}
    assert edges == {("scopus:1", "machine learning", "author:scopus"), ("scopus:1", "gaussian process", "author:scopus"),
                     ("scopus:1", "human", "index:scopus")}
    sync_from_columns(con)   # idempotent
    assert con.execute("SELECT COUNT(*) FROM publication_keyword").fetchone()[0] == 3


def test_backfilled_author_keywords_never_overwrite(tmp_path):
    con = _db(tmp_path)
    sync_from_columns(con)
    assert fill_author_keywords(con, "scopus:2", ["Malaria", "Vaccination"], "europepmc")
    assert not fill_author_keywords(con, "scopus:1", ["Something else"], "europepmc")
    src = {r[0] for r in con.execute("SELECT source FROM publication_keyword WHERE pub_id='scopus:2'")}
    assert src == {"author:europepmc"}
    assert con.execute("SELECT author_keywords FROM publication WHERE pub_id='scopus:1'").fetchone()[0] \
        == "Machine learning; Gaussian processes"
    # a reload that blanks the backfilled column forgets the lookup so the next backfill asks again
    con.execute("INSERT INTO keyword_lookup VALUES ('scopus:2', 'europepmc', 1, '2026-01-01')")
    con.execute("UPDATE publication SET author_keywords=NULL WHERE pub_id='scopus:2'")
    sync_from_columns(con)
    assert con.execute("SELECT COUNT(*) FROM keyword_lookup").fetchone()[0] == 0


def _kw(**postings) -> KeywordIndex:
    post = {k.replace("_", " "): set(v) for k, v in postings.items()}
    post.update({f"filler {i}": {f"f{i}"} for i in range(200)})   # a realistic corpus size for idf / max_df
    by_pub: dict[str, set[str]] = {}
    for k, ps in post.items():
        for p in ps:
            by_pub.setdefault(p, set()).add(k)
    return KeywordIndex(post, by_pub, {k: k.title() for k in post}, len(by_pub))


def test_expansion_needs_two_faculty_and_skips_generic_words():
    kw = _kw(pancreatic_cancer=["p1", "p2"], tumor_microenvironment=["p1", "p3"], down_syndrome=["p1", "p2"],
             expertise=["p1", "p3"])
    fac_of = {"p1": {"A"}, "p2": {"A"}, "p3": {"B"}}
    terms, extra = expansion_terms(kw, "Expertise in pancreatic cancer biology", ["p1", "p2", "p3"], fac_of, 8)
    assert terms[0] == "pancreatic cancer"              # phrase of the query that is a faculty keyword
    assert "tumor microenvironment" in extra            # recurs across two different authors' papers
    assert "down syndrome" not in terms                 # only author A uses it
    assert "expertise" not in terms                     # query vocabulary, not a research term


def test_keyword_channel_and_rank_fusion():
    kw = _kw(pancreatic_cancer=["p1", "p2"], tumor_microenvironment=["p3"])
    s = keyword_scores(kw, ["pancreatic cancer", "tumor microenvironment"], {"p1", "p3"})
    assert set(s) == {"p1", "p3"}                       # p2 is not an allowed (e.g. held-out) item
    fused = rrf({"p9": 0.9, "p1": 0.5, "p3": 0.1}, s, 0.5)
    assert fused["p1"] > fused["p9"] and fused["p3"] > fused["p9"]   # keyword evidence lifts both


def test_competency_kind_and_staffed_split():
    assert Competency(name="x", kind="Process").kind == "process"
    assert Competency(name="x", kind="expertise").kind == "research"
    rs = RequirementSet(competencies=[Competency(id="c1", name="geodesy"),
                                      Competency(id="c2", name="pilot data", kind="process")])
    assert [c.id for c in rs.staffed()] == ["c1"]
    only_process = RequirementSet(competencies=[Competency(id="c1", name="pilot data", kind="process")])
    assert [c.id for c in only_process.staffed()] == ["c1"]   # never staff nothing


def test_kind_disagreement_merges_to_research():
    a = RequirementSet(competencies=[Competency(name="translational research", kind="process")])
    b = RequirementSet(competencies=[Competency(name="translational research", kind="research")])
    m, d = diff_and_merge(a, b, "A", "B")
    assert m.competencies[0].kind == "research"
    assert any(x.field == "competency kind" for x in d)


def test_judge_null_span_is_empty():
    out = _Out.model_validate({"entries": [{"competency_id": "c1", "level": 0, "record_id": None, "span": None}]})
    assert not out.entries[0].span
