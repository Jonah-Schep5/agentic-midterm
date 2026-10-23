"""Team builder: optimizer, constraints, extraction diff, solicitation store, budget, the
degraded (no-LLM) pipeline, a scripted two-family LLM pipeline, chat/revision, and the API."""
import copy
import json
import time
from datetime import date

import pytest

from vtgrants.teams.constraints import Problem, choose_leader
from vtgrants.teams.extract import diff_and_merge, span_in
from vtgrants.teams.optimizer import optimize, solve_bruteforce
from vtgrants.teams.pipeline import Orchestrator
from vtgrants.teams.schemas import Cited, Competency, RequirementSet
from vtgrants.teams.solicitations import RefreshFailed, SolicitationStore, refresh

from .conftest import FIX, FakeHTTP
from .teams_support import REQ, llm_settings, offline_settings, scripted


def problem(**kw):
    base = dict(pool=["a", "b", "c", "d"], competencies=["c1", "c2", "c3"],
                cover={"a": {"c1", "c2"}, "b": {"c3"}, "c": {"c1"}, "d": {"c2", "c3"}},
                pi_eligible={"a", "b", "c", "d"}, max_size=4, score={f: 500 for f in "abcd"})
    base.update(kw)
    return Problem(**base)


# ---------------------------------------------------------------- optimizer + constraints
def test_optimizer_minimal_and_lexicographic():
    out = optimize(problem())
    assert out["feasible"] and out["solver"] == "cp-sat"
    assert out["team"] == ["a", "b"]            # size 2; ties broken on canonical id
    assert solve_bruteforce(problem())["team"] == ["a", "b"]
    assert out["proof"]["violations"] == [] and out["proof"]["removable_members"] == []


def test_optimizer_uses_configured_score_before_ids():
    p = problem(score={"a": 500, "b": 100, "c": 500, "d": 900})
    assert optimize(p)["team"] == ["a", "d"]
    assert solve_bruteforce(p)["team"] == ["a", "d"]


def test_optimizer_pins_excludes_and_reports_infeasible():
    assert optimize(problem(pinned={"c"}))["team"] == ["c", "d"]
    out = optimize(problem(excluded={"b", "d"}))
    assert not out["feasible"] and "c3" in out["uncovered"]
    assert not optimize(problem(pi_eligible=set()))["feasible"]
    assert not optimize(problem(max_size=1))["feasible"]


def test_problem_check_and_minimality():
    p = problem()
    assert p.check(["a", "b"]) == []
    assert any("uncovered" in v for v in p.check(["a"]))
    assert p.removable(["a", "b", "c"]) == ["c"]
    assert any("PI" in v for v in problem(pi_eligible={"c"}).check(["a", "b"]))


def test_leader_rule_names_deciding_signal():
    m = {"x": {"name": "X", "pi_awards": 3, "career_stage": "mid", "h5_index": 5, "citation_count": 10},
         "y": {"name": "Y", "pi_awards": 1, "career_stage": "senior", "h5_index": 20, "citation_count": 900}}
    ld = choose_leader(["x", "y"], m, {"x", "y"})
    assert ld["leader"] == "x" and ld["decided_by"] == "prior PI awards"
    m["x"]["pi_awards"] = 1
    ld = choose_leader(["x", "y"], m, {"x", "y"})
    assert ld["leader"] == "y" and ld["decided_by"] == "seniority"
    assert choose_leader(["x", "y"], m, {"x"})["decided_by"] == "only PI-eligible member"


# ---------------------------------------------------------------- extraction
def test_span_verification_is_verbatim():
    doc = "Supports research in  model\nreduction. Award ceiling: $500,000"
    assert span_in("model reduction", doc) and span_in("AWARD CEILING: $500,000", doc)
    assert not span_in("model order reduction", doc) and not span_in("", doc)


def test_dual_extraction_diff_is_field_by_field_and_conservative():
    a = RequirementSet(competencies=[Competency(id="c1", name="model reduction"), Competency(id="c2", name="Krylov methods")],
                       budget_ceiling=Cited(value=500000.0), cost_share=Cited(value=False))
    b = RequirementSet(competencies=[Competency(id="c1", name="reduction of models"), Competency(id="c2", name="seismology")],
                       budget_ceiling=Cited(value=300000.0), cost_share=Cited(value=True))
    m, d = diff_and_merge(a, b, "A", "B")
    fields = {x.field for x in d}
    assert {"budget_ceiling", "cost_share", "competencies"} <= fields
    assert m.budget_ceiling.value == 300000.0 and m.cost_share.value is True
    names = {c.name: c for c in m.competencies}
    assert names["model reduction"].sources == ["A", "B"] and not names["model reduction"].disputed
    assert names["Krylov methods"].disputed and names["seismology"].disputed


# ---------------------------------------------------------------- solicitation store (R1-R4, R13)
class AmendingHTTP(FakeHTTP):
    def __init__(self, s, fail=False):
        super().__init__(s)
        self.fail = fail
        self.fetch_calls = 0

    def request_json(self, method, url, params=None, body=None, **kw):
        if url.endswith("fetchOpportunity"):
            self.fetch_calls += 1
            if self.fail:
                raise RuntimeError("grants.gov 503")
        return super().request_json(method, url, params=params, body=body)


def test_store_refresh_no_refetch_amendment_archive_and_atomic_failure(tmp_path, settings):
    store = SolicitationStore(tmp_path / "sol")
    http = AmendingHTTP(settings)
    rep = refresh(store, http, date(2026, 9, 23))
    assert rep.added == 5 and http.fetch_calls == 5
    rep = refresh(store, http, date(2026, 9, 23))           # R3: nothing held is fetched again
    assert rep.added == 0 and rep.unchanged == 5 and http.fetch_calls == 5
    # an amendment: new version + new close date on the search hit
    gid = next(i for i, d in http.gg.items() if d["data"]["opportunityNumber"] == "PD-16-1271")
    amended = copy.deepcopy(http.gg[gid])
    amended["data"]["synopsis"]["version"] = 99
    amended["data"]["synopsis"]["responseDateStr"] = "2027-01-15-00-00-00"
    http.gg[gid] = amended
    hits = [{"id": str(i), "number": d["data"]["opportunityNumber"], "title": d["data"]["opportunityTitle"],
             "closeDate": "01/15/2027" if i == gid else None} for i, d in http.gg.items()]
    settings.offline = False
    import sqlite3
    con = sqlite3.connect(str(tmp_path / "b.sqlite"))
    from vtgrants.db import SCHEMA
    con.executescript(SCHEMA)
    con.execute("INSERT INTO team_build (build_id, opp_number, opp_version, status, created_at, updated_at) "
                "VALUES ('b1', 'PD-16-1271', 17, 'complete', 'x', 'x')")
    for h in hits:
        if h["closeDate"] is None:
            held = store.get(h["number"])
            h["closeDate"] = held["close_date"] and "/".join([held["close_date"][5:7], held["close_date"][8:10], held["close_date"][:4]])
    rep = refresh(store, http, date(2026, 9, 23), con, hits=hits)
    assert rep.amended == 1 and rep.amended_numbers == ["PD-16-1271"]
    versions = {r["version"]: r for _, r in store.all_records() if r["number"] == "PD-16-1271"}
    assert set(versions) == {17, 99} and versions[17]["superseded_by"] == "PD-16-1271|v99"
    assert con.execute("SELECT stale FROM team_build WHERE build_id='b1'").fetchone()[0] == 1
    # R2: archive once the close date passes
    rep = refresh(store, http, date(2026, 12, 2), hits=[])
    assert rep.archived >= 2
    open_, closed = store.load()
    assert all(r["close_date"] is None or r["close_date"] >= "2026-12-02" for r in open_.values())
    # R4: a failure partway leaves both stores unchanged
    gen = store.generation()
    before = store.load()
    new_hit = [{"id": "999999", "number": "NEW-1", "title": "x", "closeDate": None}]
    with pytest.raises(RefreshFailed):
        refresh(store, AmendingHTTP(settings, fail=True), date(2026, 12, 2), hits=new_hit)
    assert store.generation() == gen and store.load() == before


def test_store_filters(team_world):
    _, store = team_world
    assert [r["number"] for r in store.search(agency="NSF", due_to="2026-12-31")]
    assert all("Computational" in r["title"] for r in store.search(program="Computational"))
    assert all((r["award_ceiling"] or r["estimated_funding"] or 0) >= 1_000_000 for r in store.search(min_amount=1e6))


# ---------------------------------------------------------------- the degraded (no-LLM) pipeline
@pytest.fixture
def orch(team_world):
    s, store = team_world
    return Orchestrator(s, offline_settings(), store=store)


def test_degraded_build_end_to_end(orch):
    b = orch.build("PD-16-1271", requirements=REQ)
    assert b["status"] == "complete", b["result"]
    r = b["result"]
    names = {m["name"] for m in r["team"]}
    assert len(names) == 2 and "Stamps, D S." in names      # only Stamps evidences GNSS; one numerics person
    assert r["leader"]["leader"] and r["leader"]["decided_by"]
    # R24/R25: every claim cites a record linked to that member, with a verbatim span
    from vtgrants.teams.extract import span_in
    from vtgrants.teams.graph import Graph
    g = Graph(orch.con(), orch.s.today, orch.ts)
    for c in r["claims"]:
        assert g.is_author(c["record_id"], c["member"]) and span_in(c["span"], g.record_text(c["record_id"]))
    # R31: degradation is named, never hidden; R41: non-empty dissent -> review flag
    assert any("LLM" in d for d in r["degraded"]) and b["needs_review"] == 1
    # R16: progress by stage, elapsed and cost
    stages = [e["stage"] for e in b["progress"]]
    for st in ("extract", "confirm", "retrieve", "graph", "coverage", "draft", "verify", "write", "validate", "archive"):
        assert st in stages
    assert r["elapsed_s"] >= 0 and r["cost_usd"] == 0
    # R32: run log
    log = b["run_log"]
    assert log["retrieval"]["pool"] and log["optimizer_input"]["weights"] and log["optimizer"]
    assert log["rounds"][0]["label_map"] and log["winner_source"] in ("optimizer", "greedy")
    # R40: the sampled canary ran (rate 1.0 here) and every plant was blocked
    assert r["canary"] and all(p["blocked"] for p in r["canary"]), r["canary"]
    plants = {p["plant"] for p in r["canary"]}
    assert {"fabricated_metric", "cross_author_citation", "uncovered_competency", "removable_member",
            "injected_instruction"} <= plants
    # R15: export carries team, justification, citations and dissent
    from vtgrants.teams.export import to_json, to_markdown
    md = to_markdown(b)
    assert "## Justification" in md and "## Dissent record" in md and r["claims"][0]["record_id"] in md
    assert json.loads(to_json(b))["claims"]


def test_build_is_reproducible(orch):
    runs = [orch.build("PD-16-1271", requirements=REQ)["result"] for _ in range(3)]
    assert len({tuple(r["team_ids"]) for r in runs}) == 1
    assert len({r["leader"]["leader"] for r in runs}) == 1


def test_abstains_on_uncovered_competency_and_ineligible_institution(orch):
    req = copy.deepcopy(REQ)
    req["competencies"].append({"name": "underwater basket weaving", "description": "", "span": ""})
    r = orch.build("PD-16-1271", requirements=req)["result"]
    assert r["abstained"] and "underwater basket weaving" in r["uncovered"]
    assert not r.get("team")
    r = orch.build("23-598")["result"]                         # HBCU-only solicitation
    assert r["abstained"] and "institution type" in r["reasons"][0]


def test_budget_cap_aborts_with_partial_explanation(team_world):
    s, store = team_world
    o = Orchestrator(s, offline_settings(max_retrieval_calls=2), store=store)
    b = o.build("PD-16-1271", requirements=REQ)
    assert b["status"] == "aborted"
    assert "retrieval call cap" in b["result"]["reasons"][0] and not b["result"].get("team")


def test_unavailable_faculty_is_never_proposed(orch):
    con = orch.con()
    fid = con.execute("SELECT faculty_id FROM faculty WHERE display_name LIKE 'Stamps%'").fetchone()[0]
    con.execute("INSERT INTO faculty_unavailability VALUES (?, '2026-01-01', '2027-06-30', 'sabbatical')", (fid,))
    con.commit()
    try:
        r = orch.build("PD-16-1271", requirements=REQ)["result"]
        assert fid not in (r.get("team_ids") or [])
        assert r["abstained"] and "GNSS" in r["uncovered"]   # nobody else evidences GNSS
    finally:
        con.execute("DELETE FROM faculty_unavailability")
        con.commit()


def test_chat_answers_from_record_and_revision_reruns_selection(orch):
    from vtgrants.teams.chat import answer
    b = orch.build("PD-16-1271", requirements=REQ)
    fac = {r[0]: r[1] for r in orch.con().execute("SELECT faculty_id, display_name FROM faculty")}
    out = answer(b, "Why was this leader chosen?", fac, None)
    assert out["revision"] is None and b["result"]["leader"]["decided_by"] in out["answer"]
    out = answer(b, "Tell me about De Sturler", fac, None)
    assert "Krylov" in out["answer"] or "model reduction" in out["answer"]
    out = answer(b, "Remove Stamps from the team", fac, None)
    stamps = next(f for f, n in fac.items() if n.startswith("Stamps"))
    assert out["revision"] == {"remove": [stamps], "add": []}
    nid = orch.revise(b["build_id"], [], [stamps])
    nb = orch.get(nid)
    assert nb["parent_build_id"] == b["build_id"] and stamps in nb["excluded"]
    assert set(nb["pinned"]) == set(b["result"]["team_ids"]) - {stamps}
    assert nb["result"]["abstained"] and "GNSS" in nb["result"]["uncovered"]


# ---------------------------------------------------------------- scripted two-family LLM pipeline
def test_llm_pipeline_two_families_anonymized_and_logged(team_world):
    s, store = team_world
    be = scripted()
    o = Orchestrator(s, llm_settings(), backend=be, store=store)
    bid = o.start_build("PD-16-1271", fresh_extraction=True)
    ex = o.run_extraction(bid)
    assert any(d.field == "budget_ceiling" for d in ex.disagreements)       # R34 diff highlighted
    assert ex.merged.budget_ceiling.value == 600000.0                       # conservative merge
    o.confirm(bid)
    b = o.get(bid)
    assert b["status"] == "complete", b["result"]
    r, log = b["result"], b["run_log"]
    assert len(r["team"]) == 2 and "Stamps, D S." in {m["name"] for m in r["team"]}
    calls = log["budget"]["calls"]
    fam = {c["role"]: c["family"] for c in calls}
    assert fam["drafter"] != fam["critic"] and fam["writer"] != fam["support_judge"]
    assert fam["extractor_a"] != fam["extractor_b"]
    assert all(c["prompt_version"] and c["model"] and c["tokens_in"] for c in calls)   # R32
    # R37: critics never learn sources or models; R36: drafter never sees the optimizer's draft
    for role, system, user in be.seen:
        if role == "critic":
            assert "draft-a" in user
            for leak in ("optimizer", "llm_drafter", "greedy", "model-a", "model-b", "family-a", "family-b"):
                assert leak not in user and leak not in system
        if role == "drafter":
            assert "draft-a" not in user and "optimizer" not in user.lower()
    assert set(log["rounds"][0]["label_map"].values()) == {"optimizer", "llm_drafter"}
    # R38: critic findings are checked in code; unconfirmed ones stay in the dissent record
    kinds = {d["kind"] for d in r["dissent"]}
    assert "unresolved_finding" in kinds and "extractor_disagreement" in kinds
    crit = log["rounds"][0]["critique"]["drafts"]
    rem = [f for d in crit for f in d["findings"] if f["type"] == "removable_member"]
    assert rem and all(f["confirmed"] in (True, False) for f in rem)      # code decided every one
    results = {x["label"]: x for x in log["rounds"][0]["results"]}
    for d in crit:  # a confirmed removable member always fails that draft
        if any(f["type"] == "removable_member" and f["confirmed"] for f in d["findings"]):
            assert not results[d["label"]]["passed"]
    # R39: release decided by the verifier, never by critic agreement
    assert any(res["passed"] for res in log["rounds"][0]["results"])
    assert all(v["support"]["supported"] for v in log["validation"])


def test_llm_chat_answer_numbers_validated(team_world):
    s, store = team_world
    o = Orchestrator(s, llm_settings(), backend=scripted(), store=store)
    b = o.build("PD-16-1271")
    from vtgrants.teams.chat import answer
    from vtgrants.teams.llm import LLM, BuildBudget
    fac = {r[0]: r[1] for r in o.con().execute("SELECT faculty_id, display_name FROM faculty")}
    out = answer(b, "Why this leader?", fac, LLM(o.ts, BuildBudget.from_settings(o.ts), o.backend))
    assert out["source"] == "run record via chat model"


# ---------------------------------------------------------------- API (R10, R11)
def test_api_flow(team_world):
    from fastapi.testclient import TestClient

    from vtgrants.teams.api import create_app
    s, store = team_world
    c = TestClient(create_app(Orchestrator(s, offline_settings(), store=store)))
    assert c.get("/health").json()["ok"]
    sols = c.get("/solicitations", params={"q": "Computational"}).json()
    assert sols and sols[0]["number"] == "PD-16-1271"
    assert "Description:" in c.get("/solicitations/PD-16-1271").json()["document"]
    bid = c.post("/builds", json={"number": "PD-16-1271"}).json()["build_id"]

    def wait(status_set):
        for _ in range(200):
            b = c.get(f"/builds/{bid}").json()
            if b["status"] in status_set:
                return b
            time.sleep(0.05)
        raise AssertionError(b["status"])
    b = wait({"awaiting_confirmation"})
    req = b["extraction"]["merged"] | {"competencies": REQ["competencies"]}
    assert c.post(f"/builds/{bid}/confirm", json={"requirements": req}).json()["status"] == "running"
    b = wait({"complete", "abstained", "failed", "aborted"})
    assert b["status"] == "complete"
    assert "## Team" in c.get(f"/builds/{bid}/export", params={"fmt": "md"}).text
    assert c.post(f"/builds/{bid}/chat", json={"message": "who leads?"}).json()["answer"]
    assert bid in [x["build_id"] for x in c.get("/builds").json()]
    rid = b["result"]["claims"][0]["record_id"]
    assert c.get(f"/records/{rid}").json()["record_id"] == rid
    assert c.get("/faculty", params={"name": "Stamps"}).json()[0]["metrics_refreshed_at"]
