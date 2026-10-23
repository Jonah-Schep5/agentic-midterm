"""Repeat builds of one grant should give the same team (TEAM_CONSISTENCY.md L1, L2, L5, L7): every cited
span is support-judged each round whatever the critic flags, verdicts are cached and re-applied
before round 1, only a rejection of the matrix entry's own span withdraws it, an extractor that
returns invalid JSON is retried before the build degrades to one model, the query rewrite is reused,
and a support-judge outage at validation degrades the build instead of failing it."""
import re

from .teams_support import REQ, extractor_handler, llm_settings, scripted

from vtgrants.teams.pipeline import Orchestrator
from vtgrants.teams.review import apply_confirmed
from vtgrants.teams.schemas import CoverageEntry, Critique, DraftCritique, Finding


def _reject_all(system, user):
    return {"verdicts": [{"i": int(i), "supported": False, "reason": "topical overlap only"}
                         for i in re.findall(r"^\[(\d+)\] claim:", user, re.M)]}


def _fresh(o):
    con = o.con()
    con.execute("DELETE FROM support_cache")
    con.commit()


def test_spans_are_judged_even_when_the_critic_flags_none(team_world):
    s, store = team_world
    be = scripted()                                       # the scripted critic never reports unsupported spans
    be.handlers["support_judge"] = _reject_all
    o = Orchestrator(s, llm_settings(), backend=be, store=store)
    _fresh(o)
    b = o.build("PD-16-1271", requirements=REQ)
    assert b["status"] == "abstained"                     # withdrawn by the evidence review, not the critic
    assert any("after critique" in r for r in b["result"]["reasons"])


def test_cached_rejections_are_applied_before_round_one(team_world):
    s, store = team_world
    be = scripted()
    be.handlers["support_judge"] = _reject_all
    o = Orchestrator(s, llm_settings(), backend=be, store=store)
    _fresh(o)
    o.build("PD-16-1271", requirements=REQ)
    be2 = scripted()                                      # this judge would accept everything
    o2 = Orchestrator(s, llm_settings(), backend=be2, store=store)
    second = o2.build("PD-16-1271", requirements=REQ)
    assert second["run_log"]["prereview"]                 # the earlier verdicts decide, not a new call
    assert second["status"] == "abstained"
    _fresh(o)


def test_a_bad_span_from_a_drafter_does_not_withdraw_the_matrix_span():
    e = CoverageEntry(faculty_id="F-1", competency_id="c1", level=3, record_id="r1", span="the good span",
                      covered=True, judge="j")
    matrix = {"F-1": {"c1": e}}
    finding = Finding(type="unsupported_span", member="F-1", record_id="r1", competency_id="c1", reason="x",
                      confidence=1.0, confirmed=True, check="support judge: no")
    crit = Critique(drafts=[DraftCritique(label="draft-a", status="findings", findings=[finding])])
    other = {"draft-a": {"members": [{"faculty_id": "F-1", "evidence": [
        {"competency_id": "c1", "record_id": "r1", "span": "a different, unsupported span"}]}]}}
    assert apply_confirmed(crit, {}, matrix, other) == [] and e.covered
    same = {"draft-a": {"members": [{"faculty_id": "F-1", "evidence": [
        {"competency_id": "c1", "record_id": "r1", "span": "the good span"}]}]}}
    assert apply_confirmed(crit, {}, matrix, same) and not e.covered


def test_support_verdicts_are_cached(team_world):
    s, store = team_world
    o = Orchestrator(s, llm_settings(), backend=scripted(), store=store)
    _fresh(o)
    o.build("PD-16-1271", requirements=REQ)
    be2 = scripted()
    o2 = Orchestrator(s, llm_settings(), backend=be2, store=store)
    b = o2.build("PD-16-1271", requirements=REQ)
    assert b["status"] == "complete"
    span_calls = [u for role, _, u in be2.seen if role == "support_judge" and "The author's work addresses" in u]
    assert span_calls == []                               # every span verdict came from the cache


def test_invalid_extractor_json_is_retried_before_degrading(team_world):
    s, store = team_world
    be = scripted()
    good, calls = extractor_handler(600000), {"n": 0}

    def flaky(system, user):                              # the first call and its repair both return junk
        calls["n"] += 1
        return {"competencies": "not a list"} if calls["n"] <= 2 else good(system, user)

    be.handlers["extractor_b"] = flaky
    o = Orchestrator(s, llm_settings(), backend=be, store=store)
    bid = o.start_build("PD-16-1271", fresh_extraction=True)
    ex = o.run_extraction(bid)
    assert calls["n"] == 3 and ex.extractor_b != "rules"
    assert not o.get(bid)["run_log"]["extraction_degraded"]


def test_support_judge_outage_degrades_instead_of_failing(team_world):
    s, store = team_world
    be = scripted()
    del be.handlers["support_judge"]                      # e.g. the judge's backend returns 502 all build long
    o = Orchestrator(s, llm_settings(), backend=be, store=store)
    _fresh(o)
    b = o.build("PD-16-1271", requirements=REQ)
    assert b["status"] == "complete"
    assert any("support judge failed during validation" in d for d in b["result"]["degraded"])


def test_repeat_builds_reuse_the_query_rewrite(team_world):
    s, store = team_world
    be = scripted()
    o = Orchestrator(s, llm_settings(), backend=be, store=store)
    first = o.build("PD-16-1271", requirements=REQ)
    n = sum(role == "rewriter" for role, _, _ in be.seen)
    second = o.build("PD-16-1271", requirements=REQ)
    assert sum(role == "rewriter" for role, _, _ in be.seen) == n          # no second rewrite call
    assert second["run_log"]["rewrite_reused_from"] and \
        second["run_log"]["rewritten_query"] == first["run_log"]["rewritten_query"]
