"""Regressions for the bugs found in the 2026-10-07 end-to-end UI test (PROGRESS.md): interrupted
builds, extractor matching and partial failure, award size, revisions, chat numbering, reasoning
caps and call limits, any-of research areas, concurrent extraction and claim validation."""
import json

from .teams_support import REQ, llm_settings, offline_settings, scripted

from vtgrants.teams.extract import same_item
from vtgrants.teams.pipeline import Orchestrator
from vtgrants.teams.solicitations import award_size


def test_extractor_plurals_pair_up():
    assert same_item("mathematical theories, methodologies, and tools", "Mathematical theory and methodology development")


def test_award_size_is_per_award_not_program_total():
    assert award_size({"award_ceiling": 5e5, "estimated_funding": 9e6, "num_awards": 3}) == 5e5
    assert award_size({"estimated_funding": 9.9e6, "num_awards": 12}) == 825000
    assert award_size({"estimated_funding": 1e6}) == 1e6 and award_size({}) is None


def test_interrupted_builds_are_failed_at_startup(team_world):
    s, store = team_world
    o = Orchestrator(s, offline_settings(), store=store)
    bid = o.start_build("PD-16-1271")                      # left 'extracting', as a restart would leave it
    assert bid in o.fail_interrupted()
    b = o.get(bid)
    assert b["status"] == "failed" and "restart" in b["result"]["reasons"][0]
    assert bid not in o.fail_interrupted()


def test_one_failed_extractor_keeps_the_other(team_world):
    s, store = team_world
    be = scripted()
    del be.handlers["extractor_b"]                        # model B down
    o = Orchestrator(s, llm_settings(), backend=be, store=store)
    bid = o.start_build("PD-16-1271", fresh_extraction=True)
    ex = o.run_extraction(bid)
    assert ex.extractor_a.startswith("model-a") and ex.extractor_b == "rules"
    assert {c.name for c in ex.merged.competencies} >= {c["name"] for c in REQ["competencies"]}
    assert any("cross-checked against the deterministic rules" in d for d in o.get(bid)["run_log"]["degraded"])
    assert all(c.sources != ["rules"] for c in ex.merged.competencies)   # rules only cross-check
    assert [c.id for c in ex.merged.competencies] == [f"c{i}" for i in range(1, len(ex.merged.competencies) + 1)]


def test_extractors_get_a_longer_call_limit():
    ts = llm_settings()
    assert ts.call_timeout("extractor_b") == 480 and ts.call_timeout("critic") == ts.llm_call_timeout_s == 240


def test_revision_keeps_retained_members_verified_evidence(team_world):
    s, store = team_world
    o = Orchestrator(s, offline_settings(), store=store)
    b = o.build("PD-16-1271", requirements=REQ)
    keep = sorted(b["result"]["team_ids"])[0]
    old = b["run_log"]["coverage"]["matrix"][keep]
    cid = next(c for c, e in old.items() if e["covered"])
    # simulate this run's judge missing the record it verified last time
    con = o.con()
    nid = o.revise(b["build_id"], [], [], run=False)
    nb = o.row(con, nid)
    from vtgrants.teams.graph import Graph
    from vtgrants.teams.schemas import CoverageEntry
    m = {f: {c: CoverageEntry(**e) for c, e in row.items()} for f, row in b["run_log"]["coverage"]["matrix"].items()}
    m[keep][cid] = CoverageEntry(faculty_id=keep, competency_id=cid, level=0, check="rubric level 0 < 2")
    n = o._carry_coverage(con, Graph(con, s.today, o.ts), nb, set(nb["pinned"]), m)
    assert n >= 1 and m[keep][cid].covered and "re-checked" in m[keep][cid].check
    # a tampered parent span is not carried over
    bad = json.loads(json.dumps(b["run_log"]))
    bad["coverage"]["matrix"][keep][cid]["span"] = "words that are not in the record at all"
    o._save(con, b["build_id"], run_log=bad)
    m[keep][cid] = CoverageEntry(faculty_id=keep, competency_id=cid, level=0)
    assert o._carry_coverage(con, Graph(con, s.today, o.ts), nb, set(nb["pinned"]), m) == 0


def test_chat_numbers_claims_from_one(team_world):
    from vtgrants.teams.chat import answer
    from vtgrants.teams.llm import LLM, BuildBudget
    s, store = team_world
    be = scripted()
    o = Orchestrator(s, llm_settings(), backend=be, store=store)
    b = o.build("PD-16-1271", requirements=REQ)
    answer(b, "Why this team?", {}, LLM(o.ts, BuildBudget.from_settings(o.ts), be))
    user = next(u for r, _, u in reversed(be.seen) if r == "chat")
    assert '"i": 1' in user and '"i": 0' not in user


def test_revision_does_not_inherit_parents_selection_degradations(team_world):
    s, store = team_world
    o = Orchestrator(s, offline_settings(), store=store)
    b = o.build("PD-16-1271", requirements=REQ)
    con = o.con()
    rl = dict(b["run_log"], degraded=["LLM extraction failed (X); rules extractor used", "critic failed in round 2 (Y)"])
    rl.pop("extraction_degraded", None)                   # a build made before the key existed
    o._save(con, b["build_id"], run_log=rl)
    nid = o.revise(b["build_id"], [], [], run=False)
    assert o.row(con, nid)["run_log"]["degraded"] == ["LLM extraction failed (X); rules extractor used"]


def test_reasoning_caps_per_role_and_thinking_off_repair():
    from pydantic import BaseModel

    from vtgrants.teams.llm import LLM, BuildBudget, ScriptedBackend
    ts = llm_settings()
    seen = []

    class Rec(ScriptedBackend):
        def complete(self, *, thinking="on", **kw):
            seen.append((kw["role"], thinking))
            return ("not json" if len(seen) == 1 else '{"x": 1}'), 1, 1

    class X(BaseModel):
        x: int

    llm = LLM(ts, BuildBudget.from_settings(ts), Rec({}))
    assert llm.thinking("critic") == "low" and llm.thinking("support_judge") == "low"
    assert llm.thinking("drafter") == "off" and llm.thinking("coverage_judge") == "off"
    assert llm.thinking("extractor_a") == "low" and llm.thinking("chat") == "on"   # extractors capped (#36)
    llm.json_call("critic", "v", "s", "u", X)              # first reply invalid -> repair
    assert seen == [("critic", "low"), ("critic", "off")]  # the repair never reasons
    assert [c.thinking for c in llm.budget.calls] == ["low", "off"]


def test_call_deadline_stops_a_steadily_streaming_reply(monkeypatch):
    import time as _t

    import pytest

    from vtgrants.teams.llm import LLMCallTimeout, OpenAICompatibleBackend

    class Chunk:
        usage = None
        class _D: content = "x"
        choices = [type("C", (), {"delta": _D})()]

    class Stream:
        closed = False
        def __iter__(self):
            while True:
                yield Chunk()
        def close(self):
            Stream.closed = True

    be = OpenAICompatibleBackend.__new__(OpenAICompatibleBackend)
    be.call_timeout_s = lambda role: 0.05
    be.client = type("Cl", (), {"with_options": classmethod(lambda cls, **kw: cls),
                                "chat": type("Ch", (), {"completions": type("Co", (), {
        "create": staticmethod(lambda **kw: Stream())})})})
    with pytest.raises(LLMCallTimeout):
        be.complete(model="m", system="s", user="u", temperature=0, seed=0, role="critic", thinking="low")
    assert Stream.closed


# ---------------------------------------------------------------- any-of research areas (#25)
def _plasma_problem(**kw):
    from vtgrants.teams.constraints import Problem
    base = dict(pool=["A", "B", "C"], competencies=["c1", "c2", "c3", "c4"],
                cover={"A": {"c1"}, "B": {"c2", "c4"}, "C": {"c4"}},
                pi_eligible={"A", "B", "C"}, max_size=6, score={"A": 3, "B": 2, "C": 1},
                any_of={"c1": "plasma area", "c2": "plasma area", "c3": "plasma area"})
    base.update(kw)
    return Problem(**base)


def test_any_of_group_needs_only_one_member_covered():
    from vtgrants.teams.optimizer import optimize
    p = _plasma_problem()
    assert p.units() == [["c1", "c2", "c3"], ["c4"]]
    assert p.uncovered() == []                          # c3 nobody covers: fine, c1/c2 do
    out = optimize(p)
    assert out["feasible"] and out["team"] == ["B"]     # B alone covers the group (c2) and c4
    assert not p.check(["B"])
    q = _plasma_problem(any_of={})                      # without the group every area is required
    assert q.uncovered() == ["c3"] and not optimize(q)["feasible"]


def test_unmet_group_is_described_as_alternatives():
    p = _plasma_problem(cover={"A": {"c4"}})
    names = {"c1": "magnetized", "c2": "HED", "c3": "non-neutral", "c4": "diagnostics"}
    assert p.uncovered() == ["c1", "c2", "c3"]
    assert p.describe(p.uncovered(), names) == ["any one of magnetized / HED / non-neutral"]


def test_groups_survive_merge_and_singletons_are_cleared():
    from vtgrants.teams.extract import diff_and_merge, finalize
    from vtgrants.teams.schemas import Competency, RequirementSet
    doc = "magnetized plasmas, low temperature plasmas, non-neutral plasmas, plasma diagnostics"
    a = RequirementSet(competencies=[Competency(name="magnetized plasma physics", group="plasma research area"),
                                     Competency(name="low temperature plasma physics", group="plasma research area"),
                                     Competency(name="plasma diagnostics", group="lonely")])
    b = RequirementSet(competencies=[Competency(name="magnetized plasma physics", group="plasma subfield"),
                                     Competency(name="non-neutral plasma physics", group="plasma subfield"),
                                     Competency(name="low temperature plasma physics")])
    a, b = finalize(a, doc, "Plasma Physics"), finalize(b, doc, "Plasma Physics")
    assert [c.group for c in a.competencies] == ["plasma research area", "plasma research area", ""]  # singleton cleared
    m, d = diff_and_merge(a, b, "A", "B")
    g = {c.name: c.group for c in m.competencies}
    assert g["magnetized plasma physics"] == g["non-neutral plasma physics"] == g["low temperature plasma physics"] \
        == "plasma research area"                       # B's label mapped onto A's; grouping from either side kept
    assert any(x.field == "competency group" for x in d)
    assert b.competencies[0].group == "plasma subfield" # the caller's B extraction is untouched


def test_extractors_run_concurrently(team_world):
    import threading
    import time as _t
    s, store = team_world
    be = scripted()
    active, peak = [0], [0]
    lock = threading.Lock()
    for role in ("extractor_a", "extractor_b"):
        inner = be.handlers[role]
        def slow(sys_, user, inner=inner):
            with lock:
                active[0] += 1; peak[0] = max(peak[0], active[0])
            _t.sleep(0.2)
            with lock:
                active[0] -= 1
            return inner(sys_, user)
        be.handlers[role] = slow
    o = Orchestrator(s, llm_settings(), backend=be, store=store)
    o.run_extraction(o.start_build("PD-16-1271", fresh_extraction=True))
    assert peak[0] == 2


def test_template_claims_the_judge_rejects_are_dropped_not_blocking(team_world):
    s, store = team_world
    be = scripted()
    o = Orchestrator(s, llm_settings(), backend=be, store=store)
    b = o.build("PD-16-1271", requirements=REQ)
    from vtgrants.teams.graph import Graph
    from vtgrants.teams.justify import template_justification, validate
    from vtgrants.teams.llm import LLM, BuildBudget
    from vtgrants.teams.schemas import Competency, CoverageEntry
    con = o.con()
    g = Graph(con, s.today, o.ts)
    team = b["result"]["team_ids"]
    matrix = {f: {c: CoverageEntry(**e) for c, e in row.items()} for f, row in b["run_log"]["coverage"]["matrix"].items()}
    comps = [Competency(**c) for c in b["requirements"]["competencies"]]
    metrics = {f: g.metrics(f) for f in team}
    j = template_justification(team, matrix, comps, metrics)
    assert len(j.claims) >= len(team)
    first = j.claims[0]
    # judge rejects only the first claim
    be.handlers["support_judge"] = lambda sys_, u: {"verdicts": [
        {"i": i, "supported": i != 0, "reason": "too specific" if i == 0 else "ok"}
        for i in range(len(j.claims))]}
    llm = LLM(o.ts, BuildBudget.from_settings(o.ts), be)
    strict, _ = validate(j, team, g, metrics, llm, None)
    assert any("does not support" in f for f in strict)
    lenient, checks = validate(j, team, g, metrics, llm, None, drop_unsupported=True)
    others = [c for c in j.claims[1:] if c.member == first.member]
    assert checks[0].get("dropped")
    assert (lenient == []) == bool(others)               # blocks only if that member has no other supported claim


# ---------------------------------------------------------------- critic failure, rules-only flag, honest labels
def test_critic_failure_falls_back_to_evidence_review(team_world):
    s, store = team_world
    be = scripted()
    del be.handlers["critic"]                             # critic down for the whole build
    o = Orchestrator(s, llm_settings(), backend=be, store=store)
    b = o.build("PD-16-1271", requirements=REQ)
    assert b["status"] == "complete"
    assert b["run_log"]["rounds"][0]["critique"] is not None          # the round was still reviewed
    assert any("re-checked by code and the support judge" in d for d in b["result"]["degraded"])
    assert any(e["detail"].startswith("fallback evidence review") for e in b["progress"])


def test_rejected_spans_in_the_fallback_review_block_the_draft(team_world):
    s, store = team_world
    be = scripted()
    del be.handlers["critic"]
    be.handlers["support_judge"] = lambda sys_, u: {"verdicts": [
        {"i": int(i), "supported": False, "reason": "topical overlap only"} for i in __import__("re").findall(r"^\[(\d+)\] claim:", u, 8)]}
    o = Orchestrator(s, llm_settings(), backend=be, store=store)
    b = o.build("PD-16-1271", requirements=REQ)
    assert b["status"] != "complete"                      # nothing passes on unreviewed evidence


def test_rules_only_builds_are_flagged(team_world):
    s, store = team_world
    orch = Orchestrator(s, offline_settings(), store=store)
    b = orch.build("PD-16-1271", requirements=REQ)        # offline: every stage is a deterministic stand-in
    assert b["result"]["rules_only"] and b["result"]["model_stages"] == []
    assert any("RULES-ONLY BUILD" in d for d in b["result"]["degraded"])
    assert next(x for x in orch.list_builds("PD-16-1271") if x["build_id"] == b["build_id"])["rules_only"]
    from vtgrants.teams.export import to_markdown
    assert "Rules-only build" in to_markdown(orch.get(b["build_id"]))


def test_model_builds_are_not_rules_only(team_world):
    s, store = team_world
    o = Orchestrator(s, llm_settings(), backend=scripted(), store=store)
    b = o.build("PD-16-1271", requirements=REQ)
    assert not b["result"]["rules_only"] and "coverage judgment" in b["result"]["model_stages"]


def test_coverage_event_names_the_rules_judge_when_it_stood_in(team_world):
    s, store = team_world
    be = scripted()
    del be.handlers["coverage_judge"]
    o = Orchestrator(s, llm_settings(), backend=be, store=store)
    req = json.loads(json.dumps(REQ))
    req["competencies"][0]["description"] += " (uncached variant)"   # a fresh cache key: the judge must run
    b = o.build("PD-16-1271", requirements=req)
    done = next(e["detail"] for e in b["progress"] if e["stage"] == "coverage" and e["status"] == "done")
    assert "rules judge for" in done


# ---------------------------------------------------------------- consistency: extraction reuse, stable winner
def test_repeat_builds_reuse_the_clean_extraction(team_world):
    s, store = team_world
    be = scripted()
    o = Orchestrator(s, llm_settings(), backend=be, store=store)
    first = o.start_build("PD-16-1271", fresh_extraction=True)
    o.run_extraction(first)
    n_calls = sum(1 for r, _, _ in be.seen if r.startswith("extractor"))
    again = o.start_build("PD-16-1271")
    ex = o.run_extraction(again)
    assert sum(1 for r, _, _ in be.seen if r.startswith("extractor")) == n_calls       # no model was asked
    assert o.get(again)["run_log"]["extraction_reused_from"] == first
    assert ex.model_dump() == o.get(first)["extraction"]
    assert "reused from build" in o.get(again)["progress"][-2]["detail"]
    fresh = o.start_build("PD-16-1271", fresh_extraction=True)   # the user can ask for a new reading
    o.run_extraction(fresh)
    assert "extraction_reused_from" not in o.get(fresh)["run_log"]
    assert sum(1 for r, _, _ in be.seen if r.startswith("extractor")) == n_calls + 2


def test_degraded_or_other_model_extractions_are_not_reused(team_world):
    s, store = team_world
    be = scripted()
    del be.handlers["extractor_b"]
    o = Orchestrator(s, llm_settings(), backend=be, store=store)
    bad = o.start_build("PD-16-1271", fresh_extraction=True)
    o.run_extraction(bad)                                  # one model failed: degraded, never reused
    o2 = Orchestrator(s, llm_settings(), backend=scripted(), store=store)
    nb = o2.start_build("PD-16-1271")
    o2.run_extraction(nb)
    assert o2.get(nb)["run_log"].get("extraction_reused_from") != bad
    from vtgrants.teams.settings import ModelSpec
    import dataclasses
    o3 = Orchestrator(s, dataclasses.replace(llm_settings(), model_b=ModelSpec("model-c", "family-c")),
                      backend=scripted(), store=store)
    assert o3._reusable_extraction(o3.con(), o3.get(nb)) is None or         o3._reusable_extraction(o3.con(), o3.get(nb))[0] != nb   # a different model B never reuses nb


# ---------------------------------------------------------------- silent reasoning vs. the read timeout (#34)
class _Client:
    """Fake OpenAI client: records the per-call timeout and replays `outcomes` (exceptions or a stream)."""
    def __init__(self, outcomes):
        self.outcomes, self.timeouts = list(outcomes), []
        self.chat = type("Ch", (), {"completions": self})()

    def with_options(self, timeout=None, max_retries=None):
        self.timeouts.append((timeout.read, max_retries))
        return self

    def create(self, **kw):
        out = self.outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        return out


def _backend(client, limit):
    from vtgrants.teams.llm import OpenAICompatibleBackend
    be = OpenAICompatibleBackend.__new__(OpenAICompatibleBackend)
    be.call_timeout_s = lambda role: limit
    be.client = client
    return be


def _reply(text):
    chunk = type("K", (), {"usage": None, "choices": [type("C", (), {"delta": type("D", (), {"content": text})})()]})
    return [chunk]


def test_read_timeout_follows_the_role_limit_and_is_not_retried():
    import httpx
    import openai
    import pytest
    from vtgrants.teams.llm import LLMCallTimeout
    req = httpx.Request("POST", "https://llm.arc.vt.edu/v1/chat/completions")
    cl = _Client([openai.APITimeoutError(request=req), _reply("{}")])
    with pytest.raises(LLMCallTimeout, match="before the model replied"):
        _backend(cl, 480).complete(model="m", system="s", user="u", temperature=0, seed=0, role="extractor_b")
    (read, retries), = cl.timeouts                         # one attempt: a silent model is not asked twice
    assert 470 < read <= 480 and retries == 0               # 480 s for the extractor, not the client's 180 s


def test_one_retry_for_a_transient_server_error():
    import httpx
    import openai
    req = httpx.Request("POST", "https://llm.arc.vt.edu/v1/chat/completions")
    err = openai.InternalServerError("bad gateway", response=httpx.Response(502, request=req), body=None)
    cl = _Client([err, _reply('{"ok": true}')])
    text, _, _ = _backend(cl, 240).complete(model="m", system="s", user="u", temperature=0, seed=0, role="critic")
    assert text == '{"ok": true}' and len(cl.timeouts) == 2


def test_thinking_off_reply_in_the_reasoning_channel_is_used():
    """ARC's GLM puts a thinking-off reply in `reasoning_content` and leaves `content` empty (#36)."""
    def chunk(content=None, reasoning=None):
        delta = type("D", (), {"content": content, "model_extra": {"reasoning_content": reasoning} if reasoning else {}})
        return type("K", (), {"usage": None, "choices": [type("C", (), {"delta": delta})()]})
    stream = [chunk(reasoning='{"competencies": '), chunk(reasoning='[]}')]
    text, _, _ = _backend(_Client([list(stream)]), 240).complete(model="m", system="s", user="u", temperature=0,
                                                                  seed=0, role="extractor_b", thinking="off")
    assert text == '{"competencies": []}'
    # with thinking on, reasoning is deliberation and never stands in for a missing answer
    text, _, _ = _backend(_Client([list(stream)]), 240).complete(model="m", system="s", user="u", temperature=0,
                                                                  seed=0, role="extractor_b", thinking="low")
    assert text == ""


def test_extractors_reason_at_low_effort_by_default(monkeypatch):
    monkeypatch.delenv("VTGRANTS_REASONING_EFFORT", raising=False)
    from vtgrants.teams.settings import TeamSettings
    assert TeamSettings().reasoning_effort.get("extractor_a") == "low"
    assert TeamSettings().reasoning_effort.get("extractor_b") == "low"


def test_abstention_names_a_single_extractor_competency(team_world):
    """An uncovered competency only one extractor found is named as such, with the remedy (#37)."""
    import copy
    from vtgrants.teams.pipeline import Orchestrator
    from .teams_support import REQ, offline_settings
    s, store = team_world
    o = Orchestrator(s, offline_settings(), store=store)
    req = copy.deepcopy(REQ)
    req["competencies"].append({"name": "underwater basket weaving", "description": "", "span": "", "disputed": True})
    r = o.build("PD-16-1271", requirements=req)["result"]
    assert r["abstained"] and any("only one extractor found underwater basket weaving" in x for x in r["reasons"])
    req["competencies"][-1]["disputed"] = False             # both extractors found it: no such hint
    r = o.build("PD-16-1271", requirements=req)["result"]
    assert r["abstained"] and not any("only one extractor" in x for x in r["reasons"])
