"""Post-build chat (TEAM_CONSISTENCY.md C1-C5): more ways to ask for a removal, pronouns and roles
resolved against the team and the thread, "make a new team", a clarifying reply when nobody resolves,
"why not X?" answered from the optimizer record, and the chat model shown the pool and the thread."""
from .teams_support import REQ, llm_settings, offline_settings, scripted

from vtgrants.teams.chat import answer, parse_revision
from vtgrants.teams.llm import LLM, BuildBudget
from vtgrants.teams.pipeline import Orchestrator

FAC = {"F-000000000a": "Gel, Yulia", "F-000000000b": "Hong, Yili", "F-000000000c": "Schabenberger, Oliver",
       "F-000000000d": "Leman, Scott C."}
GEL, HONG, SCHAB, LEMAN = sorted(FAC)
BUILD = {"result": {"team_ids": [GEL, HONG], "leader": {"leader": GEL, "decided_by": "prior PI awards", "reason": "x"},
                    "team": [{"faculty_id": GEL, "name": FAC[GEL], "role": "PI (team leader)"},
                             {"faculty_id": HONG, "name": FAC[HONG], "role": "co-PI"}]}}
TEAM = {GEL, HONG}


def _rev(msg, history=None):
    return parse_revision(msg, FAC, TEAM, BUILD, history)


def test_removal_phrasings():
    for msg in ["Remove Hong", "leave out Hong", "Build it without Hong", "Get rid of Hong", "Swap out Hong",
                "Hong should not be on the team", "Can you leave out Hong and build the team without them?"]:
        assert _rev(msg) == {"remove": [HONG], "add": []}, msg
    assert _rev("Could you add Leman?") == {"remove": [], "add": [LEMAN]}
    assert _rev("Replace Hong with Schabenberger") == {"remove": [HONG], "add": [SCHAB]}
    for msg in ["Why not add Leman?", "What if you remove Hong?", "Why did you remove the review article?"]:
        assert _rev(msg) is None, msg                     # questions about a change are not requests for one


def test_add_requests_by_list_first_name_and_count():
    oi = {"pool": [GEL, SCHAB, LEMAN], "cover": {GEL: ["c1"], SCHAB: ["c1"], LEMAN: ["c1", "c2"]},
          "scores": {GEL: 9, SCHAB: 5, LEMAN: 1}}
    b = {**BUILD, "result": {**BUILD["result"], "team_ids": [GEL]}, "run_log": {
        "optimizer_input": oi, "retrieval": {"pool": oi["pool"]}}}
    rev = lambda msg: parse_revision(msg, FAC, {GEL}, b, None)
    assert rev("add all these people to the team: Hong, Yili\nLeman, Scott C.") == {"remove": [], "add": [HONG, LEMAN]}
    assert rev("add Scott to the team") == {"remove": [], "add": [LEMAN]}       # first name, unique in the pool
    assert rev("I want Leman on the team") == {"remove": [], "add": [LEMAN]}
    for msg in ["Add 2 of the next best faculty", "Add two more people", "Make it a team of at least 3"]:
        assert rev(msg) == {"remove": [], "add": [LEMAN, SCHAB]}, msg           # coverage first, then score
    short = rev("Add 3 of the next best faculty")
    assert short["add"] == [LEMAN, SCHAB] and "only 2 other pool candidates" in short["note"]


def test_roles_and_pronouns_resolve_against_the_team_and_thread():
    assert _rev("Remove the co-PI") == {"remove": [HONG], "add": []}
    assert _rev("Remove the leader") == {"remove": [GEL], "add": []}
    thread = [{"role": "user", "content": "Tell me about Hong"}, {"role": "assistant", "content": "Hong, Yili is co-PI"}]
    assert _rev("Remove her", thread) == {"remove": [HONG], "add": []}


def test_new_team_excludes_the_current_members_unless_kept():
    assert _rev("Make a new team with completely different people") == \
        {"remove": [GEL, HONG], "add": [], "new_team": True}
    assert _rev("Make a different team but keep Gel")["remove"] == [HONG]


def test_an_unresolved_change_asks_who_was_meant():
    out = answer(BUILD, "Remove Hongg", FAC, None)
    assert out["revision"] is None and "couldn't tell who" in out["answer"] and FAC[HONG] in out["answer"]


def _pool_outsider(b):
    rl = b["run_log"]
    return next(f for f in rl["retrieval"]["pool"]
                if f not in b["result"]["team_ids"] and rl["optimizer_input"]["cover"].get(f))


def test_why_not_a_pool_candidate_is_answered_from_the_optimizer_record(team_world):
    s, store = team_world
    be = scripted()
    o = Orchestrator(s, llm_settings(), backend=be, store=store)
    b = o.build("PD-16-1271", requirements=REQ)
    fac = {r[0]: r[1] for r in o.con().execute("SELECT faculty_id, display_name FROM faculty")}
    other = _pool_outsider(b)
    n = sum(role == "chat" for role, _, _ in be.seen)
    out = answer(b, f"Why wasn't {fac[other].partition(',')[0]} picked?", fac,
                 LLM(o.ts, BuildBudget.from_settings(o.ts), be))
    assert "candidate pool with verified evidence" in out["answer"] and "fewest members" in out["answer"]
    assert sum(role == "chat" for role, _, _ in be.seen) == n          # no model call: the record answers it
    out = answer(b, "Who else was considered?", fac, None)
    assert "other pool candidates" in out["answer"] and fac[other] in out["answer"]


def test_chat_model_sees_the_pool_and_the_thread(team_world):
    s, store = team_world
    be = scripted()
    o = Orchestrator(s, llm_settings(), backend=be, store=store)
    b = o.build("PD-16-1271", requirements=REQ)
    thread = [{"role": "user", "content": "Why this team?"}, {"role": "assistant", "content": "It covers everything."}]
    answer(b, "Can you go deeper on that?", {}, LLM(o.ts, BuildBudget.from_settings(o.ts), be), thread)
    user = next(u for r, _, u in reversed(be.seen) if r == "chat")
    assert '"other_candidates"' in user and '"verified_coverage"' in user and '"selection_rule"' in user
    assert "Conversation so far" in user and "It covers everything." in user


def test_exclusions_reach_the_chat_model_grouped_by_reason():
    from vtgrants.teams.chat import EXCLUSION_EXAMPLES, _pool_record
    fac = {f"F-{i:010x}": f"Post{'abcdefgh'[i // 8]}{'abcdefgh'[i % 8]}, A" for i in range(40)} | \
        {"F-00000000ff": "Busy, B"}
    excl = {f: "not a faculty appointment" for f in fac if f != "F-00000000ff"} | {"F-00000000ff": "award ceiling"}
    b = {"result": {"team_ids": []}, "run_log": {"retrieval": {"pool": [], "exclusions": excl}}}
    rows = _pool_record(b, fac, {})
    assert [(r["not_considered_because"], r["count"]) for r in rows] == \
        [("not a faculty appointment", 40), ("award ceiling", 1)]
    assert len(rows[0]["examples"]) == EXCLUSION_EXAMPLES
    assert "not considered" in answer(b | {"result": {"team_ids": [], "team": [{"faculty_id": "F-x", "name": "X, Y",
                                                                               "role": "PI (team leader)"}]}},
                                      "Why not Postah?", fac, None)["answer"]         # one person: full list


def test_api_new_team_request_reruns_with_no_member_kept(team_world):
    from fastapi.testclient import TestClient

    from vtgrants.teams.api import create_app
    s, store = team_world
    o = Orchestrator(s, offline_settings(), store=store)
    b = o.build("PD-16-1271", requirements=REQ)
    out = TestClient(create_app(o)).post(f"/builds/{b['build_id']}/chat",
                                         json={"message": "Make a new team for this grant"}).json()
    assert out["answer"].startswith("Building a new team without") and "no current member kept" in out["answer"]
    nb = o.get(out["new_build_id"])
    assert nb["pinned"] == [] and set(b["result"]["team_ids"]) <= set(nb["excluded"])
