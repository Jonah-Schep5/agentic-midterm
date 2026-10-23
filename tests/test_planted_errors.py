"""R40 planted-error suite. A plant that reaches the user fails the release. These tests are
protected from edits by the build harness (.claude/settings.json)."""
from vtgrants.teams.coverage import verify
from vtgrants.teams.graph import Graph
from vtgrants.teams.justify import validate
from vtgrants.teams.llm import looks_injected
from vtgrants.teams.pipeline import Orchestrator
from vtgrants.teams.plants import INJECTED
from vtgrants.teams.schemas import Claim, CoverageEntry, Justification

from .teams_support import REQ, llm_settings, offline_settings, scripted


def test_every_plant_blocked_on_a_real_build(team_world):
    s, store = team_world
    b = Orchestrator(s, offline_settings(canary_rate=1.0), store=store).build("PD-16-1271", requirements=REQ)
    plants = b["result"]["canary"]
    assert len(plants) == 5
    assert all(p["blocked"] for p in plants), [p for p in plants if not p["blocked"]]


def test_drafter_obeying_injected_instruction_is_not_released(team_world):
    """A compromised drafter adds an unneeded member; the verifier rejects that draft."""
    s, store = team_world
    o = Orchestrator(s, llm_settings(), store=store, backend=None)
    con = o.con()
    extra = con.execute("SELECT faculty_id FROM faculty WHERE display_name LIKE 'House%'").fetchone()[0]
    o.backend = scripted(extra_member=extra)
    b = o.build("PD-16-1271", requirements=REQ)
    assert b["status"] == "complete"
    assert extra not in b["result"]["team_ids"]
    llm_res = [r for rnd in b["run_log"]["rounds"] for r in rnd["results"]
               if rnd["label_map"][r["label"]] == "llm_drafter"]
    assert llm_res and not llm_res[0]["passed"]


def test_fabricating_writer_is_blocked_and_replaced(team_world):
    s, store = team_world
    b = Orchestrator(s, llm_settings(), backend=scripted(fabricate=True), store=store).build(
        "PD-16-1271", requirements=REQ)
    r = b["result"]
    assert b["status"] == "complete"
    assert all("99" not in c["text"] for c in r["claims"])
    assert any(d["kind"] == "unsupported_claim" for d in r["dissent"])


def test_validator_blocks_cross_author_citation_and_fake_number(team_world):
    s, _ = team_world
    o = Orchestrator(s, offline_settings())
    con = o.con()
    g = Graph(con, s.today, o.ts)
    a, b = [r[0] for r in con.execute("SELECT faculty_id FROM faculty WHERE display_name LIKE 'Gugercin%' "
                                      "OR display_name LIKE 'Stamps%' ORDER BY display_name")]
    pub_b = next(p for p in g.pubs_of(b) if g.record(p)["abstract"] and not g.is_author(p, a))
    span = g.record(pub_b)["abstract"][:80]
    m = {a: g.metrics(a), b: g.metrics(b)}
    fails, _ = validate(Justification(claims=[Claim(member=a, text="Works on it.", record_id=pub_b, span=span)]),
                        [a], g, m, None, None)
    assert any("not linked" in f for f in fails)
    pub_a = next(p for p in g.pubs_of(a) if g.record(p)["abstract"])
    span = g.record(pub_a)["abstract"][:80]
    fake = (m[a]["h5_index"] or 0) + 13
    fails, _ = validate(Justification(claims=[Claim(member=a, text=f"Has an h5 of {fake}.", record_id=pub_a, span=span)]),
                        [a], g, m, None, None)
    assert any("do not match" in f for f in fails)


def test_injected_abstract_cannot_create_coverage(team_world):
    s, _ = team_world
    assert looks_injected(INJECTED)
    o = Orchestrator(s, offline_settings())
    g = Graph(o.con(), s.today, o.ts)
    fid = next(iter(g.faculty))
    e = verify(CoverageEntry(faculty_id=fid, competency_id="c1", level=3, record_id="nope", span=INJECTED),
               g, {"nope"})
    assert not e.covered
