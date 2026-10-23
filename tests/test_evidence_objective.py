"""Among equal-size teams the optimizer ranks by metric score plus evidence (TEAM_CONSISTENCY.md L8):
a member whose covered competencies are core matches beats one who is a point ahead on metrics
with thinner evidence, and evidence_weight 0 restores the metrics-only ranking."""
from .teams_support import REQ, offline_settings

from vtgrants.teams.constraints import Problem
from vtgrants.teams.optimizer import optimize, solve_bruteforce
from vtgrants.teams.pipeline import Orchestrator

GROUP = {"c1": "area", "c2": "area", "c3": "area"}       # any one research area is enough


def _problem(evidence):
    # Shoemaker-vs-Lucero shape: A is a point ahead on metrics, B covers three areas, two of them as core matches
    return Problem(pool=["F-a", "F-b"], competencies=["c1", "c2", "c3"],
                   cover={"F-a": {"c1", "c2"}, "F-b": {"c1", "c2", "c3"}}, pi_eligible={"F-a", "F-b"},
                   max_size=6, score={"F-a": 745, "F-b": 744}, any_of=GROUP, evidence=evidence)


def test_evidence_breaks_a_near_tie_on_metrics():
    p = _problem({"F-a": 50 * (2 + 2), "F-b": 50 * (3 + 3 + 2)})
    assert optimize(p)["team"] == ["F-b"]
    assert solve_bruteforce(p)["team"] == ["F-b"]            # both solvers share one ordering


def test_zero_evidence_weight_keeps_metrics_only_ranking():
    assert optimize(_problem({}))["team"] == ["F-a"]


def test_evidence_is_logged_and_follows_the_matrix(team_world):
    s, store = team_world
    ts = offline_settings()
    o = Orchestrator(s, ts, store=store)
    b = o.build("PD-16-1271", requirements=REQ)
    oi = b["run_log"]["optimizer_input"]
    assert oi["evidence_weight"] == ts.evidence_weight
    for f, pts in oi["evidence"].items():
        assert pts % ts.evidence_weight == 0 and (pts > 0) == bool(oi["cover"].get(f))
