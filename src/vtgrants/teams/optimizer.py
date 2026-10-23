"""CP-SAT team optimizer: a drafter, not a decider (R18, R19, R22, R29).

One boolean per candidate. Constraints are those of `constraints.Problem`. Objectives are
solved in sequence so the result is unique and reproducible:
  1. minimize team size;
  2. with size fixed, maximize the configured contributor score plus the evidence bonus
     (`Problem.value`: weighted rubric levels of the competencies each member covers);
  3. with both fixed, break remaining ties lexicographically on canonical faculty id.
The solver runs single-threaded with a fixed seed. A brute-force solver with the same
semantics is used when OR-Tools is missing (pools are small).
"""
from __future__ import annotations

import itertools
import time

from .constraints import Problem


def _cp_model(p: Problem):
    from ortools.sat.python import cp_model
    m = cp_model.CpModel()
    x = {f: m.NewBoolVar(f) for f in p.pool}  # x[f] = 1 when faculty f is on the team
    for unit in p.units():  # an any-of group is satisfied by covering any one of its competencies
        m.Add(sum(x[f] for f in p.pool if set(unit) & p.cover.get(f, set())) >= 1)
    m.Add(sum(x[f] for f in p.pool if f in p.pi_eligible) >= 1)  # someone must be able to lead (R21)
    m.Add(sum(x.values()) <= p.max_size)  # stated personnel cap / budget ceiling
    for f in p.pinned & set(p.pool):  # members the user kept in a chat revision
        m.Add(x[f] == 1)
    for f in p.excluded & set(p.pool):  # members removed by the user or by a confirmed critic finding
        m.Add(x[f] == 0)
    if p.max_per_dept:
        for d in {p.dept.get(f, "") for f in p.pool}:
            m.Add(sum(x[f] for f in p.pool if p.dept.get(f, "") == d) <= p.max_per_dept)
    return m, x


def _solve(m):
    from ortools.sat.python import cp_model
    sol = cp_model.CpSolver()
    # one worker and a fixed seed: the parallel portfolio search is the solver's only source of
    # run-to-run variation, so the same problem always returns the same solution (R29)
    sol.parameters.num_workers = 1
    sol.parameters.random_seed = 0
    sol.parameters.max_time_in_seconds = 20
    st = sol.Solve(m)
    return sol, st in (cp_model.OPTIMAL, cp_model.FEASIBLE), sol.StatusName(st)


def solve_cpsat(p: Problem) -> dict:
    # stage 1: the smallest team that satisfies every constraint (R18, R19)
    m, x = _cp_model(p)
    m.Minimize(sum(x.values()))
    sol, ok, status = _solve(m)
    if not ok:
        return {"feasible": False, "status": status}
    size = int(round(sol.ObjectiveValue()))
    # stage 2: among teams of that size, the highest metric score plus evidence bonus (R22)
    m, x = _cp_model(p)
    m.Add(sum(x.values()) == size)
    m.Maximize(sum(p.value(f) * x[f] for f in p.pool))
    sol, ok, status = _solve(m)
    best = int(round(sol.ObjectiveValue()))
    fixed: dict[str, int] = {}
    for f in p.pool:  # lexicographic tie-break on canonical id: prefer including earlier ids
        m, x = _cp_model(p)
        m.Add(sum(x.values()) == size)
        m.Add(sum(p.value(g) * x[g] for g in p.pool) == best)
        for g, v in fixed.items():
            m.Add(x[g] == v)
        m.Add(x[f] == 1)
        fixed[f] = 1 if _solve(m)[1] else 0
    team = [f for f, v in fixed.items() if v]
    return {"feasible": True, "status": "OPTIMAL", "team": team, "size": size, "score": best}


def solve_bruteforce(p: Problem) -> dict:
    pool = [f for f in p.pool if f not in p.excluded]
    pinned = sorted(p.pinned & set(pool))
    rest = [f for f in pool if f not in pinned]
    for k in range(len(pinned), p.max_size + 1):  # smallest size first, as in stage 1 of CP-SAT
        best = None
        for combo in itertools.combinations(rest, k - len(pinned)):
            team = sorted(pinned + list(combo))
            if not p.check(team):
                q = p.quality(team)
                if best is None or q < best[0]:  # quality() = (size, -value, ids), same order as CP-SAT
                    best = (q, team)
        if best:
            return {"feasible": True, "status": "OPTIMAL", "team": best[1], "size": k, "score": -best[0][1]}
    return {"feasible": False, "status": "INFEASIBLE"}


def optimize(p: Problem) -> dict:
    """Returns the optimizer's output plus a feasibility proof: which member covers each
    competency and which constraints were checked."""
    t0 = time.monotonic()
    pre = p.uncovered()  # a competency nobody in the pool covers: abstain without solving (R23)
    if pre:
        return {"feasible": False, "status": "INFEASIBLE", "reason": f"no candidate covers {pre}",
                "uncovered": pre, "solver": "precheck"}
    if not (set(p.pool) - p.excluded) & p.pi_eligible:
        return {"feasible": False, "status": "INFEASIBLE", "reason": "no PI-eligible candidate", "uncovered": [],
                "solver": "precheck"}
    try:
        out, solver = solve_cpsat(p), "cp-sat"
    except ImportError:
        out, solver = solve_bruteforce(p), "bruteforce"
    out["solver"] = solver
    out["elapsed_s"] = round(time.monotonic() - t0, 3)
    if out["feasible"]:
        team = out["team"]
        # the proof is what the UI and chat show for "why this team": who covers what, and that
        # no member can be dropped without losing coverage
        out["proof"] = {
            "violations": p.check(team),
            "coverage": {c: sorted(f for f in team if c in p.cover.get(f, set())) for c in p.competencies},
            "any_of": p.any_of,
            "pi_eligible_members": sorted(set(team) & p.pi_eligible),
            "size_limit": p.max_size, "size_basis": p.size_basis,
            "removable_members": p.removable(team),
        }
    else:
        out.setdefault("reason", "no team satisfies the size, PI, department and retained-member constraints")
        out.setdefault("uncovered", [])
    return out
