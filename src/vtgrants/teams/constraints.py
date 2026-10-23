"""The acceptability constraint model (R18-R20), the configured scoring (R22), leader choice
(R21) and role assignment. The optimizer encodes exactly these constraints in CP-SAT and the
verifier re-checks drafts with `Problem.check`, so both use one definition (R39)."""
from __future__ import annotations

from dataclasses import dataclass, field

from .graph import STAGE_SENIORITY
from .settings import TeamSettings


def metric_score(m: dict, s: TeamSettings) -> float:
    """Weighted contributor score in [0, 1]; the weights are configuration, not model judgment."""
    parts = {
        "h5": min(1.0, (m.get("h5_index") or 0) / s.h5_cap),
        "recency": m.get("recency") or 0.0,
        "quartile": (m.get("top_quartile_pct") or 0.0) / 100.0,
    }
    return round(sum(s.weights.get(k, 0.0) * v for k, v in parts.items()), 4)


@dataclass
class Problem:
    pool: list[str]                         # canonical order (sorted faculty ids)
    competencies: list[str]                 # competency ids
    cover: dict[str, set[str]]              # faculty -> covered competency ids (verified matrix only)
    pi_eligible: set[str]
    max_size: int
    score: dict[str, int]                   # integer scores (x1000) for CP-SAT
    dept: dict[str, str] = field(default_factory=dict)
    max_per_dept: int = 0
    pinned: set[str] = field(default_factory=set)
    excluded: set[str] = field(default_factory=set)
    size_basis: str = ""
    any_of: dict[str, str] = field(default_factory=dict)   # competency id -> any-of group label
    evidence: dict[str, int] = field(default_factory=dict)  # faculty -> weighted rubric levels of covered competencies

    def value(self, f: str) -> int:
        """What the second objective maximizes per member: configured metric score plus evidence."""
        return self.score.get(f, 0) + self.evidence.get(f, 0)

    def units(self) -> list[list[str]]:
        """What the team must cover: each ungrouped competency on its own, and each any-of group
        as one unit that any of its competencies satisfies."""
        out: list[list[str]] = []
        groups: dict[str, list[str]] = {}
        for c in self.competencies:
            g = self.any_of.get(c)
            if not g:
                out.append([c])
            elif g in groups:
                groups[g].append(c)
            else:
                groups[g] = [c]
                out.append(groups[g])
        return out

    def uncovered(self, members: set[str] | None = None) -> list[str]:
        """Competency ids of the units nobody covers (every competency of an unmet any-of group)."""
        pool = set(self.pool) - self.excluded if members is None else members
        got = set().union(*(self.cover.get(f, set()) for f in pool)) if pool else set()
        return [c for u in self.units() if not set(u) & got for c in u]

    def describe(self, ids: list[str], names: dict[str, str]) -> list[str]:
        """Human-readable uncovered units: a group reads 'any one of A / B / C'."""
        ids_set = set(ids)
        return [names.get(u[0], u[0]) if len(u) == 1 else "any one of " + " / ".join(names.get(c, c) for c in u)
                for u in self.units() if set(u) <= ids_set]

    def check(self, team: list[str]) -> list[str]:
        """Violations of R18/R20 for a proposed team; empty means acceptable."""
        v = []
        t = set(team)
        if len(t) != len(team):
            v.append("duplicate members")
        outside = sorted(t - set(self.pool))
        if outside:
            v.append(f"members outside the eligible, available candidate pool: {outside}")
        if t & self.excluded:
            v.append(f"members the user removed: {sorted(t & self.excluded)}")
        if self.pinned - t:
            v.append(f"retained members missing: {sorted(self.pinned - t)}")
        unc = self.uncovered(t & set(self.pool))
        if unc:
            v.append(f"uncovered competencies: {unc}")
        if not t & self.pi_eligible:
            v.append("no member eligible to serve as PI")
        if len(t) > self.max_size:
            v.append(f"team size {len(t)} exceeds the limit {self.max_size} ({self.size_basis})")
        if self.max_per_dept:
            counts: dict[str, int] = {}
            for f in t:
                counts[self.dept.get(f, "")] = counts.get(self.dept.get(f, ""), 0) + 1
            over = {d: n for d, n in counts.items() if n > self.max_per_dept}
            if over:
                v.append(f"department cap {self.max_per_dept} exceeded: {over}")
        return v

    def removable(self, team: list[str]) -> list[str]:
        """R19: members (other than user-retained ones) whose removal leaves the team acceptable."""
        return [f for f in sorted(team) if f not in self.pinned
                and not self.check([g for g in team if g != f])]

    def quality(self, team: list[str]) -> tuple:
        """Configured release ordering among acceptable teams: smaller, then higher score plus
        evidence, then canonical ids (R39)."""
        return (len(team), -sum(self.value(f) for f in team), tuple(sorted(team)))


def team_size_limit(stated_max: int | None, budget: float | None, s: TeamSettings) -> tuple[int, str]:
    limits = [(s.default_max_personnel, f"default limit {s.default_max_personnel}")]
    if stated_max:
        limits.append((int(stated_max), f"solicitation limit {int(stated_max)}"))
    if budget and s.cost_per_member > 0:
        n = max(1, int(budget // s.cost_per_member))
        limits.append((n, f"budget ceiling ${budget:,.0f} / ${s.cost_per_member:,.0f} per member"))
    return min(limits, key=lambda x: x[0])


def choose_leader(team: list[str], metrics: dict[str, dict], pi_eligible: set[str]) -> dict:
    """R21: exactly one leader. Primary signal: prior PI award history; then seniority, then h5,
    then citations, then canonical id. Reports which signal decided."""
    elig = sorted(f for f in team if f in pi_eligible)
    if not elig:
        return {"leader": None, "decided_by": "none", "reason": "no PI-eligible member"}
    if len(elig) == 1:
        m = metrics[elig[0]]
        return {"leader": elig[0], "decided_by": "only PI-eligible member",
                "reason": f"{m['name']} is the only member eligible to serve as PI",
                "signals": _signals(m)}
    keys = [("prior PI awards", lambda m: m["pi_awards"]),
            ("seniority", lambda m: STAGE_SENIORITY.get(m["career_stage"], 0)),
            ("h5 index", lambda m: m.get("h5_index") or 0),
            ("citation count", lambda m: m.get("citation_count") or 0)]
    cands = elig
    for name, key in keys:
        best = max(key(metrics[f]) for f in cands)
        top = [f for f in cands if key(metrics[f]) == best]
        if len(top) < len(cands) and len(top) == 1:
            m = metrics[top[0]]
            runner = max((f for f in cands if f != top[0]), key=lambda f: (key(metrics[f]), f))
            return {"leader": top[0], "decided_by": name,
                    "reason": f"{m['name']} leads on {name} ({key(m)} vs. {key(metrics[runner])} for "
                              f"{metrics[runner]['name']})" + ("" if name == "prior PI awards" else
                                                              "; prior PI award history was tied"),
                    "signals": _signals(m)}
        cands = top
    leader = sorted(cands)[0]
    return {"leader": leader, "decided_by": "canonical id tiebreak",
            "reason": f"{metrics[leader]['name']}: all signals tied; lowest canonical id chosen",
            "signals": _signals(metrics[leader])}


def _signals(m: dict) -> dict:
    return {k: m.get(k) for k in ("pi_awards", "career_stage", "h5_index", "citation_count",
                                  "metrics_refreshed_at")}


def assign_roles(team: list[str], leader: str | None, cover: dict[str, set[str]], scores: dict[str, int],
                 pi_eligible: set[str]) -> dict[str, str]:
    """Roles from coverage and the configured score: leader -> PI; PI-eligible members at or
    above the team's median score -> co-PI; everyone else -> senior personnel."""
    others = [f for f in team if f != leader]
    med = sorted(scores.get(f, 0) for f in others)[len(others) // 2] if others else 0
    roles = {}
    for f in sorted(team):
        if f == leader:
            roles[f] = "PI (team leader)"
        elif f in pi_eligible and scores.get(f, 0) >= med and cover.get(f):
            roles[f] = "co-PI"
        else:
            roles[f] = "senior personnel"
    return roles
