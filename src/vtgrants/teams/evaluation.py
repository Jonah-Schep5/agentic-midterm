"""Team-builder evaluation (R33, R42).

Held-out set: NSF/NIH awards from 2016 on whose PI and at least one co-PI resolved to roster
faculty. The funded team is the known answer. The award's title, program and abstract stand
in for the solicitation (optimistic: the PIs wrote that text), the award itself is removed
from the evidence, evidence is limited to records dated before the award start, and faculty
hired after the start are left out. Only the `test` half (md5 of the award id) is evaluated;
the `tune` half is the only one that may be used to adjust prompts or weights.

Negatives (the build should abstain): solicitations restricted to institution types VT is
not, and synthetic calls outside the College of Science's published work.

Arms on the same cases:
  - optimizer_only: CP-SAT draft, verifier, validator; no LLM deliberation (the R42 baseline);
  - full: the default pipeline with deliberation on;
  - single_agent_vote: one LLM drafter sampled k times at temperature 0.7 under the same call
    budget, majority vote on membership (needs an LLM; skipped and reported otherwise).
Also: run-to-run stability of `full` (pairwise Jaccard over 5 runs, leader agreement) and the
flip rate of each critique round.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import statistics
from collections import Counter
from dataclasses import replace
from pathlib import Path

from ..config import Settings
from ..db import connect
from ..embed import clean_award_abstract
from .constraints import Problem
from .drafting import llm_draft
from .graph import Graph
from .llm import LLM, BudgetExceeded, BuildBudget
from .pipeline import Orchestrator
from .settings import TeamSettings


def split_of(award_id: str) -> str:
    return "tune" if int(hashlib.md5(award_id.encode()).hexdigest(), 16) % 2 == 0 else "test"


class EvalStore:
    """In-memory solicitation store holding proxy records for held-out cases."""

    def __init__(self, records: list[dict]):
        self.recs = {r["number"]: r for r in records}

    def get(self, number, version=None):
        return self.recs.get(number)

    def generation(self):
        return "eval"


def held_out_cases(con, split: str = "test", min_year: int = 2016, limit: int = 20) -> list[dict]:
    rows = con.execute("""SELECT w.award_id, w.title, w.program, w.abstract, w.start_date, w.amount,
                                 GROUP_CONCAT(ap.faculty_id) fids, SUM(ap.role='PI') n_pi
                          FROM award w JOIN award_person ap USING (award_id)
                          WHERE ap.match_status IN ('auto','confirmed') AND ap.faculty_id IS NOT NULL
                            AND w.source IN ('nsf','nih') AND w.abstract IS NOT NULL AND w.start_date >= ?
                            AND w.title NOT LIKE 'Conference%' AND w.title NOT LIKE 'Collaborative Research: Conference%'
                          GROUP BY w.award_id HAVING COUNT(DISTINCT ap.faculty_id) >= 2 AND n_pi >= 1
                          ORDER BY w.award_id""", (f"{min_year}-01-01",)).fetchall()
    cases = []
    for r in rows:
        if split and split_of(r["award_id"]) != split:
            continue
        number = f"eval:{r['award_id']}"
        cases.append({"kind": "positive", "funded": sorted(set(r["fids"].split(","))), "record": {
            "number": number, "version": 1, "opportunity_id": f"eval-{r['award_id']}", "title": r["title"],
            "agency": r["award_id"].split(":")[0].upper(), "program": r["program"],
            "description": clean_award_abstract(r["abstract"]), "eligibility_text": None, "applicant_types": [],
            "close_date": None, "award_ceiling": None, "cost_sharing": False, "url": None,
            "as_of": r["start_date"][:10], "exclude_items": [r["award_id"]]}})
        if len(cases) >= limit:
            break
    return cases


NEGATIVE_TEXTS = [
    ("Naval Sonar Transducer Arrays", "Supports development of piezoelectric hydrophone transducer arrays and "
     "beamforming hardware for shipboard sonar, including sea trials of towed array prototypes."),
    ("Commercial Fisheries Stock Assessment in the Gulf of Alaska", "Supports stock assessment of walleye pollock "
     "and Pacific cod fisheries, including trawl survey design, observer programs and harvest control rules."),
    ("Highway Pavement Asphalt Binder Performance", "Supports research on asphalt binder rheology, pavement rutting "
     "and fatigue cracking, and full-scale accelerated pavement testing of highway mixtures."),
]


def negative_cases(store=None) -> list[dict]:
    cases = []
    for i, (t, d) in enumerate(NEGATIVE_TEXTS):
        cases.append({"kind": "negative", "funded": [], "record": {
            "number": f"eval:neg-{i}", "version": 1, "opportunity_id": f"eval-neg-{i}", "title": t, "agency": "SYN",
            "program": None, "description": d, "eligibility_text": None, "applicant_types": [], "close_date": None,
            "award_ceiling": None, "cost_sharing": False, "url": None}})
    if store is not None:  # real solicitations VT cannot apply to
        for r in store.search(q="Historically Black Colleges", include_closed=True, limit=2):
            cases.append({"kind": "negative", "funded": [], "record": {**r, "number": f"eval:{r['number']}",
                                                                       "close_date": None}})
    return cases


def jaccard(a, b) -> float:
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 1.0


def run_case(orch: Orchestrator, case: dict) -> dict:
    res = orch.build(case["record"]["number"])
    r = res["result"] or {}
    team = r.get("team_ids") or []
    rl = res.get("run_log") or {}
    pool = (rl.get("retrieval") or {}).get("pool", [])
    out = {"number": case["record"]["number"], "kind": case["kind"], "status": res["status"],
           "abstained": bool(r.get("abstained")), "team": team, "leader": (r.get("leader") or {}).get("leader"),
           "funded": case["funded"], "cost_usd": res.get("cost_usd") or 0.0, "rounds": rl.get("rounds", []),
           "llm_calls": (rl.get("budget") or {}).get("llm_calls", 0)}
    if case["funded"]:
        f = set(case["funded"])
        out.update(recall=len(f & set(team)) / len(f), jaccard=jaccard(team, f) if team else 0.0,
                   funded_in_pool=len(f & set(pool)) / len(f))
    return out


def single_agent_vote(orch: Orchestrator, case: dict, k: int = 5) -> dict:
    """Same retrieval/coverage as the pipeline, then one LLM drafter sampled k times (temperature
    0.7) under the same budget; members kept if they appear in more than half the samples."""
    base = orch.get(orch.build(case["record"]["number"])["build_id"])
    rl = base.get("run_log") or {}
    oi = rl.get("optimizer_input")
    if not oi:
        return {"number": case["record"]["number"], "abstained": True, "team": []}
    con = orch.con()
    g = Graph(con, orch.s.today, orch.ts)
    p = Problem(pool=oi["pool"], competencies=oi["competencies"], cover={f: set(v) for f, v in oi["cover"].items()},
                pi_eligible=set(oi["pi_eligible"]), max_size=oi["max_size"], score=oi["scores"],
                any_of=oi.get("any_of") or {}, evidence=oi.get("evidence") or {})
    from .coverage import CoverageEntry
    from .schemas import Competency
    matrix = {f: {c: CoverageEntry.model_validate(e) for c, e in row.items()}
              for f, row in rl["coverage"]["matrix"].items()}
    comps = [Competency.model_validate(c) for c in base["requirements"]["competencies"]]
    metrics = {f: g.metrics(f) for f in p.pool}
    budget = BuildBudget.from_settings(orch.ts)
    llm = LLM(orch.ts, budget, orch.backend, temperature=0.7)
    samples = []
    for _ in range(k):
        try:
            samples.append(llm_draft(llm, g, budget, comps, p, matrix, metrics, "").ids())
        except BudgetExceeded:
            break
        except Exception:
            continue
    votes = Counter(f for s in samples for f in s)
    team = sorted(f for f, n in votes.items() if n > len(samples) / 2)
    out = {"number": case["record"]["number"], "kind": case["kind"], "abstained": not team, "team": team,
           "funded": case["funded"], "samples": len(samples), "acceptable": not p.check(team) if team else False}
    if case["funded"]:
        f = set(case["funded"])
        out.update(recall=len(f & set(team)) / len(f), jaccard=jaccard(team, f) if team else 0.0)
    return out


def summarize(rows: list[dict]) -> dict:
    pos = [r for r in rows if r["kind"] == "positive"]
    neg = [r for r in rows if r["kind"] == "negative"]
    mean = lambda xs: round(statistics.fmean(xs), 4) if xs else None
    return {"n_positive": len(pos), "n_negative": len(neg),
            "answered_rate_positive": mean([not r["abstained"] for r in pos]),
            "abstain_rate_negative": mean([r["abstained"] for r in neg]),
            "recall_funded_mean": mean([r.get("recall", 0.0) for r in pos]),
            "jaccard_funded_mean": mean([r.get("jaccard", 0.0) for r in pos]),
            "funded_in_pool_mean": mean([r["funded_in_pool"] for r in pos if "funded_in_pool" in r]),
            "team_size_mean": mean([len(r["team"]) for r in pos if r["team"]]),
            "cost_usd_total": round(sum(r.get("cost_usd", 0.0) for r in rows), 6)}


def flip_rates(rows: list[dict]) -> dict:
    """Per critique round transition: drafts moving verifier pass->fail (right to wrong) vs fail->pass,
    and funded-team recall moving down vs up, tracked per draft source via the logged label map."""
    out = Counter()
    for r in rows:
        f = set(r.get("funded") or [])
        prev: dict[str, tuple[bool, float]] = {}
        for rnd in r.get("rounds", []):
            cur = {}
            for res in rnd["results"]:
                src = rnd["label_map"][res["label"]]
                cur[src] = (res["passed"], len(f & set(res["team"])) / len(f) if f else 0.0)
            for src, (ok, rec) in cur.items():
                if src in prev:
                    pok, prec = prev[src]
                    out["pass_to_fail"] += pok and not ok
                    out["fail_to_pass"] += (not pok) and ok
                    out["recall_down"] += rec < prec
                    out["recall_up"] += rec > prec
                    out["transitions"] += 1
            prev = cur
    return dict(out)


def stability(orch: Orchestrator, cases: list[dict], runs: int = 5) -> dict:
    per = []
    for c in cases:
        teams, leaders = [], []
        for _ in range(runs):
            r = orch.build(c["record"]["number"])["result"] or {}
            teams.append(r.get("team_ids") or [])
            leaders.append((r.get("leader") or {}).get("leader"))
        js = [jaccard(a, b) for a, b in itertools.combinations(teams, 2)]
        top = Counter(leaders).most_common(1)[0][1] if leaders else 0
        per.append({"number": c["record"]["number"], "min_pairwise_jaccard": min(js), "mean_pairwise_jaccard":
                    round(statistics.fmean(js), 4), "leader_agreement": top, "runs": runs,
                    "meets_R29": min(js) >= 0.8 and top >= 4})
    return {"cases": per, "all_meet_R29": all(p["meets_R29"] for p in per)}


def evaluate(s: Settings, ts: TeamSettings, n: int = 12, stability_cases: int = 3, runs: int = 5,
             backend=None, split: str = "test", out_dir: Path | None = None) -> dict:
    con = connect(s.db_path)
    from .solicitations import SolicitationStore
    real = SolicitationStore(s.data_dir / "solicitations")
    cases = held_out_cases(con, split, limit=n) + negative_cases(real)
    store = EvalStore([c["record"] for c in cases])
    arms = {"optimizer_only": replace(ts, deliberation="off"), "full": replace(ts, deliberation="on")}
    report: dict = {"split": split, "cases": len(cases), "arms": {}}
    rows_by_arm = {}
    for name, t in arms.items():
        orch = Orchestrator(s, t, backend, store)
        rows = [run_case(orch, c) for c in cases]
        rows_by_arm[name] = rows
        report["arms"][name] = summarize(rows) | {"llm_calls_total": sum(r["llm_calls"] for r in rows)}
    full = Orchestrator(s, arms["full"], backend, store)
    llm_on = LLM(ts, BuildBudget.from_settings(ts), backend).available
    report["llm_available"] = llm_on
    if llm_on:
        sa = [single_agent_vote(full, c) for c in cases if c["kind"] == "positive"]
        report["arms"]["single_agent_vote"] = {
            "recall_funded_mean": round(statistics.fmean([r.get("recall", 0) for r in sa]), 4) if sa else None,
            "jaccard_funded_mean": round(statistics.fmean([r.get("jaccard", 0) for r in sa]), 4) if sa else None,
            "acceptable_rate": round(statistics.fmean([r["acceptable"] for r in sa]), 4) if sa else None}
    else:
        report["arms"]["single_agent_vote"] = {"skipped": "no LLM configured"}
    report["flip_rates"] = flip_rates(rows_by_arm["full"])
    pos = [c for c in cases if c["kind"] == "positive"][:stability_cases]
    report["stability"] = stability(full, pos, runs)
    # R42 decision: deliberation must beat optimizer-alone by more than run-to-run noise
    diffs = [a.get("recall", 0) - b.get("recall", 0) for a, b in zip(rows_by_arm["full"], rows_by_arm["optimizer_only"])
             if a["kind"] == "positive"]
    gain = statistics.fmean(diffs) if diffs else 0.0
    noise = 1 - min((p["mean_pairwise_jaccard"] for p in report["stability"]["cases"]), default=1.0)
    se = statistics.stdev(diffs) / len(diffs) ** 0.5 if len(diffs) > 1 else 0.0
    threshold = max(noise, 2 * se)
    report["deliberation_decision"] = {
        "gain_recall": round(gain, 4), "noise_threshold": round(threshold, 4),
        "keep_deliberation": gain > threshold if llm_on else None,
        "basis": "LLM deliberation measured" if llm_on else
                 "not decided: no LLM configured, so the 'full' arm ran deterministic stand-ins only"}
    out_dir = out_dir or s.data_dir / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "team_eval.json").write_text(json.dumps({**report, "rows": rows_by_arm}, indent=1, default=str))
    if llm_on:
        (out_dir / "deliberation_decision.json").write_text(json.dumps(report["deliberation_decision"], indent=1))
    return report
