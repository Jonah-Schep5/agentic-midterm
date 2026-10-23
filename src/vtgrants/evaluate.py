"""Backtest (plan Phase 6).

For each historical NSF/NIH award whose PI resolved to a roster faculty member:
  * the award is held out of the PI's profile, and only evidence dated before the award's
    start date is used (no look-ahead);
  * faculty hired > 1 year after the award start are not in the candidate pool;
  * we rank the pool and record the true PI's rank.

Two query modes:
  abstract - the award's own title+abstract (optimistic upper bound: the text was written by
             the PI, so it shares their vocabulary);
  program  - the centroid of OTHER VT awards in the same program (NSF fundProgramName /
             NIH IC+activity), a proxy for the solicitation text. Closer to the real task.
"""
from __future__ import annotations

import hashlib
import sqlite3
from collections import defaultdict

import numpy as np

from .config import Settings
from .embed import load_vectors
from .genre import is_edu_item
from .match import get_index


def _split_of(award_id: str) -> str:
    return "tune" if int(hashlib.md5(award_id.encode()).hexdigest(), 16) % 2 == 0 else "test"


def backtest(con: sqlite3.Connection, s: Settings, ks: list[int], min_year: int = 2016, max_awards: int = 400,
             mode: str = "both", split: str | None = None, idx=None) -> dict:
    """split: None = all sampled awards; 'tune' / 'test' = deterministic halves (tune weights on
    'tune', report on 'test')."""
    idx = idx or get_index(con, s)
    models = idx.models
    vecs = {m: load_vectors(con, m, "award") for m in models}
    avec = vecs[models[0]]
    rows = [dict(r) for r in con.execute("""
        SELECT w.award_id, w.source, w.program, w.start_date, w.title, w.abstract, w.sub_agency, ap.faculty_id
        FROM award w JOIN award_person ap USING (award_id)
        WHERE ap.role='PI' AND ap.match_status IN ('auto','confirmed') AND w.start_date >= ?""", (f"{min_year}-01-01",))
            if r["award_id"] in avec and (split is None or _split_of(r["award_id"]) == split)]
    rows.sort(key=lambda r: hashlib.md5(r["award_id"].encode()).hexdigest())  # deterministic sample
    rows = rows[:max_awards]
    program_members = defaultdict(list)
    for r in con.execute("SELECT award_id, program FROM award WHERE program IS NOT NULL AND source IN ('nsf','nih')"):
        if r["award_id"] in avec:
            program_members[r["program"]].append(r["award_id"])
    hire = np.array([idx.faculty[f]["hire_date"] or "1900-01-01" for f in idx.fids], dtype="U10")

    modes = ["abstract", "program"] if mode == "both" else [mode]
    report = {"model": "+".join(models), "split": split or "all", "n_candidates_pool_median": None, "modes": {}}
    pools = []
    for m in modes:
        ranks, per_source = [], defaultdict(list)
        skipped = 0
        for r in rows:
            start = r["start_date"][:10]
            if m == "abstract":
                q = {mm: vecs[mm][r["award_id"]] for mm in models}
            else:
                others = [a for a in program_members.get(r["program"], []) if a != r["award_id"]]
                if len(others) < 2:
                    skipped += 1
                    continue
                q = {mm: np.mean([vecs[mm][a] for a in others], axis=0) for mm in models}
            edu = is_edu_item(r["title"] or "", r["abstract"], None, r["sub_agency"])
            sc = idx.score(q, int(start[:4]), as_of=start, exclude_items={r["award_id"]}, edu_query=edu)
            # pool: hired no later than a year after the award start, and with prior evidence
            hire_ok = hire <= f"{int(start[:4]) + 1}{start[4:]}"
            pool = sc.has_evidence & hire_ok
            ti = idx.frow[r["faculty_id"]]
            if not pool[ti]:
                skipped += 1
                continue
            pools.append(int(pool.sum()))
            better = int(((sc.total > sc.total[ti]) & pool).sum())
            ranks.append(better + 1)
            per_source[r["source"]].append(better + 1)
        ranks_a = np.array(ranks)

        def rec(rs, k):
            return round(float((np.array(rs) <= k).mean()), 3) if len(rs) else None
        report["modes"][m] = {
            "n": len(ranks), "skipped": skipped,
            **{f"recall@{k}": rec(ranks, k) for k in ks},
            "mrr": round(float((1 / ranks_a).mean()), 3) if len(ranks) else None,
            "median_rank": int(np.median(ranks_a)) if len(ranks) else None,
            "by_source": {src: {"n": len(v), **{f"recall@{k}": rec(v, k) for k in ks}} for src, v in per_source.items()},
        }
    if pools:
        med = int(np.median(pools))
        report["n_candidates_pool_median"] = med
        report["random_baseline"] = {f"recall@{k}": round(k / med, 3) for k in ks}
    return report
