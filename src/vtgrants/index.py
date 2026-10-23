"""Faculty evidence index: every embedded publication / funded award attached to the
faculty it belongs to, with a date, so profiles can be built for any as-of date.

score(faculty | grant) = 0.5 * cos(recency-weighted profile, grant)
                       + 0.5 * mean(top-3 item cosines, recency-damped)
Honors add at most +0.02 (minor feature by design).
"""
from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass

import numpy as np

from .embed import load_vectors
from .genre import is_edu_item

PUB_WINDOW_YEARS = 7       # plan: recent abstracts, last ~5-7 years
PUB_TAU, AWARD_TAU = 4.0, 5.0
AWARD_WEIGHT = 1.5         # funded-award abstracts count more than a single paper
SERVICE_WEIGHT = 0.3       # conference/workshop/travel/REU awards: community service, weak topic evidence
EDU_WEIGHT = 0.25          # education/training-genre evidence when the solicitation is research (see genre.py)
SERVICE_RE = re.compile(r"^(Conference|Workshop|Travel|Symposium)\b|\b(Conference|Workshop|Symposium|Summer School|"
                        r"Travel (Support|Grant)|REU Site|Research Experiences? for Undergraduates)\b", re.I)
TOPK_ITEMS = 3
PROFILE_ALPHA = 0.5        # weight of the profile cosine vs. the top-k item cosines
HONOR_BONUS, HONOR_CAP = 0.01, 0.02


@dataclass
class Scores:
    faculty_ids: list[str]
    total: np.ndarray
    profile: np.ndarray
    items: np.ndarray
    honors: np.ndarray
    has_evidence: np.ndarray


class FacultyIndex:
    def __init__(self, con: sqlite3.Connection, model: str):
        self.con = con
        self.model = model
        # tunable (see evaluate.sweep); defaults chosen on the program-mode backtest
        self.alpha = PROFILE_ALPHA
        self.topk = TOPK_ITEMS
        self.award_weight = AWARD_WEIGHT
        self.pub_tau = PUB_TAU
        self.faculty = {r["faculty_id"]: dict(r) for r in con.execute("SELECT * FROM faculty")}
        self.fids = list(self.faculty)
        self.frow = {f: i for i, f in enumerate(self.fids)}
        pubs = load_vectors(con, model, "pub")
        awards = load_vectors(con, model, "award")
        item_fac, item_ids, item_kind, item_year, item_date, vecs, edu = [], [], [], [], [], [], []
        for r in con.execute("""SELECT DISTINCT a.faculty_id, p.pub_id, p.year, p.title, p.abstract, p.venue FROM authorship a
                                JOIN publication p USING (pub_id) WHERE a.faculty_id IS NOT NULL"""):
            v = pubs.get(r["pub_id"])
            if v is not None and r["year"]:
                edu.append(is_edu_item(r["title"], r["abstract"], r["venue"]))
                item_fac.append(self.frow[r["faculty_id"]]); item_ids.append(r["pub_id"]); item_kind.append(0)
                item_year.append(r["year"]); item_date.append(f"{r['year']}-07-01"); vecs.append(v)
        for r in con.execute("""SELECT DISTINCT ap.faculty_id, w.award_id, w.start_date, w.title, w.abstract, w.sub_agency
                                FROM award_person ap
                                JOIN award w USING (award_id)
                                WHERE ap.faculty_id IS NOT NULL AND ap.match_status IN ('auto','confirmed')"""):
            v = awards.get(r["award_id"])
            if v is not None and r["start_date"]:
                edu.append(is_edu_item(r["title"] or "", r["abstract"], None, r["sub_agency"]))
                item_fac.append(self.frow[r["faculty_id"]]); item_ids.append(r["award_id"])
                item_kind.append(2 if SERVICE_RE.search(r["title"] or "") else 1)
                item_year.append(int(r["start_date"][:4])); item_date.append(r["start_date"][:10]); vecs.append(v)
        self.item_fac = np.array(item_fac, dtype=np.int64)
        self.item_ids = np.array(item_ids, dtype=object)
        self.item_kind = np.array(item_kind, dtype=np.int8)
        self.item_edu = np.array(edu, dtype=bool)
        self.item_year = np.array(item_year, dtype=np.int32)
        self.item_date = np.array(item_date, dtype="U10")
        dim = len(next(iter(pubs.values()))) if pubs else (len(next(iter(awards.values()))) if awards else 1)
        self.V = np.vstack(vecs).astype(np.float32) if vecs else np.zeros((0, dim), np.float32)
        self.honors = np.zeros(len(self.fids), np.float32)
        for r in con.execute("SELECT faculty_id, COUNT(*) n FROM honor GROUP BY 1"):
            if r["faculty_id"] in self.frow:
                self.honors[self.frow[r["faculty_id"]]] = min(HONOR_CAP, HONOR_BONUS * r["n"])

    def weights(self, ref_year: int, mask: np.ndarray, edu_query: bool = False) -> np.ndarray:
        age = np.clip(ref_year - self.item_year, 0, None).astype(np.float32)
        award_w = np.where(self.item_kind == 2, SERVICE_WEIGHT, self.award_weight) * np.exp(-age / AWARD_TAU)
        w = np.where(self.item_kind == 0, np.exp(-age / self.pub_tau), award_w)
        if not edu_query:
            w = np.where(self.item_edu, EDU_WEIGHT * w, w)
        recent = (self.item_kind > 0) | (age <= PUB_WINDOW_YEARS)
        # faculty with nothing in the window fall back to their older work (down-weighted by decay)
        fac_has_recent = np.zeros(len(self.fids), bool)
        fac_has_recent[self.item_fac[mask & recent]] = True
        keep = mask & (recent | ~fac_has_recent[self.item_fac])
        return np.where(keep, w, 0.0).astype(np.float32)

    @property
    def models(self) -> list[str]:
        return [self.model]

    def item_penalty(self, edu_query: bool) -> np.ndarray:
        """Multiplier on item cosines: service awards always, education items for research calls."""
        pen = np.where(self.item_kind == 2, 0.85, 1.0)
        if not edu_query:
            pen = pen * np.where(self.item_edu, 0.8, 1.0)
        return pen

    def score(self, q, ref_year: int, as_of: str | None = None,
              exclude_items: set[str] | None = None, edu_query: bool = False) -> Scores:
        """Score all faculty against query vector q (or {model: vector}) using only evidence
        dated before as_of."""
        if isinstance(q, dict):
            q = q[self.model]
        n = len(self.fids)
        mask = np.ones(len(self.item_ids), bool)
        if as_of:
            mask &= self.item_date < as_of
        if exclude_items:
            mask &= ~np.isin(self.item_ids, list(exclude_items))
        w = self.weights(ref_year, mask, edu_query)
        q = q / (np.linalg.norm(q) or 1.0)
        sims = self.V @ q if len(self.V) else np.zeros(0, np.float32)
        # profile cosine: (sum w_i v_i) . q / ||sum w_i v_i||
        P = np.zeros((n, self.V.shape[1]), np.float32)
        np.add.at(P, self.item_fac, self.V * w[:, None])
        norms = np.linalg.norm(P, axis=1)
        has = norms > 0
        prof = np.where(has, (P @ q) / np.where(has, norms, 1), 0.0)
        # item-level: mean of top-k damped sims per faculty
        # recency damping: a brand-new item keeps its full cosine, a 7-year-old paper ~81%
        eff = np.where(w > 0, sims * (0.75 + 0.25 * np.minimum(1.0, w)) * self.item_penalty(edu_query), -np.inf)
        items = np.zeros(n, np.float32)
        order = np.lexsort((-eff, self.item_fac))
        f_sorted, e_sorted = self.item_fac[order], eff[order]
        starts = np.searchsorted(f_sorted, np.arange(n))
        ends = np.searchsorted(f_sorted, np.arange(n), side="right")
        for i in np.nonzero(has)[0]:
            top = e_sorted[starts[i]:min(ends[i], starts[i] + self.topk)]
            top = top[np.isfinite(top)]
            items[i] = top.mean() if len(top) else 0.0
        total = np.where(has, self.alpha * prof + (1 - self.alpha) * items + self.honors, -1.0)
        return Scores(self.fids, total, prof, items, self.honors, has)

    def evidence(self, fid: str, q, k: int = 5, as_of: str | None = None,
                 edu_query: bool = False) -> list[tuple[str, float]]:
        if isinstance(q, dict):
            q = q[self.model]
        idx = np.nonzero(self.item_fac == self.frow[fid])[0]
        if as_of:
            idx = idx[self.item_date[idx] < as_of]
        if not len(idx):
            return []
        sims = self.V[idx] @ (q / (np.linalg.norm(q) or 1.0))
        sims = sims * self.item_penalty(edu_query)[idx]  # same penalties as score()
        top = idx[np.argsort(-sims)[:k]]
        return [(str(self.item_ids[j]), float(self.V[j] @ q / (np.linalg.norm(q) or 1.0))) for j in top]


class HybridIndex:
    """Weighted blend of several FacultyIndex channels (e.g. dense bge + lexical LSA).
    The first channel is primary: its similarities pick the evidence shown to users."""

    def __init__(self, parts: list[tuple[FacultyIndex, float]]):
        self.parts = parts
        p0 = parts[0][0]
        self.faculty, self.fids, self.frow = p0.faculty, p0.fids, p0.frow

    @property
    def models(self) -> list[str]:
        return [p.model for p, _ in self.parts]

    def score(self, qs: dict, ref_year: int, as_of: str | None = None,
              exclude_items: set[str] | None = None, edu_query: bool = False) -> Scores:
        subs = [(p.score(qs, ref_year, as_of, exclude_items, edu_query), w) for p, w in self.parts]
        has = subs[0][0].has_evidence
        wsum = sum(w for _, w in subs)
        total = sum(w * (sc.total - sc.honors) for sc, w in subs) / wsum + subs[0][0].honors
        return Scores(self.fids, np.where(has, total, -1.0), subs[0][0].profile, subs[0][0].items,
                      subs[0][0].honors, has)

    def evidence(self, fid: str, qs: dict, k: int = 5, as_of: str | None = None, edu_query: bool = False):
        return self.parts[0][0].evidence(fid, qs, k, as_of, edu_query)
