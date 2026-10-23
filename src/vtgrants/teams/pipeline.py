"""The orchestrator (service layer). It is the only component that calls other components:
retrieval does not call the graph, the graph does not call the optimizer, and agents reach
data only through named read-only tools routed through here (R10). It holds intermediate
state, enforces the per-build budget (R28), emits a progress event per stage (R16), and
archives every build with its sources, run log and dissent record (R13, R26, R32, R41).

Build lifecycle:
  start_build -> run_extraction -> (user confirms requirements) -> confirm -> run_selection
A revision from chat creates a child build with retained members pinned (R14).
"""
from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import time
import uuid
from datetime import datetime
from pathlib import Path

from ..config import Settings, get_settings
from ..db import connect
from .constraints import Problem, assign_roles, choose_leader, metric_score, team_size_limit
from .coverage import check_provenance, coverage_matrix, covered_sets
from .drafting import anonymize, draft_from_team, greedy_draft, llm_draft, narrative_context, render
from .extract import PROMPT_VERSION as EXTRACT_VERSION
from .extract import extract, finalize, solicitation_document
from .fulltext import FullText, cached as cached_full_text, full_text
from .graph import Graph
from .justify import llm_justification, template_justification, validate
from .llm import LLM, BudgetExceeded, BuildBudget, CallRecord
from .optimizer import optimize
from .plants import run_plants
from .retrieval import retrieve, rewrite_key, rewrite_query
from .review import (SupportCache, apply_confirmed, check_findings, critique, decide, evidence_review, merge_reviews,
                     prereview, verify_draft)
from .schemas import CoverageEntry, DissentEntry, Extraction, RequirementSet
from .settings import TeamSettings, get_team_settings
from .solicitations import SolicitationStore

log = logging.getLogger(__name__)
JSON_COLS = ("pinned", "excluded", "extraction", "requirements", "result", "run_log", "progress", "chat")


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


class Abstain(Exception):
    def __init__(self, reasons: list[str], **detail):
        super().__init__("; ".join(reasons))
        self.reasons = reasons
        self.detail = detail


class Orchestrator:
    def __init__(self, settings: Settings | None = None, team_settings: TeamSettings | None = None,
                 backend=None, store: SolicitationStore | None = None):
        self.s = settings or get_settings()
        self.ts = team_settings or get_team_settings()
        self.backend = backend
        self.store = store or SolicitationStore(self.s.data_dir / "solicitations")

    # ------------------------------------------------------------------ persistence helpers
    def con(self) -> sqlite3.Connection:
        return connect(self.s.db_path)

    def row(self, con: sqlite3.Connection, build_id: str) -> dict:
        r = con.execute("SELECT * FROM team_build WHERE build_id=?", (build_id,)).fetchone()
        if not r:
            raise KeyError(f"build {build_id} not found")
        d = dict(r)
        for c in JSON_COLS:
            d[c] = json.loads(d[c]) if d[c] else None
        return d

    def _save(self, con, build_id: str, **fields) -> None:
        fields["updated_at"] = _now()
        vals = [json.dumps(v, default=str) if k in JSON_COLS else v for k, v in fields.items()]
        con.execute(f"UPDATE team_build SET {', '.join(f'{k}=?' for k in fields)} WHERE build_id=?", (*vals, build_id))
        con.commit()

    def _event(self, con, build_id: str, stage: str, status: str, detail: str = "") -> None:
        prog = json.loads(con.execute("SELECT progress FROM team_build WHERE build_id=?", (build_id,)).fetchone()[0]
                          or "[]")
        prog.append({"stage": stage, "status": status, "detail": detail, "at": _now()})
        self._save(con, build_id, progress=prog)

    def fail_interrupted(self) -> list[str]:
        """Builds run in the service's own thread pool, so any build still extracting or running
        when the service starts was cut off by a restart: mark it failed instead of leaving it
        (and any UI polling it) waiting forever. Call only at service startup."""
        con = self.con()
        ids = [r[0] for r in con.execute("SELECT build_id FROM team_build WHERE status IN ('extracting','running')")]
        for bid in ids:
            self._event(con, bid, "archive", "failed", "interrupted by a service restart; start the build again")
            self._save(con, bid, status="failed", needs_review=1,
                       result={"abstained": True, "reasons": ["interrupted by a service restart; start the build again"]})
        return ids

    def _carry_coverage(self, con, graph: Graph, b: dict, pinned: set[str], matrix: dict) -> int:
        """R14: a revision holds the retained members fixed, and their verified evidence with them.
        Retrieval and the judge are re-run and may not surface the same record again, so any entry
        the parent build verified for a retained member, and that this run did not, is carried over
        once its provenance still checks out against the graph."""
        if not b.get("parent_build_id") or not pinned:
            return 0
        parent = self.row(con, b["parent_build_id"])
        old = ((parent.get("run_log") or {}).get("coverage") or {}).get("matrix") or {}
        n = 0
        for f in pinned & set(matrix):
            for cid, d in (old.get(f) or {}).items():
                e = CoverageEntry(**d)
                cur = matrix[f].get(cid)
                if not e.covered or cur is None or cur.covered:
                    continue
                if check_provenance(graph, f, e.record_id, e.span) is None:
                    matrix[f][cid] = e.model_copy(update={"check": f"verified in build {parent['build_id']}; "
                                                                   "provenance re-checked"})
                    n += 1
        return n

    def deliberation_enabled(self) -> bool:
        """R42: deliberation stays on the default path only while evaluation shows it helps."""
        mode = self.ts.deliberation
        if mode in ("on", "off"):
            return mode == "on"
        p = self.s.data_dir / "eval" / "deliberation_decision.json"
        if p.exists():
            return bool(json.loads(p.read_text()).get("keep_deliberation", True))
        return True

    @staticmethod
    def _budget(ts: TeamSettings, saved: dict | None) -> BuildBudget:
        b = BuildBudget.from_settings(ts)
        if saved:
            b.llm_calls, b.retrieval_calls, b.cost_usd = saved["llm_calls"], saved["retrieval_calls"], saved["cost_usd"]
            b.calls = [CallRecord(**c) for c in saved.get("calls", [])]
        return b

    # ------------------------------------------------------------------ lifecycle
    def start_build(self, number: str, version: int | None = None, user_prompt: str = "",
                    pinned: list[str] | None = None, excluded: list[str] | None = None,
                    parent: str | None = None, fresh_extraction: bool = False) -> str:
        rec = self.store.get(number, version)
        if rec is None:
            raise KeyError(f"solicitation {number} v{version} not in the store")
        bid = uuid.uuid4().hex[:12]
        con = self.con()
        con.execute("INSERT INTO team_build (build_id, parent_build_id, opp_number, opp_version, opp_title, status, "
                    "user_prompt, pinned, excluded, progress, chat, run_log, created_at, updated_at) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (bid, parent, rec["number"], rec["version"], rec["title"], "extracting", user_prompt,
                     json.dumps(sorted(pinned or [])), json.dumps(sorted(excluded or [])), "[]", "[]",
                     json.dumps({"fresh_extraction": True} if fresh_extraction else {}), _now(), _now()))
        con.commit()
        return bid

    def _with_full_text(self, con, rec: dict, fetch: bool = True) -> tuple[dict, FullText]:
        """The record plus the full announcement's scope and eligibility sections (fetched once per
        solicitation version and cached; `fetch=False` reads only the cache)."""
        ft = (full_text(con, self.s, self.ts, rec) if fetch
              else cached_full_text(con, rec["number"], rec["version"])) or FullText()
        return {**rec, "full_text": ft.text, "full_text_source": ft.source, "full_text_url": ft.url}, ft

    def _extraction_key(self, doc: str) -> str:
        """What an extraction depends on besides the solicitation version: the prompt, both models and
        the document text (the synopsis plus any full announcement that was read)."""
        digest = hashlib.sha256(doc.encode("utf-8")).hexdigest()[:12]
        return f"{EXTRACT_VERSION}|{self.ts.model_a.model}|{self.ts.model_b.model}|{digest}"

    def _reusable_extraction(self, con, b: dict, doc: str | None = None) -> tuple[str, dict] | None:
        """The latest clean extraction of this exact solicitation version by the same prompt and
        models. Reusing it keeps repeated builds of one grant on one requirement set (two fresh
        extractions word and split competencies differently, which changes the team); an amended
        solicitation, a new prompt or other models extract afresh."""
        if doc is None:
            rec, _ = self._with_full_text(con, self.store.get(b["opp_number"], b["opp_version"]), fetch=False)
            doc = solicitation_document(rec)
        key = self._extraction_key(doc)
        for r in con.execute("SELECT build_id, extraction, run_log FROM team_build WHERE opp_number=? AND "
                             "opp_version=? AND build_id<>? AND extraction IS NOT NULL ORDER BY created_at DESC, rowid DESC",
                             (b["opp_number"], b["opp_version"], b["build_id"])):
            rl = json.loads(r["run_log"] or "{}")
            if rl.get("extraction_key") == key and not rl.get("extraction_degraded") and not rl.get("extraction_reused_from"):
                return r["build_id"], json.loads(r["extraction"])
        return None

    def _reusable_rewrite(self, con, b: dict, key: str) -> tuple[str, str] | None:
        """The latest rewritten query of this solicitation version with the same rewrite key (prompt,
        model, solicitation text and staffed competencies). A fresh rewrite words the query differently,
        which changes the candidate pool and evidence records and so the team."""
        for r in con.execute("SELECT build_id, run_log FROM team_build WHERE opp_number=? AND opp_version=? AND "
                             "build_id<>? AND run_log IS NOT NULL ORDER BY created_at DESC, rowid DESC",
                             (b["opp_number"], b["opp_version"], b["build_id"])):
            rl = json.loads(r["run_log"] or "{}")
            if rl.get("rewrite_key") == key and rl.get("rewritten_query"):
                return r["build_id"], rl["rewritten_query"]
        return None

    def run_extraction(self, build_id: str) -> Extraction:
        con = self.con()
        b = self.row(con, build_id)
        rec = self.store.get(b["opp_number"], b["opp_version"])
        budget = self._budget(self.ts, None)
        llm = LLM(self.ts, budget, self.backend)
        t0 = time.monotonic()
        self._event(con, build_id, "extract", "started")
        rec, ft = self._with_full_text(con, rec)
        if ft.text:
            self._event(con, build_id, "full text", "done",
                        f"read the full announcement: {ft.source}, {len(ft.text):,} characters of scope and eligibility"
                        + (f" ({ft.note})" if ft.note else ""))
        else:
            self._event(con, build_id, "full text", "skipped",
                        f"extracting from the grants.gov synopsis only: {ft.note or 'no full announcement found'}")
        doc = solicitation_document(rec)
        key = self._extraction_key(doc)
        reuse = None if (b["run_log"] or {}).get("fresh_extraction") else self._reusable_extraction(con, b, doc)
        if reuse:
            src, data = reuse
            ex = Extraction.model_validate(data)
            self._event(con, build_id, "extract", "done",
                        f"{len(ex.merged.competencies)} competencies, {len(ex.disagreements)} disagreements; reused from "
                        f"build {src} (same solicitation version, extraction prompt and models)")
            self._save(con, build_id, extraction=ex.model_dump(), status="awaiting_confirmation",
                       elapsed_s=round(time.monotonic() - t0, 2), cost_usd=0.0,
                       run_log={"budget": budget.summary(), "degraded": [], "extraction_degraded": [],
                                "extractors": [ex.extractor_a, ex.extractor_b], "extraction_key": key,
                                "extraction_reused_from": src, "full_text": ft.as_dict()})
            self._event(con, build_id, "confirm", "waiting", "confirm or correct the extracted requirements")
            return ex
        degraded = []
        try:
            ex, degraded = extract(rec, llm, str(self.s.db_path))
        except BudgetExceeded:
            raise
        except Exception as e:  # R31: name the failed component, fall back, keep going
            log.warning("LLM extraction failed: %s", e)
            ex, more = extract(rec, LLM.disabled(self.ts, budget, "extractor failed"), str(self.s.db_path))
            degraded = [f"LLM extraction failed ({type(e).__name__}: {e}); rules extractor used"] + more
        self._event(con, build_id, "extract", "done",
                    f"{len(ex.merged.competencies)} competencies, {len(ex.disagreements)} disagreements")
        self._save(con, build_id, extraction=ex.model_dump(), status="awaiting_confirmation",
                   elapsed_s=round(time.monotonic() - t0, 2), cost_usd=budget.cost_usd,
                   run_log={"budget": budget.summary(), "degraded": degraded, "extraction_degraded": degraded,
                            "extractors": [ex.extractor_a, ex.extractor_b], "extraction_key": key, "full_text": ft.as_dict()})
        self._event(con, build_id, "confirm", "waiting", "confirm or correct the extracted requirements")
        return ex

    def confirm(self, build_id: str, requirements: dict | None = None, run: bool = True) -> dict | None:
        con = self.con()
        b = self.row(con, build_id)
        ex = Extraction.model_validate(b["extraction"])
        rs = RequirementSet.model_validate(requirements) if requirements else ex.merged
        rs = finalize(rs, ex.document, b["opp_title"] or "")
        self._save(con, build_id, requirements=rs.model_dump(), status="running")
        self._event(con, build_id, "confirm", "done", "requirements confirmed by the user")
        return self.run_selection(build_id) if run else None

    # ------------------------------------------------------------------ the selection path
    def run_selection(self, build_id: str) -> dict:
        con = self.con()
        b = self.row(con, build_id)
        rec = self.store.get(b["opp_number"], b["opp_version"])
        rs = RequirementSet.model_validate(b["requirements"])
        runlog = b["run_log"] or {}
        budget = self._budget(self.ts, runlog.get("budget"))
        llm = LLM(self.ts, budget, self.backend)
        degraded: list[str] = list(runlog.get("degraded", []))
        if not llm.available and not any("LLM" in d for d in degraded):
            degraded.append("LLM path unavailable (" + "; ".join(llm.problems) + "): deterministic stand-ins used")
        deliberate = self.deliberation_enabled()
        runlog["deliberation"] = deliberate
        pinned, excluded = set(b["pinned"] or []), set(b["excluded"] or [])
        t0 = time.monotonic() - (b["elapsed_s"] or 0)
        graph = Graph(con, self.s.today, self.ts)
        partial: dict = {"stages_completed": []}
        names = {c.id: c.name for c in rs.competencies}
        # process requirements (pilot data, innovation...) are not expertise: nothing below staffs them
        staffed = rs.staffed()
        rs_staffed = rs.model_copy(update={"competencies": staffed})
        process = [c.name for c in rs.competencies if c.id not in {x.id for x in staffed}]
        runlog["process_requirements"] = process
        ev = lambda stage, status, detail="": self._event(con, build_id, stage, status, detail)

        def finish(status: str, result: dict) -> dict:
            result.update(elapsed_s=round(time.monotonic() - t0, 2), cost_usd=round(budget.cost_usd, 6),
                          degraded=sorted(set(degraded)), deliberation=deliberate)
            dissent = result.get("dissent", [])
            runlog.update(budget=budget.summary(), degraded=sorted(set(degraded)),
                          prompt_versions=sorted({c.prompt_version for c in budget.calls}),
                          final_team=result.get("team_ids"))
            self._save(con, build_id, status=status, result=result, run_log=runlog,
                       elapsed_s=result["elapsed_s"], cost_usd=result["cost_usd"],
                       needs_review=int(bool(dissent) or status != "complete"))
            ev("archive", "done", f"build {status} in {result['elapsed_s']}s, ${result['cost_usd']:.4f}")
            return result

        dissent: list[DissentEntry] = []
        for d in (b["extraction"] or {}).get("disagreements", []):
            dissent.append(DissentEntry(kind="extractor_disagreement",
                                        detail=f"{d['field']}: A={d.get('a')!r} B={d.get('b')!r} ({d.get('note')})"))
        try:
            # ---- retrieval
            ev("retrieve", "started")
            rewrite, rw_key, rw_from = None, None, None
            if llm.available:
                try:
                    rw_key = rewrite_key(llm, rec, rs_staffed)
                    reuse = self._reusable_rewrite(con, b, rw_key)
                    if reuse:
                        rw_from, rewrite = reuse
                    else:
                        rewrite = rewrite_query(llm, rec, rs_staffed)
                except BudgetExceeded:
                    raise
                except Exception as e:
                    degraded.append(f"query rewriter failed ({type(e).__name__}); field-derived queries only")
            # as_of / exclude_items are set only on held-out evaluation records (no leakage of the answer)
            r = retrieve(con, self.s, self.ts, graph, rec, rs_staffed, budget, rewrite, as_of=rec.get("as_of"),
                         exclude_items=set(rec.get("exclude_items") or []) or None, user_excluded=excluded,
                         force_include=pinned)
            degraded += r.degraded
            runlog.update(retrieval=r.log(), rewritten_query=rewrite, rewrite_key=rw_key, rewrite_reused_from=rw_from)
            partial.update(pool=r.pool, opp_flags=r.opp_flags)
            ev("retrieve", "done", f"{len(r.pool)} candidates from {len(r.queries)} queries"
                                   + (f"; rewrite: {rewrite!r}" if rewrite else "")
                                   + (f" (reused from build {rw_from})" if rw_from else ""))
            partial["stages_completed"].append("retrieve")
            if r.opp_level_exclusion:
                raise Abstain([f"the solicitation excludes this applicant: {r.opp_level_exclusion}"])
            if not r.pool:
                raise Abstain(["retrieval found no eligible, available candidates with evidence"], weak_evidence=True)
            lost = sorted(pinned - set(r.pool))
            if lost:
                raise Abstain([f"retained members cannot be placed (excluded or unavailable): {lost}"])

            # ---- graph expansion
            ev("graph", "started")
            metrics = {f: graph.metrics(f) for f in r.pool}
            narrative = narrative_context(graph, r.pool)
            ev("graph", "done", "metrics, award history and co-authorship ties loaded")
            partial["stages_completed"].append("graph")

            # ---- coverage matrix
            ev("coverage", "started", f"{len(r.pool)} candidates x {len(staffed)} research competencies"
                                      + (f" ({len(process)} process requirements not staffed)" if process else ""))
            judge_failures: list[str] = []
            try:
                matrix, judge, hits = coverage_matrix(con, graph, llm, rec, staffed, r.pool, r.evidence,
                                                      failures=judge_failures)
                if judge_failures:
                    degraded.append(f"coverage judge failed for {len(judge_failures)} of {len(r.pool)} candidates; "
                                    f"rules judge used for those only (first: {judge_failures[0]})")
            except BudgetExceeded:
                raise
            except Exception as e:
                if not llm.available:
                    raise
                degraded.append(f"coverage judge failed ({type(e).__name__}: {e}); rules judge used")
                matrix, judge, hits = coverage_matrix(con, graph, LLM.disabled(self.ts, budget, "judge failed"),
                                                      rec, staffed, r.pool, r.evidence)
            carried = self._carry_coverage(con, graph, b, pinned, matrix)
            if carried:
                ev("coverage", "done", f"{carried} verified entries of retained members carried over from "
                                       f"build {b['parent_build_id']}")
            support_cache = SupportCache(con, llm if deliberate else None)
            pre = prereview(matrix, graph, support_cache, names) if llm.available and deliberate else []
            if pre:
                ev("coverage", "done", f"{len(pre)} entries withdrawn: their spans were rejected by the support "
                                       "judge in an earlier build")
            runlog["prereview"] = pre
            runlog["coverage"] = {"judge": judge, "cache_hits": hits, "carried_over": carried,
                                  "matrix": {f: {c: e.model_dump() for c, e in row.items()} for f, row in matrix.items()}}
            n_cov = sum(e.covered for row in matrix.values() for e in row.values())
            label = judge if not judge_failures else (f"{judge} for {len(r.pool) - len(judge_failures)} of {len(r.pool)} "
                                                      f"candidates, rules judge for {len(judge_failures)}")
            ev("coverage", "done", f"judge {label}: {n_cov} verified entries ({hits} cached)")
            partial["stages_completed"].append("coverage")

            # ---- constraint problem
            size, basis = team_size_limit(rs.max_personnel.value, rs.budget_ceiling.value, self.ts)
            scores = {f: int(round(1000 * metric_score(metrics[f], self.ts))) for f in r.pool}
            staffed_ids = {c.id for c in staffed}
            evidence_of = lambda: {f: self.ts.evidence_weight * sum(e.level for c, e in matrix.get(f, {}).items()
                                                                    if e.covered and c in staffed_ids) for f in r.pool}
            evidence = evidence_of()
            p = Problem(pool=r.pool, competencies=[c.id for c in staffed], cover=covered_sets(matrix),
                        pi_eligible=r.pi_eligible, max_size=size, score=scores,
                        dept={f: metrics[f]["department"] or "" for f in r.pool},
                        max_per_dept=self.ts.max_per_department, pinned=pinned, excluded=excluded, size_basis=basis,
                        any_of={c.id: c.group for c in staffed if c.group}, evidence=evidence)
            runlog["optimizer_input"] = {"pool": p.pool, "competencies": p.competencies,
                                         "cover": {f: sorted(v) for f, v in p.cover.items()},
                                         "pi_eligible": sorted(p.pi_eligible), "max_size": size, "size_basis": basis,
                                         "scores": scores, "weights": self.ts.weights, "pinned": sorted(pinned),
                                         "excluded": sorted(excluded), "any_of": p.any_of,
                                         "evidence": evidence, "evidence_weight": self.ts.evidence_weight}
            unc = p.uncovered()
            if unc or not p.pi_eligible:
                reasons = []
                if unc:
                    reasons.append("no candidate has verified evidence for: " + "; ".join(p.describe(unc, names)))
                    # a competency only one extractor found is the likeliest to be over-specific; say so, since
                    # dropping it at confirmation (a new build reuses this extraction) is the usual remedy
                    single = [c.name for c in rs.competencies if c.id in set(unc) and c.disputed]
                    if single:
                        reasons.append("only one extractor found " + "; ".join(single) + ": if the solicitation does "
                                       "not need it on its own, start a new build and delete it at confirmation")
                if not p.pi_eligible:
                    reasons.append("no candidate in the pool is eligible to serve as PI"
                                   + (f" ({rs.pi_eligibility.value})" if rs.pi_eligibility.value else ""))
                raise Abstain(reasons, uncovered=p.describe(unc, names), no_eligible_pi=not p.pi_eligible,
                              weak_evidence=n_cov == 0)

            # ---- independent drafts + bounded deliberation
            drafts: dict = {}
            feedback: list[str] = []
            tool_log: list = []
            rounds: list = []
            runlog["optimizer"] = []
            winner = None
            for rnd in range(1, self.ts.max_rounds + 1):
                ev("draft", "started", f"round {rnd}")
                opt = optimize(p)
                runlog["optimizer"].append({k: v for k, v in opt.items()})
                drafts = {}
                if opt["feasible"]:
                    drafts["optimizer"] = draft_from_team(opt["team"], matrix)
                if llm.available and deliberate:
                    try:
                        drafts["llm_drafter"] = llm_draft(llm, graph, budget, staffed, p, matrix, metrics,
                                                          narrative, feedback or None, tool_log)
                    except BudgetExceeded:
                        raise
                    except Exception as e:
                        degraded.append(f"LLM team builder failed in round {rnd} ({type(e).__name__}: {e})")
                elif deliberate:
                    g = greedy_draft(p)
                    if g:
                        drafts["greedy"] = g
                    if "second drafter is the deterministic greedy fallback (no LLM)" not in degraded:
                        degraded.append("second drafter is the deterministic greedy fallback (no LLM)")
                if not drafts:
                    raise Abstain([f"no feasible team: {opt.get('reason')}"], uncovered=p.describe(opt.get("uncovered", []), names))
                ev("draft", "done", f"round {rnd}: {len(drafts)} independent drafts")
                labeled, mapping = anonymize(drafts, build_id, rnd)
                crit = None
                if llm.available and deliberate:
                    ev("critique", "started", f"round {rnd} (fresh context)")
                    try:
                        crit = check_findings(critique(llm, graph, rs_staffed, labeled, metrics), labeled, p, graph, llm,
                                              names, support_cache)
                        n_conf = sum(bool(f.confirmed) for d in crit.drafts for f in d.findings)
                        # every cited span is judged too (cached verdicts), so which evidence is withdrawn
                        # does not depend on which spans the critic happened to flag this run
                        try:
                            crit = merge_reviews(crit, evidence_review(labeled, graph, llm, names, support_cache,
                                                                       reason="evidence review by code and support judge"))
                        except BudgetExceeded:
                            raise
                        except Exception as e:
                            degraded.append(f"evidence review failed in round {rnd} ({type(e).__name__}: {e}); "
                                            "only the critic's findings were checked")
                        n_rev = sum(bool(f.confirmed) for d in crit.drafts for f in d.findings) - n_conf
                        ev("critique", "done", f"{sum(len(d.findings) for d in crit.drafts)} findings, {n_conf} confirmed by code"
                                               + (f", {n_rev} more spans rejected by the evidence review" if n_rev else ""))
                    except BudgetExceeded:
                        raise
                    except Exception as e:
                        ev("critique", "failed", str(e)[:200])
                        try:  # never let a draft pass unreviewed: fall back to the code-confirmable review
                            crit = evidence_review(labeled, graph, llm, names, support_cache)
                            n_conf = sum(len(d.findings) for d in crit.drafts)
                            degraded.append(f"critic failed in round {rnd} ({type(e).__name__}: {e}); every cited "
                                            "span re-checked by code and the support judge instead")
                            ev("critique", "done", f"fallback evidence review: {n_conf} spans rejected")
                        except BudgetExceeded:
                            raise
                        except Exception as e2:
                            degraded.append(f"critic failed in round {rnd} ({type(e).__name__}: {e}) and the fallback "
                                            f"evidence review failed ({type(e2).__name__}); drafts verified by code only")
                elif deliberate and "critic unavailable (no LLM): drafts verified by code only" not in degraded:
                    degraded.append("critic unavailable (no LLM): drafts verified by code only")
                changes = apply_confirmed(crit, mapping, matrix, labeled) if crit else []
                if changes:
                    p.cover, p.evidence = covered_sets(matrix), evidence_of()
                ev("verify", "started", f"round {rnd}")
                fb = {dc.label: dc.findings for dc in crit.drafts} if crit else {}
                results = [verify_draft(lab, labeled[lab], p, graph, fb.get(lab, [])) for lab in sorted(labeled)]
                win = decide(results, p)
                held = ""
                if win and changes and rnd < self.ts.max_rounds:
                    # the critique withdrew evidence, so a draft may pass only because the optimizer's
                    # pick lost a match; if the optimum on the reviewed matrix beats the passing draft,
                    # it gets a reviewed round instead of losing by default (keeps the result stable
                    # across runs instead of following whichever draft the LLM happened to write)
                    best = optimize(p)
                    if best["feasible"] and p.quality(best["team"]) < p.quality(win["team"]):
                        held = (f"; {win['label']} passes but the optimum on the reviewed evidence scores higher, "
                                "so it is reviewed next round")
                        win = None
                rounds.append({"round": rnd, "label_map": mapping, "drafts": labeled, "results": results,
                               "critique": crit.model_dump() if crit else None, "matrix_changes": changes,
                               "held_for_review": bool(held)})
                ev("verify", "done", f"round {rnd}: " + (f"{win['label']} passes" if win else
                                                          ("no accepted draft" + held if held else "no draft passes")))
                if win:
                    winner = (win, mapping[win["label"]], labeled, crit)
                    break
                if p.uncovered():
                    raise Abstain(["after critique, no candidate keeps verified evidence for: "
                                   + "; ".join(p.describe(p.uncovered(), names))], uncovered=p.describe(p.uncovered(), names))
                feedback = sorted({reason for res in results for reason in res["reasons"]})
            runlog.update(rounds=rounds, tool_calls=tool_log)
            if not winner:
                raise Abstain([f"no draft passed verification within {self.ts.max_rounds} rounds"],
                              last_reasons=rounds[-1]["results"] if rounds else [])
            win, source, labeled, crit = winner
            team = win["team"]
            partial["stages_completed"].append("verify")

            # ---- leader, roles, dissent
            leader = choose_leader(team, metrics, p.pi_eligible)
            roles = assign_roles(team, leader["leader"], p.cover, scores, p.pi_eligible)
            if crit:
                for dc in crit.drafts:
                    if dc.status == "abstain":
                        dissent.append(DissentEntry(kind="critic_abstention", detail=f"{dc.label}: {dc.abstain_reason}"))
                    for f in dc.findings:
                        if f.confirmed is None:
                            dissent.append(DissentEntry(kind="unresolved_finding", detail=f"{f.type}: {f.reason} ({f.check})",
                                                        record_ids=[x for x in [f.record_id] if x],
                                                        members=[x for x in [f.member] if x], confidence=f.confidence))
            all_members = [set(m["faculty_id"] for m in d["members"]) for d in labeled.values()]
            if len(all_members) > 1:
                union, inter = set().union(*all_members), set.intersection(*all_members)
                for f in sorted(union - inter):
                    dissent.append(DissentEntry(kind="draft_difference", members=[f],
                                                detail=f"{metrics[f]['name']} is in some drafts but not all"))
            if "llm_drafter" in drafts and drafts["llm_drafter"].leader and drafts["llm_drafter"].leader != leader["leader"] \
                    and set(drafts["llm_drafter"].ids()) == set(team):
                dissent.append(DissentEntry(kind="leader_disagreement", members=[drafts["llm_drafter"].leader],
                                            detail="the LLM drafter proposed a different leader than the code rule"))

            # ---- writer + provenance validator
            ev("write", "started")
            just, writer_family = None, None
            if llm.available:
                try:
                    just = llm_justification(llm, team, matrix, staffed, metrics, roles, leader["reason"])
                    writer_family = llm.spec("writer").family
                except BudgetExceeded:
                    raise
                except Exception as e:
                    degraded.append(f"LLM writer failed ({type(e).__name__}); template justification used")
            ev("write", "done")
            ev("validate", "started")
            judge_llm = llm
            try:
                failures, checks = (validate(just, team, graph, metrics, llm, writer_family) if just else (["no LLM text"], []))
            except BudgetExceeded:
                raise
            except Exception as e:
                # the support judge is down: LLM-written text is never released unjudged, so fall back to
                # the template (verbatim spans only), checked by code
                judge_llm = None
                degraded.append(f"support judge failed during validation ({type(e).__name__}: {str(e)[:200]}); "
                                "template justification used, claims checked by code only")
                failures, checks = ["support judge unavailable"], []
            writer_used = just is not None and not failures
            if failures and just is not None and judge_llm is not None:
                dissent.append(DissentEntry(kind="unsupported_claim",
                                            detail="LLM-written justification blocked: " + "; ".join(failures[:3])))
            if failures:
                just = template_justification(team, matrix, staffed, metrics)
                try:
                    failures, checks = validate(just, team, graph, metrics, judge_llm, None, drop_unsupported=True)
                except BudgetExceeded:
                    raise
                except Exception as e:
                    degraded.append(f"support judge failed during validation ({type(e).__name__}: {str(e)[:200]}); "
                                    "template claims checked by code only")
                    failures, checks = validate(just, team, graph, metrics, None, None, drop_unsupported=True)
                dropped = {chk["i"] for chk in checks if chk.get("dropped")}
                for chk in checks:
                    if chk.get("dropped"):
                        dissent.append(DissentEntry(kind="unsupported_claim", members=[chk["member"]],
                                                    record_ids=[chk["record_id"]],
                                                    detail="template claim dropped, support judge: "
                                                           + chk["support"]["reason"]))
                if dropped and not failures:
                    just = just.model_copy(update={"claims": [c for i, c in enumerate(just.claims) if i not in dropped]})
            runlog["validation"] = checks
            if failures:
                ev("validate", "failed", "; ".join(failures[:3]))
                raise Abstain(["provenance validation blocked the output: " + "; ".join(failures[:5])])
            ev("validate", "done", f"{len(just.claims)} claims verified")

            # ---- canary (sampled planted-error run on this build)
            canary = None
            if int(hashlib.sha1(build_id.encode()).hexdigest(), 16) % 10_000 < self.ts.canary_rate * 10_000:
                canary = run_plants(p, graph, team, just, metrics, lambda t: render(draft_from_team(t, matrix)))
                runlog["canary"] = canary
                if not all(c["blocked"] for c in canary):
                    leaked = [c["plant"] for c in canary if not c["blocked"]]
                    ev("validate", "failed", f"canary plants reached the output: {leaked}")
                    return finish("failed", {"abstained": True, "reasons": [f"release blocked: canary plants {leaked} "
                                                                           "were not caught by the validator"],
                                             "dissent": [d.model_dump() for d in dissent]})

            # which stages had a model's judgment in them; none means a keyword-match shortlist
            model_stages = [name for name, used in [
                ("extraction", (b["extraction"] or {}).get("extractor_a", "rules") != "rules"),
                ("coverage judgment", any(e.judge and not e.judge.startswith("rules")
                                          for row in matrix.values() for e in row.values())),
                ("drafting", source == "llm_drafter"),
                ("critique", crit is not None),
                ("justification", writer_used)] if used]
            if not model_stages:
                degraded.append("RULES-ONLY BUILD: no model judgment reached this team (extraction, coverage, "
                                "drafting, critique and justification all used deterministic stand-ins); treat it "
                                "as a keyword-match shortlist, not a vetted team")
            for d in sorted(set(degraded)):
                if not any(x.kind == "degraded" and x.detail == d for x in dissent):
                    dissent.append(DissentEntry(kind="degraded", detail=d))
            claims = []
            for c in just.claims:
                rec_ = graph.record(c.record_id) or {}
                claims.append({**c.model_dump(), "competency": names.get(c.competency_id or "", ""),
                               "record_title": rec_.get("title"), "record_year": rec_.get("year"),
                               "record_url": rec_.get("url"), "record_kind": rec_.get("kind")})
            result = {
                "abstained": False,
                "solicitation": {"number": rec["number"], "version": rec["version"], "title": rec["title"],
                                 "agency": rec.get("agency"), "close_date": rec.get("close_date"), "url": rec.get("url")},
                "team_ids": team,
                "team": [{"faculty_id": f, "name": metrics[f]["name"], "department": metrics[f]["department"],
                          "rank": metrics[f]["rank"], "role": roles[f],
                          "competencies": sorted(p.cover.get(f, set()) & set(p.competencies)),
                          "score": scores[f] / 1000, "metrics": metrics[f]} for f in team],
                "leader": leader,
                "competencies": [c.model_dump() for c in rs.competencies],
                "process_requirements": process,
                "claims": claims,
                "dissent": [d.model_dump() for d in dissent],
                "needs_review": bool(dissent),
                "rounds": len(rounds),
                "winning_label": win["label"],
                "opp_flags": r.opp_flags,
                "weights": self.ts.weights,
                "canary": canary,
                "model_stages": model_stages,
                "rules_only": not model_stages,
            }
            runlog["winner_source"] = source
            return finish("complete", result)
        except Abstain as a:
            for d in sorted(set(degraded)):
                dissent.append(DissentEntry(kind="degraded", detail=d))
            ev("abstain", "done", "; ".join(a.reasons)[:300])
            return finish("abstained", {"abstained": True, "reasons": a.reasons, **a.detail,
                                        "partial": partial, "dissent": [d.model_dump() for d in dissent]})
        except BudgetExceeded as e:
            ev("abort", "done", str(e))
            return finish("aborted", {"abstained": True, "aborted": True,
                                      "reasons": [f"build aborted: {e}. Partial work: stages completed "
                                                  f"{partial['stages_completed']}; candidate pool "
                                                  f"{len(partial.get('pool', []))} faculty. Nothing below this "
                                                  "point was produced, so no team is shown."],
                                      "partial": partial, "dissent": [d.model_dump() for d in dissent]})
        except Exception as e:
            log.exception("build %s failed", build_id)
            ev("error", "failed", f"{type(e).__name__}: {e}")
            return finish("failed", {"abstained": True, "reasons": [f"internal error in the build: {type(e).__name__}: {e}"],
                                     "partial": partial, "dissent": [d.model_dump() for d in dissent]})

    # ------------------------------------------------------------------ convenience
    def build(self, number: str, version: int | None = None, requirements: dict | None = None, **kw) -> dict:
        """Run a whole build synchronously, auto-confirming the extracted requirements (CLI / eval)."""
        bid = self.start_build(number, version, **kw)
        self.run_extraction(bid)
        self.confirm(bid, requirements)
        return self.get(bid)

    def get(self, build_id: str) -> dict:
        return self.row(self.con(), build_id)

    def list_builds(self, number: str | None = None, limit: int = 100) -> list[dict]:
        con = self.con()
        q = ("SELECT build_id, parent_build_id, opp_number, opp_version, opp_title, status, stale, needs_review, "
             "cost_usd, elapsed_s, created_at, COALESCE(json_extract(result, '$.rules_only'), 0) AS rules_only "
             "FROM team_build")
        args: tuple = ()
        if number:
            q += " WHERE opp_number=?"
            args = (number,)
        else:  # evaluation builds are kept out of the user's archive
            q += " WHERE opp_number NOT LIKE 'eval:%'"
        return [dict(r) for r in con.execute(q + " ORDER BY created_at DESC LIMIT ?", (*args, limit))]

    def revise(self, build_id: str, add: list[str], remove: list[str], run: bool = True) -> str:
        """R14: a membership change re-runs the selection path with retained members pinned."""
        con = self.con()
        b = self.row(con, build_id)
        team = set((b["result"] or {}).get("team_ids") or [])
        pinned = (team - set(remove)) | set(add)
        excluded = set(b["excluded"] or []) | set(remove)
        # only the extraction's degradations still apply: the selection path runs again from scratch
        prl = b["run_log"] or {}
        extraction_degraded = prl.get("extraction_degraded",
                                      [d for d in prl.get("degraded", []) if "extract" in d.lower()])
        nid = uuid.uuid4().hex[:12]
        name = lambda fid: (con.execute("SELECT display_name FROM faculty WHERE faculty_id=?", (fid,)).fetchone()
                            or [fid])[0]
        change = "; ".join([*(f"added {name(f)}" for f in add), *(f"removed {name(f)}" for f in remove)]) or "no change"
        con.execute("INSERT INTO team_build (build_id, parent_build_id, opp_number, opp_version, opp_title, status, "
                    "user_prompt, pinned, excluded, extraction, requirements, progress, chat, run_log, created_at, "
                    "updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (nid, build_id, b["opp_number"], b["opp_version"], b["opp_title"], "running", b["user_prompt"],
                     json.dumps(sorted(pinned)), json.dumps(sorted(excluded)), json.dumps(b["extraction"]),
                     json.dumps(b["requirements"]), json.dumps([{"stage": "revision", "status": "done",
                                                                 "detail": f"from {build_id}: {change}",
                                                                 "at": _now()}]),
                     "[]", json.dumps({"degraded": extraction_degraded, "extraction_degraded": extraction_degraded}),
                     _now(), _now()))
        con.commit()
        if run:
            self.run_selection(nid)
        return nid
