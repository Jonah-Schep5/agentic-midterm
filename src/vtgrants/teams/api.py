"""FastAPI service layer (R10, R11). The Streamlit UI talks only to this API; this API is the
only code that opens the stores. Long stages run in a small background pool and report
progress through the build record.

    uvicorn vtgrants.teams.api:app --port 8000
"""
from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

from ..http import CachedClient
from .chat import answer
from .export import to_json, to_markdown
from .extract import solicitation_document
from .fulltext import cached as cached_full_text
from .graph import Graph
from .llm import LLM, BuildBudget
from .pipeline import Orchestrator
from .solicitations import RefreshFailed, award_size, refresh

log = logging.getLogger(__name__)


class StartBuild(BaseModel):
    number: str
    version: Optional[int] = None
    user_prompt: str = ""
    pinned: list[str] = []
    excluded: list[str] = []
    fresh_extraction: bool = False   # ignore a saved extraction of this solicitation version


class Confirm(BaseModel):
    requirements: Optional[dict[str, Any]] = None


class ChatIn(BaseModel):
    message: str


class RefreshIn(BaseModel):
    limit: Optional[int] = None


def create_app(orch: Orchestrator | None = None) -> FastAPI:
    orch = orch or Orchestrator()
    if lost := orch.fail_interrupted():
        log.warning("marked %d build(s) interrupted by the restart as failed: %s", len(lost), ", ".join(lost))
    app = FastAPI(title="VT grant team builder", version="0.2")
    pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="build")
    refresh_lock = threading.Lock()
    app.state.orch = orch
    app.state.pool = pool
    probe_cache: dict = {}

    def reachability(llm: LLM) -> str | None:
        """Whether the configured endpoint actually answers (configured is not reachable: ARC refuses
        every call from off the VT VPN). Probed at most once a minute."""
        if not llm.available or not hasattr(llm.backend, "probe"):
            return None
        if time.monotonic() - probe_cache.get("at", -1e9) > 60:
            probe_cache.update(at=time.monotonic(), problem=llm.backend.probe())
        return probe_cache["problem"]

    def bg(fn, build_id: str, *a):
        def run():
            try:
                fn(build_id, *a)
            except Exception as e:  # never leave a build silently stuck
                log.exception("background stage failed")
                con = orch.con()
                orch._save(con, build_id, status="failed",
                           result={"abstained": True, "reasons": [f"{type(e).__name__}: {e}"]})
        return pool.submit(run)

    @app.get("/health")
    def health():
        llm = LLM(orch.ts, BuildBudget.from_settings(orch.ts), orch.backend)
        unreachable = reachability(llm)
        return {"ok": True, "llm_available": llm.available and not unreachable,
                "llm_problems": llm.problems + ([f"endpoint unreachable ({unreachable})"] if unreachable else []),
                "models": {"A": orch.ts.model_a.__dict__, "B": orch.ts.model_b.__dict__},
                "deliberation": orch.deliberation_enabled(), "solicitation_generation": orch.store.generation(),
                "today": orch.s.today.isoformat()}

    # ---------------------------------------------------------------- solicitations
    @app.get("/solicitations")
    def solicitations(q: str = "", agency: str = "", program: str = "", due_from: Optional[str] = None,
                      due_to: Optional[str] = None, min_amount: Optional[float] = None,
                      max_amount: Optional[float] = None, include_closed: bool = False, limit: int = 200):
        rows = orch.store.search(q=q, agency=agency, program=program, due_from=due_from, due_to=due_to,
                                 min_amount=min_amount, max_amount=max_amount, include_closed=include_closed,
                                 limit=limit)
        return [{**{k: r.get(k) for k in ("number", "version", "opportunity_id", "title", "agency", "agency_code",
                                          "program", "close_date", "close_date_text", "award_ceiling",
                                          "estimated_funding", "num_awards", "store", "url")},
                 "award_size": award_size(r)} for r in rows]

    @app.get("/solicitations/{number}")
    def solicitation(number: str, version: Optional[int] = None):
        r = orch.store.get(number, version)
        if not r:
            raise HTTPException(404, f"solicitation {number} not found")
        # the full announcement is fetched by the first build of this version; show it once it is cached
        ft = cached_full_text(orch.con(), r["number"], r["version"])
        doc_rec = {**r, "full_text": ft.text, "full_text_source": ft.source} if ft and ft.text else r
        return {**r, "document": solicitation_document(doc_rec), "full_text": ft.as_dict() if ft else None}

    @app.post("/solicitations/refresh")
    def do_refresh(body: RefreshIn):
        if not refresh_lock.acquire(blocking=False):
            raise HTTPException(409, "a refresh is already running")
        http = CachedClient(orch.s)
        try:
            rep = refresh(orch.store, http, orch.s.today, orch.con(), limit=body.limit)
            return rep.as_dict()
        except RefreshFailed as e:
            raise HTTPException(502, str(e))
        finally:
            http.close()
            refresh_lock.release()

    # ---------------------------------------------------------------- faculty, records, review queue
    @app.get("/faculty")
    def faculty(name: str = "", department: str = "", limit: int = 100):
        con = orch.con()
        rows = con.execute("SELECT faculty_id FROM faculty WHERE display_name LIKE ? AND COALESCE(department,'') LIKE ? "
                           "ORDER BY display_name LIMIT ?", (f"%{name}%", f"%{department}%", limit)).fetchall()
        g = Graph(con, orch.s.today, orch.ts)
        return [g.metrics(r[0]) | {"unavailable": g.unavailable(r[0])} for r in rows]

    @app.get("/departments")
    def departments():
        return [r[0] for r in orch.con().execute("SELECT DISTINCT department FROM faculty WHERE department IS NOT NULL "
                                                 "ORDER BY 1")]

    @app.get("/records/{record_id}")
    def record(record_id: str):
        g = Graph(orch.con(), orch.s.today, orch.ts)
        r = g.record(record_id)
        if not r:
            raise HTTPException(404, "record not found")
        return {**r, "keyword_edges": g.record_keywords(record_id)}

    @app.get("/review-queue")
    def review_queue(limit: int = 100):
        return [dict(r) for r in orch.con().execute(
            "SELECT q.item_type, q.item_key, q.person_name, q.confidence, q.reasons, f.display_name AS candidate, "
            "f.department FROM review_queue q JOIN faculty f ON f.faculty_id=q.candidate_faculty_id "
            "WHERE q.status='open' ORDER BY q.confidence DESC LIMIT ?", (limit,))]

    # ---------------------------------------------------------------- builds
    @app.post("/builds")
    def start(body: StartBuild):
        try:
            bid = orch.start_build(body.number, body.version, body.user_prompt, body.pinned, body.excluded,
                               fresh_extraction=body.fresh_extraction)
        except KeyError as e:
            raise HTTPException(404, str(e))
        bg(orch.run_extraction, bid)
        return {"build_id": bid}

    @app.get("/builds")
    def builds(number: Optional[str] = None, limit: int = 100):
        return orch.list_builds(number, limit)

    @app.get("/builds/{build_id}")
    def get_build(build_id: str):
        try:
            return orch.get(build_id)
        except KeyError as e:
            raise HTTPException(404, str(e))

    @app.post("/builds/{build_id}/confirm")
    def confirm(build_id: str, body: Confirm):
        b = get_build(build_id)
        if b["status"] != "awaiting_confirmation":
            raise HTTPException(409, f"build is {b['status']}, not awaiting confirmation")
        orch.confirm(build_id, body.requirements, run=False)
        bg(orch.run_selection, build_id)
        return {"build_id": build_id, "status": "running"}

    @app.post("/builds/{build_id}/chat")
    def chat(build_id: str, body: ChatIn):
        b = get_build(build_id)
        con = orch.con()
        fac = {r[0]: r[1] for r in con.execute("SELECT faculty_id, display_name FROM faculty")}
        llm = LLM(orch.ts, BuildBudget.from_settings(orch.ts), orch.backend)
        try:
            parent = orch.get(b["parent_build_id"]) if b.get("parent_build_id") else {}
        except KeyError:
            parent = {}
        earlier = (parent.get("chat") or []) + (b.get("chat") or [])  # the thread as the UI shows it
        out = answer(b, body.message, fac, llm, earlier)
        history = (b.get("chat") or []) + [{"role": "user", "content": body.message}]
        if out.get("revision"):
            rev = out["revision"]
            nid = orch.revise(build_id, rev["add"], rev["remove"], run=False)
            bg(orch.run_selection, nid)
            names = lambda ids: ", ".join(fac.get(i, i) for i in ids) or "nobody"
            kept = set((b.get("result") or {}).get("team_ids") or []) - set(rev["remove"])
            held = (f"{names(sorted(kept))} held fixed" if kept else "no current member kept")
            out["answer"] = ((f"Building a new team without {names(rev['remove'])}" if rev.get("new_team") else
                              f"Re-running team selection with {names(rev['remove'])} removed and "
                              f"{names(rev['add'])} added")
                             + f"; {held}. New build: {nid}." + (f" {rev['note']}" if rev.get("note") else ""))
            out["new_build_id"] = nid
        history.append({"role": "assistant", "content": out["answer"], "new_build_id": out.get("new_build_id")})
        orch._save(con, build_id, chat=history)
        return out

    @app.get("/builds/{build_id}/export", response_class=PlainTextResponse)
    def export(build_id: str, fmt: str = "md"):
        b = get_build(build_id)
        return to_markdown(b) if fmt == "md" else to_json(b)

    return app


def __getattr__(name):  # lazy module-level `app` for `uvicorn vtgrants.teams.api:app`
    if name == "app":
        globals()["app"] = create_app()
        return globals()["app"]
    raise AttributeError(name)
