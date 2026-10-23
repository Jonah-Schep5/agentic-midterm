"""Grant team builder UI. Talks only to the FastAPI service layer, never to a store (R11).

    vtgrants serve                      # FastAPI on :8000
    streamlit run app/streamlit_app.py  # this UI (VTGRANTS_API_URL to point elsewhere)
"""
from __future__ import annotations

import io
import json
import os
import re
import wave

import httpx
import numpy as np
import pandas as pd
import streamlit as st

API = os.getenv("VTGRANTS_API_URL", "http://127.0.0.1:8000")
st.set_page_config(page_title="VT Grant Team Builder", layout="wide")
http = httpx.Client(base_url=API, timeout=120)


def api(method: str, path: str, **kw):
    try:
        r = http.request(method, path, **kw)
    except httpx.TransportError as e:  # R31: name the unavailable component
        st.error(f"The team-builder service at {API} is unavailable ({type(e).__name__}). Start it with `vtgrants serve`.")
        st.stop()
    if r.status_code >= 400:
        detail = r.json().get("detail") if r.headers.get("content-type", "").startswith("application/json") else r.text
        st.error(f"{method} {path} failed ({r.status_code}): {detail}")
        return None
    return r.json() if r.headers.get("content-type", "").startswith("application/json") else r.text


def slot_machine_wav() -> bytes:
    """Stretch goal: a synthesized slot-machine whirr and jackpot chime."""
    sr = 22050
    parts = []
    for i in range(18):  # reel clicks speeding up then slowing down
        f = 600 + 40 * (i % 6)
        t = np.linspace(0, 0.05, int(sr * 0.05), False)
        parts.append(0.3 * np.sin(2 * np.pi * f * t) * np.exp(-t * 60))
        parts.append(np.zeros(int(sr * (0.02 + 0.004 * abs(9 - i)))))
    for f in (784, 988, 1175, 1568):  # jackpot arpeggio
        t = np.linspace(0, 0.18, int(sr * 0.18), False)
        parts.append(0.35 * np.sin(2 * np.pi * f * t) * np.exp(-t * 6))
    sig = (np.concatenate(parts) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(sr), w.writeframes(sig.tobytes())
    return buf.getvalue()


health = api("GET", "/health") or {}
st.title("VT College of Science — grant team builder")
cols = st.columns(4)
cols[0].metric("LLM path", "available" if health.get("llm_available") else "degraded")
cols[1].metric("Deliberation", "on" if health.get("deliberation") else "off")
cols[2].metric("Solicitation store gen.", health.get("solicitation_generation") or "empty")
cols[3].metric("Today", health.get("today", "?"))
if not health.get("llm_available"):
    st.caption("LLM unavailable: " + "; ".join(health.get("llm_problems", [])) +
               ". Builds run with deterministic stand-ins and say so in their dissent record.")

tab_sol, tab_build, tab_arch, tab_fac, tab_rev = st.tabs(
    ["Solicitations", "Build team", "Archived teams", "Faculty", "Entity review queue"])

# ---------------------------------------------------------------- solicitations (R1-R4, R12)
with tab_sol:
    c = st.columns([3, 2, 2, 2, 2])
    q = c[0].text_input("Keyword")
    agency = c[1].text_input("Agency")
    program = c[2].text_input("Program area")
    due_from = c[3].date_input("Due from", value=None)
    due_to = c[4].date_input("Due by", value=None)
    c2 = st.columns([2, 2, 2, 3])
    min_amt = c2[0].number_input("Min award ($)", value=0, step=50_000)
    max_amt = c2[1].number_input("Max award ($, 0 = any)", value=0, step=50_000)
    closed = c2[2].checkbox("Include closed (archived)")
    if c2[3].button("Refresh from grants.gov"):
        with st.spinner("Harvesting grants.gov (records already held are not re-fetched)…"):
            rep = api("POST", "/solicitations/refresh", json={})
        if rep:
            st.success(f"Added {rep['added']}, amended {rep['amended']}, archived {rep['archived']} "
                       f"({rep['unchanged']} unchanged, {rep['fetched']} fetched).")
    params = {"q": q, "agency": agency, "program": program, "include_closed": closed, "limit": 500}
    if due_from:
        params["due_from"] = due_from.isoformat()
    if due_to:
        params["due_to"] = due_to.isoformat()
    if min_amt:
        params["min_amount"] = min_amt
    if max_amt:
        params["max_amount"] = max_amt
    rows = api("GET", "/solicitations", params=params) or []
    st.caption(f"{len(rows)} solicitations" + (" (first 500 shown; narrow the filters to see the rest)"
                                               if len(rows) == params["limit"] else ""))
    df = pd.DataFrame(rows)
    if not df.empty:
        shown = [c for c in ("number", "version", "agency_code", "close_date", "award_ceiling", "award_size",
                             "estimated_funding", "title", "store") if c in df]
        ev = st.dataframe(df[shown], width="stretch", hide_index=True, on_select="rerun", selection_mode="single-row",
                          column_config={"award_size": st.column_config.NumberColumn(
                              "award size", help="Ceiling, or total funding / expected awards; what the award filters use")})
        if ev.selection.rows:
            sel = rows[ev.selection.rows[0]]
            if st.session_state.get("selected") != (sel["number"], sel["version"]):
                st.session_state.pop("build_id", None)  # the Build tab must not show another solicitation's build
            st.session_state["selected"] = (sel["number"], sel["version"])
            st.success(f"Selected {sel['number']} v{sel['version']}: {sel['title']} — open the Build team tab.")


# ---------------------------------------------------------------- result view (shared)
def show_progress(b: dict):
    st.markdown("**Build progress**")
    if not b.get("progress"):
        st.write("⏳ queued — waiting for a free build worker (the service runs two builds at a time)")
    for e in b.get("progress") or []:
        icon = {"done": "✅", "started": "⏳", "waiting": "✋", "failed": "❌"}.get(e["status"], "•")
        st.write(f"{icon} `{e['stage']}` {e['status']} — {e['detail']}")


def highlight(text: str, span: str) -> str:
    """Colour the quoted span inside the source text. The whole span is matched (whitespace-
    insensitive), and the markup sits inside the colour directive so it never leaves stray **."""
    if not span or not span.strip():
        return text
    pat = re.compile(r"\s+".join(re.escape(w) for w in span.split()), re.I)
    return pat.sub(lambda m: ":orange[**" + m.group(0).replace("[", "(").replace("]", ")") + "**]", text, count=1)


def show_result(b: dict, where: str):
    """where: which tab renders this, so widget keys stay unique when two tabs show the same build."""
    res = b.get("result") or {}
    st.caption(f"Build {b['build_id']} · {b['status']} · elapsed {res.get('elapsed_s')} s · "
               f"LLM cost ${res.get('cost_usd') or 0:.4f}" + (" · ⚠ STALE: solicitation amended since" if b.get("stale") else ""))
    if b.get("parent_build_id"):
        st.info(f"Re-run of build {b['parent_build_id']} · held fixed: {len(b.get('pinned') or [])} member(s) · "
                f"excluded: {len(b.get('excluded') or [])} · the request that triggered it is in the chat below.")
    if res.get("abstained"):
        st.error("No team returned.")
        for r in res.get("reasons", []):
            st.write(f"- {r}")
    else:
        comps = {c["id"]: c["name"] for c in res.get("competencies", [])}
        if res.get("rules_only"):
            st.warning("**Rules-only build.** No model judgment reached this team: extraction, coverage, drafting, "
                       "critique and justification all fell back to deterministic stand-ins. Treat it as a "
                       "keyword-match shortlist, not a vetted team.")
        st.subheader("Team")
        st.dataframe(pd.DataFrame([{
            "name": m["name"], "role": m["role"], "department": m["department"], "rank": m["rank"],
            "competencies": ", ".join(comps.get(c, c) for c in m["competencies"]), "score": m["score"],
            "h5": m["metrics"].get("h5_index"), "recency": m["metrics"].get("recency"),
            "top-quartile %": round(m["metrics"].get("top_quartile_pct") or 0, 1), "prior PI awards": m["metrics"].get("pi_awards"),
            "active awards": m["metrics"].get("active_awards"),
            "metrics refreshed": m["metrics"].get("metrics_refreshed_at")} for m in res["team"]]),
            width="stretch", hide_index=True)
        if res.get("process_requirements"):
            st.caption("Process requirements (not staffed by expertise): " + "; ".join(res["process_requirements"]))
        groups: dict[str, list[str]] = {}
        for c in res.get("competencies", []):
            if c.get("group"):
                groups.setdefault(c["group"], []).append(c["name"])
        for g, names in groups.items():
            st.caption(f"Alternative research areas ({g}; covering any one is enough): " + " / ".join(names))
        ld = res.get("leader", {})
        st.info(f"**Leader** — {ld.get('reason')} · decided by **{ld.get('decided_by')}**")
        st.caption(f"Scoring weights (configurable): {res.get('weights')}")
        st.subheader("Justification (every claim traceable to its source)")
        for i, c in enumerate(res.get("claims", []), 1):
            with st.expander(f"{i}. {c['text']}"):
                st.markdown(f"> {c['span']}")
                st.caption(f"{c.get('record_kind')} `{c['record_id']}` — {c.get('record_title')} ({c.get('record_year')})"
                           + (f" · [link]({c['record_url']})" if c.get("record_url") else ""))
                if st.button("Show source text", key=f"src-{where}-{b['build_id']}-{i}"):
                    rec = api("GET", f"/records/{c['record_id']}")
                    if rec:
                        src = f"**{rec['title']}**\n\n{rec.get('abstract') or '(no abstract)'}"
                        if rec.get("keywords"):
                            src += f"\n\n*Keywords:* {rec['keywords']}"
                        machine = sorted({k["keyword"] for k in rec.get("keyword_edges") or []
                                          if not k["source"].startswith("author:")})
                        if machine:
                            src += ("\n\n*Indexer / classifier keywords (not quotable evidence):* "
                                    + "; ".join(machine[:25]))
                        st.markdown(highlight(src, c["span"]))
    st.subheader("Dissent record")
    ds = res.get("dissent") or []
    if b.get("needs_review"):
        st.warning("Flagged for human review.")
    for d in ds:
        st.write(f"- **{d['kind']}** — {d['detail']}" + (f" (confidence {d['confidence']})" if d.get("confidence") is not None else ""))
    if not ds:
        st.write("Empty.")
    c1, c2 = st.columns(2)
    md = api("GET", f"/builds/{b['build_id']}/export", params={"fmt": "md"})
    js = api("GET", f"/builds/{b['build_id']}/export", params={"fmt": "json"})
    c1.download_button("Export Markdown", md or "", f"team_{b['build_id']}.md", key=f"md-{where}-{b['build_id']}")
    c2.download_button("Export JSON", js or "", f"team_{b['build_id']}.json", key=f"js-{where}-{b['build_id']}")
    with st.expander("Progress log"):
        show_progress(b)
    chat_box(b, where)


def chat_box(b: dict, where: str):
    st.subheader("Ask about this team, or request a change")
    thread = b.get("chat") or []
    if b.get("parent_build_id"):  # a re-run: carry the conversation that produced it
        parent = api("GET", f"/builds/{b['parent_build_id']}") or {}
        thread = (parent.get("chat") or []) + thread
    for m in thread:
        with st.chat_message(m["role"]):
            st.write(m["content"])
    msg = st.chat_input("e.g. Why is the leader chosen? · Replace Smith with Jones · Remove Lee",
                        key=f"chat-{where}-{b['build_id']}")
    if msg:
        out = api("POST", f"/builds/{b['build_id']}/chat", json={"message": msg})
        if out and out.get("new_build_id"):
            st.session_state["build_id"] = out["new_build_id"]
            st.session_state["selected"] = (b["opp_number"], b["opp_version"])
            st.session_state["flash"] = out["answer"]  # shown once in the Build tab, where the new build runs
            if where == "archive":  # the archive reloads with no row selected, so say where the build went
                st.session_state["arch_flash"] = out["answer"] + " Follow it in the Build team tab."
        st.rerun()


@st.fragment(run_every=2)
def poll_build(bid: str):
    """Only this fragment reruns while a build is in progress, so the other tabs stay usable;
    the whole page reruns once the build leaves extracting/running."""
    b = api("GET", f"/builds/{bid}")
    if b and b["status"] in ("extracting", "running"):
        show_progress(b)
    else:
        st.rerun()


# ---------------------------------------------------------------- build (R14-R17, R34)
with tab_build:
    sel = st.session_state.get("selected")
    if not sel:
        st.info("Select a solicitation in the Solicitations tab.")
    else:
        number, version = sel
        sol = api("GET", f"/solicitations/{number}", params={"version": version}) or {}
        st.markdown(f"### {sol.get('title')}\n{sol.get('agency')} · {number} v{version} · closes "
                    f"{sol.get('close_date') or sol.get('close_date_text') or 'n/a'} · [grants.gov]({sol.get('url')})")
        ft = sol.get("full_text") or {}
        with st.expander("Solicitation text" + (" (synopsis + full announcement)" if ft.get("chars") else "")):
            if not ft:
                st.caption("The full announcement is fetched when the first build of this version starts.")
            elif not ft.get("chars"):
                st.caption(f"No usable full announcement: {ft.get('note')}. Builds read the grants.gov synopsis only.")
            st.text(sol.get("document", ""))
        prompt = st.text_input("Notes for this build (optional)")
        fresh = st.checkbox("Re-extract the requirements", help="By default a build reuses the last clean extraction of "
                            "this solicitation version, so repeated builds of one grant start from the same requirements. "
                            "Tick this to have both models read the solicitation again.")
        lucky = st.toggle("Feeling lucky 🎰")
        if st.button("Build Team", type="primary"):
            if lucky:
                st.audio(slot_machine_wav(), format="audio/wav", autoplay=True)
            out = api("POST", "/builds", json={"number": number, "version": version, "user_prompt": prompt,
                                               "fresh_extraction": fresh})
            if out:
                st.session_state["build_id"] = out["build_id"]
    bid = st.session_state.get("build_id")
    if flash := st.session_state.pop("flash", None):
        st.success(flash)
    if bid:
        b = api("GET", f"/builds/{bid}")
        if b and b["status"] in ("extracting", "running"):
            poll_build(bid)
        elif b and b["status"] == "awaiting_confirmation":
            ex = b["extraction"]
            st.subheader("Confirm the extracted requirements")
            who = (f"{ex['extractor_a']} and {ex['extractor_b']}" if ex["extractor_b"] != "unavailable"
                   else f"{ex['extractor_a']} only (no second extractor without an LLM, so nothing to cross-check)")
            st.caption(f"Extractors: {who}. Every field cites the solicitation; "
                       "fields the extractors disagree on are listed first.")
            ftl = (b.get("run_log") or {}).get("full_text") or {}
            if ftl.get("chars"):
                st.caption(f"Read: the grants.gov synopsis and the full announcement ([{ftl['source']}]({ftl['url']}), "
                           f"{ftl['chars']:,} characters of scope and eligibility sections"
                           + (f"; {ftl['note']}" if ftl.get("note") else "") + ").")
            elif ftl:
                st.caption(f"Read: the grants.gov synopsis only ({ftl.get('note') or 'no full announcement found'}).")
            for why in (b.get("run_log") or {}).get("extraction_degraded") or []:
                st.error(f"**Extraction degraded:** {why}")
            for d in ex["disagreements"]:
                st.warning(f"**{d['field']}** — A: {d.get('a')!r} · B: {d.get('b')!r} · {d.get('note')}")
            m = ex["merged"]
            comp_df = pd.DataFrame([{"name": c["name"], "kind": c.get("kind") or "research",
                                     "group": c.get("group") or "",
                                     "description": c["description"], "span": c["span"],
                                     "span verified": c["span_verified"], "disputed": c["disputed"],
                                     "sources": ", ".join(c["sources"])} for c in m["competencies"]])
            st.caption("**kind**: *research* competencies must be covered by a team member's publications or awards; "
                       "*process* requirements (pilot data, innovation, translation…) are kept but not staffed. "
                       "**group**: research competencies with the same group label are alternatives (the program "
                       "funds any one of them), so the team needs to cover only one; leave it empty when the "
                       "competency is needed on its own.")
            edited = st.data_editor(comp_df, num_rows="dynamic", width="stretch", hide_index=True,
                                    disabled=["span verified", "sources"], key=f"comp-{bid}",
                                    column_config={"kind": st.column_config.SelectboxColumn(
                                        "kind", options=["research", "process"], required=True)})
            f = st.columns(3)
            ceiling = f[0].number_input("Budget ceiling ($, 0 = none)", value=float(m["budget_ceiling"]["value"] or 0))
            maxp = f[1].number_input("Max senior personnel (0 = not stated)", value=int(m["max_personnel"]["value"] or 0))
            deadline = f[2].text_input("Deadline (YYYY-MM-DD)", value=m["deadline"]["value"] or "")
            g = st.columns(3)
            pi_rule = g[0].text_input("PI eligibility rule", value=m["pi_eligibility"]["value"] or "")
            cost = g[1].checkbox("Cost share required", value=bool(m["cost_share"]["value"]))
            lim = g[2].checkbox("Limited submission", value=bool(m["limited_submission"]["value"]))
            for k in ("budget_ceiling", "max_personnel", "deadline", "pi_eligibility", "cost_share", "limited_submission"):
                if m[k]["span"]:
                    st.caption(f"{k}: “{m[k]['span'][:200]}” {'✓' if m[k]['span_verified'] else '✗ not found in text'}")
            if st.button("Confirm and build", type="primary"):
                req = dict(m)
                req["competencies"] = [{"name": r["name"], "kind": r.get("kind") or "research",
                                        "group": r["group"] if isinstance(r.get("group"), str) else "",
                                        "description": r.get("description") or "",
                                        "span": r.get("span") or "", "sources": (r.get("sources") or "").split(", "),
                                        "disputed": bool(r.get("disputed"))}
                                       for r in edited.to_dict("records") if r.get("name")]
                req["budget_ceiling"] = {**m["budget_ceiling"], "value": ceiling or None}
                req["max_personnel"] = {**m["max_personnel"], "value": maxp or None}
                req["deadline"] = {**m["deadline"], "value": deadline or None}
                req["pi_eligibility"] = {**m["pi_eligibility"], "value": pi_rule or None}
                req["cost_share"] = {**m["cost_share"], "value": cost}
                req["limited_submission"] = {**m["limited_submission"], "value": lim}
                api("POST", f"/builds/{bid}/confirm", json={"requirements": req})
                st.rerun()
        elif b:
            show_result(b, "build")

# ---------------------------------------------------------------- archive (R13)
@st.fragment(run_every=5)
def watch_builds(active: tuple):
    """While any build is in progress, re-check every 5 s and rerun the page once one changes
    status, so the archive never shows a finished build as running (whichever build the Build
    tab is following). Renders nothing."""
    now = {b["build_id"]: b["status"] for b in api("GET", "/builds", params={"limit": 50}) or []}
    if any(now.get(bid) != status for bid, status in active):
        st.rerun()


with tab_arch:
    if arch_flash := st.session_state.pop("arch_flash", None):
        st.success(arch_flash)
    builds = api("GET", "/builds") or []
    active = tuple((b["build_id"], b["status"]) for b in builds if b["status"] in ("extracting", "running"))
    if active:
        watch_builds(active)
    if builds:
        df = pd.DataFrame(builds)
        df["flags"] = df.apply(lambda r: ("STALE " if r["stale"] else "") + ("REVIEW " if r["needs_review"] else "")
                               + ("RULES-ONLY" if r.get("rules_only") else ""), axis=1)
        ev = st.dataframe(df[["build_id", "created_at", "status", "flags", "opp_number", "opp_version", "opp_title",
                              "elapsed_s", "cost_usd", "parent_build_id"]], width="stretch", hide_index=True,
                          on_select="rerun", selection_mode="single-row")
        if ev.selection.rows:
            b = api("GET", f"/builds/{builds[ev.selection.rows[0]]['build_id']}")
            if b and b["status"] in ("extracting", "running", "awaiting_confirmation"):
                st.info(f"Build {b['build_id']} is {b['status'].replace('_', ' ')}; it has no team yet.")
                if st.button("Open it in the Build team tab", key=f"open-{b['build_id']}"):
                    st.session_state["build_id"] = b["build_id"]
                    st.session_state["selected"] = (b["opp_number"], b["opp_version"])
                    st.rerun()
            elif b:
                show_result(b, "archive")
    else:
        st.info("No archived builds yet.")

# ---------------------------------------------------------------- faculty (R6, R12)
with tab_fac:
    c = st.columns(2)
    name = c[0].text_input("Faculty name")
    dept = c[1].selectbox("Department", [""] + (api("GET", "/departments") or []))
    fac = api("GET", "/faculty", params={"name": name, "department": dept, "limit": 1000}) or []
    st.caption(f"{len(fac)} faculty")
    if fac:
        st.dataframe(pd.DataFrame(fac)[["name", "department", "rank", "career_stage", "h5_index", "h_index",
                                        "top_quartile_pct", "last_pub_year", "pi_awards", "active_awards",
                                        "unavailable", "metrics_refreshed_at"]].round({"top_quartile_pct": 1}),
                     width="stretch", hide_index=True)

with tab_rev:
    st.caption("Ambiguous author/award links are held here rather than guessed (R8). Decide with `vtgrants review`.")
    st.dataframe(pd.DataFrame(api("GET", "/review-queue") or []), width="stretch", hide_index=True)
