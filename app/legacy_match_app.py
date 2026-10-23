"""LEGACY (pre-team-builder) single-PI ranking UI. Reads SQLite directly, so it is not part of
the team builder, whose UI (streamlit_app.py) talks only to the FastAPI service (R11).

Minimal review UI: pick an open opportunity, run/see the ranked faculty with scores,
rationale and evidence links, the exclusion log, and suggested co-PIs.

    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from vtgrants.config import get_settings
from vtgrants.db import connect
from vtgrants.match import run_match

st.set_page_config(page_title="VT Faculty-Grant Matching", layout="wide")
s = get_settings()
con = connect(s.db_path)

st.title("Faculty ↔ grant matching (VT College of Science pilot)")
opps = pd.read_sql_query(
    "SELECT opp_id, number, agency_code, close_date, title FROM opportunity "
    "WHERE close_date IS NULL OR close_date >= ? ORDER BY close_date", con, params=(s.today.isoformat(),))
q = st.text_input("Filter opportunities by title / number / agency", "")
if q:
    m = opps.apply(lambda r: q.lower() in f"{r.title} {r.number} {r.agency_code}".lower(), axis=1)
    opps = opps[m]
st.caption(f"{len(opps)} open opportunities")
label = st.selectbox("Opportunity", opps.apply(lambda r: f"{r.opp_id} | {r.number} | {r.close_date or 'rolling'} | {r.title[:90]}", axis=1))
if not label:
    st.stop()
opp_id = label.split(" | ")[0]

c1, c2, c3 = st.columns(3)
top = c1.slider("Candidates", 5, 40, 20)
rerank = c2.selectbox("Rerank", ["auto", "heuristic", "llm", "none", "claude"])
prev = con.execute("SELECT run_id, created_at, method FROM match_run WHERE opp_id=? ORDER BY created_at DESC", (opp_id,)).fetchall()
use_prev = c3.selectbox("Saved run", ["(run new)"] + [f"{r['run_id']} {r['created_at']} {r['method']}" for r in prev])

o = dict(con.execute("SELECT * FROM opportunity WHERE opp_id=?", (opp_id,)).fetchone())
with st.expander("Solicitation", expanded=False):
    st.markdown(f"**{o['title']}** — {o['agency']}  \nClose: {o['close_date'] or o['close_date_text'] or 'n/a'} · "
                f"Ceiling: {o['award_ceiling'] or 'n/a'} · [grants.gov]({o['url']})")
    st.write((o["description"] or "")[:3000])
    if o["eligibility_text"]:
        st.markdown("**Eligibility**")
        st.write(o["eligibility_text"][:1500])

if use_prev == "(run new)":
    if not st.button("Run match"):
        st.stop()
    res = run_match(con, s, opp_id, top_n=top, rerank=rerank)
    run_id, copis, flags = res.run_id, res.copis, res.opp_flags
else:
    run_id = use_prev.split()[0]
    params = json.loads(con.execute("SELECT params FROM match_run WHERE run_id=?", (run_id,)).fetchone()[0] or "{}")
    copis, flags = params.get("copis", []), params.get("opp_flags", [])

for f in flags:
    st.warning(f)
rows = con.execute("""SELECT r.rank, f.display_name, f.department, f.rank AS title, r.fit_score, r.sim_score, r.rationale,
                             r.citations, r.flags FROM match_result r JOIN faculty f USING (faculty_id)
                      WHERE r.run_id=? ORDER BY r.rank""", (run_id,)).fetchall()


def links(cites: str) -> str:
    out = []
    for cid in json.loads(cites or "[]"):
        p = con.execute("SELECT title, year, doi, url FROM publication WHERE pub_id=?", (cid,)).fetchone()
        if p:
            out.append(f"[{p['title'][:70]} ({p['year']})]({'https://doi.org/' + p['doi'] if p['doi'] else p['url']})")
            continue
        a = con.execute("SELECT title, start_date, url FROM award WHERE award_id=?", (cid,)).fetchone()
        if a:
            out.append(f"[Award: {a['title'][:70]} ({(a['start_date'] or '')[:4]})]({a['url']})")
    return "<br>".join(out)


st.subheader("Ranked faculty")
for r in rows:
    with st.container(border=True):
        st.markdown(f"**{r['rank']}. {r['display_name']}** — {r['title']}, {r['department']}  \n"
                    f"fit **{r['fit_score']}** · similarity {r['sim_score']:.3f}")
        st.write(r["rationale"])
        st.markdown(links(r["citations"]), unsafe_allow_html=True)
        for fl in json.loads(r["flags"] or "[]"):
            st.caption(f"⚑ {fl}")

if copis:
    st.subheader("Suggested co-PI pairings")
    st.dataframe(pd.DataFrame(copis), width="stretch")
st.subheader("Exclusion log")
ex = pd.read_sql_query("""SELECT f.display_name, f.department, f.rank, e.reason FROM match_exclusion e
                          JOIN faculty f USING (faculty_id) WHERE e.run_id=? ORDER BY e.reason""", con, params=(run_id,))
st.dataframe(ex, width="stretch")
st.download_button("Download CSV", pd.DataFrame([dict(r) for r in rows]).to_csv(index=False), f"{opp_id}.csv")
