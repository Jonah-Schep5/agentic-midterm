"""vtgrants CLI: collect <source> | resolve | review | embed | match --grant <id> | evaluate | export."""
from __future__ import annotations

import json
import logging
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Optional

import typer

from .config import get_settings
from .db import connect

app = typer.Typer(add_completion=False, help=__doc__)
log = logging.getLogger("vtgrants")


class Source(str, Enum):
    roster = "roster"
    publications = "publications"
    honors = "honors"
    local = "local"            # roster + publications + honors
    openalex = "openalex"      # author IDs / ORCID via DOIs
    openalex_works = "openalex-works"
    nsf = "nsf"
    nih = "nih"
    usaspending = "usaspending"
    orcid = "orcid"
    grantsgov = "grantsgov"
    elsevier = "elsevier"      # Scopus Search + Author Retrieval APIs (needs ELSEVIER_API_KEY)
    keywords = "keywords"                    # rebuild keyword graph edges from the publication table (no network)
    keywords_europepmc = "keywords-europepmc"  # author keywords + MeSH for papers still missing keywords
    keywords_elsevier = "keywords-elsevier"    # author keywords of Elsevier articles (needs ScienceDirect entitlement)
    keywords_openalex = "keywords-openalex"    # OpenAlex keywords + topics for every paper with a DOI


@app.callback()
def _main(verbose: bool = typer.Option(False, "-v", "--verbose")):
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)


def _ctx():
    s = get_settings()
    if not s.contact_email and not s.offline:
        typer.secho("VTGRANTS_CONTACT_EMAIL is not set (.env); APIs expect a contact in the User-Agent.",
                    fg="yellow", err=True)
    return s, connect(s.db_path)


@app.command()
def collect(source: Source,
            start_year: int = typer.Option(2012, help="first award year / fiscal year"),
            end_year: Optional[int] = typer.Option(None, help="last year (default: current)"),
            limit: Optional[int] = typer.Option(None, help="grants.gov: max opportunities to fetch"),
            statuses: str = typer.Option("posted", help="grants.gov: posted|forecasted"),
            max_calls: int = typer.Option(40, help="openalex-works / elsevier / keywords-*: request budget"),
            max_pages: int = typer.Option(10, help="usaspending: pages (100 awards, largest first) per fiscal year")):
    """Collect one source into the database (resumable; cached HTTP)."""
    from .http import CachedClient
    s, con = _ctx()
    end_year = end_year or s.today.year
    http = CachedClient(s)
    inp = s.input_dir
    if source in (Source.roster, Source.local):
        from .collectors.local import load_roster
        typer.echo(f"roster: {load_roster(con, inp / 'authors.csv')} faculty")
    if source in (Source.publications, Source.local):
        from .collectors.local import load_scopus_publications
        p = inp / "publications.csv"
        p = p if p.exists() else inp / "publications.csv.zip"
        n, linked = load_scopus_publications(con, p)
        typer.echo(f"publications: {n} works, {linked} faculty authorships")
    if source in (Source.honors, Source.local):
        from .collectors.local import load_honors
        typer.echo(f"honors: {load_honors(con, inp / 'faculty_awards_matched.csv')}")
    if source == Source.openalex:
        from .collectors.openalex import resolve_author_ids
        typer.echo(f"openalex: {resolve_author_ids(con, http)}")
    if source == Source.openalex_works:
        from .collectors.openalex import collect_recent_works
        typer.echo(f"openalex works added: {collect_recent_works(con, http, start_year, max_calls)}")
    if source == Source.nsf:
        from .collectors.awards import collect_nsf
        typer.echo(f"nsf: {collect_nsf(con, http, start_year, end_year)} awards")
    if source == Source.nih:
        from .collectors.awards import collect_nih
        typer.echo(f"nih: {collect_nih(con, http, start_year, end_year)} projects")
    if source == Source.usaspending:
        from .collectors.awards import collect_usaspending
        typer.echo(f"usaspending: {collect_usaspending(con, http, max(start_year, end_year - 4), end_year, max_pages)} awards")
    if source == Source.orcid:
        from .collectors.awards import collect_orcid
        typer.echo(f"orcid: {collect_orcid(con, http)} funding records")
    if source == Source.grantsgov:
        from .opportunities.grantsgov import GrantsGovSource
        n = GrantsGovSource(http).collect(con, datetime.now().isoformat(timespec="seconds"),
                                          statuses=statuses, limit=limit)
        typer.echo(f"grants.gov: {n} opportunities")
    if source == Source.elsevier:
        from .collectors.elsevier import refresh_faculty
        typer.echo(f"elsevier: {refresh_faculty(con, http, start_year, max_calls, s.today)}")
    if source in (Source.publications, Source.local, Source.elsevier, Source.keywords):
        from .keywords import sync_from_columns
        typer.echo(f"keyword graph: {sync_from_columns(con)}")
    if source == Source.keywords_europepmc:
        from .collectors.keywords import backfill_europepmc
        typer.echo(f"europepmc keywords: {backfill_europepmc(con, http, max_calls)}")
    if source == Source.keywords_elsevier:
        from .collectors.keywords import backfill_elsevier
        typer.echo(f"elsevier keywords: {backfill_elsevier(con, http, max_calls)}")
    if source == Source.keywords_openalex:
        from .collectors.keywords import backfill_openalex
        typer.echo(f"openalex keywords: {backfill_openalex(con, http, max_calls)}")
    if source.value.startswith("keywords"):
        from .keywords import summary
        typer.echo(json.dumps(summary(con), indent=1))
    typer.echo(f"http: {http.fetches} fetched, {http.hits} from cache")
    http.close()


@app.command()
def resolve():
    """Entity resolution: link award PIs/co-PIs to faculty; fill the review queue."""
    from .resolve import resolve_awards
    _, con = _ctx()
    typer.echo(json.dumps(resolve_awards(con), indent=1))


@app.command()
def review(item_key: Optional[str] = typer.Argument(None), accept: Optional[str] = typer.Option(None, help="faculty_id"),
           reject: bool = False, limit: int = 30):
    """List open review items, or decide one: review '<key>' --accept F-xxx | --reject."""
    from .resolve import decide
    _, con = _ctx()
    if item_key:
        decide(con, item_key, None if reject else accept)
        typer.echo("recorded")
        return
    for r in con.execute("""SELECT q.item_key, q.person_name, q.confidence, q.reasons, f.display_name, f.department,
                                   q.candidate_faculty_id FROM review_queue q JOIN faculty f ON f.faculty_id=q.candidate_faculty_id
                            WHERE q.status='open' ORDER BY q.confidence DESC LIMIT ?""", (limit,)):
        typer.echo(f"{r['confidence']:.2f}  {r['item_key']}\n      -> {r['display_name']} ({r['department']}) "
                   f"{r['candidate_faculty_id']}\n      {'; '.join(json.loads(r['reasons']))}")


@app.command()
def embed(model: Optional[str] = typer.Option(None, help="one model: sentence-transformers name, 'lsa-256' or 'hashing'"),
          since_year: int = typer.Option(2015, help="embed publications from this year on")):
    """Embed publications, funded awards and opportunities with the dense model and the
    lexical (LSA) channel. Dense is incremental by text hash; LSA refits on the corpus."""
    from .embed import embed_all
    s, con = _ctx()
    models = [model] if model else [s.embed_model] + ([s.lexical_model] if s.lexical_model else [])
    for m in models:
        typer.echo(json.dumps(embed_all(con, s, m, since_year), indent=1))


@app.command()
def match(grant: str = typer.Option(..., "--grant", help="opportunity id, e.g. grantsgov:357578, or its number"),
          top: int = 20, rerank: str = typer.Option("auto", help="auto (ARC LLM if configured) | llm | heuristic | none | claude"),
          out: Optional[Path] = typer.Option(None, help="CSV path (default data/matches/<grant>.csv)"),
          copis: str = typer.Option("auto", help="co-PI suggestions: auto (multidisciplinary calls) | always | never")):
    """Rank faculty for one opportunity: hard filters -> retrieval -> rerank."""
    from .match import run_match
    s, con = _ctx()
    res = run_match(con, s, grant, top_n=top, rerank=rerank, suggest_copis=copis)
    path = out or s.data_dir / "matches" / f"{res.opp['opp_id'].replace(':', '_')}.csv"
    res.to_csv(path)
    typer.echo(res.summary())
    typer.echo(f"\nCSV: {path}   run_id: {res.run_id}")


@app.command()
def evaluate(ks: str = "5,10,20", min_year: int = 2016, max_awards: int = 400,
             mode: str = typer.Option("both", help="abstract|program|both"),
             split: Optional[str] = typer.Option(None, help="tune|test half (default: all)"),
             out: Optional[Path] = typer.Option(None, help="also write the JSON report here")):
    """Backtest: hold out historical NSF/NIH awards and check the PI's rank."""
    from .evaluate import backtest
    s, con = _ctx()
    rep = backtest(con, s, [int(k) for k in ks.split(",")], min_year, max_awards, mode, split)
    if out:
        out.write_text(json.dumps(rep, indent=1))
    typer.echo(json.dumps(rep, indent=1))


@app.command()
def opportunities(q: str = typer.Argument("", help="title search"), limit: int = 20):
    """List stored open opportunities."""
    s, con = _ctx()
    for r in con.execute("""SELECT opp_id, number, agency_code, close_date, title FROM opportunity
                            WHERE title LIKE ? AND (close_date IS NULL OR close_date >= ?)
                            ORDER BY close_date LIMIT ?""", (f"%{q}%", s.today.isoformat(), limit)):
        typer.echo(f"{r['opp_id']:<20} {r['number'] or '':<18} {r['agency_code'] or '':<12} {r['close_date'] or 'rolling':<10} {r['title'][:80]}")


@app.command()
def reparse():
    """Re-apply eligibility / limited-submission parsing to stored opportunities."""
    from .opportunities.base import reparse as _reparse
    _, con = _ctx()
    n = _reparse(con)
    ls = con.execute("SELECT COUNT(*) FROM opportunity WHERE limited_submission=1").fetchone()[0]
    cs = con.execute("SELECT COUNT(*) FROM opportunity WHERE career_stage IS NOT NULL").fetchone()[0]
    typer.echo(f"reparsed {n}: {ls} limited-submission, {cs} with career-stage rules")


@app.command()
def stats():
    """Row counts and resolution status."""
    _, con = _ctx()
    for t in ("faculty", "publication", "authorship", "award", "award_person", "review_queue", "honor",
              "opportunity", "embedding", "match_run"):
        typer.echo(f"{t:<14} {con.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0]}")
    for r in con.execute("SELECT match_status, COUNT(*) FROM award_person GROUP BY 1"):
        typer.echo(f"  award_person.{r[0]:<16} {r[1]}")
    typer.echo(f"  faculty with ORCID   {con.execute('SELECT COUNT(*) FROM faculty WHERE orcid IS NOT NULL').fetchone()[0]}")
    typer.echo(f"  faculty w/ OpenAlex  {con.execute('SELECT COUNT(*) FROM faculty WHERE openalex_id IS NOT NULL').fetchone()[0]}")


# ---------------------------------------------------------------- team builder
sol_app = typer.Typer(help="grants.gov solicitation JSON stores (open / closed)")
team_app = typer.Typer(help="grant team builder")
app.add_typer(sol_app, name="solicitations")
app.add_typer(team_app, name="team")


def _store(s):
    from .teams.solicitations import SolicitationStore
    return SolicitationStore(s.data_dir / "solicitations")


@sol_app.command("refresh")
def sol_refresh(limit: Optional[int] = typer.Option(None, help="max search hits to process"),
                check_amendments: bool = typer.Option(True, help="re-fetch held records whose search hit changed")):
    """Harvest grants.gov into the JSON stores; all-or-nothing; reports added / amended / archived."""
    from .http import CachedClient
    from .teams.solicitations import RefreshFailed, refresh
    s, con = _ctx()
    http = CachedClient(s)
    try:
        rep = refresh(_store(s), http, s.today, con, limit=limit, check_amendments=check_amendments)
    except RefreshFailed as e:
        typer.secho(str(e), fg="red", err=True)
        raise typer.Exit(1)
    finally:
        http.close()
    typer.echo(json.dumps(rep.as_dict(), indent=1))


@sol_app.command("seed")
def sol_seed():
    """Build the JSON stores from grants.gov responses already in the HTTP cache (offline)."""
    from .teams.solicitations import seed_from_cache
    s, _ = _ctx()
    typer.echo(json.dumps(seed_from_cache(_store(s), s.cache_dir, s.today).as_dict(), indent=1))


@sol_app.command("list")
def sol_list(q: str = typer.Argument(""), agency: str = "", program: str = "", due_to: Optional[str] = None,
             min_amount: Optional[float] = None, include_closed: bool = False, limit: int = 30):
    """Filter solicitations by keyword, agency, program area, due date and award amount."""
    s, _ = _ctx()
    for r in _store(s).search(q=q, agency=agency, program=program, due_to=due_to, min_amount=min_amount,
                              include_closed=include_closed, limit=limit):
        typer.echo(f"{r['number']:<20} v{r['version']:<3} {r.get('agency_code') or '':<10} "
                   f"{r.get('close_date') or 'rolling':<10} {r['title'][:70]}")


@team_app.command("build")
def team_build(number: str, version: Optional[int] = None,
               pin: list[str] = typer.Option([], help="faculty id to keep on the team (repeatable)"),
               exclude: list[str] = typer.Option([], help="faculty id to leave out (repeatable)"),
               fmt: str = typer.Option("md", help="md|json")):
    """Build a team end to end, auto-confirming the extracted requirements."""
    from .teams.export import to_json, to_markdown
    from .teams.pipeline import Orchestrator
    b = Orchestrator().build(number, version, pinned=pin, excluded=exclude)
    typer.echo(to_markdown(b) if fmt == "md" else to_json(b))


@team_app.command("show")
def team_show(build_id: str, fmt: str = typer.Option("md", help="md|json|progress")):
    from .teams.export import to_json, to_markdown
    from .teams.pipeline import Orchestrator
    b = Orchestrator().get(build_id)
    if fmt == "progress":
        for e in b["progress"] or []:
            typer.echo(f"{e['at']}  {e['stage']:<9} {e['status']:<8} {e['detail']}")
        return
    typer.echo(to_markdown(b) if fmt == "md" else to_json(b))


@team_app.command("list")
def team_list(number: Optional[str] = None):
    from .teams.pipeline import Orchestrator
    for b in Orchestrator().list_builds(number):
        typer.echo(f"{b['build_id']}  {b['created_at']}  {b['status']:<10} {'STALE ' if b['stale'] else ''}"
                   f"{'REVIEW ' if b['needs_review'] else ''}{b['opp_number']} v{b['opp_version']}  {b['opp_title'][:50]}")


@team_app.command("chat")
def team_chat(build_id: str, message: str):
    """Ask about a build, or request a membership change (re-runs selection with pinned members)."""
    from .teams.chat import answer
    from .teams.llm import LLM, BuildBudget
    from .teams.pipeline import Orchestrator
    o = Orchestrator()
    b = o.get(build_id)
    fac = {r[0]: r[1] for r in o.con().execute("SELECT faculty_id, display_name FROM faculty")}
    out = answer(b, message, fac, LLM(o.ts, BuildBudget.from_settings(o.ts)))
    if out.get("revision"):
        nid = o.revise(build_id, out["revision"]["add"], out["revision"]["remove"])
        typer.echo(f"revision built as {nid}: vtgrants team show {nid}")
    else:
        typer.echo(out["answer"])


@team_app.command("evaluate")
def team_evaluate(n: int = typer.Option(12, help="held-out positive cases"), runs: int = 5,
                  stability_cases: int = 3, split: str = "test"):
    """R33/R42: held-out funded teams, abstention negatives, stability, baselines, flip rates."""
    from .teams.evaluation import evaluate
    from .teams.settings import get_team_settings
    s, _ = _ctx()
    rep = evaluate(s, get_team_settings(), n=n, stability_cases=stability_cases, runs=runs, split=split)
    typer.echo(json.dumps(rep, indent=1, default=str))


@team_app.command("unavailable")
def team_unavailable(faculty_id: str, start: str, end: str, reason: str):
    """Record faculty unavailability (sabbatical, leave); team building will not propose them."""
    s, con = _ctx()
    con.execute("INSERT INTO faculty_unavailability VALUES (?,?,?,?) ON CONFLICT (faculty_id, start_date) DO UPDATE "
                "SET end_date=excluded.end_date, reason=excluded.reason", (faculty_id, start, end, reason))
    con.commit()
    typer.echo("recorded")


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000):
    """Run the FastAPI service layer (the Streamlit UI talks only to this)."""
    import uvicorn
    uvicorn.run("vtgrants.teams.api:app", host=host, port=port)


if __name__ == "__main__":
    app()
