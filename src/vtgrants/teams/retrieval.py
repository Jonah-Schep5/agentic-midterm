"""Candidate retrieval for team building.

- Queries come from the confirmed requirement set's own fields (one per competency, the topic
  areas, the full solicitation). An LLM rewrite, when available, is one more variant and never
  replaces them (Issue 4).
- Each query ranks publication/award evidence; a per-author cap stops a prolific author from
  filling the list (Issue 1). Candidates are taken round-robin across queries, so every
  competency contributes its own best matches and a specialist is not truncated (Issue 3).
- Competency and topic queries are expanded with the faculty's own keywords (the keyword layer
  of the graph): phrases of the query that are faculty keywords, plus keywords that recur across
  the query's best first-pass matches. The expanded text is embedded again, and a keyword channel
  (publications carrying those keywords) is fused with the embedding ranking by reciprocal rank.
  This bridges solicitation wording and the terms researchers actually use.
- Similarity only decides who enters the pool; fitness is computed later in code.
- The pool is returned in canonical order (sorted faculty id) before any model sees it (R30).
"""
from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
from dataclasses import dataclass, field
from datetime import date

import numpy as np

from ..config import Settings
from ..eligibility import PI_ELIGIBLE_DEFAULT, opportunity_rules
from ..embed import embed_query, embed_text_cached, opp_text
from ..keywords import tokens as keyword_tokens
from .graph import Graph, KeywordIndex
from .llm import LLM, BuildBudget, untrusted
from .schemas import RequirementSet
from .settings import TeamSettings

log = logging.getLogger(__name__)
NON_FACULTY_STAGES = {"postdoc", "other"}  # ASSUMPTION: teams are built from faculty, not postdocs
REWRITE_VERSION = "rewrite-v1"


@dataclass
class Query:
    name: str
    kind: str          # competency | topic | solicitation | rewrite
    text: str
    competency_id: str | None = None
    expansion: list[str] = field(default_factory=list)   # faculty keywords used by the keyword channel
    expanded_text: str = ""                               # text embedded after expansion ("" = not expanded)


@dataclass
class Retrieval:
    pool: list[str]
    queries: list[Query]
    per_query: dict[str, list[str]]                  # query name -> faculty in retrieval order
    evidence: dict[str, list[str]]                   # faculty -> record ids (for the coverage judge)
    item_sims: dict[str, dict[str, float]]           # query name -> record id -> similarity
    exclusions: dict[str, str]
    pi_eligible: set[str]
    opp_level_exclusion: str | None
    opp_flags: list[str]
    channels: list[str]
    degraded: list[str] = field(default_factory=list)

    def log(self) -> dict:
        return {"pool": self.pool, "queries": [q.__dict__ for q in self.queries],
                "per_query_top": {k: v[:10] for k, v in self.per_query.items()},
                "evidence": self.evidence, "channels": self.channels,
                "excluded_count": len(self.exclusions), "exclusions": self.exclusions,
                "opp_level_exclusion": self.opp_level_exclusion}


def _can_embed(model: str, s: Settings) -> bool:
    if model.startswith("hashing"):
        return True
    if model.startswith("lsa-"):
        return (s.vector_dir / f"{model}.pkl").exists()
    if model.startswith("arc:"):
        import os
        return bool((os.getenv("ARC_EMBED_BASE_URL") or os.getenv("ARC_LLM_BASE_URL"))
                    and (os.getenv("ARC_EMBED_API_KEY") or os.getenv("ARC_LLM_API_KEY")))
    try:
        import sentence_transformers  # noqa: F401
        return True
    except ImportError:
        return False


def _parts(idx):
    return list(idx.parts) if hasattr(idx, "parts") else [(idx, 1.0)]


def opp_row(rec: dict) -> dict:
    """The record in the shape eligibility.opportunity_rules expects."""
    return {**rec, "applicant_types": json.dumps(rec.get("applicant_types") or []), "career_stage": None,
            "limited_submission": 0, "opp_id": f"grantsgov:{rec['opportunity_id']}"}


def _rewrite_input(rec: dict, rs: RequirementSet) -> str:
    return untrusted("solicitation", f"{rec['title']}\n{(rec.get('description') or '')[:3000]}") + \
        "\nCompetencies: " + "; ".join(c.name for c in rs.competencies)


def rewrite_key(llm: LLM, rec: dict, rs: RequirementSet) -> str:
    """What the rewrite depends on: prompt version, rewriter model and its input. Builds with the same
    key reuse the earlier rewrite, since a fresh one changes the pool and evidence, and so the team."""
    raw = json.dumps([REWRITE_VERSION, llm.spec("rewriter").model, _rewrite_input(rec, rs)])
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def rewrite_query(llm: LLM, rec: dict, rs: RequirementSet) -> str | None:
    from pydantic import BaseModel

    class Out(BaseModel):
        query: str

    sysm = ("Rewrite a grant solicitation into one search query (15-40 words of technical research terms) "
            "for finding faculty publications whose authors could do the work. Return {\"query\": str}.")
    return llm.json_call("rewriter", REWRITE_VERSION, sysm, _rewrite_input(rec, rs), Out).query.strip() or None


# ------------------------------------------------------------------ keyword expansion
EXPANDED = ("competency", "topic")   # query kinds that get keyword expansion
PRF_SEEDS = 30                       # best-matching publications that vote for expansion keywords
PRF_PER_AUTHOR = 3                   # ...at most this many from one faculty member
RRF_K = 60                           # reciprocal-rank fusion constant (standard value)


QUERY_WORDS = {"expertise", "expert", "mechanism", "disease", "study", "focus", "impact", "patient",
               "clinical", "measuring", "measurement", "conducting", "designing", "generation", "concept"}


def _usable(kw: KeywordIndex, kid: str, max_df: int) -> bool:
    from .extract import BOILERPLATE, EDGE_STOP, GENERIC
    words = kid.split()
    df = len(kw.postings.get(kid, ()))
    if not 2 <= df <= max_df:
        return False
    if words[0] in EDGE_STOP or words[-1] in EDGE_STOP:
        return False
    if len(words) > 1:
        return True
    # a single word must be a rare, specific term ("ivermectin"), not query or proposal vocabulary
    generic = BOILERPLATE | GENERIC | {g.rstrip("s") for g in GENERIC} | QUERY_WORDS
    return words[0] not in generic and df <= max(3, max_df // 6)


def expansion_terms(kw: KeywordIndex, text: str, seeds: list[str], fac_of: dict[str, set[str]],
                    k: int) -> tuple[list[str], list[str]]:
    """Faculty keywords for one query, as (all terms, terms not already in the query text), best first.

    1. Phrases of the query text that are themselves faculty keywords (exact, normalized).
    2. Keywords that recur across the query's best-matching publications (pseudo-relevance
       feedback), weighted by rank and rarity. A keyword must sit on those publications of at
       least two different faculty members, and one author contributes at most PRF_PER_AUTHOR
       publications, so a single author's own topics cannot pull the query off course."""
    if k <= 0 or not kw.n_pubs:
        return [], []
    max_df = max(3, int(0.03 * kw.n_pubs))   # keywords on >3% of papers ("humans", "article") carry no signal
    toks = keyword_tokens(text)
    in_text: dict[str, float] = {}
    for n in (4, 3, 2, 1):
        for i in range(len(toks) - n + 1):
            kid = " ".join(toks[i:i + n])
            if kid in kw.postings and _usable(kw, kid, max_df) and not any(kid in o for o in in_text):
                in_text[kid] = n * kw.idf(kid)
    votes: dict[str, float] = {}
    voters: dict[str, set[str]] = {}   # keyword -> faculty whose seed publications carry it
    per_author: dict[str, int] = {}
    used = 0
    for rank, item in enumerate(seeds):
        if used >= PRF_SEEDS:
            break
        if item not in kw.by_pub:
            continue
        authors = fac_of.get(item, set())
        if authors and all(per_author.get(a, 0) >= PRF_PER_AUTHOR for a in authors):
            continue
        for a in authors:
            per_author[a] = per_author.get(a, 0) + 1
        used += 1
        for kid in kw.by_pub[item]:
            votes[kid] = votes.get(kid, 0.0) + 1.0 / (10 + rank)
            voters.setdefault(kid, set()).update(authors or {item})
    fed = sorted(((v * kw.idf(kid), kid) for kid, v in votes.items()
                  if len(voters[kid]) >= 2 and kid not in in_text and _usable(kw, kid, max_df)),
                 key=lambda x: (-x[0], x[1]))
    lexical = [kid for kid, _ in sorted(in_text.items(), key=lambda x: (-x[1], x[0]))]
    extra = [kid for _, kid in fed][:max(0, k - len(lexical))]
    return (lexical + extra)[:k], extra


def keyword_scores(kw: KeywordIndex, terms: list[str], allowed: set[str]) -> dict[str, float]:
    """Keyword channel: an item scores the idf-weighted share of the query's terms it carries."""
    out: dict[str, float] = {}
    for kid in terms:
        w = kw.idf(kid)
        for item in kw.postings.get(kid, ()):
            if item in allowed:
                out[item] = out.get(item, 0.0) + w
    return out


def rrf(dense: dict[str, float], kwd: dict[str, float], weight: float) -> dict[str, float]:
    """Reciprocal-rank fusion: scale-free, so cosine similarities and keyword weights need no calibration."""
    out = {item: 1.0 / (RRF_K + r) for r, (item, _) in
           enumerate(sorted(dense.items(), key=lambda kv: (-kv[1], kv[0])), 1)}
    for r, (item, _) in enumerate(sorted(kwd.items(), key=lambda kv: (-kv[1], kv[0])), 1):
        out[item] = out.get(item, 0.0) + weight / (RRF_K + r)
    return out


def build_queries(rec: dict, rs: RequirementSet, rewrite: str | None) -> list[Query]:
    qs = [Query(f"competency:{c.id}", "competency", f"{c.name}. {c.description}".strip(". "), c.id)
          for c in rs.competencies]
    topics = "; ".join(str(t.value) for t in rs.topic_areas if t.value)
    if topics:
        qs.append(Query("topics", "topic", topics))
    qs.append(Query("solicitation", "solicitation", ""))      # the stored solicitation vector
    if rewrite:
        qs.append(Query("rewrite", "rewrite", rewrite))
    return qs


def retrieve(con: sqlite3.Connection, s: Settings, ts: TeamSettings, graph: Graph, rec: dict,
             rs: RequirementSet, budget: BuildBudget, rewrite: str | None = None,
             as_of: str | None = None, exclude_items: set[str] | None = None,
             user_excluded: set[str] = frozenset(), force_include: set[str] = frozenset()) -> Retrieval:
    from ..match import get_index
    idx = get_index(con, s)
    degraded: list[str] = []
    rules = opportunity_rules(opp_row(rec), s.today if as_of is None else date.fromisoformat(as_of))
    allowed = set(rs.pi_allowed_stages) if rs.pi_allowed_stages else PI_ELIGIBLE_DEFAULT
    exclusions: dict[str, str] = {}
    pi_eligible: set[str] = set()
    for fid, f in idx.faculty.items():
        stage = f["career_stage"] or "other"
        if rules.opp_level_exclusion:
            exclusions[fid] = rules.opp_level_exclusion
        elif stage in NON_FACULTY_STAGES:
            exclusions[fid] = f"'{f['rank']}' is not a faculty appointment (team pool is faculty only)"
        elif fid in user_excluded:
            exclusions[fid] = "removed by the user"
        elif as_of and f.get("hire_date") and f["hire_date"] > as_of:
            exclusions[fid] = f"hired {f['hire_date']}, after the as-of date {as_of}"
        else:
            why = graph.unavailable(fid)
            if why:
                exclusions[fid] = why
        if fid not in exclusions and stage in allowed:
            pi_eligible.add(fid)

    queries = build_queries(rec, rs, rewrite)
    opp_id = f"grantsgov:{rec['opportunity_id']}"
    sims: dict[str, dict[str, float]] = {}
    fac_of: dict[str, set[str]] = {}
    item_date: dict[str, str] = {}
    channels = []
    from ..embed import stored_name
    if stored_name(s.embed_model) not in [p.model for p, _ in _parts(idx)]:
        degraded.append(f"dense embedding model {stored_name(s.embed_model)} has no stored vectors "
                        "(run `vtgrants embed`): retrieval uses the lexical channel only")
    for part, w in _parts(idx):
        channels.append(part.model)
        for i, item in enumerate(part.item_ids):
            fac_of.setdefault(item, set()).add(part.fids[part.item_fac[i]])
            item_date[item] = part.item_date[i]
    def dense(q: Query, text: str) -> dict[str, float]:
        budget.charge_retrieval()
        blended: dict[str, float] = {}
        wsum: dict[str, float] = {}
        for part, w in _parts(idx):
            if q.kind == "solicitation":
                stored = con.execute("SELECT 1 FROM embedding WHERE model=? AND item_type='opp' AND item_id=?",
                                     (part.model, opp_id)).fetchone()
                if not stored and not _can_embed(part.model, s):
                    continue
                vec = embed_query(con, part.model, "opp", opp_id, opp_text(
                    {"title": rec["title"], "program": rec.get("program"), "description": rec.get("description")}))
            elif _can_embed(part.model, s):
                vec = embed_text_cached(con, part.model, "opp", text)
            else:
                if f"no query encoder for {part.model}" not in " ".join(degraded):
                    degraded.append(f"no query encoder for {part.model} (sentence-transformers not installed, "
                                    "or the ARC embedding endpoint is not configured): "
                                    "field-derived queries use the other channel only")
                continue
            if not len(part.V):
                continue
            v = part.V @ (vec / (np.linalg.norm(vec) or 1.0))
            for item, sim in zip(part.item_ids, v):
                blended[item] = blended.get(item, 0.0) + w * float(sim)
                wsum[item] = wsum.get(item, 0.0) + w
        return {k: blended[k] / wsum[k] for k in blended}

    def usable_item(item: str) -> bool:  # held-out evaluation items never seed or enter anything
        return not (exclude_items and item in exclude_items) and not (as_of and item_date.get(item, "") >= as_of)

    kw = graph.keywords() if ts.expansion_terms > 0 else None
    if kw is not None and not kw.n_pubs:
        degraded.append("keyword graph is empty (run `vtgrants collect keywords`): queries are not expanded")
        kw = None
    allowed = {it for it in fac_of if usable_item(it)}
    for q in queries:
        sims[q.name] = dense(q, q.text)
        if kw is None or q.kind not in EXPANDED:
            continue
        seeds = [it for it, _ in sorted(sims[q.name].items(), key=lambda kv: (-kv[1], kv[0]))[:4 * PRF_SEEDS]
                 if usable_item(it)]
        terms, extra = expansion_terms(kw, q.text, seeds, fac_of, ts.expansion_terms)
        q.expansion = [kw.display[t] for t in terms]
        if extra:  # second embedding pass in the researchers' own vocabulary
            q.expanded_text = f"{q.text}. Related research keywords: " + "; ".join(kw.display[t] for t in extra)
            sims[q.name] = dense(q, q.expanded_text)
        if terms and ts.keyword_weight > 0:
            sims[q.name] = rrf(sims[q.name], keyword_scores(kw, terms, allowed), ts.keyword_weight)

    per_query: dict[str, list[str]] = {}
    for q in queries:
        ranked = sorted(sims[q.name].items(), key=lambda kv: (-kv[1], kv[0]))
        taken: dict[str, int] = {}
        order: list[str] = []
        n_items = 0
        for item, _ in ranked:
            if exclude_items and item in exclude_items:
                continue
            if as_of and item_date.get(item, "") >= as_of:
                continue
            for fid in sorted(fac_of.get(item, ())):
                if fid in exclusions or taken.get(fid, 0) >= ts.per_author_cap:
                    continue
                taken[fid] = taken.get(fid, 0) + 1
                if fid not in order:
                    order.append(fid)
            n_items += 1
            if n_items >= ts.items_per_query:
                break
        per_query[q.name] = order

    pool: list[str] = []
    depth = 0
    while len(pool) < ts.pool_size and any(depth < len(v) for v in per_query.values()):
        for q in queries:
            lst = per_query[q.name]
            if depth < len(lst) and lst[depth] not in pool:
                pool.append(lst[depth])
                if len(pool) >= ts.pool_size:
                    break
        depth += 1
    for fid in sorted(force_include):  # user-retained members enter the pool whatever their rank
        if fid not in exclusions and fid not in pool and fid in idx.faculty:
            pool.append(fid)

    evidence: dict[str, list[str]] = {}
    for fid in pool:
        items = [it for it, fs in fac_of.items() if fid in fs and not (exclude_items and it in exclude_items)
                 and not (as_of and item_date.get(it, "") >= as_of)]
        chosen: list[str] = []
        for q in queries:  # each query's best items for this person, competencies first
            for it in sorted(items, key=lambda it: (-sims[q.name].get(it, -1), it))[:2]:
                if it not in chosen:
                    chosen.append(it)
        evidence[fid] = chosen[:ts.evidence_per_candidate]
    return Retrieval(sorted(pool), queries, per_query, evidence, sims, exclusions, pi_eligible & set(pool),
                     rules.opp_level_exclusion, rules.flags, channels, degraded)


def query_publications(graph: Graph, budget: BuildBudget, faculty_id: str, pool: set[str], limit: int = 5,
                       contains: str = "") -> list[dict]:
    """Read-only tool for the team builder (routed through the orchestrator)."""
    budget.charge_retrieval()
    if faculty_id not in pool:
        return []
    out = []
    for pid in sorted(graph.pubs_of(faculty_id), reverse=True):
        r = graph.record(pid)
        if r and (not contains or contains.lower() in f"{r['title']} {r['abstract']}".lower()):
            out.append({"record_id": pid, "title": r["title"], "year": r["year"], "abstract": r["abstract"][:600]})
    return sorted(out, key=lambda r: (-(r["year"] or 0), r["record_id"]))[:limit]
