"""Team-builder settings. Everything a stakeholder might argue with (weights, caps, model
assignments) is configuration, never a prompt or a hidden model preference (R22, R28)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from urllib.parse import urlparse


def _f(env: str, default: float) -> float:
    v = os.getenv(env)
    return float(v) if v not in (None, "") else default


def _i(env: str, default: int) -> int:
    v = os.getenv(env)
    return int(v) if v not in (None, "") else default


def parse_weights(raw: str) -> dict[str, float]:
    out = {}
    for part in raw.split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip()] = float(v)
    total = sum(out.values()) or 1.0
    return {k: v / total for k, v in out.items()}


@dataclass
class ModelSpec:
    model: str
    family: str


@dataclass
class TeamSettings:
    # --- R22: stated, configurable weighting among contributor metrics
    weights: dict[str, float] = field(default_factory=lambda: parse_weights(
        os.getenv("VTGRANTS_TEAM_WEIGHTS", "h5=0.4,recency=0.3,quartile=0.3")))
    h5_cap: float = field(default_factory=lambda: _f("VTGRANTS_H5_CAP", 20.0))   # h5 at/above this scores 1.0
    # among equal-size teams the optimizer maximizes score + evidence: each covered competency adds its
    # coverage rubric level (2 or 3) times this many points (scores run 0-1000), so a core match outranks
    # a borderline one instead of losing on metrics alone (TEAM_CONSISTENCY.md L8); 0 = metrics only
    evidence_weight: int = field(default_factory=lambda: _i("VTGRANTS_EVIDENCE_WEIGHT", 50))
    recency_tau: float = field(default_factory=lambda: _f("VTGRANTS_RECENCY_TAU", 3.0))  # years
    # --- R18/R20 constraints
    default_max_personnel: int = field(default_factory=lambda: _i("VTGRANTS_MAX_PERSONNEL", 6))
    cost_per_member: float = field(default_factory=lambda: _f("VTGRANTS_COST_PER_MEMBER", 50_000.0))
    max_active_awards: int = field(default_factory=lambda: _i("VTGRANTS_MAX_ACTIVE_AWARDS", 4))
    max_per_department: int = field(default_factory=lambda: _i("VTGRANTS_MAX_PER_DEPARTMENT", 0))  # 0 = off
    # --- retrieval
    pool_size: int = field(default_factory=lambda: _i("VTGRANTS_POOL_SIZE", 20))
    items_per_query: int = field(default_factory=lambda: _i("VTGRANTS_ITEMS_PER_QUERY", 60))
    per_author_cap: int = field(default_factory=lambda: _i("VTGRANTS_PER_AUTHOR_CAP", 2))
    evidence_per_candidate: int = field(default_factory=lambda: _i("VTGRANTS_EVIDENCE_PER_CANDIDATE", 8))
    # keyword layer: each competency / topic query is expanded with up to `expansion_terms`
    # faculty keywords, and a keyword channel is fused with the embedding ranking at `keyword_weight`
    # (reciprocal-rank fusion; 0 turns the channel off). Classifier keywords scored below
    # `keyword_min_score` are ignored.
    expansion_terms: int = field(default_factory=lambda: _i("VTGRANTS_EXPANSION_TERMS", 8))
    keyword_weight: float = field(default_factory=lambda: _f("VTGRANTS_KEYWORD_WEIGHT", 0.5))
    keyword_min_score: float = field(default_factory=lambda: _f("VTGRANTS_KEYWORD_MIN_SCORE", 0.5))
    # --- R28: per-build budget, enforced in the service layer
    max_llm_calls: int = field(default_factory=lambda: _i("VTGRANTS_MAX_LLM_CALLS", 80))
    max_retrieval_calls: int = field(default_factory=lambda: _i("VTGRANTS_MAX_RETRIEVAL_CALLS", 60))
    max_cost_usd: float = field(default_factory=lambda: _f("VTGRANTS_MAX_COST_USD", 2.0))
    max_rounds: int = 3  # R28: deliberation capped at three rounds (not configurable upward)
    # --- full announcement text: grants.gov carries only a ~2 KB synopsis, so extraction also reads
    # the scope and eligibility sections of the full announcement (attachment or agency page)
    full_text: bool = field(default_factory=lambda: os.getenv("VTGRANTS_FULL_TEXT", "1") != "0")
    full_text_max_chars: int = field(default_factory=lambda: _i("VTGRANTS_FULL_TEXT_MAX_CHARS", 30000))
    # --- R40: share of production builds that also run the planted-error canary
    canary_rate: float = field(default_factory=lambda: _f("VTGRANTS_CANARY_RATE", 0.05))
    # --- R42: deliberation on the default path: auto (follow the last evaluation), on, off
    deliberation: str = field(default_factory=lambda: os.getenv("VTGRANTS_DELIBERATION", "auto"))
    # --- R27: ARC-hosted models, two families
    llm_base_url: str = field(default_factory=lambda: os.getenv("ARC_LLM_BASE_URL", ""))
    llm_api_key: str = field(default_factory=lambda: os.getenv("ARC_LLM_API_KEY", ""))
    allow_non_arc: bool = field(default_factory=lambda: os.getenv("VTGRANTS_ALLOW_NON_ARC_LLM", "0") == "1")
    model_a: ModelSpec = field(default_factory=lambda: ModelSpec(os.getenv("VTGRANTS_MODEL_A", ""),
                                                                 os.getenv("VTGRANTS_MODEL_A_FAMILY", "")))
    model_b: ModelSpec = field(default_factory=lambda: ModelSpec(os.getenv("VTGRANTS_MODEL_B", ""),
                                                                 os.getenv("VTGRANTS_MODEL_B_FAMILY", "")))
    # Roles whose replies are tightly schema-bound and checked by code afterwards run with the
    # models' thinking switched off (an order of magnitude faster on ARC). The drafter is among
    # them: with thinking on it could spend its whole output budget reasoning and return nothing.
    no_thinking_roles: frozenset[str] = field(default_factory=lambda: frozenset(
        r.strip() for r in os.getenv("VTGRANTS_NO_THINKING_ROLES", "coverage_judge,rewriter,writer,drafter,reranker").split(",")
        if r.strip()))
    # Roles that keep thinking but with a capped effort ("role:low|medium|high"). GLM honours
    # `reasoning_effort`; uncapped, its critic and support judge spent 10-16k tokens (5-16 min) per
    # call and often returned no answer at all. DeepSeek ignores it (use no_thinking_roles there).
    # The extractors are capped too: on a full announcement (~22k characters) GLM at full effort
    # reasoned for 400 s, spent its whole 16k-token output budget and returned nothing; at `low` it
    # returned the requirement set in 20 s.
    reasoning_effort: dict[str, str] = field(default_factory=lambda: dict(
        p.split(":", 1) for p in (x.strip() for x in os.getenv(
            "VTGRANTS_REASONING_EFFORT", "critic:low,support_judge:low,extractor_a:low,extractor_b:low").split(","))
        if ":" in p))
    # Wall-clock cap on one LLM call, however steadily it streams; a call that hits it fails and the
    # stage falls back as for any other model failure.
    llm_call_timeout_s: float = field(default_factory=lambda: _f("VTGRANTS_LLM_CALL_TIMEOUT_S", 240.0))
    # Per-role overrides ("role:seconds"). Extraction keeps full reasoning, and GLM's extraction
    # takes 70-250 s, so it gets more room than the capped roles.
    llm_role_timeouts: dict[str, float] = field(default_factory=lambda: {
        k: float(v) for k, v in (p.split(":", 1) for p in (x.strip() for x in os.getenv(
            "VTGRANTS_LLM_ROLE_TIMEOUTS", "extractor_a:480,extractor_b:480").split(",")) if ":" in p)})

    def call_timeout(self, role: str) -> float:
        return self.llm_role_timeouts.get(role, self.llm_call_timeout_s)
    # Coverage-judge calls are independent per candidate, so they run concurrently.
    judge_workers: int = field(default_factory=lambda: _i("VTGRANTS_JUDGE_WORKERS", 4))
    # a span's first support verdict is the majority of this many judge calls (distinct seeds, rotated
    # pair order, `support_vote_temperature`), so one borderline call does not decide it; 1 = single call
    support_votes: int = field(default_factory=lambda: _i("VTGRANTS_SUPPORT_VOTES", 3))
    support_vote_temperature: float = field(default_factory=lambda: _f("VTGRANTS_SUPPORT_VOTE_TEMPERATURE", 0.5))
    price_in_per_mtok: float = field(default_factory=lambda: _f("VTGRANTS_PRICE_IN_PER_MTOK", 0.0))
    price_out_per_mtok: float = field(default_factory=lambda: _f("VTGRANTS_PRICE_OUT_PER_MTOK", 0.0))
    seed: int = 0

    def llm_problems(self) -> list[str]:
        """Reasons the LLM path is unavailable; empty when two ARC families are configured."""
        p = []
        if not self.llm_base_url or not self.llm_api_key:
            p.append("ARC LLM endpoint not configured (ARC_LLM_BASE_URL / ARC_LLM_API_KEY)")
        elif not self.allow_non_arc and not (urlparse(self.llm_base_url).hostname or "").endswith("arc.vt.edu"):
            p.append(f"LLM endpoint {self.llm_base_url} is not ARC-hosted (R27)")
        if not (self.model_a.model and self.model_b.model):
            p.append("two models not configured (VTGRANTS_MODEL_A / VTGRANTS_MODEL_B)")
        elif not self.model_a.family or self.model_a.family == self.model_b.family:
            p.append("models A and B must name two different families (R27)")
        return p


def get_team_settings() -> TeamSettings:
    from ..config import PROJECT_ROOT  # noqa: F401  (loads .env)
    return TeamSettings()
