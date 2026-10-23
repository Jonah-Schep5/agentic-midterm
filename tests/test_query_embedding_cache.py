"""Query embeddings are stored by their exact text (TEAM_CONSISTENCY.md L9): the ARC endpoint returns
slightly different vectors for the same text, which reordered near-tied evidence records, so the
first vector is kept and every later build reuses it."""
import sqlite3

import numpy as np

import vtgrants.embed as embed
from vtgrants.db import SCHEMA


class NoisyEmbedder:
    name = "noisy"

    def __init__(self):
        self.calls = 0

    def encode(self, texts):
        self.calls += 1
        return np.array([[1.0, 2.0, 3.0 + 1e-3 * self.calls] for _ in texts], dtype=np.float32)


def test_the_same_query_text_gets_the_same_vector(monkeypatch):
    con = sqlite3.connect(":memory:")
    con.executescript(SCHEMA)
    emb = NoisyEmbedder()
    monkeypatch.setattr(embed, "get_embedder", lambda model: emb)
    a = embed.embed_text_cached(con, "noisy", "opp", "statistical theory")
    b = embed.embed_text_cached(con, "noisy", "opp", "statistical theory")
    assert emb.calls == 1 and np.array_equal(a, b)                    # second build: no call, same vector
    c = embed.embed_text_cached(con, "noisy", "opp", "stochastic modeling")
    assert emb.calls == 2 and not np.array_equal(a, c)
    assert con.execute("SELECT COUNT(*) FROM embedding WHERE item_type='query'").fetchone()[0] == 2


def test_retrieval_embeds_competency_queries_through_the_cache(team_world, monkeypatch):
    from .teams_support import REQ, offline_settings
    from vtgrants.teams.pipeline import Orchestrator
    import vtgrants.teams.retrieval as retrieval
    seen = []
    real = retrieval.embed_text_cached
    monkeypatch.setattr(retrieval, "embed_text_cached", lambda con, m, t, text: seen.append(text) or real(con, m, t, text))
    s, store = team_world
    Orchestrator(s, offline_settings(), store=store).build("PD-16-1271", requirements=REQ)
    assert seen                                                       # field-derived queries go through it
