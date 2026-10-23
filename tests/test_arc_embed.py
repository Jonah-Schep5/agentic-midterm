"""ARC embeddings (Qwen3-Embedding-4B via the OpenAI-compatible /api/v1/embeddings endpoint),
checked against a mock ARC server: request shape, batching, ordering, normalization, retries,
query instruction, dimension naming, and embed_all storing the vectors incrementally."""
import json

import httpx
import numpy as np
import pytest

from vtgrants.embed import ArcEmbedder, QWEN_QUERY_PREFIX, stored_name, with_role


BASE = "https://llm-api.arc.vt.edu/api/v1"


def mock_arc(log, fail_first=0, dim=8):
    state = {"n": 0}

    def handler(req: httpx.Request):
        state["n"] += 1
        if state["n"] <= fail_first:
            return httpx.Response(503, json={"error": "busy"})
        body = json.loads(req.content)
        log.append((str(req.url), req.headers["authorization"], body))
        data = [{"index": i, "object": "embedding",
                 "embedding": [float(len(t) + k) for k in range(body.get("dimensions") or dim)]}
                for i, t in enumerate(body["input"])]
        return httpx.Response(200, json={"object": "list", "data": list(reversed(data)), "model": body["model"]})
    return httpx.MockTransport(handler)


def test_request_shape_batching_and_normalization():
    log = []
    e = ArcEmbedder("arc:Qwen3-Embedding-4B", BASE, "k123", batch_size=2, transport=mock_arc(log))
    v = e.encode(["a", "bb", "ccc"])
    assert [u for u, _, _ in log] == [f"{BASE}/embeddings"] * 2           # 3 texts, batches of 2
    assert log[0][1] == "Bearer k123" and log[0][2]["model"] == "Qwen3-Embedding-4B"
    assert log[0][2]["input"] == ["a", "bb"] and "dimensions" not in log[0][2]
    assert v.shape == (3, 8) and e.dim == 8 and e.name == "arc:Qwen3-Embedding-4B"
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0)
    # results are re-ordered by index even when the server returns them reversed
    assert v[0][0] < v[1][0] < v[2][0]


def test_dimensions_retries_and_guards(monkeypatch):
    log = []
    e = ArcEmbedder("arc:Qwen3-Embedding-4B", BASE, "k", dimensions=4, transport=mock_arc(log, fail_first=1))
    monkeypatch.setattr("time.sleep", lambda s: None)
    v = e.encode(["x"])
    # ARC rejects `dimensions` for this model, so the full vector is requested and truncated locally
    assert v.shape == (1, 4) and "dimensions" not in log[0][2] and e.name == "arc:Qwen3-Embedding-4B:d4"
    assert np.isclose(np.linalg.norm(v[0]), 1.0)
    with pytest.raises(RuntimeError, match="not ARC-hosted"):
        ArcEmbedder("arc:Qwen3-Embedding-4B", "https://api.example.com/v1", "k")
    with pytest.raises(RuntimeError, match="ARC_EMBED_BASE_URL"):
        ArcEmbedder("arc:Qwen3-Embedding-4B", "", "")
    monkeypatch.setenv("VTGRANTS_EMBED_DIMENSIONS", "1024")
    assert stored_name("arc:Qwen3-Embedding-4B") == "arc:Qwen3-Embedding-4B:d1024"
    assert stored_name("lsa-256") == "lsa-256"


def test_over_long_input_is_split_and_truncated_not_fatal():
    calls = []

    def handler(req):
        body = json.loads(req.content)
        calls.append([len(t) for t in body["input"]])
        if any(len(t) > 3000 for t in body["input"]):
            return httpx.Response(400, json={"error": {"message": "This model's maximum context length is 8192 tokens."}})
        return httpx.Response(200, json={"data": [{"index": i, "embedding": [1.0, float(len(t))]}
                                                  for i, t in enumerate(body["input"])]})
    e = ArcEmbedder("arc:Qwen3-Embedding-4B", BASE, "k", batch_size=4, transport=httpx.MockTransport(handler))
    v = e.encode(["short", "x" * 20000, "also short"])
    assert v.shape == (3, 2)
    assert max(calls[0]) == ArcEmbedder.MAX_CHARS            # capped before sending
    assert calls[-1][0] <= 3000                                # the long one was halved until it fit


def test_query_instruction_only_on_solicitations():
    assert with_role("arc:Qwen3-Embedding-4B", "opp", "q").startswith(QWEN_QUERY_PREFIX)
    assert with_role("arc:Qwen3-Embedding-4B", "pub", "doc") == "doc"


def test_embed_all_with_arc(settings, monkeypatch):
    """End to end: the fixture corpus embedded through the mock ARC endpoint, then incremental."""
    from vtgrants import embed as E
    from vtgrants.collectors.local import load_roster, load_scopus_publications
    from vtgrants.db import connect
    from tests.conftest import FIX
    log = []
    arc = ArcEmbedder("arc:Qwen3-Embedding-4B", BASE, "k", batch_size=16, transport=mock_arc(log))
    monkeypatch.setattr(E, "get_embedder", lambda m: arc)
    con = connect(settings.db_path)
    load_roster(con, FIX / "authors.csv")
    load_scopus_publications(con, FIX / "publications.csv")
    out = E.embed_all(con, settings, "arc:Qwen3-Embedding-4B")
    assert out["model"] == "arc:Qwen3-Embedding-4B" and out["embedded_now"] > 50
    assert con.execute("SELECT DISTINCT dim FROM embedding WHERE model=?", (out["model"],)).fetchall()[0][0] == 8
    n = len(log)
    assert E.embed_all(con, settings, "arc:Qwen3-Embedding-4B")["embedded_now"] == 0 and len(log) == n
