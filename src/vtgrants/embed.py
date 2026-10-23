"""Embeddings for publications, funded awards and opportunities, stored in SQLite
(float32 BLOBs) and re-computed only when an item's text changes."""
from __future__ import annotations

import hashlib
import logging
import os
import re
import sqlite3
from functools import lru_cache
from typing import Protocol

import numpy as np

from .config import Settings

log = logging.getLogger(__name__)

HASHING_MODEL = "hashing-2048"  # dependency-light, deterministic; used in tests and as fallback


class Embedder(Protocol):
    name: str
    dim: int

    def encode(self, texts: list[str]) -> np.ndarray: ...


class HashingEmbedder:
    """Bag-of-words hashing + L2 norm. Weak but fast and deterministic (tests/CI)."""
    name = HASHING_MODEL
    dim = 2048

    def __init__(self):
        from sklearn.feature_extraction.text import HashingVectorizer
        self.v = HashingVectorizer(n_features=self.dim, stop_words="english", alternate_sign=False,
                                   norm="l2", ngram_range=(1, 2))

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.v.transform(texts).toarray().astype(np.float32)


class STEmbedder:
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer
        self.name = model_name
        self.m = SentenceTransformer(model_name, device="cpu")
        self.m.max_seq_length = 384
        self.dim = (getattr(self.m, "get_embedding_dimension", None) or self.m.get_sentence_embedding_dimension)()

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.m.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=len(texts) > 500,
                             convert_to_numpy=True).astype(np.float32)


class LSAEmbedder:
    """Lexical channel: TF-IDF (uni+bigrams) -> TruncatedSVD. Captures exact technical terms
    ('Krylov', 'model reduction') that a small dense model blurs. Fitted on the local corpus."""

    def __init__(self, name: str, path):
        import pickle
        self.name = name
        self.dim = int(name.split("-")[1])
        self.path = path
        self.pipe = pickle.load(open(path, "rb")) if path.exists() else None

    def fit(self, texts: list[str]) -> None:
        import pickle
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.pipeline import make_pipeline
        self.pipe = make_pipeline(
            TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=2, max_df=0.3, ngram_range=(1, 2),
                            max_features=200_000),
            TruncatedSVD(self.dim, random_state=0))
        self.pipe.fit(texts)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        pickle.dump(self.pipe, open(self.path, "wb"))

    def encode(self, texts: list[str]) -> np.ndarray:
        if self.pipe is None:
            raise RuntimeError(f"{self.name} not fitted; run `vtgrants embed --model {self.name}`")
        v = self.pipe.transform(texts).astype(np.float32)
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


ARC_PREFIX = "arc:"


class ContextTooLong(RuntimeError):
    pass


class ArcEmbedder:
    """Embedding model served by VT ARC through the OpenAI-compatible endpoint
    POST {ARC_EMBED_BASE_URL}/embeddings (https://llm-api.arc.vt.edu/api/v1/embeddings).

    Model names are written `arc:<served model id>`, e.g. `arc:Qwen3-Embedding-4B` (2560-d,
    ~1.3 s per 32 abstracts, verified 2026-10-07). With VTGRANTS_EMBED_DIMENSIONS set, vectors
    are truncated here (ARC rejects the `dimensions` parameter for this model) and the stored
    model name records the size, so vectors of different sizes never mix. The key is sent as a
    header only; vectors are L2-normalized here."""

    def __init__(self, model: str, base_url: str, api_key: str, dimensions: int | None = None,
                 batch_size: int = 32, transport=None):
        import httpx
        from urllib.parse import urlparse
        if not base_url or not api_key:
            raise RuntimeError(f"{model}: set ARC_EMBED_BASE_URL (or ARC_LLM_BASE_URL) and ARC_EMBED_API_KEY "
                               "(or ARC_LLM_API_KEY) in .env")
        host = urlparse(base_url).hostname or ""
        if not host.endswith("arc.vt.edu") and os.getenv("VTGRANTS_ALLOW_NON_ARC_LLM", "0") != "1":
            raise RuntimeError(f"{model}: embedding endpoint {base_url} is not ARC-hosted")
        self.served = model[len(ARC_PREFIX):]
        self.dimensions = dimensions
        self.name = model + (f":d{dimensions}" if dimensions else "")
        self.batch_size = batch_size
        self.url = base_url.rstrip("/") + "/embeddings"
        self.http = httpx.Client(timeout=180, transport=transport,
                                 headers={"Authorization": f"Bearer {api_key}", "Accept": "application/json"})
        self.dim = dimensions or 0

    def _post(self, texts: list[str]) -> list[list[float]]:
        import httpx
        from tenacity import Retrying, retry_if_exception, stop_after_attempt, wait_exponential
        # ARC rejects the `dimensions` parameter, so truncation (if configured) happens in encode()
        body = {"model": self.served, "input": texts, "encoding_format": "float"}

        def retryable(e):
            return isinstance(e, httpx.TransportError) or (
                isinstance(e, httpx.HTTPStatusError) and e.response.status_code in (429, 500, 502, 503, 504))
        for attempt in Retrying(retry=retry_if_exception(retryable), stop=stop_after_attempt(6),
                                wait=wait_exponential(multiplier=2, min=2, max=60), reraise=True):
            with attempt:
                r = self.http.post(self.url, json=body)
                if r.status_code == 400 and "context length" in r.text:
                    raise ContextTooLong(r.text[:300])
                if r.status_code >= 400 and r.status_code not in (429, 500, 502, 503, 504):
                    raise RuntimeError(f"ARC embeddings {r.status_code}: {r.text[:300]}")
                r.raise_for_status()
                data = sorted(r.json()["data"], key=lambda d: d["index"])
        return [d["embedding"] for d in data]

    MAX_CHARS = 12_000  # ARC serves this model with an 8192-token limit per input

    def _post_fitting(self, texts: list[str]) -> list[list[float]]:
        """Split the batch, then halve the one text, until every input fits the context limit."""
        try:
            return self._post(texts)
        except ContextTooLong:
            if len(texts) > 1:
                mid = len(texts) // 2
                return self._post_fitting(texts[:mid]) + self._post_fitting(texts[mid:])
            log.warning("embedding input of %d chars over the context limit; truncating", len(texts[0]))
            return self._post_fitting([texts[0][:len(texts[0]) // 2]])

    def encode(self, texts: list[str]) -> np.ndarray:
        out = []
        texts = [t[:self.MAX_CHARS] for t in texts]
        for i in range(0, len(texts), self.batch_size):
            out.extend(self._post_fitting(texts[i:i + self.batch_size]))
        v = np.asarray(out, dtype=np.float32)
        if self.dimensions and len(v):
            v = v[:, :self.dimensions]  # Matryoshka truncation: Qwen3-Embedding is trained for prefix vectors
        if len(v):
            self.dim = v.shape[1]
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


def arc_embedder(model: str) -> ArcEmbedder:
    dims = os.getenv("VTGRANTS_EMBED_DIMENSIONS")
    return ArcEmbedder(model,
                       os.getenv("ARC_EMBED_BASE_URL") or os.getenv("ARC_LLM_BASE_URL", ""),
                       os.getenv("ARC_EMBED_API_KEY") or os.getenv("ARC_LLM_API_KEY", ""),
                       int(dims) if dims else None, int(os.getenv("VTGRANTS_EMBED_BATCH", "32")))


def stored_name(model: str) -> str:
    """The name vectors are stored under (adds the requested dimension for ARC models)."""
    dims = os.getenv("VTGRANTS_EMBED_DIMENSIONS")
    return model + (f":d{dims}" if model.startswith(ARC_PREFIX) and dims else "")


@lru_cache(maxsize=4)
def get_embedder(model: str) -> Embedder:
    if model in (HASHING_MODEL, "hashing", "tfidf"):
        return HashingEmbedder()
    if model.startswith("lsa-"):
        from .config import get_settings
        return LSAEmbedder(model, get_settings().vector_dir / f"{model}.pkl")
    if model.startswith(ARC_PREFIX):
        return arc_embedder(re.sub(r":d\d+$", "", model))  # stored names may carry the dimension
    return STEmbedder(model)


BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
# Qwen3-Embedding is instruction-aware on the query side only (documents are embedded as-is).
QWEN_QUERY_PREFIX = ("Instruct: Given a research funding solicitation, retrieve publications and funded awards "
                     "whose authors have the expertise to do the work\nQuery:")


def with_role(model: str, item_type: str, text: str) -> str:
    """bge / Qwen3 embedding models expect an instruction on the query side; solicitations are our queries."""
    if item_type != "opp":
        return text
    m = model.lower()
    if "qwen3-embedding" in m:
        return QWEN_QUERY_PREFIX + text
    return BGE_QUERY_PREFIX + text if "bge" in m else text


def pub_text(r) -> str:
    kw = r["author_keywords"] or ""
    return f"{r['title']}. {(r['abstract'] or '')[:2500]} {kw}".strip()


NSF_BOILERPLATE = re.compile(r"This (award|project) reflects NSF'?s statutory mission.*?criteria\.?", re.I | re.S)
PROCESS_CUES = re.compile(
    r"must be submitted|submission (window|date|deadline)|returned without review|budget|in advance of|"
    r"proposals? (for|to support) (conferences|workshops|travel)|solicitation|PAPPG|Grants\.gov|Research\.gov|"
    r"eligib|letter of intent|page limit|contact the program|program officer|cognizant|deadline", re.I)


def clean_award_abstract(a: str | None) -> str:
    return NSF_BOILERPLATE.sub("", a or "").strip()


def research_focus(desc: str | None) -> str:
    """Keep the paragraphs that describe the science; drop submission-logistics paragraphs,
    which otherwise pull conference/travel awards to the top."""
    paras = [p.strip() for p in re.split(r"\n\s*\n|\n(?=[A-Z][^\n]{0,40}\n)", desc or "") if p.strip()]
    keep = [p for i, p in enumerate(paras)
            if i == 0 or (len(PROCESS_CUES.findall(p)) < 2 and not re.match(r"(Conferences|Deadlines?|Submission)\b", p))]
    return "\n\n".join(keep)


def award_text(r) -> str:
    return f"{r['title'] or ''}. {clean_award_abstract(r['abstract'])[:3000]}".strip()


def opp_text(r) -> str:
    return f"{r['title']}. {r['program'] or ''}. {research_focus(r['description'])[:4000]}".strip()


def _items(con: sqlite3.Connection, since_year: int):
    for r in con.execute("""SELECT DISTINCT p.pub_id, p.title, p.abstract, p.author_keywords FROM publication p
                            JOIN authorship a USING (pub_id) WHERE a.faculty_id IS NOT NULL AND p.year >= ?
                            AND p.doc_type NOT IN ('Erratum','Retracted')""", (since_year,)):
        yield "pub", r["pub_id"], pub_text(r)
    for r in con.execute("SELECT award_id, title, abstract FROM award WHERE source IN ('nsf','nih') AND abstract IS NOT NULL"):
        yield "award", r["award_id"], award_text(r)
    for r in con.execute("SELECT opp_id, title, program, description FROM opportunity"):
        yield "opp", r["opp_id"], opp_text(r)


def embed_all(con: sqlite3.Connection, s: Settings, model: str, since_year: int = 2015) -> dict:
    emb = get_embedder(model)
    have = {(r[0], r[1]): r[2] for r in con.execute("SELECT item_type, item_id, text_hash FROM embedding WHERE model=?", (emb.name,))}
    items = list(_items(con, since_year))
    if isinstance(emb, LSAEmbedder):  # corpus-fitted: refit, then every vector changes
        emb.fit([text for _, _, text in items])
        have = {}
        con.execute("DELETE FROM embedding WHERE model=? AND item_type='query'", (emb.name,))  # stale space
    todo = []
    items = [(t, i, with_role(emb.name, t, text)) for t, i, text in items]
    for t, i, text in items:
        h = hashlib.sha1(text.encode()).hexdigest()[:16]
        if have.get((t, i)) != h:
            todo.append((t, i, text, h))
    log.info("embedding %d new/changed items with %s", len(todo), emb.name)
    B = 512
    for k in range(0, len(todo), B):
        chunk = todo[k:k + B]
        vecs = emb.encode([c[2] for c in chunk])
        con.executemany("INSERT INTO embedding (item_type, item_id, model, text_hash, dim, vector) VALUES (?,?,?,?,?,?) "
                        "ON CONFLICT (item_type, item_id, model) DO UPDATE SET text_hash=excluded.text_hash, "
                        "dim=excluded.dim, vector=excluded.vector",
                        [(t, i, emb.name, h, emb.dim, v.tobytes()) for (t, i, _, h), v in zip(chunk, vecs)])
        con.commit()  # committed per chunk, so an interrupted run resumes where it stopped
        log.info("%s: %d/%d embedded", emb.name, min(k + B, len(todo)), len(todo))
    counts = dict(con.execute("SELECT item_type, COUNT(*) FROM embedding WHERE model=? GROUP BY 1", (emb.name,)).fetchall())
    return {"model": emb.name, "embedded_now": len(todo), "totals": counts}


def load_vectors(con: sqlite3.Connection, model: str, item_type: str, ids: list[str] | None = None) -> dict[str, np.ndarray]:
    q = "SELECT item_id, vector FROM embedding WHERE model=? AND item_type=?"
    out = {r[0]: np.frombuffer(r[1], dtype=np.float32) for r in con.execute(q, (model, item_type))}
    if ids is not None:
        want = set(ids)
        out = {k: v for k, v in out.items() if k in want}
    return out


def embed_query(con: sqlite3.Connection, model: str, item_type: str, item_id: str, text: str) -> np.ndarray:
    """Stored vector if present, else embed on the fly (e.g. an opportunity added after `embed`)."""
    r = con.execute("SELECT vector FROM embedding WHERE model=? AND item_type=? AND item_id=?",
                    (model, item_type, item_id)).fetchone()
    if r:
        return np.frombuffer(r[0], dtype=np.float32)
    return embed_text_cached(con, model, item_type, text)


def embed_text_cached(con: sqlite3.Connection, model: str, item_type: str, text: str) -> np.ndarray:
    """Vector for a query text, stored under item_type 'query' keyed by the exact role-tagged text.
    The ARC endpoint is not bit-for-bit deterministic (repeat calls differ by ~1e-3 per component),
    which reorders near-tied records; storing the first vector keeps every later build identical."""
    t = with_role(model, item_type, text)
    h = hashlib.sha1(t.encode()).hexdigest()[:16]
    r = con.execute("SELECT vector FROM embedding WHERE model=? AND item_type='query' AND item_id=?",
                    (model, h)).fetchone()
    if r:
        return np.frombuffer(r[0], dtype=np.float32)
    vec = np.asarray(get_embedder(model).encode([t])[0], dtype=np.float32)
    con.execute("INSERT INTO embedding (item_type, item_id, model, text_hash, dim, vector) VALUES ('query',?,?,?,?,?) "
                "ON CONFLICT (item_type, item_id, model) DO NOTHING", (h, model, h, len(vec), vec.tobytes()))
    con.commit()
    return vec
