"""Local text embeddings (BAAI/bge-base-en-v1.5 via fastembed / ONNX, 768-d) with an on-disk cache.

Why local: no API rate limits or cost for ~20k graph texts, and question-time retrieval
needs no external call. Gemini is still used for extraction and answer generation.
"""
import hashlib

import numpy as np

from config import DATA, EMBED_DIM

MODEL_NAME = "BAAI/bge-base-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # BGE convention for queries
CACHE = DATA / "embeddings_cache_bge.npz"

_model = None


def model():
    global _model
    if _model is None:
        from fastembed import TextEmbedding

        _model = TextEmbedding(MODEL_NAME)
    return _model


def _h(text: str) -> str:
    return hashlib.sha1(f"{MODEL_NAME}|{text}".encode()).hexdigest()


def _save(cache: dict) -> None:
    np.savez(CACHE, keys=np.array(list(cache.keys())), vecs=np.stack(list(cache.values())))


def embed_documents(texts: list[str]) -> np.ndarray:
    cache: dict[str, np.ndarray] = {}
    if CACHE.exists():
        z = np.load(CACHE)
        cache = dict(zip(z["keys"].tolist(), z["vecs"]))
    keys = [_h(t) for t in texts]
    todo = list({k: t for k, t in zip(keys, texts) if k not in cache}.items())
    print(f"embeddings: {len(texts)} requested, {len(texts) - len(todo)} cached, {len(todo)} to compute", flush=True)
    step = 2000
    for i in range(0, len(todo), step):
        part = todo[i:i + step]
        for (k, _), v in zip(part, model().embed([t for _, t in part], batch_size=64)):
            cache[k] = np.asarray(v, dtype=np.float32)
        _save(cache)
        print(f"  {min(i + step, len(todo))}/{len(todo)}", flush=True)
    return np.stack([cache[k] for k in keys]) if keys else np.zeros((0, EMBED_DIM), np.float32)


def embed_query(text: str) -> list[float]:
    return next(iter(model().embed([QUERY_PREFIX + text]))).tolist()
