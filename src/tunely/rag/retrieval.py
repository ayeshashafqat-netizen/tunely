"""Indexes: BM25 (sparse), dense vectors (FAISS when installed), and hybrid fusion."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter, defaultdict
from typing import Callable, Sequence

import numpy as np

_TOKEN = re.compile(r"[a-z0-9]+")
STOP = frozenset("a an the of to in and or for on with is are was were be by as at it this that from what how "
                 "why when which who do does did i you he she we they my your can".split())


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOP]


class BM25Index:
    def __init__(self, texts: Sequence[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.n = len(texts)
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        lengths = np.zeros(self.n, dtype=np.float32)
        for i, text in enumerate(texts):
            toks = tokenize(text)
            lengths[i] = len(toks)
            for term, tf in Counter(toks).items():
                postings[term].append((i, tf))
        self.avgdl = float(lengths.mean()) if self.n else 1.0
        self.norm = (k1 * (1 - b + b * lengths / max(self.avgdl, 1e-9))).astype(np.float32)
        self.postings = {t: (np.array([p[0] for p in ps], dtype=np.int64),
                             np.array([p[1] for p in ps], dtype=np.float32)) for t, ps in postings.items()}
        self.idf = {t: math.log(1 + (self.n - len(ps[0]) + 0.5) / (len(ps[0]) + 0.5))
                    for t, ps in self.postings.items()}

    def scores(self, query: str) -> np.ndarray:
        s = np.zeros(self.n, dtype=np.float32)
        for term in set(tokenize(query)):
            p = self.postings.get(term)
            if p is None:
                continue
            idx, tf = p
            s[idx] += self.idf[term] * tf * (self.k1 + 1) / (tf + self.norm[idx])
        return s

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        return _topk(self.scores(query), k)


# --------------------------------------------------------------------------- embeddings


class HashEmbedder:
    """Dependency-free embedding (signed feature hashing of words and bigrams). For tests and
    offline demos; use a real model for anything that matters."""

    def __init__(self, dim: int = 1024):
        self.dim = dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        toks = tokenize(text)
        feats = toks + [a + "_" + b for a, b in zip(toks, toks[1:])]
        for f in feats:
            h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "little")
            v[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def encode(self, texts: Sequence[str], **_) -> np.ndarray:
        return np.stack([self._vec(t) for t in texts]) if texts else np.zeros((0, self.dim), np.float32)


def load_embedder(name: str):
    if name in ("hash", "hashing"):
        return HashEmbedder()
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name, device=_device())


def _device() -> str:
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def embed(model, texts: Sequence[str], batch_size: int = 64) -> np.ndarray:
    if isinstance(model, HashEmbedder):
        return model.encode(texts)
    vecs = model.encode(list(texts), batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False,
                        convert_to_numpy=True)
    return vecs.astype(np.float32)


class DenseIndex:
    def __init__(self, vectors: np.ndarray):
        self.vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        self._faiss = None
        try:
            import faiss

            self._faiss = faiss.IndexFlatIP(self.vectors.shape[1])
            self._faiss.add(self.vectors)
        except ImportError:
            pass

    def search_vec(self, qvec: np.ndarray, k: int) -> list[tuple[int, float]]:
        k = min(k, len(self.vectors))
        if k <= 0:
            return []
        if self._faiss is not None:
            scores, idx = self._faiss.search(qvec.reshape(1, -1).astype(np.float32), k)
            return [(int(i), float(s)) for i, s in zip(idx[0], scores[0]) if i >= 0]
        return _topk(self.vectors @ qvec, k)


def _topk(scores: np.ndarray, k: int) -> list[tuple[int, float]]:
    k = min(k, len(scores))
    if k <= 0:
        return []
    idx = np.argpartition(-scores, k - 1)[:k]
    idx = idx[np.argsort(-scores[idx], kind="stable")]
    return [(int(i), float(scores[i])) for i in idx]


def fuse(lists: Sequence[list[tuple[int, float]]], method: str = "rrf", weights: Sequence[float] | None = None,
         k: int = 60) -> list[tuple[int, float]]:
    """Combine ranked lists. ``rrf`` = reciprocal rank fusion; ``weighted`` = min-max normalised score sum."""
    weights = list(weights) if weights else [1.0] * len(lists)
    agg: dict[int, float] = defaultdict(float)
    for lst, w in zip(lists, weights):
        if not lst:
            continue
        if method == "rrf":
            for rank, (i, _) in enumerate(lst):
                agg[i] += w / (k + rank + 1)
        else:
            vals = [s for _, s in lst]
            lo, hi = min(vals), max(vals)
            span = (hi - lo) or 1.0
            for i, s in lst:
                agg[i] += w * (s - lo) / span
    return sorted(agg.items(), key=lambda x: -x[1])


Reranker = Callable[[str, list[str]], list[float]]


def load_reranker(name: str) -> Reranker:
    if name in ("overlap", "lexical"):
        def overlap(query: str, texts: list[str]) -> list[float]:
            q = set(tokenize(query))
            return [len(q & set(tokenize(t))) / (len(q) or 1) for t in texts]

        return overlap
    from sentence_transformers import CrossEncoder

    import threading

    model = CrossEncoder(name, device=_device())
    lock = threading.Lock()  # one model shared by every config that uses it

    def score(query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        with lock:
            preds = model.predict([(query, t) for t in texts], show_progress_bar=False)
        return [float(s) for s in preds]

    return score
