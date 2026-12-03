"""Embedding helpers.

* NormalizedEmbeddings - wraps any LangChain Embeddings and L2-normalises vectors so that
  FAISS L2 distance can be converted to a cosine similarity (used as a confidence signal).
* HashingEmbeddings    - tiny deterministic bag-of-words embedder. NO network, NO model
  download. Used for unit tests and the offline demo only - real runs should use OpenAI /
  Gemini / sentence-transformers embeddings.
"""
from __future__ import annotations

import hashlib
import math
import re

from langchain_core.embeddings import Embeddings

_STOP = {
    "the", "a", "an", "is", "are", "do", "does", "you", "your", "i", "to", "of", "and", "in",
    "on", "for", "it", "we", "can", "what", "how", "me", "my", "have", "with", "at", "or",
}


def _tokens(text: str) -> list[str]:
    out = []
    for t in re.findall(r"[a-z0-9£]+", text.lower()):
        if t in _STOP:
            continue
        if len(t) > 3 and t.endswith("s"):  # crude plural stemming
            t = t[:-1]
        out.append(t)
    return out


class HashingEmbeddings(Embeddings):
    def __init__(self, dim: int = 1024):
        self.dim = dim

    def _vec(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        toks = _tokens(text)
        grams = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
        for g in grams:
            h = int(hashlib.md5(g.encode()).hexdigest(), 16)
            vec[h % self.dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


class NormalizedEmbeddings(Embeddings):
    def __init__(self, inner: Embeddings):
        self.inner = inner

    @staticmethod
    def _norm(v: list[float]) -> list[float]:
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._norm(v) for v in self.inner.embed_documents(texts)]

    def embed_query(self, text: str) -> list[float]:
        return self._norm(self.inner.embed_query(text))
