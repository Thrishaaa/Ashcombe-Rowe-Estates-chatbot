"""RAG over faq.csv: embed -> FAISS vector store -> retrieve top-k -> LLM answers from context only."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import pandas as pd
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from .embeddings import NormalizedEmbeddings
from .messages import NOT_IN_DATA
from .prompts import FAQ_HUMAN, FAQ_SYSTEM

log = logging.getLogger(__name__)

TOP_K = 3
MIN_COSINE_FOR_LLM_FREE_ANSWER = 0.45  # only used when the LLM is unavailable


class FAQService:
    def __init__(self, faq_df: pd.DataFrame, embeddings: Embeddings, llm=None, retries: int = 3):
        # One Document per FAQ row. We EMBED the question (a visitor's question looks like an FAQ
        # question, so the vectors line up well) but keep the answer in metadata and hand the full
        # Q&A pair to the LLM as context.
        docs = [
            Document(
                page_content=r.question,
                metadata={"faq_id": r.faq_id, "category": r.category, "answer": r.answer, "question": r.question},
            )
            for r in faq_df.itertuples()
        ]
        self.store = FAISS.from_documents(docs, NormalizedEmbeddings(embeddings))
        self._chain = None
        if llm is not None:
            prompt = ChatPromptTemplate.from_messages([("system", FAQ_SYSTEM), ("human", FAQ_HUMAN)])
            self._chain = (prompt | llm | StrOutputParser()).with_retry(
                stop_after_attempt=retries, wait_exponential_jitter=retries > 1
            )

    @classmethod
    def from_csv(cls, path: Path | str, embeddings: Embeddings, llm=None) -> "FAQService":
        return cls(pd.read_csv(path), embeddings, llm)

    def retrieve(self, question: str, k: int = TOP_K) -> list[tuple[Document, float]]:
        """Returns (document, cosine similarity). FAISS gives squared L2 on unit vectors: cos = 1 - d/2."""
        hits = self.store.similarity_search_with_score(question, k=k)
        return [(d, 1.0 - float(dist) / 2.0) for d, dist in hits]

    def answer(self, question: str) -> str:
        hits = self.retrieve(question)
        if not hits:
            return NOT_IN_DATA
        if self._chain is not None:
            try:
                context = "\n\n".join(f"Q: {d.metadata['question']}\nA: {d.metadata['answer']}" for d, _ in hits)
                out = (self._chain.invoke({"context": context, "question": question}) or "").strip()
                if not out or out.upper().startswith("NOT_FOUND"):
                    return NOT_IN_DATA
                return out
            except Exception as exc:
                log.warning("FAQ LLM failed (%s); falling back to best retrieved answer", exc)
        best, cos = hits[0]
        return best.metadata["answer"] if cos >= MIN_COSINE_FOR_LLM_FREE_ANSWER else NOT_IN_DATA
