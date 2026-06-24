from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

from app.domain.models import AnswerEvidence, KnowledgeDocument


TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_]+")


def _tokens(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_PATTERN.findall(text)]


class LocalDocumentStore:
    """Small BM25-like fallback used when Haystack dependencies are unavailable."""

    def __init__(self) -> None:
        self._documents: dict[str, KnowledgeDocument] = {}
        self._term_freqs: dict[str, Counter[str]] = {}
        self._doc_freqs: Counter[str] = Counter()
        self._doc_lengths: dict[str, int] = {}

    def write_documents(self, documents: list[KnowledgeDocument]) -> None:
        for document in documents:
            previous_terms = set(self._term_freqs.get(document.id, Counter()).keys())
            for term in previous_terms:
                self._doc_freqs[term] -= 1

            terms = Counter(_tokens(document.content))
            self._documents[document.id] = document
            self._term_freqs[document.id] = terms
            self._doc_lengths[document.id] = sum(terms.values())
            for term in terms:
                self._doc_freqs[term] += 1

    def query(self, question: str, dataset_id: str, top_k: int = 5) -> list[AnswerEvidence]:
        query_terms = _tokens(question)
        if not query_terms:
            return []

        grouped_terms = Counter(query_terms)
        total_docs = max(1, len(self._documents))
        avg_doc_len = sum(self._doc_lengths.values()) / total_docs if self._doc_lengths else 1
        scores: defaultdict[str, float] = defaultdict(float)

        for doc_id, document in self._documents.items():
            if document.metadata.get("dataset_id") != dataset_id:
                continue
            doc_len = max(1, self._doc_lengths.get(doc_id, 1))
            term_freqs = self._term_freqs.get(doc_id, Counter())
            for term, query_count in grouped_terms.items():
                if term not in term_freqs:
                    continue
                doc_freq = max(1, self._doc_freqs[term])
                idf = math.log(1 + (total_docs - doc_freq + 0.5) / (doc_freq + 0.5))
                tf = term_freqs[term]
                score = idf * ((tf * 2.2) / (tf + 1.2 * (1 - 0.75 + 0.75 * doc_len / avg_doc_len)))
                scores[doc_id] += score * query_count

        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_k]
        return [
            AnswerEvidence(
                document_id=doc_id,
                content=self._documents[doc_id].content,
                metadata=self._documents[doc_id].metadata,
                score=round(score, 4),
            )
            for doc_id, score in ranked
        ]


class HaystackIndex:
    def __init__(self) -> None:
        self.local_store = LocalDocumentStore()
        self._haystack_store = None
        self._haystack_ready = False
        self._try_init_haystack()

    @property
    def backend_name(self) -> str:
        return "haystack-inmemory" if self._haystack_ready else "local-bm25-fallback"

    def _try_init_haystack(self) -> None:
        try:
            from haystack import Document
            from haystack.document_stores.in_memory import InMemoryDocumentStore

            self._haystack_document = Document
            self._haystack_store = InMemoryDocumentStore()
            self._haystack_ready = True
        except Exception:
            self._haystack_ready = False

    def index(self, documents: list[KnowledgeDocument]) -> None:
        self.local_store.write_documents(documents)
        if not self._haystack_ready or self._haystack_store is None:
            return

        haystack_documents = [
            self._haystack_document(content=document.content, meta=document.metadata, id=document.id) for document in documents
        ]
        self._haystack_store.write_documents(haystack_documents)

    def retrieve(self, question: str, dataset_id: str, top_k: int = 5) -> list[AnswerEvidence]:
        return self.local_store.query(question=question, dataset_id=dataset_id, top_k=top_k)


INDEX = HaystackIndex()
