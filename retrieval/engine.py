"""Unified search interface across dataset, term strategy, index type, and ranker."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from indexing.index_manager import IndexBundle, load_index
from ingestion.schema import Document, read_documents_jsonl
from retrieval.bm25_retriever import BM25Retriever
from retrieval.boolean_retriever import BooleanRetriever, PhraseSearchResponse
from retrieval.tfidf_retriever import TfidfRetriever


@dataclass(slots=True)
class SearchHit:
    """Enriched search result returned by SearchEngine."""

    rank: int
    doc_id: str
    score: float
    title: str
    text: str
    term_contributions: dict[str, float] = field(default_factory=dict)


@dataclass(slots=True)
class SearchResponse:
    """Complete search response including latency and configuration metadata."""

    dataset: str
    term_strategy: str
    index_type: str
    ranker: str
    query: str
    processed_terms: list[str]
    latency_ms: float
    hits: list[SearchHit]
    phrase_info: PhraseSearchResponse | None = None


class SearchEngine:
    """Configuration-driven search engine caching loaded indexes and document texts."""

    def __init__(
        self,
        processed_dir: Path | str = "data/processed",
        indexes_dir: Path | str = "indexes",
        k1: float = 1.2,
        b: float = 0.75,
        unique_query_terms: bool = True,
    ) -> None:
        self.processed_dir = Path(processed_dir)
        self.indexes_dir = Path(indexes_dir)
        self.k1 = k1
        self.b = b
        self.unique_query_terms = unique_query_terms

        self._docs_cache: dict[str, dict[str, Document]] = {}
        self._bundle_cache: dict[tuple[str, str, str], IndexBundle] = {}
        self._ranker_cache: dict[tuple[str, str, str, str], Any] = {}

    def get_documents(self, dataset: str) -> dict[str, Document]:
        if dataset not in self._docs_cache:
            path = self.processed_dir / dataset / "documents.jsonl"
            docs = read_documents_jsonl(path)
            self._docs_cache[dataset] = {d.doc_id: d for d in docs}
        return self._docs_cache[dataset]

    def get_bundle(
        self, dataset: str, term_strategy: str, index_type: str
    ) -> IndexBundle:
        key = (dataset, term_strategy.upper(), index_type.upper())
        if key not in self._bundle_cache:
            self._bundle_cache[key] = load_index(
                dataset=dataset,
                term_strategy=key[1],
                index_type=key[2],
                indexes_dir=self.indexes_dir,
            )
        return self._bundle_cache[key]

    def get_retriever(
        self,
        dataset: str,
        term_strategy: str,
        index_type: str,
        ranker: str,
    ) -> Any:
        key = (dataset, term_strategy.upper(), index_type.upper(), ranker.lower())
        if key not in self._ranker_cache:
            bundle = self.get_bundle(dataset, term_strategy, index_type)
            r = key[3]
            if r == "tfidf":
                self._ranker_cache[key] = TfidfRetriever(bundle.index, bundle.selector)
            elif r == "bm25":
                self._ranker_cache[key] = BM25Retriever(
                    bundle.index,
                    bundle.selector,
                    k1=self.k1,
                    b=self.b,
                    unique_query_terms=self.unique_query_terms,
                )
            elif r in {"boolean", "phrase"}:
                self._ranker_cache[key] = BooleanRetriever(bundle.index, bundle.selector)
            else:
                raise ValueError(f"Unsupported ranker: {ranker}")
        return self._ranker_cache[key]

    def search(
        self,
        dataset: str,
        term_strategy: str,
        index_type: str,
        ranker: str,
        query: str,
        top_k: int = 100,
        explain: bool = False,
        include_text: bool = True,
    ) -> SearchResponse:
        """Execute search across any valid combination of dataset/T1-T2/II-PII/ranker."""
        strat = term_strategy.upper()
        idx_type = index_type.upper()
        r_name = ranker.lower()

        bundle = self.get_bundle(dataset, strat, idx_type)
        retriever = self.get_retriever(dataset, strat, idx_type, r_name)
        docs_map = self.get_documents(dataset) if include_text else {}
        processed_terms = bundle.selector.process_query(query)

        t0 = time.perf_counter()
        phrase_info: PhraseSearchResponse | None = None
        hits: list[SearchHit] = []

        if r_name in {"tfidf", "bm25"}:
            ranked = retriever.search(query, top_k=top_k, explain=explain)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            for rank_num, item in enumerate(ranked, start=1):
                doc = docs_map.get(item.doc_id)
                hits.append(
                    SearchHit(
                        rank=rank_num,
                        doc_id=item.doc_id,
                        score=item.score,
                        title=doc.title if doc else "",
                        text=doc.metadata.get("abstract", doc.text) if doc else "",
                        term_contributions=item.term_contributions,
                    )
                )
        elif r_name == "boolean":
            doc_ids = retriever.search_boolean(query, top_k=top_k)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            for rank_num, did in enumerate(doc_ids, start=1):
                doc = docs_map.get(did)
                hits.append(
                    SearchHit(
                        rank=rank_num,
                        doc_id=did,
                        score=1.0,
                        title=doc.title if doc else "",
                        text=doc.metadata.get("abstract", doc.text) if doc else "",
                    )
                )
        elif r_name == "phrase":
            all_docs = self.get_documents(dataset)
            phrase_info = retriever.search_phrase(
                query,
                top_k=top_k,
                exact_text_getter=lambda did: all_docs[did].text,
            )
            latency_ms = (time.perf_counter() - t0) * 1000.0
            for rank_num, did in enumerate(phrase_info.doc_ids, start=1):
                doc = all_docs.get(did)
                hits.append(
                    SearchHit(
                        rank=rank_num,
                        doc_id=did,
                        score=1.0,
                        title=doc.title if doc else "",
                        text=doc.metadata.get("abstract", doc.text) if doc else "",
                    )
                )
        else:
            raise ValueError(f"Unsupported ranker: {ranker}")

        return SearchResponse(
            dataset=dataset,
            term_strategy=strat,
            index_type=idx_type,
            ranker=r_name,
            query=query,
            processed_terms=processed_terms,
            latency_ms=latency_ms,
            hits=hits,
            phrase_info=phrase_info,
        )
