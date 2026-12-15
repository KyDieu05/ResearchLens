"""T1 (Stopword Filtering) and T2 (Statistical DF Filtering) term selection."""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

from ingestion.schema import Document
from preprocessing.stemmer import stem
from preprocessing.stopwords import load_stopwords
from preprocessing.tokenizer import tokenize


@dataclass
class TermSelectionStats:
    """Vocabulary and timing statistics recorded during corpus term selection."""

    strategy: str
    corpus_size: int
    min_df: int
    max_df_ratio: float
    max_df_abs: int
    raw_vocab_size: int
    t1_vocab_size: int
    selected_vocab_size: int
    removed_low_df_count: int
    removed_high_df_count: int
    removed_df_total: int
    reduction_ratio_vs_raw: float
    reduction_ratio_vs_t1: float
    total_raw_tokens: int
    total_t1_tokens: int
    total_selected_tokens: int
    processing_time_sec: float
    sample_removed_low_df: list[tuple[str, int]] = field(default_factory=list)
    sample_removed_high_df: list[tuple[str, int]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


T2_MIN_DF = 2
T2_MAX_DF_RATIO = 0.85


class TermSelector:
    """Fit corpus DF and apply the same T1 and T2 steps to queries."""

    def __init__(
        self,
        strategy: str = "T1",
        min_df: int = T2_MIN_DF,
        max_df_ratio: float = T2_MAX_DF_RATIO,
    ) -> None:
        self.strategy = strategy.upper()
        if self.strategy not in {"T1", "T2"}:
            raise ValueError(f"Unsupported term strategy: {strategy}")
        if min_df < 1 or not 0.0 < max_df_ratio <= 1.0:
            raise ValueError("Invalid document frequency thresholds")
        self.min_df = min_df if self.strategy == "T2" else 1
        self.max_df_ratio = max_df_ratio if self.strategy == "T2" else 1.0
        self.stopwords = load_stopwords()
        self.corpus_size = 0
        self.raw_df: Counter[str] = Counter()
        self.t1_df: Counter[str] = Counter()
        self.vocabulary: set[str] | None = None

    def t1_tokens(self, tokens: list[str]) -> list[str]:
        return [stem(token) for token in tokens if token not in self.stopwords]

    def fit_transform(
        self, documents: Sequence[Document]
    ) -> tuple[dict[str, list[str]], TermSelectionStats]:
        """Fit DF and return T1 token streams for indexing with the fitted vocabulary."""
        t0 = time.perf_counter()
        self.corpus_size = len(documents)
        self.raw_df.clear()
        self.t1_df.clear()
        total_raw_tokens = 0
        total_t1_tokens = 0
        document_tokens: dict[str, list[str]] = {}
        for doc in documents:
            if doc.doc_id in document_tokens:
                raise ValueError(f"duplicate document ID: {doc.doc_id}")
            raw = tokenize(doc.text)
            terms = self.t1_tokens(raw)
            self.raw_df.update(set(raw))
            self.t1_df.update(set(terms))
            total_raw_tokens += len(raw)
            total_t1_tokens += len(terms)
            document_tokens[doc.doc_id] = terms

        self.vocabulary = {
            term for term, df in self.t1_df.items()
            if df >= self.min_df and df / self.corpus_size <= self.max_df_ratio
        }
        removed_low = sorted(
            ((term, df) for term, df in self.t1_df.items() if df < self.min_df),
            key=lambda item: (item[1], item[0]),
        )
        removed_high = sorted(
            ((term, df) for term, df in self.t1_df.items()
             if df >= self.min_df and df / self.corpus_size > self.max_df_ratio),
            key=lambda item: (-item[1], item[0]),
        )
        raw_size, t1_size, selected_size = len(self.raw_df), len(self.t1_df), len(self.vocabulary)
        return document_tokens, TermSelectionStats(
            strategy=self.strategy,
            corpus_size=self.corpus_size,
            min_df=self.min_df,
            max_df_ratio=self.max_df_ratio,
            max_df_abs=int(self.max_df_ratio * self.corpus_size),
            raw_vocab_size=raw_size,
            t1_vocab_size=t1_size,
            selected_vocab_size=selected_size,
            removed_low_df_count=len(removed_low),
            removed_high_df_count=len(removed_high),
            removed_df_total=len(removed_low) + len(removed_high),
            reduction_ratio_vs_raw=1 - selected_size / raw_size if raw_size else 0.0,
            reduction_ratio_vs_t1=1 - selected_size / t1_size if t1_size else 0.0,
            total_raw_tokens=total_raw_tokens,
            total_t1_tokens=total_t1_tokens,
            total_selected_tokens=sum(
                term in self.vocabulary for terms in document_tokens.values() for term in terms
            ),
            processing_time_sec=time.perf_counter() - t0,
            sample_removed_low_df=removed_low[:20],
            sample_removed_high_df=removed_high[:20],
        )

    def process_query(self, text: str) -> list[str]:
        terms, _, _ = self.process_query_with_positions(text)
        return terms

    def process_query_with_positions(
        self, text: str
    ) -> tuple[list[str], list[int], list[str]]:
        """Return selected query terms, their T1 offsets, and normalized raw tokens."""
        raw = tokenize(text)
        terms = []
        positions = []
        for position, term in enumerate(self.t1_tokens(raw)):
            if self.strategy == "T2" and self.vocabulary is not None and term not in self.vocabulary:
                continue
            terms.append(term)
            positions.append(position)
        return terms, positions, raw

    def explain_tokens(self, text: str) -> dict[str, Any]:
        """Explain TF/DF filtering for a document's indexed text or a query."""
        raw = tokenize(text)
        trace = []
        t1_terms = []
        t2_terms = []
        for token in raw:
            term = None if token in self.stopwords else stem(token)
            position = len(t1_terms) if term is not None else None
            df = self.t1_df[term] if term is not None else None
            reason = None
            if term is None:
                reason = "stopword"
            else:
                t1_terms.append(term)
                if self.strategy == "T2" and self.vocabulary is not None and term not in self.vocabulary:
                    max_df = int(self.max_df_ratio * self.corpus_size)
                    reason = (
                        f"df<{self.min_df} (df={df})" if df < self.min_df
                        else f"df>{max_df} (df={df})"
                    )
                else:
                    t2_terms.append(term)
            trace.append({
                "position": position,
                "field": "indexed text",
                "raw_token": token,
                "raw_df": self.raw_df[token],
                "stemmed": term,
                "t1_df": df,
                "kept_t1": term is not None,
                "kept_t2": reason is None,
                "removal_reason": reason,
            })
        return {"raw_tokens": raw, "t1_tokens": t1_terms, "t2_tokens": t2_terms, "trace": trace}
