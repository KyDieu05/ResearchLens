"""T1 (Stopword Filtering) and T2 (Statistical DF Filtering) term selection."""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Sequence

from ingestion.schema import Document
from preprocessing.stemmer import PorterStemmer
from preprocessing.stopwords import load_stopwords
from preprocessing.tokenizer import TokenSpan, Tokenizer


@dataclass(slots=True)
class ProcessedDocument:
    """Preprocessed document with surviving terms and original pre-filter offsets."""

    doc_id: str
    terms: list[str]
    positions: list[int]
    doc_length: int
    raw_token_count: int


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


class TermSelector:
    """Applies T1 or T2 preprocessing consistently to corpus documents and queries."""

    def __init__(
        self,
        strategy: str = "T1",
        min_df: int = 1,
        max_df_ratio: float = 1.0,
        stopword_source: str = "nltk_english",
        tokenizer: Tokenizer | None = None,
        stemmer: PorterStemmer | None = None,
    ) -> None:
        strategy_norm = strategy.upper()
        if strategy_norm not in {"T1", "T2"}:
            raise ValueError(f"Unsupported term strategy: {strategy}")
        if min_df < 1:
            raise ValueError("min_df must be >= 1")
        if not (0.0 < max_df_ratio <= 1.0):
            raise ValueError("max_df_ratio must be in (0, 1]")

        self.strategy = strategy_norm
        if strategy_norm == "T1":
            self.min_df = 1
            self.max_df_ratio = 1.0
        else:
            self.min_df = min_df
            self.max_df_ratio = max_df_ratio

        self.stopword_source = stopword_source
        self.stopwords: frozenset[str] = load_stopwords(stopword_source)
        self.tokenizer = tokenizer or Tokenizer()
        self.stemmer = stemmer or PorterStemmer()

        self.corpus_size: int = 0
        self.raw_df: Counter[str] = Counter()
        self.t1_df: Counter[str] = Counter()
        self.vocabulary: frozenset[str] = frozenset()
        self.stats: TermSelectionStats | None = None
        self._fitted: bool = False

    def _spans_to_t1(self, spans: list[TokenSpan]) -> list[tuple[str, int, str]]:
        """Return (stemmed_term, original_position, raw_token) for non-stopword tokens."""
        result: list[tuple[str, int, str]] = []
        stem = self.stemmer.stem
        sw = self.stopwords
        for sp in spans:
            if sp.token in sw:
                continue
            result.append((stem(sp.token), sp.position, sp.token))
        return result

    def fit_transform(
        self, documents: Sequence[Document]
    ) -> tuple[list[ProcessedDocument], TermSelectionStats]:
        """Fit corpus DF statistics (never using queries/qrels) and transform documents."""
        t0 = time.perf_counter()
        self.corpus_size = len(documents)
        raw_df: Counter[str] = Counter()
        t1_df: Counter[str] = Counter()
        total_raw_tokens = 0
        total_t1_tokens = 0

        intermediate: list[tuple[str, list[tuple[str, int]], int]] = []
        for doc in documents:
            spans = self.tokenizer.tokenize_fields(doc.title, doc.text)
            total_raw_tokens += len(spans)
            raw_df.update({sp.token for sp in spans})

            t1_items = self._spans_to_t1(spans)
            total_t1_tokens += len(t1_items)
            t1_pairs = [(term, pos) for term, pos, _ in t1_items]
            t1_df.update({term for term, _ in t1_pairs})
            intermediate.append((doc.doc_id, t1_pairs, len(spans)))

        self.raw_df = raw_df
        self.t1_df = t1_df

        max_df_abs = (
            int(self.max_df_ratio * self.corpus_size)
            if self.corpus_size > 0
            else 0
        )

        if self.strategy == "T1":
            selected_vocab = frozenset(t1_df.keys())
            removed_low: list[tuple[str, int]] = []
            removed_high: list[tuple[str, int]] = []
        else:
            selected_set: set[str] = set()
            removed_low = []
            removed_high = []
            for term, df_val in t1_df.items():
                if df_val < self.min_df:
                    removed_low.append((term, df_val))
                elif df_val > max_df_abs:
                    removed_high.append((term, df_val))
                else:
                    selected_set.add(term)
            selected_vocab = frozenset(selected_set)
            removed_low.sort(key=lambda x: (x[1], x[0]))
            removed_high.sort(key=lambda x: (-x[1], x[0]))

        self.vocabulary = selected_vocab
        self._fitted = True

        processed_docs: list[ProcessedDocument] = []
        total_selected_tokens = 0
        for doc_id, t1_pairs, raw_count in intermediate:
            pairs = (
                t1_pairs
                if self.strategy == "T1"
                else [(term, pos) for term, pos in t1_pairs if term in selected_vocab]
            )
            terms = [t for t, _ in pairs]
            positions = [p for _, p in pairs]
            total_selected_tokens += len(terms)
            processed_docs.append(
                ProcessedDocument(
                    doc_id=doc_id,
                    terms=terms,
                    positions=positions,
                    doc_length=len(terms),
                    raw_token_count=raw_count,
                )
            )

        elapsed = time.perf_counter() - t0
        t1_vocab_size = len(t1_df)
        raw_vocab_size = len(raw_df)
        selected_vocab_size = len(selected_vocab)
        red_vs_raw = (
            1.0 - (selected_vocab_size / raw_vocab_size) if raw_vocab_size > 0 else 0.0
        )
        red_vs_t1 = (
            1.0 - (selected_vocab_size / t1_vocab_size) if t1_vocab_size > 0 else 0.0
        )

        self.stats = TermSelectionStats(
            strategy=self.strategy,
            corpus_size=self.corpus_size,
            min_df=self.min_df,
            max_df_ratio=self.max_df_ratio,
            max_df_abs=max_df_abs,
            raw_vocab_size=raw_vocab_size,
            t1_vocab_size=t1_vocab_size,
            selected_vocab_size=selected_vocab_size,
            removed_low_df_count=len(removed_low),
            removed_high_df_count=len(removed_high),
            removed_df_total=len(removed_low) + len(removed_high),
            reduction_ratio_vs_raw=red_vs_raw,
            reduction_ratio_vs_t1=red_vs_t1,
            total_raw_tokens=total_raw_tokens,
            total_t1_tokens=total_t1_tokens,
            total_selected_tokens=total_selected_tokens,
            processing_time_sec=elapsed,
            sample_removed_low_df=removed_low[:20],
            sample_removed_high_df=removed_high[:20],
        )
        return processed_docs, self.stats

    def process_query(self, text: str) -> list[str]:
        """Process a query string using the same T1/T2 pipeline and corpus vocabulary."""
        terms, _, _ = self.process_query_with_positions(text)
        return terms

    def process_query_with_positions(
        self, text: str
    ) -> tuple[list[str], list[int], list[str]]:
        """Return (selected_terms, original_positions, raw_normalized_tokens)."""
        raw_tokens = self.tokenizer.tokenize(text)
        terms: list[str] = []
        positions: list[int] = []
        stem = self.stemmer.stem
        sw = self.stopwords
        for pos, tok in enumerate(raw_tokens):
            if tok in sw:
                continue
            stemmed = stem(tok)
            if self.strategy == "T2" and self._fitted and stemmed not in self.vocabulary:
                continue
            terms.append(stemmed)
            positions.append(pos)
        return terms, positions, raw_tokens

    def explain_tokens(self, title: str, text: str) -> dict[str, Any]:
        """Produce step-by-step T1/T2 token trace with pre-filter DF and removal reasons."""
        spans = self.tokenizer.tokenize_fields(title, text)
        raw_tokens = [sp.token for sp in spans]
        t1_tokens: list[str] = []
        t2_tokens: list[str] = []
        trace: list[dict[str, Any]] = []
        max_df_abs = (
            int(self.max_df_ratio * self.corpus_size)
            if self.corpus_size > 0
            else 0
        )

        for sp in spans:
            is_stop = sp.token in self.stopwords
            raw_df_val = self.raw_df.get(sp.token, 0)
            if is_stop:
                trace.append(
                    {
                        "position": sp.position,
                        "field": sp.field,
                        "raw_token": sp.token,
                        "raw_df": raw_df_val,
                        "stemmed": None,
                        "t1_df": None,
                        "kept_t1": False,
                        "kept_t2": False,
                        "removal_reason": "stopword",
                    }
                )
                continue

            stemmed = self.stemmer.stem(sp.token)
            t1_df_val = self.t1_df.get(stemmed, 0)
            t1_tokens.append(stemmed)

            if self.strategy == "T2" and self._fitted:
                if stemmed in self.vocabulary:
                    kept_t2 = True
                    reason = None
                    t2_tokens.append(stemmed)
                else:
                    kept_t2 = False
                    if t1_df_val < self.min_df:
                        reason = f"df<{self.min_df} (df={t1_df_val})"
                    elif t1_df_val > max_df_abs:
                        reason = f"df>{max_df_abs} (df={t1_df_val})"
                    else:
                        reason = f"oov (df={t1_df_val})"
            else:
                kept_t2 = stemmed in self.vocabulary if self._fitted else True
                reason = None

            trace.append(
                {
                    "position": sp.position,
                    "field": sp.field,
                    "raw_token": sp.token,
                    "raw_df": raw_df_val,
                    "stemmed": stemmed,
                    "t1_df": t1_df_val,
                    "kept_t1": True,
                    "kept_t2": kept_t2,
                    "removal_reason": reason,
                }
            )

        return {
            "raw_tokens": raw_tokens,
            "t1_tokens": t1_tokens,
            "t2_tokens": t2_tokens if self.strategy == "T2" else t1_tokens,
            "trace": trace,
        }
