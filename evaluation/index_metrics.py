"""Latency, index footprint, RSS, and phrase-query functionality benchmarking."""

from __future__ import annotations

import platform
import sys
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Sequence

import numpy as np
import psutil

from ingestion.schema import Query
from retrieval.boolean_retriever import BooleanRetriever


@dataclass
class LatencyStats:
    """Query latency summary in milliseconds."""

    num_queries: int
    warmup_runs: int
    measured_runs: int
    mean_ms: float
    median_ms: float
    p95_ms: float
    min_ms: float
    max_ms: float
    total_measured_sec: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def get_system_environment() -> dict[str, Any]:
    """Record OS, Python, CPU, and RAM metadata for reproducible timing reports."""
    vm = psutil.virtual_memory()
    return {
        "os": platform.platform(),
        "python_version": sys.version.split()[0],
        "cpu_count_logical": psutil.cpu_count(logical=True),
        "ram_total_gb": round(vm.total / (1024.0**3), 2),
    }


def benchmark_query_latency(
    search_fn: Callable[[str], Any],
    queries: Sequence[Query],
    warmup_runs: int = 1,
    measured_runs: int = 3,
) -> LatencyStats:
    """Measure per-query retrieval latency excluding disk I/O and report generation."""
    query_texts = [q.text for q in queries]
    for _ in range(warmup_runs):
        for qt in query_texts:
            search_fn(qt)

    if not query_texts:
        return LatencyStats(0, warmup_runs, measured_runs, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    per_query_samples: list[list[float]] = [[] for _ in query_texts]
    t_total_start = time.perf_counter()
    for _ in range(measured_runs):
        for idx, qt in enumerate(query_texts):
            t0 = time.perf_counter()
            search_fn(qt)
            per_query_samples[idx].append((time.perf_counter() - t0) * 1000.0)
    total_sec = time.perf_counter() - t_total_start

    arr = np.mean(np.asarray(per_query_samples, dtype=np.float64), axis=1)
    return LatencyStats(
        num_queries=len(query_texts),
        warmup_runs=warmup_runs,
        measured_runs=measured_runs,
        mean_ms=float(np.mean(arr)),
        median_ms=float(np.median(arr)),
        p95_ms=float(np.percentile(arr, 95)),
        min_ms=float(np.min(arr)),
        max_ms=float(np.max(arr)),
        total_measured_sec=total_sec,
    )


@dataclass
class PhraseTestCase:
    """Single labeled phrase-query test case for comparing II vs PII."""

    case_id: str
    phrase: str
    expected_doc_ids: list[str]
    must_exclude_doc_ids: list[str]
    description: str
    expect_supported: bool = True
    expect_supported_by_index: dict[str, bool] | None = None

    def expected_support_for(self, index_type: str) -> bool:
        if self.expect_supported_by_index is not None and index_type in self.expect_supported_by_index:
            return self.expect_supported_by_index[index_type]
        return self.expect_supported


def evaluate_phrase_queries(
    retriever: BooleanRetriever,
    cases: Sequence[PhraseTestCase],
    exact_text_getter: Callable[[str], tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Evaluate phrase query support expectations and accuracy separately.

    Distinguishes unsupported queries (e.g., II lacking positions or all-filtered phrases)
    from accuracy over supported queries (`accuracy_on_supported`), while penalizing any
    mismatch between `resp.supported` and index-specific expected support in `overall_pass_rate`.
    """
    idx_type = retriever.index.index_type
    results: list[dict[str, Any]] = []
    passed_on_supported = 0
    supported_count = 0
    unsupported_count = 0
    support_mismatch_count = 0
    overall_passed_count = 0

    for case in cases:
        t0 = time.perf_counter()
        resp = retriever.search_phrase(
            case.phrase,
            top_k=0,
            exact_text_getter=exact_text_getter,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        expected_support = case.expected_support_for(idx_type)
        support_matched = resp.supported == expected_support
        if not support_matched:
            support_mismatch_count += 1

        returned_set = set(resp.doc_ids)
        exp_set = set(case.expected_doc_ids)
        excl_set = set(case.must_exclude_doc_ids)

        if resp.supported:
            supported_count += 1
            is_exact_match: bool | None = (
                exp_set.issubset(returned_set)
                and returned_set.isdisjoint(excl_set)
                and (returned_set == exp_set if exp_set else len(returned_set) == 0)
            )
            if is_exact_match:
                passed_on_supported += 1
            case_passed = support_matched and bool(is_exact_match)
        else:
            unsupported_count += 1
            is_exact_match = None
            case_passed = support_matched

        if case_passed:
            overall_passed_count += 1

        results.append(
            {
                "case_id": case.case_id,
                "phrase": case.phrase,
                "description": case.description,
                "expect_supported": expected_support,
                "supported": resp.supported,
                "support_matched": support_matched,
                "reason": resp.reason,
                "verified_exact": resp.verified_exact,
                "surviving_terms": resp.surviving_terms,
                "surviving_offsets": resp.surviving_offsets,
                "expected_doc_ids": case.expected_doc_ids,
                "returned_doc_ids": resp.doc_ids,
                "matched_on_supported": is_exact_match,
                "passed": case_passed,
                "latency_ms": latency_ms,
            }
        )

    total = len(cases)
    return {
        "index_type": idx_type,
        "total_cases": total,
        "supported_cases": supported_count,
        "unsupported_cases": unsupported_count,
        "support_mismatch_cases": support_mismatch_count,
        "passed_on_supported": passed_on_supported,
        "accuracy_on_supported": (
            (passed_on_supported / supported_count) if supported_count > 0 else None
        ),
        "overall_passed_cases": overall_passed_count,
        "overall_pass_rate": (overall_passed_count / total) if total > 0 else 0.0,
        "cases": results,
    }
