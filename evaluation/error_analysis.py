"""Error analysis helpers: good/bad query selection, term traces, and model comparisons."""

from __future__ import annotations

from typing import Any, Sequence

from evaluation.evaluator import QueryEvalResult
from ingestion.schema import Document, Qrel, Query
from preprocessing.term_selector import TermSelector
from retrieval.engine import SearchEngine


def select_good_and_bad_queries(
    per_query_results: Sequence[QueryEvalResult],
    queries_by_id: dict[str, Query],
    n_good: int = 4,
    n_bad: int = 4,
) -> tuple[list[QueryEvalResult], list[QueryEvalResult]]:
    """Select representative high-AP (good) and low-AP (bad) queries deterministically.

    Criterion:
    - Good queries: highest AP@100 (tie-break by nDCG@10 desc, query_id asc) among queries with >=1 relevant doc.
    - Bad queries: lowest AP@100 (prefer AP@100 == 0 or lowest non-trivial queries with non-empty text, tie-break by query_id asc).
    """
    valid = [r for r in per_query_results if r.num_relevant_total > 0 and r.query_id in queries_by_id]
    good = sorted(valid, key=lambda r: (-r.ap_at_k, -r.ndcg_at_10, r.query_id))[:n_good]
    good_ids = {r.query_id for r in good}
    bad = sorted(
        [r for r in valid if r.query_id not in good_ids],
        key=lambda r: (r.ap_at_k, r.ndcg_at_10, -r.num_relevant_total, r.query_id),
    )[:n_bad]
    return good, bad


def inspect_query_case(
    engine: SearchEngine,
    dataset: str,
    query: Query,
    relevant_doc_ids: set[str],
    graded_map: dict[str, int],
    term_strategy: str = "T1",
    index_type: str = "II",
    ranker: str = "bm25",
    top_k: int = 5,
) -> dict[str, Any]:
    """Produce detailed diagnostic info for a single query: top hits, missed relevant docs, and term contributions."""
    resp = engine.search(
        dataset=dataset,
        term_strategy=term_strategy,
        index_type=index_type,
        ranker=ranker,
        query=query.text,
        top_k=100,
        explain=True,
    )
    bundle = engine.get_bundle(dataset, term_strategy, index_type)
    docs_map = engine.get_documents(dataset)
    selector = bundle.selector
    q_trace = selector.explain_tokens("", query.text)

    top_hits = []
    for h in resp.hits[:top_k]:
        top_hits.append(
            {
                "rank": h.rank,
                "doc_id": h.doc_id,
                "score": round(h.score, 6),
                "is_relevant": h.doc_id in relevant_doc_ids,
                "grade": graded_map.get(h.doc_id, 0),
                "doc_length": bundle.index.doc_length(h.doc_id),
                "title": h.title[:140],
                "term_contributions": {
                    k: round(v, 4)
                    for k, v in sorted(h.term_contributions.items(), key=lambda x: -x[1])
                },
            }
        )

    rank_by_doc = {h.doc_id: (h.rank, h.score) for h in resp.hits}
    relevant_details = []
    for rel_id in sorted(relevant_doc_ids):
        doc: Document | None = docs_map.get(rel_id)
        rank_info = rank_by_doc.get(rel_id)
        doc_terms = set(selector.process_query((doc.title + " " + doc.text) if doc else ""))
        overlap = sorted(set(resp.processed_terms) & doc_terms)
        relevant_details.append(
            {
                "doc_id": rel_id,
                "grade": graded_map.get(rel_id, 1),
                "retrieved_rank": rank_info[0] if rank_info else None,
                "score": round(rank_info[1], 6) if rank_info else 0.0,
                "doc_length": bundle.index.doc_length(rel_id),
                "title": doc.title[:140] if doc else "",
                "matched_query_terms": overlap,
                "missed_query_terms": sorted(set(resp.processed_terms) - doc_terms),
            }
        )

    term_dfs = {t: bundle.index.df(t) for t in resp.processed_terms}
    return {
        "query_id": query.query_id,
        "query_text": query.text,
        "processed_terms": resp.processed_terms,
        "term_dfs": term_dfs,
        "query_token_trace": q_trace["trace"],
        "top_hits": top_hits,
        "relevant_details": relevant_details,
    }


def compare_t1_t2_example(
    doc: Document,
    query: Query,
    t1_selector: TermSelector,
    t2_selector: TermSelector,
) -> dict[str, Any]:
    """Generate before/after T1 and T2 token trace with DF and removal reason on real doc + query."""
    doc_t1 = t1_selector.explain_tokens(doc.title, doc.text)
    doc_t2 = t2_selector.explain_tokens(doc.title, doc.text)
    q_t1 = t1_selector.explain_tokens("", query.text)
    q_t2 = t2_selector.explain_tokens("", query.text)
    doc_removed_stops = [tr for tr in doc_t2["trace"] if tr["removal_reason"] == "stopword"]
    doc_removed_df = [
        tr for tr in doc_t2["trace"] if tr["removal_reason"] and tr["removal_reason"] != "stopword"
    ]
    return {
        "doc_id": doc.doc_id,
        "doc_title": doc.title,
        "doc_text_snippet": doc.text[:400],
        "doc_raw_tokens": doc_t1["raw_tokens"][:40],
        "doc_t1_tokens": doc_t1["t1_tokens"][:30],
        "doc_t2_tokens": doc_t2["t2_tokens"][:30],
        "doc_trace": doc_t2["trace"][:40],
        "doc_removed_stops": doc_removed_stops,
        "doc_removed_df": doc_removed_df,
        "query_id": query.query_id,
        "query_text": query.text,
        "query_raw_tokens": q_t1["raw_tokens"],
        "query_t1_tokens": q_t1["t1_tokens"],
        "query_t2_tokens": q_t2["t2_tokens"],
        "query_trace": q_t2["trace"],
    }
