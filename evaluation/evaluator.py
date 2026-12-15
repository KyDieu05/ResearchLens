"""Core IR Evaluator backed by ir-measures (pytrec_eval) and pandas."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import ir_measures
import pandas as pd
from ir_measures import AP, P, R, RR, nDCG

from evaluation.precision_recall import deduplicate_ranked_ids, precision_recall_f1
from ingestion.schema import Qrel, Query


@dataclass
class QueryEvalResult:
    """Evaluation metrics for a single query."""

    query_id: str
    num_retrieved: int
    num_relevant_total: int
    num_relevant_retrieved: int
    precision: float
    recall: float
    f1: float
    ap_at_k: float
    mrr_at_k: float
    ndcg_at_10: float
    p_at_10: float
    r_at_10: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AggregateEvalResult:
    """Macro-averaged evaluation metrics across all evaluated queries."""

    num_queries_total: int
    num_queries_evaluated: int
    num_queries_without_positives: int
    top_k: int
    cutoff_k: int
    map_at_k: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    mrr_at_k: float
    ndcg_at_10: float
    p_at_10: float
    r_at_10: float
    zero_hit_queries: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_qrels_lookup(
    qrels: Sequence[Qrel], relevance_threshold: int = 0
) -> tuple[dict[str, set[str]], dict[str, dict[str, int]]]:
    """Build binary relevant sets (rel > threshold) and graded relevance dicts."""
    binary_rel: dict[str, set[str]] = defaultdict(set)
    graded_rel: dict[str, dict[str, int]] = defaultdict(dict)
    for q in qrels:
        grade = max(0, int(q.relevance))
        if q.relevance > relevance_threshold:
            binary_rel[q.query_id].add(q.doc_id)
            graded_rel[q.query_id][q.doc_id] = grade
        else:
            graded_rel[q.query_id][q.doc_id] = 0
    return dict(binary_rel), dict(graded_rel)


class Evaluator:
    """Evaluates ranked or Boolean retrieval results against normalized qrels."""

    def __init__(
        self,
        queries: Sequence[Query],
        qrels: Sequence[Qrel],
        relevance_threshold: int = 0,
        top_k: int = 100,
        cutoff_k: int = 10,
        exclude_queries_without_positives: bool = True,
    ) -> None:
        self.queries = list(queries)
        self.qrels = list(qrels)
        self.relevance_threshold = relevance_threshold
        self.top_k = top_k
        self.cutoff_k = cutoff_k
        self.exclude_queries_without_positives = exclude_queries_without_positives
        self.binary_rel, self.graded_rel = build_qrels_lookup(qrels, relevance_threshold)

    def evaluate_rankings(
        self, rankings_by_qid: Mapping[str, Sequence[str]]
    ) -> tuple[AggregateEvalResult, list[QueryEvalResult]]:
        """Evaluate rankings mapping query_id -> ordered retrieved doc_ids."""
        eval_qids: list[str] = []
        deduped_by_qid: dict[str, list[str]] = {}
        without_pos = 0
        zero_hits = 0

        for q in self.queries:
            qid = q.query_id
            rel_set = self.binary_rel.get(qid, set())
            if not rel_set:
                without_pos += 1
                if self.exclude_queries_without_positives:
                    continue
            eval_qids.append(qid)
            ranked = deduplicate_ranked_ids(rankings_by_qid.get(qid, []))[: self.top_k]
            deduped_by_qid[qid] = ranked
            if not ranked:
                zero_hits += 1

        if not eval_qids:
            agg = AggregateEvalResult(
                num_queries_total=len(self.queries),
                num_queries_evaluated=0,
                num_queries_without_positives=without_pos,
                top_k=self.top_k,
                cutoff_k=self.cutoff_k,
                map_at_k=0.0,
                macro_precision=0.0,
                macro_recall=0.0,
                macro_f1=0.0,
                mrr_at_k=0.0,
                ndcg_at_10=0.0,
                p_at_10=0.0,
                r_at_10=0.0,
                zero_hit_queries=zero_hits,
            )
            return agg, []

        # Single ir-measures pass for AP@top_k, RR@top_k, exponential nDCG@cutoff_k, P@cutoff_k, R@cutoff_k.
        # Transform qrels > threshold to (2^rel - 1) so binary measures (rel>=1) and nDCG match exactly.
        m_ap = AP(rel=1) @ self.top_k
        m_rr = RR(rel=1) @ self.top_k
        m_ndcg = nDCG @ self.cutoff_k
        m_p_cut = P(rel=1) @ self.cutoff_k
        m_r_cut = R(rel=1) @ self.cutoff_k

        eval_qid_set = set(eval_qids)
        ir_qrels = [
            ir_measures.Qrel(
                q.query_id,
                q.doc_id,
                (2 ** int(q.relevance) - 1) if q.relevance > self.relevance_threshold else 0,
            )
            for q in self.qrels
            if q.query_id in eval_qid_set
        ]
        # Synthetic strictly-descending scores preserve the caller's exact tie-broken rank order
        ir_run = [
            ir_measures.ScoredDoc(qid, doc_id, float(len(deduped_by_qid[qid]) - idx))
            for qid in eval_qids
            for idx, doc_id in enumerate(deduped_by_qid[qid])
        ]
        ir_scores: dict[str, dict[Any, float]] = defaultdict(dict)
        for item in ir_measures.iter_calc([m_ap, m_rr, m_ndcg, m_p_cut, m_r_cut], ir_qrels, ir_run):
            ir_scores[item.query_id][item.measure] = float(item.value)

        per_query: list[QueryEvalResult] = []
        for qid in eval_qids:
            rel_set = self.binary_rel.get(qid, set())
            retrieved = deduped_by_qid[qid]
            p, r, f1 = precision_recall_f1(retrieved, rel_set, k=self.top_k)
            tp = sum(1 for did in retrieved if did in rel_set)
            q_ir = ir_scores.get(qid, {})

            per_query.append(
                QueryEvalResult(
                    query_id=qid,
                    num_retrieved=len(retrieved),
                    num_relevant_total=len(rel_set),
                    num_relevant_retrieved=tp,
                    precision=p,
                    recall=r,
                    f1=f1,
                    ap_at_k=q_ir.get(m_ap, 0.0),
                    mrr_at_k=q_ir.get(m_rr, 0.0),
                    ndcg_at_10=q_ir.get(m_ndcg, 0.0),
                    p_at_10=q_ir.get(m_p_cut, 0.0),
                    r_at_10=q_ir.get(m_r_cut, 0.0),
                )
            )

        df = pd.DataFrame([pq.to_dict() for pq in per_query])
        agg = AggregateEvalResult(
            num_queries_total=len(self.queries),
            num_queries_evaluated=len(per_query),
            num_queries_without_positives=without_pos,
            top_k=self.top_k,
            cutoff_k=self.cutoff_k,
            map_at_k=float(df["ap_at_k"].mean()),
            macro_precision=float(df["precision"].mean()),
            macro_recall=float(df["recall"].mean()),
            macro_f1=float(df["f1"].mean()),
            mrr_at_k=float(df["mrr_at_k"].mean()),
            ndcg_at_10=float(df["ndcg_at_10"].mean()),
            p_at_10=float(df["p_at_10"].mean()),
            r_at_10=float(df["r_at_10"].mean()),
            zero_hit_queries=zero_hits,
        )
        return agg, per_query
