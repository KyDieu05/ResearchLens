"""Evaluation engine: Precision, Recall, F1, AP, MAP, MRR, and nDCG@k.

Relevance conventions:
- Binary relevance: Cranfield labels 1-4 are relevant, -1 is not relevant;
  LitSearch (and other datasets) treat relevance > 0 as relevant.
- Graded relevance (for nDCG):
  * Cranfield ``cranfield_scale="readme"`` (default, per original cranqrel.readme):
    label 1 -> gain 4 (most relevant), 2 -> 3, 3 -> 2, 4 -> 1, -1 -> 0.
  * Cranfield ``cranfield_scale="ir_datasets"`` (for comparison):
    label 1..4 -> gain 1..4, -1 -> 0.
  * Other datasets: ``max(0, relevance)``.
- nDCG uses TREC / ``pytrec_eval`` linear discount ``gain / log2(rank + 1)`` by default
  (set ``exp_gain=True`` for ``(2**gain - 1) / log2(rank + 1)``).
- Queries missing from ``runs`` or with empty rankings contribute 0.0 to every metric.
- Duplicate document IDs in a ranking raise ``ValueError``.
"""

import math


def binary_relevant(relevance, dataset="cranfield"):
    if dataset == "cranfield":
        return relevance in (1, 2, 3, 4)
    return relevance > 0


def graded_gain(relevance, dataset="cranfield", cranfield_scale="readme"):
    if dataset == "cranfield":
        if relevance not in (1, 2, 3, 4):
            return 0
        if cranfield_scale == "readme":
            return 5 - relevance
        if cranfield_scale == "ir_datasets":
            return relevance
        raise ValueError(f"Unknown cranfield_scale: {cranfield_scale}")
    return max(0, int(relevance))


def _validate_ranking(ranked_doc_ids):
    if len(set(ranked_doc_ids)) != len(ranked_doc_ids):
        raise ValueError("Duplicate document ID in ranking")


def _validate_k(k):
    if k <= 0:
        raise ValueError(f"Cutoff k must be positive, got {k}")


def precision_at_k(ranked_doc_ids, relevant_ids, k):
    _validate_ranking(ranked_doc_ids)
    _validate_k(k)
    top = ranked_doc_ids[:k]
    if not top:
        return 0.0
    return sum(1 for d in top if d in relevant_ids) / k


def recall_at_k(ranked_doc_ids, relevant_ids, k):
    _validate_ranking(ranked_doc_ids)
    _validate_k(k)
    if not relevant_ids:
        return 0.0
    top = ranked_doc_ids[:k]
    if not top:
        return 0.0
    return sum(1 for d in top if d in relevant_ids) / len(relevant_ids)


def f1_at_k(ranked_doc_ids, relevant_ids, k):
    p = precision_at_k(ranked_doc_ids, relevant_ids, k)
    r = recall_at_k(ranked_doc_ids, relevant_ids, k)
    if p + r == 0.0:
        return 0.0
    return 2.0 * p * r / (p + r)


def average_precision(ranked_doc_ids, relevant_ids, cutoff=100):
    """AP with denominator = total number of relevant docs for the query."""
    _validate_ranking(ranked_doc_ids)
    _validate_k(cutoff)
    if not relevant_ids:
        return 0.0
    hits = 0
    sum_prec = 0.0
    for rank, doc_id in enumerate(ranked_doc_ids[:cutoff], start=1):
        if doc_id in relevant_ids:
            hits += 1
            sum_prec += hits / rank
    return sum_prec / len(relevant_ids)


def reciprocal_rank(ranked_doc_ids, relevant_ids, cutoff=100):
    """Reciprocal rank of the first relevant doc within cutoff, else 0.0."""
    _validate_ranking(ranked_doc_ids)
    _validate_k(cutoff)
    if not relevant_ids:
        return 0.0
    for rank, doc_id in enumerate(ranked_doc_ids[:cutoff], start=1):
        if doc_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked_doc_ids, rel_gains, k=10, exp_gain=False):
    """nDCG@k using TREC/pytrec_eval linear gain by default (or 2^g - 1 if exp_gain=True)."""
    _validate_ranking(ranked_doc_ids)
    _validate_k(k)
    positive_gains = sorted((g for g in rel_gains.values() if g > 0), reverse=True)
    if not positive_gains:
        return 0.0

    def _gain(g):
        return (2**g - 1) if exp_gain else g

    idcg = sum(
        _gain(g) / math.log2(rank + 1)
        for rank, g in enumerate(positive_gains[:k], start=1)
    )
    if idcg == 0.0:
        return 0.0

    dcg = 0.0
    for rank, doc_id in enumerate(ranked_doc_ids[:k], start=1):
        g = rel_gains.get(doc_id, 0)
        if g > 0:
            dcg += _gain(g) / math.log2(rank + 1)
    return dcg / idcg


def relevant_docs_by_query(qrels, dataset):
    rel_by_query = {}
    for q in qrels:
        if binary_relevant(q.relevance, dataset):
            rel_by_query.setdefault(q.query_id, set()).add(q.doc_id)
    return rel_by_query


def graded_docs_by_query(qrels, dataset="cranfield", cranfield_scale="readme"):
    gains_by_query = {}
    for q in qrels:
        g = graded_gain(q.relevance, dataset=dataset, cranfield_scale=cranfield_scale)
        if g > 0:
            gains_by_query.setdefault(q.query_id, {})[q.doc_id] = g
    return gains_by_query


def map_at_100(runs, qrels, query_ids, dataset="cranfield"):
    """Average over all query IDs, counting missing rankings as zero AP."""
    rel_by_query = relevant_docs_by_query(qrels, dataset)
    aps = []
    for query_id in query_ids:
        ranked = runs.get(query_id, [])
        aps.append(average_precision(ranked, rel_by_query.get(query_id, set())))
    return sum(aps) / len(aps) if aps else 0.0


def evaluate_query(ranked_doc_ids, relevant_ids, rel_gains, ks=(10, 100), cutoff=100):
    """Compute all IR metrics for a single query."""
    metrics = {
        "ap_at_100": average_precision(ranked_doc_ids, relevant_ids, cutoff=cutoff),
        "mrr": reciprocal_rank(ranked_doc_ids, relevant_ids, cutoff=cutoff),
        "ndcg_at_10": ndcg_at_k(ranked_doc_ids, rel_gains, k=10),
    }
    for k in ks:
        metrics[f"p_at_{k}"] = precision_at_k(ranked_doc_ids, relevant_ids, k)
        metrics[f"r_at_{k}"] = recall_at_k(ranked_doc_ids, relevant_ids, k)
        metrics[f"f1_at_{k}"] = f1_at_k(ranked_doc_ids, relevant_ids, k)
    return metrics


def evaluate_run(
    runs,
    qrels,
    query_ids,
    dataset="cranfield",
    cranfield_scale="readme",
    ks=(10, 100),
    cutoff=100,
):
    """Evaluate a full run across all query_ids (missing/empty rankings score 0.0)."""
    rel_by_query = relevant_docs_by_query(qrels, dataset)
    gains_by_query = graded_docs_by_query(qrels, dataset=dataset, cranfield_scale=cranfield_scale)

    per_query = {}
    for qid in query_ids:
        ranked = runs.get(qid, [])
        per_query[qid] = evaluate_query(
            ranked,
            rel_by_query.get(qid, set()),
            gains_by_query.get(qid, {}),
            ks=ks,
            cutoff=cutoff,
        )

    n = len(query_ids)
    if n == 0:
        return {"summary": {}, "per_query": {}}

    metric_names = list(next(iter(per_query.values())).keys())
    summary = {}
    for name in metric_names:
        summary_key = "map_at_100" if name == "ap_at_100" else name
        summary[summary_key] = sum(row[name] for row in per_query.values()) / n
    return {"summary": summary, "per_query": per_query}
