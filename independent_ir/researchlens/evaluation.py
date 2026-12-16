"""Evaluation: MAP@100, precision@k, with binary relevance (Cranfield 1-4 = relevant, -1 = not)."""


def binary_relevant(relevance, dataset="cranfield"):
    if dataset == "cranfield":
        return relevance in (1, 2, 3, 4)
    return relevance > 0


def _validate_ranking(ranked_doc_ids):
    if len(set(ranked_doc_ids)) != len(ranked_doc_ids):
        raise ValueError("Duplicate document ID in ranking")


def average_precision(ranked_doc_ids, relevant_ids, cutoff=100):
    """AP with denominator = total number of relevant docs for the query."""
    _validate_ranking(ranked_doc_ids)
    if not relevant_ids:
        return 0.0
    hits = 0
    sum_prec = 0.0
    for rank, doc_id in enumerate(ranked_doc_ids[:cutoff], start=1):
        if doc_id in relevant_ids:
            hits += 1
            sum_prec += hits / rank
    return sum_prec / len(relevant_ids)


def relevant_docs_by_query(qrels, dataset):
    rel_by_query = {}
    for q in qrels:
        if binary_relevant(q.relevance, dataset):
            rel_by_query.setdefault(q.query_id, set()).add(q.doc_id)
    return rel_by_query


def map_at_100(runs, qrels, query_ids, dataset="cranfield"):
    """Average over all query IDs, counting missing rankings as zero AP."""
    rel_by_query = relevant_docs_by_query(qrels, dataset)
    aps = []
    for query_id in query_ids:
        ranked = runs.get(query_id, [])
        aps.append(average_precision(ranked, rel_by_query.get(query_id, set())))
    return sum(aps) / len(aps) if aps else 0.0


def precision_at_k(ranked_doc_ids, relevant_ids, k):
    _validate_ranking(ranked_doc_ids)
    top = ranked_doc_ids[:k]
    if not top:
        return 0.0
    return sum(1 for d in top if d in relevant_ids) / k
