import time

from .evaluation import map_at_100
from .indexing import index_documents
from .loaders import load
from .preprocess import preprocess_t1, preprocess_t2
from .ranking import BM25Ranker, _tfidf_doc_norms, tfidf_scores, top_k


def _rank_queries(index, queries, use_t2, scorer_name, scorer_params):
    params = dict(scorer_params or {})
    query_terms = {
        query.query_id: preprocess_t2(query.text, index.df) if use_t2 else preprocess_t1(query.text)
        for query in queries
    }
    t0 = time.perf_counter()
    if scorer_name == "tfidf":
        if "doc_norms" not in params:
            params["doc_norms"] = _tfidf_doc_norms(index)
        rankings = {qid: top_k(tfidf_scores(index, terms, **params)) for qid, terms in query_terms.items()}
    elif scorer_name == "bm25":
        ranker = BM25Ranker(index, (term for terms in query_terms.values() for term in terms))
        rankings = {qid: ranker.rank(terms, **params) for qid, terms in query_terms.items()}
    else:
        raise ValueError(f"unknown scorer: {scorer_name}")
    return rankings, time.perf_counter() - t0


def _evaluate_index(index, queries, qrels, dataset, use_t2, scorer_name, scorer_params=None):
    rankings, elapsed = _rank_queries(index, queries, use_t2, scorer_name, scorer_params)
    runs = {qid: [doc_id for doc_id, _ in hits] for qid, hits in rankings.items()}
    return map_at_100(runs, qrels, [q.query_id for q in queries], dataset), elapsed, runs, rankings


def evaluate(dataset, use_t2, scorer_name, scorer_params=None):
    docs, queries, qrels = load(dataset)
    index = index_documents(docs, dataset, use_t2=use_t2, positional=False)
    m, elapsed, runs, _ = _evaluate_index(index, queries, qrels, dataset, use_t2, scorer_name, scorer_params)
    return m, elapsed, runs


def main():
    print(f"{'dataset':<10} {'prep':<6} {'model':<8} {'MAP@100':<8} {'query time (s)':<14}")
    results = {}
    examples = {}
    for ds in ("cranfield", "litsearch"):
        docs, queries, qrels = load(ds)
        examples[ds] = {q.query_id: (q.text, {}) for q in queries[:2]}
        for t2 in (False, True):
            prep = "T1" if not t2 else "T2"
            index = index_documents(docs, ds, use_t2=t2)
            for model in ("tfidf", "bm25"):
                m, elapsed, _, rankings = _evaluate_index(index, queries, qrels, ds, t2, model)
                results[(ds, prep, model)] = m
                print(f"{ds:<10} {prep:<6} {model:<8} {m:<8.4f} {elapsed:<14.1f}", flush=True)
                if not t2:
                    for qid, (_, scores) in examples[ds].items():
                        scores[model] = rankings[qid][:5]
            del index
    for ds, queries in examples.items():
        print(f"\n{ds} — T1/II")
        for qid, (query_text, scores) in queries.items():
            print(f"  [{qid}] {' '.join(query_text.split())}")
            for model, hits in scores.items():
                print(f"  {model}: " + ", ".join(f"{doc_id} ({score:.6f})" for doc_id, score in hits))
    return results


if __name__ == "__main__":
    main()
