import argparse
import random
from collections import Counter
from statistics import mean

from .evaluation import average_precision, relevant_docs_by_query
from .indexing import index_documents
from .loaders import load
from .ranking import BM25_B, BM25_K1, BM25Ranker
from .preprocess import preprocess_t1


K1_VALUES = [0.9, 1.2, 1.5, 2.0]
B_VALUES = [0.3, 0.5, 0.75, 0.9]
N_FOLDS = 5
SEED = 42


def _ap_for_params(ranker, query_terms, relevant, k1, b):
    aps = {}
    for qid, terms in query_terms.items():
        ranked = [doc_id for doc_id, _ in ranker.rank(terms, k1, b)]
        aps[qid] = average_precision(ranked, relevant.get(qid, set()))
    return aps


def query_folds(query_ids):
    qids = list(query_ids)
    random.Random(SEED).shuffle(qids)
    expected = set(qids)
    test_folds = [qids[i::N_FOLDS] for i in range(N_FOLDS)]
    test_counts = Counter(qid for fold in test_folds for qid in fold)
    if len(expected) != len(qids) or test_counts != dict.fromkeys(expected, 1):
        raise ValueError("Each unique query must occur in test exactly once")

    folds = []
    for test_ids in test_folds:
        held_out = set(test_ids)
        train_ids = [qid for qid in qids if qid not in held_out]
        if set(train_ids) & held_out or set(train_ids) | held_out != expected:
            raise ValueError("Train and test must partition the queries in each fold")
        folds.append((train_ids, test_ids))
    return folds


def tune_bm25(dataset="cranfield"):
    docs, queries, qrels = load(dataset)
    folds = query_folds(q.query_id for q in queries)
    print(f"Verified {len(queries)} queries: disjoint train/test in each fold, one test appearance per query",
          flush=True)
    index = index_documents(docs, dataset, use_t2=False, positional=False)
    query_terms = {q.query_id: preprocess_t1(q.text) for q in queries}
    ranker = BM25Ranker(index, (term for terms in query_terms.values() for term in terms))
    relevant = relevant_docs_by_query(qrels, dataset)
    grid = [(k1, b) for k1 in K1_VALUES for b in B_VALUES]
    aps = {}
    table = {}
    print("grid MAP@100 on all queries (T1/II):", flush=True)
    for k1, b in grid:
        aps[k1, b] = _ap_for_params(ranker, query_terms, relevant, k1, b)
        table[k1, b] = mean(aps[k1, b].values())
        print(f"  k1={k1} b={b}: {table[k1, b]:.4f}", flush=True)

    test_maps = []
    for f, (train_ids, test_ids) in enumerate(folds, start=1):
        # With the corpus fixed, an AP depends only on the query and parameters.
        train_maps = {pair: mean(aps[pair][qid] for qid in train_ids) for pair in grid}
        best = max(train_maps, key=train_maps.get)
        best_map = train_maps[best]
        m_test = mean(aps[best][qid] for qid in test_ids)
        m_default = mean(aps[BM25_K1, BM25_B][qid] for qid in test_ids)
        test_maps.append((best, best_map, m_test, m_default))
        print(f"  fold {f} (n={len(test_ids)}): chose k1={best[0]} b={best[1]} (train MAP {best_map:.4f}); "
              f"test MAP {m_test:.4f} vs default {m_default:.4f}", flush=True)
    avg_best = sum(t[2] for t in test_maps) / len(test_maps)
    avg_def = sum(t[3] for t in test_maps) / len(test_maps)
    print(f"avg test MAP (tuned): {avg_best:.4f}; avg test MAP (default): {avg_def:.4f}")
    return table, test_maps, avg_best, avg_def


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("cranfield", "litsearch"))
    args = parser.parse_args()
    print("=== BM25 k1/b tuning, T1 + II, 5-fold, seed 42 ===")
    for ds in (args.dataset,) if args.dataset else ("cranfield", "litsearch"):
        print(f"\n--- {ds} ---")
        tune_bm25(ds)


if __name__ == "__main__":
    main()
