"""Search a saved index and show how each query term contributes."""

import argparse
import math

from .experiments import CONFIGS
from .loaders import LOADERS, load
from .ranking import BM25_B, BM25_K1, _bm25_idf, _bm25_term_score, _tfidf_query_weights


def explain(index, ranker, model, query, hits):
    doc_ids = [doc_id for doc_id, _ in hits]
    breakdown = {doc_id: dict.fromkeys(query, 0.0) for doc_id in doc_ids}
    if not doc_ids:
        return breakdown
    if model == "TF-IDF":
        weights, query_norm = _tfidf_query_weights(index, query)
    for term in dict.fromkeys(query):
        if term not in index.df:
            continue
        frequencies = {doc_id: tf for doc_id, tf in index.term_frequencies(term) if doc_id in breakdown}
        for doc_id, tf in frequencies.items():
            if model == "TF-IDF":
                doc_weight = (1 + math.log(tf)) * math.log(index.n_docs / index.df[term])
                norm = ranker.norms[ranker.doc_rows[doc_id]]
                contribution = weights[term] * doc_weight / (norm * query_norm)
            else:
                contribution = _bm25_term_score(
                    _bm25_idf(index.n_docs, index.df[term]), tf, BM25_K1, BM25_B,
                    index.doc_lengths[doc_id], index.avgdl,
                )
            breakdown[doc_id][term] = contribution
    return breakdown


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=LOADERS, required=True)
    parser.add_argument("--config", choices=CONFIGS, required=True)
    parser.add_argument("--query", help="Prompt for a query when omitted")
    parser.add_argument("--index-dir", default="indexes")
    args = parser.parse_args()
    query = args.query if args.query is not None else input("Nhập query: ")
    config = CONFIGS[args.config]
    _, index = config.load_index(args.index_dir, args.dataset)
    terms = config.query_terms(query, index)
    ranker = config.ranker(index, terms)
    hits = ranker.rank(terms, limit=10)
    if not hits:
        print("Không có tài liệu có điểm dương.")
        return
    docs, _, _ = load(args.dataset)
    titles = {doc.doc_id: " ".join((doc.title or "").split()) for doc in docs}
    contributions = explain(index, ranker, config.model, terms, hits)
    print("Hạng\tID\tTiêu đề\tĐiểm\tĐóng góp theo term")
    for rank, (doc_id, score) in enumerate(hits, start=1):
        details = ", ".join(f"{term}={value:.9f}" for term, value in contributions[doc_id].items())
        print(f"{rank}\t{doc_id}\t{titles[doc_id]}\t{score:.9f}\t{details}")


if __name__ == "__main__":
    main()
