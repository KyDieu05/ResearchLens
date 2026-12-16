import math
from collections import Counter
from heapq import nsmallest

import numpy as np

BM25_K1 = 1.2
BM25_B = 0.75


def _tfidf_doc_norms(index):
    """Precompute per-doc L2 norms of TF-IDF weights over all indexed terms."""
    n_docs = index.n_docs
    norms = {doc_id: 0.0 for doc_id in index.doc_lengths}
    for term in index.postings:
        idf = math.log(n_docs / index.df[term])
        for doc_id, tf in index.term_frequencies(term):
            w = (1 + math.log(tf)) * idf
            norms[doc_id] += w * w
    return {d: math.sqrt(s) if s > 0 else 0.0 for d, s in norms.items()}


def _tfidf_query_weights(index, query_terms):
    q_weights = {}
    q_norm_sq = 0.0
    for term, qtf in Counter(query_terms).items():
        df = index.df.get(term, 0)
        if df == 0:
            continue
        idf = math.log(index.n_docs / df)
        qw = (1 + math.log(qtf)) * idf
        q_weights[term] = qw
        q_norm_sq += qw * qw
    return q_weights, math.sqrt(q_norm_sq)


def tfidf_scores(index, query_terms, doc_norms=None):
    """Return positive cosine scores using log-scaled document and query TF."""
    q_weights, q_norm = _tfidf_query_weights(index, query_terms)
    if q_norm == 0:
        return {}
    doc_dot = {}
    for term, qw in q_weights.items():
        idf = math.log(index.n_docs / index.df[term])
        for doc_id, tf in index.term_frequencies(term):
            dw = (1 + math.log(tf)) * idf
            doc_dot[doc_id] = doc_dot.get(doc_id, 0.0) + qw * dw
    if doc_norms is None:
        doc_norms = _tfidf_doc_norms(index)
    scores = {}
    for doc_id, dot in doc_dot.items():
        norm = doc_norms.get(doc_id, 0.0)
        if norm > 0 and dot > 0:
            scores[doc_id] = dot / (norm * q_norm)
    return scores


def _bm25_idf(n_docs, df):
    return math.log(1 + (n_docs - df + 0.5) / (df + 0.5))


def _bm25_term_score(idf, tf, k1, b, doc_length, avgdl):
    return idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * doc_length / avgdl))


def bm25_scores(index, query_terms, k1=BM25_K1, b=BM25_B):
    """idf = ln(1 + (N-df+0.5)/(df+0.5)); score = sum idf * tf*(k1+1)/(tf + k1*(1-b+b*dl/avgdl)).

    Each distinct query term counted once.
    Returns dict doc_id -> score, only docs with score > 0.
    """
    n_docs = index.n_docs
    avgdl = index.avgdl or 1.0
    scores = {}
    for term in sorted(set(query_terms)):
        plist = index.term_frequencies(term)
        if not plist:
            continue
        idf = _bm25_idf(n_docs, index.df[term])
        for doc_id, tf in plist:
            dl = index.doc_lengths[doc_id]
            scores[doc_id] = scores.get(doc_id, 0.0) + _bm25_term_score(idf, tf, k1, b, dl, avgdl)
    return scores


def _top_array_scores(doc_ids, scores, limit):
    candidates = np.flatnonzero(scores > 0)
    # Rows are in ascending doc_id order, so stable sorting resolves ties.
    order = np.argsort(-scores[candidates], kind="stable")[:min(limit, 100)]
    return [(doc_ids[row], float(scores[row])) for row in candidates[order]]


class TFIDFRanker:
    """Reuse document weights and norms across queries."""

    def __init__(self, index, terms):
        self.index = index
        self.doc_ids = sorted(index.doc_lengths)
        self.doc_rows = {doc_id: row for row, doc_id in enumerate(self.doc_ids)}
        self.norms = np.zeros(index.n_docs)
        self.postings = {}
        terms = set(terms)
        log_tf = [0.0] + [1 + math.log(tf) for tf in range(1, max(index.doc_lengths.values(), default=0) + 1)]
        log_tf = np.array(log_tf)
        for term, df in index.df.items():
            entries = index.term_frequencies(term)
            rows = np.array([self.doc_rows[doc_id] for doc_id, _ in entries], dtype=np.intp)
            tf = np.array([tf for _, tf in entries], dtype=np.intp)
            weights = log_tf[tf] * math.log(index.n_docs / df)
            self.norms[rows] += weights * weights
            if term in terms:
                self.postings[term] = rows, weights
        np.sqrt(self.norms, out=self.norms)

    def rank(self, terms, limit=100):
        weights, norm = _tfidf_query_weights(self.index, terms)
        if norm == 0:
            return []
        scores = np.zeros(self.index.n_docs)
        for term, weight in weights.items():
            rows, doc_weights = self.postings[term]
            scores[rows] += weight * doc_weights
        nonzero = scores > 0
        scores[nonzero] /= self.norms[nonzero] * norm
        return _top_array_scores(self.doc_ids, scores, limit)


class BM25Ranker:
    """Reuse numeric postings and lengths across queries and parameter pairs."""

    def __init__(self, index, terms):
        self.doc_ids = sorted(index.doc_lengths)
        doc_rows = {doc_id: row for row, doc_id in enumerate(self.doc_ids)}
        lengths = np.array([index.doc_lengths[doc_id] for doc_id in self.doc_ids], dtype=float)
        self.avgdl = index.avgdl or 1.0
        self.postings = {}
        for term in set(terms).intersection(index.df):
            entries = index.term_frequencies(term)
            rows = np.array([doc_rows[doc_id] for doc_id, _ in entries], dtype=np.intp)
            tf = np.array([tf for _, tf in entries], dtype=float)
            self.postings[term] = rows, tf, lengths[rows], _bm25_idf(index.n_docs, index.df[term])

    def rank(self, terms, k1=BM25_K1, b=BM25_B, limit=100):
        scores = np.zeros(len(self.doc_ids))
        for term in sorted(set(terms).intersection(self.postings)):
            rows, tf, dl, idf = self.postings[term]
            scores[rows] += _bm25_term_score(idf, tf, k1, b, dl, self.avgdl)
        return _top_array_scores(self.doc_ids, scores, limit)


def top_k(scores, k=100):
    """Return up to 100 positive scores, breaking ties by ascending doc_id."""
    positive = ((doc_id, score) for doc_id, score in scores.items() if score > 0)
    return nsmallest(min(k, 100), positive, key=lambda hit: (-hit[1], hit[0]))
