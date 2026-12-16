"""Run and verify the eight day-4 ranking configurations."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from .evaluation import map_at_100
from .indexing import PositionalIndex, index_path, load_index
from .loaders import LOADERS, load
from .preprocess import preprocess_t1, preprocess_t2
from .ranking import BM25_B, BM25_K1, BM25Ranker, TFIDFRanker


@dataclass(frozen=True)
class Configuration:
    use_t2: bool
    positional: bool
    model: str

    def query_terms(self, text, index):
        return preprocess_t2(text, index.df) if self.use_t2 else preprocess_t1(text)

    def load_index(self, directory, dataset):
        path = index_path(directory, dataset, self.use_t2, self.positional)
        index = load_index(path)
        if isinstance(index, PositionalIndex) != self.positional:
            raise ValueError(f"Unexpected index type in {path}")
        return path, index

    def ranker(self, index, terms):
        return {"TF-IDF": TFIDFRanker, "BM25": BM25Ranker}[self.model](index, terms)


CONFIGS = {
    "E1": Configuration(False, False, "TF-IDF"),
    "E2": Configuration(False, False, "BM25"),
    "E3": Configuration(True, False, "TF-IDF"),
    "E4": Configuration(True, False, "BM25"),
    "E5": Configuration(False, True, "TF-IDF"),
    "E6": Configuration(False, True, "BM25"),
    "E7": Configuration(True, True, "TF-IDF"),
    "E8": Configuration(True, True, "BM25"),
}
PAIRS = [("E1", "E5"), ("E2", "E6"), ("E3", "E7"), ("E4", "E8")]
SCORE_TOLERANCE = 1e-9


def equivalent_rankings(left, right, label):
    if left.keys() != right.keys():
        raise ValueError(f"{label}: query IDs differ")
    max_difference = 0.0
    documents_compared = 0
    for qid, left_hits in left.items():
        right_hits = right[qid]
        if [doc for doc, _ in left_hits] != [doc for doc, _ in right_hits]:
            raise ValueError(f"{label}, query {qid}: ranked documents differ")
        for (doc_id, left_score), (_, right_score) in zip(left_hits, right_hits):
            difference = abs(left_score - right_score)
            if not difference < SCORE_TOLERANCE:
                raise ValueError(f"{label}, query {qid}, document {doc_id}: score difference {difference}")
            max_difference = max(max_difference, difference)
        documents_compared += len(left_hits)
    return {"queries": len(left), "ranked_documents_compared": documents_compared,
            "max_absolute_score_difference": max_difference}


def evaluate_dataset(dataset, index_dir):
    docs, queries, qrels = load(dataset)
    doc_ids = {doc.doc_id for doc in docs}
    results = {}
    rankings = {}
    for code, config in CONFIGS.items():
        path, index = config.load_index(index_dir, dataset)
        if index.doc_lengths.keys() != doc_ids:
            raise ValueError(f"{path}: index and dataset document IDs differ")
        terms = {q.query_id: config.query_terms(q.text, index) for q in queries}
        ranker = config.ranker(index, (term for query in terms.values() for term in query))
        hits = {qid: ranker.rank(query) for qid, query in terms.items()}
        runs = {qid: [doc_id for doc_id, _ in ranking] for qid, ranking in hits.items()}
        score = map_at_100(runs, qrels, [q.query_id for q in queries], dataset)
        results[code] = {"preprocessing": "T2" if config.use_t2 else "T1",
                         "index_type": "PII" if config.positional else "II",
                         "index_path": path.as_posix(), "model": config.model, "map_at_100": score}
        rankings[code] = hits
        print(f"{dataset:<10} {code} {score:.6f} {path.name}", flush=True)
        del ranker, index
    checks = {}
    for left, right in PAIRS:
        pair = f"{left}={right}"
        checks[pair] = equivalent_rankings(rankings[left], rankings[right], f"{dataset} {pair}")
        print(f"{dataset:<10} {pair} {checks[pair]}", flush=True)
    return {"documents": len(docs), "queries": len(queries), "qrels": len(qrels),
            "configurations": results, "equivalence": checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-dir", default="indexes")
    parser.add_argument("--out", type=Path, default=Path("reports/day4.json"))
    args = parser.parse_args()
    report = {"bm25": {"k1": BM25_K1, "b": BM25_B}, "score_tolerance": SCORE_TOLERANCE,
              "datasets": {dataset: evaluate_dataset(dataset, args.index_dir) for dataset in LOADERS}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
