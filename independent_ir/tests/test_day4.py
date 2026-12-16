from collections import Counter

import pytest

from researchlens.experiments import CONFIGS, equivalent_rankings
from researchlens.indexing import build_positional, index_path, save_index
from researchlens.ranking import bm25_scores, tfidf_scores, top_k
from researchlens.search import explain
from researchlens.tune_bm25 import query_folds


@pytest.mark.parametrize(("code", "scalar_scores"), [("E5", tfidf_scores), ("E6", bm25_scores)])
def test_saved_pii_ranking_and_term_breakdown(tmp_path, code, scalar_scores):
    index = build_positional({"10": (["a", "gap", "a", "b"], {"a", "b"}),
                              "2": (["a", "c"], None), "empty": ([], None)})
    save_index(index, index_path(tmp_path, "sample", False, True))
    config = CONFIGS[code]
    _, loaded = config.load_index(tmp_path, "sample")
    terms = ["a", "a", "b", "missing"]
    ranker = config.ranker(loaded, terms)
    hits = ranker.rank(terms)
    reference = top_k(scalar_scores(loaded, terms))
    assert equivalent_rankings({"q": hits}, {"q": reference}, code)["queries"] == 1
    details = explain(loaded, ranker, config.model, terms, hits)
    for doc_id, score in hits:
        assert details[doc_id].keys() == set(terms)
        assert sum(details[doc_id].values()) == pytest.approx(score)
        assert details[doc_id]["missing"] == 0


@pytest.mark.parametrize("right", [[("b", 1.0)], [("a", 1.000000002)], []])
def test_equivalence_fails_on_rank_or_score_mismatch(right):
    with pytest.raises(ValueError, match="query q"):
        equivalent_rankings({"q": [("a", 1.0)]}, {"q": right}, "E1=E5")


def test_folds_hold_out_every_query_once():
    qids = [str(i) for i in range(597)]
    folds = query_folds(qids)
    assert [len(test) for _, test in folds] == [120, 120, 119, 119, 119]
    assert Counter(qid for _, test in folds for qid in test) == dict.fromkeys(qids, 1)
    for train, test in folds:
        assert set(train).isdisjoint(test)
        assert set(train).union(test) == set(qids)
    with pytest.raises(ValueError, match="unique query"):
        query_folds([*qids, "0"])
