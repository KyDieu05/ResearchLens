import json

import pytest

from researchlens.boolean import boolean_and, boolean_or, phrase_query
from researchlens.indexing import (
    Index,
    PositionalIndex,
    build_index,
    build_positional,
    load_index,
    save_index,
)
from researchlens.preprocess import build_t2_vocabulary

# T1 tokens with positions (positional indexes track pre-filter positions)
T1 = {
    "d1": ["thin", "boundari", "layer", "near", "left", "wing", "boundari"],
    "d2": ["thick", "boundari", "layer", "model"],
    "d3": ["layer", "boundari", "interact"],
    "d4": ["wing", "lift"],
}


def make_indexes(use_t2):
    if use_t2:
        vocab = build_t2_vocabulary(list(T1.values()))
        ii = build_index({k: [t for t in v if t in vocab] for k, v in T1.items()})
        pii = build_positional({k: (v, vocab) for k, v in T1.items()})
    else:
        ii = build_index(T1)
        pii = build_positional({k: (v, None) for k, v in T1.items()})
    return ii, pii


def test_postings_and_df():
    ii, pii = make_indexes(use_t2=False)
    assert ii.postings["wing"] == [("d1", 1), ("d4", 1)]
    assert ii.df["boundari"] == 3
    assert ii.doc_lengths == {"d1": 7, "d2": 4, "d3": 3, "d4": 2}
    assert abs(ii.avgdl - 4.0) < 1e-9
    # positional keeps positions on the T1 sequence
    assert pii.postings["boundari"] == [("d1", [1, 6]), ("d2", [1]), ("d3", [1])]
    assert pii.df["boundari"] == 3


def test_boolean_and_or():
    ii, pii = make_indexes(False)
    assert boolean_and(ii, ["boundari", "layer"]) == ["d1", "d2", "d3"]
    assert boolean_and(ii, ["boundari", "lift"]) == []  # no doc has both
    assert boolean_or(ii, ["boundari", "lift"]) == ["d1", "d2", "d3", "d4"]
    assert boolean_and(pii, ["boundari", "layer"]) == boolean_and(ii, ["boundari", "layer"])
    assert boolean_or(pii, ["boundari", "lift"]) == boolean_or(ii, ["boundari", "lift"])
    assert boolean_and(ii, []) == []


def test_phrase_correct_order():
    _, pii = make_indexes(False)
    assert phrase_query(pii, "boundary layer") == ["d1", "d2"]  # d3 has reversed order
    assert phrase_query(pii, "layer boundary") == ["d3"]
    assert phrase_query(pii, "wing lift") == ["d4"]
    assert phrase_query(pii, "boundary") == ["d1", "d2", "d3"]
    assert phrase_query(pii, "boundary wing") == []  # gap, not adjacent


def test_phrase_wrong_order_differs():
    _, pii = make_indexes(False)
    assert phrase_query(pii, "boundary layer") != phrase_query(pii, "layer boundary")


def test_phrase_survives_t2_filter():
    _, pii = make_indexes(use_t2=True)
    assert phrase_query(pii, "boundary layer") == ["d1", "d2"]
    assert phrase_query(pii, "wing") == ["d1", "d4"]
    assert phrase_query(pii, "layer wing") == []
    assert "near" not in pii.postings
    assert "left" not in pii.postings


def test_phrase_gap_from_t2_dropped_term():
    """A T2-dropped term (DF=1) between two kept terms must leave a position gap."""
    t1 = {
        # 'filler' has DF=1 -> dropped by T2; sits between boundary and layer
        "d1": ["boundari", "filler", "layer"],
        "d2": ["boundari", "layer"],
        "d3": ["wing"],
    }
    vocab = build_t2_vocabulary(list(t1.values()))
    assert vocab == {"boundari": 2, "layer": 2}
    pii = build_positional({k: (v, vocab) for k, v in t1.items()})
    assert "filler" not in pii.postings
    # d1 positions: boundary=0, layer=2 -> NOT adjacent; d2: 0,1 -> adjacent
    assert phrase_query(pii, "boundary layer") == ["d2"]
    assert pii.postings["layer"] == [("d1", [2]), ("d2", [1])]


def test_ii_pii_df_and_lengths_equal():
    for use_t2 in (False, True):
        ii, pii = make_indexes(use_t2)
        assert ii.df == pii.df
        assert ii.doc_lengths == pii.doc_lengths
        assert ii.avgdl == pii.avgdl
        for term in ii.postings:
            ii_tf = dict(ii.postings[term])
            pii_tf = {d: len(pos) for d, pos in pii.postings[term]}
            assert ii_tf == pii_tf
            assert {d for d, _ in ii.postings[term]} == {d for d, _ in pii.postings[term]}


def test_phrase_on_ii_refused():
    ii, _ = make_indexes(False)
    with pytest.raises(TypeError):
        phrase_query(ii, "boundary layer")


def test_legacy_t2_phrase_rejects_missing_term(tmp_path):
    path = tmp_path / "sample_t2_pii.json"
    path.write_text(json.dumps({
        "class": "PositionalIndex", "postings": {}, "df": {},
        "doc_lengths": {"1": 0}, "avgdl": 0.0,
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="Không thể xác nhận.*rare"):
        phrase_query(load_index(path), "rare")


def test_empty_docs_kept():
    idx = build_index({"d1": ["a"], "d2": []})
    assert idx.doc_lengths["d2"] == 0
    assert idx.n_docs == 2


def test_build_index_only_creates_non_positional_index():
    assert type(build_index(T1)) is Index
    with pytest.raises(TypeError, match="positional"):
        build_index(T1, positional=True)
    assert isinstance(build_positional({"1": (["red"], None)}), PositionalIndex)


def test_phrase_keeps_missing_t2_terms_after_reload(tmp_path):
    docs = {"1": ["red", "rare", "wing"], "2": ["red", "wing"], "3": ["blue"]}
    vocab = build_t2_vocabulary(list(docs.values()))
    pii = build_positional({d: (tokens, vocab) for d, tokens in docs.items()})
    path = tmp_path / "custom.json"
    save_index(pii, path)
    for index in (pii, load_index(path)):
        assert phrase_query(index, "RED wings") == ["2"]
        with pytest.raises(ValueError, match="Không thể xác nhận.*rare"):
            phrase_query(index, "RED rare wings")
        with pytest.raises(TypeError, match="raw text"):
            phrase_query(index, ["red", "wing"])
    assert phrase_query(build_positional({"1": (["red"], None)}), "rare") == []


def test_save_load_roundtrip(tmp_path):
    ii, pii = make_indexes(False)
    for idx in (ii, pii):
        p = str(tmp_path / "idx.json")
        save_index(idx, p)
        loaded = load_index(p)
        assert loaded.postings == idx.postings
        assert loaded.df == idx.df
        assert loaded.doc_lengths == idx.doc_lengths
        assert loaded.avgdl == idx.avgdl
        assert type(loaded) is type(idx)
