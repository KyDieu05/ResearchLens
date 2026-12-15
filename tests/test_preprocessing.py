"""Tests for NLTK preprocessing and inclusive DF filtering."""

from ingestion.schema import Document
from preprocessing.stemmer import stem
from preprocessing.term_selector import TermSelector
from preprocessing.tokenizer import tokenize


def test_tokenizer_keeps_alphabetic_runs() -> None:
    assert tokenize("Quick, Brown-fox 42! Élan_5") == ["quick", "brown", "fox", "élan"]


def test_porter_stemmer_basic() -> None:
    assert stem("aerodynamics") == "aerodynam"
    assert stem("computing") == "comput"


def test_t1_document_and_query_use_the_same_positions() -> None:
    doc = Document(doc_id="1", title="Display Title", text="The Wing in a slipstream")
    selector = TermSelector("T1")
    tokens, stats = selector.fit_transform([doc])
    terms, positions, raw = selector.process_query_with_positions(doc.text)
    assert tokens["1"] == terms == ["wing", "slipstream"]
    assert positions == [0, 1]
    assert raw == ["the", "wing", "in", "a", "slipstream"]
    assert stats.selected_vocab_size == 2


def test_t2_df_filtering_inclusive_bounds_and_query_oov() -> None:
    bodies = ["common low high frequent rare", "common low high frequent"]
    bodies += ["common high frequent"] * 15
    bodies += ["common frequent", "common", "common"]
    docs = [Document(str(i), "", text) for i, text in enumerate(bodies)]
    selector = TermSelector("T2")
    tokens, stats = selector.fit_transform(docs)

    assert stats.max_df_ratio == 0.85
    assert selector.vocabulary == {"low", "high"}
    assert stats.removed_low_df_count == 1
    assert stats.removed_high_df_count == 2
    assert tokens["0"] == ["common", "low", "high", "frequent", "rare"]
    terms, positions, _ = selector.process_query_with_positions(
        "the common low rare high unknownterm"
    )
    assert terms == ["low", "high"]
    assert positions == [1, 3]


def test_empty_document_and_empty_query() -> None:
    selector = TermSelector("T1")
    tokens, stats = selector.fit_transform([Document("empty", "", "")])
    assert tokens == {"empty": []}
    assert stats.selected_vocab_size == 0
    assert selector.process_query("") == []
    assert selector.process_query("the and of") == []
