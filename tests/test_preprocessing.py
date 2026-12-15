"""Unit tests for tokenization, stemming, T1/T2 filtering, and position preservation."""

from ingestion.schema import Document
from preprocessing.stemmer import PorterStemmer
from preprocessing.term_selector import TermSelector
from preprocessing.tokenizer import Tokenizer


def test_tokenizer_lowercase_and_field_boundary_gap() -> None:
    tok = Tokenizer(field_boundary_gap=1)
    spans = tok.tokenize_fields("Deep Learning", "Networks work well.")
    assert [(s.token, s.position, s.field) for s in spans] == [
        ("deep", 0, "title"),
        ("learning", 1, "title"),
        ("networks", 3, "text"),
        ("work", 4, "text"),
        ("well", 5, "text"),
    ]


def test_porter_stemmer_basic() -> None:
    stemmer = PorterStemmer()
    assert stemmer.stem("aerodynamics") == "aerodynam"
    assert stemmer.stem("computing") == "comput"


def test_t1_preserves_pre_filter_positions() -> None:
    docs = [
        Document(doc_id="1", title="The Wing", text="in a slipstream"),
    ]
    selector = TermSelector(strategy="T1")
    processed, stats = selector.fit_transform(docs)
    assert len(processed) == 1
    # "the" (pos 0) removed, "wing" -> pos 1; gap at pos 2; "in" (3), "a" (4) removed; "slipstream" -> pos 5
    assert processed[0].terms == ["wing", "slipstream"]
    assert processed[0].positions == [1, 5]
    assert processed[0].doc_length == 2
    assert stats.selected_vocab_size == 2


def test_t2_df_filtering_inclusive_bounds_and_query_oov() -> None:
    # 5 docs:
    # "common" in 5/5 (df=5 > floor(0.95*5)=4 -> filtered)
    # "rare" in 1/5 (df=1 < min_df=2 -> filtered)
    # "mid" in 3/5 (2 <= df=3 <= 4 -> kept)
    # "edge2" in 2/5 (df=2 >= min_df=2 -> kept)
    # "edge4" in 4/5 (df=4 <= 4 -> kept)
    docs = [
        Document(doc_id="1", title="", text="common mid edge2 edge4 rare"),
        Document(doc_id="2", title="", text="common mid edge2 edge4"),
        Document(doc_id="3", title="", text="common mid edge4"),
        Document(doc_id="4", title="", text="common edge4"),
        Document(doc_id="5", title="", text="common"),
    ]
    selector = TermSelector(strategy="T2", min_df=2, max_df_ratio=0.95)
    processed, stats = selector.fit_transform(docs)

    assert selector.vocabulary == frozenset({"mid", "edge2", "edge4"})
    assert stats.removed_low_df_count == 1
    assert stats.removed_high_df_count == 1
    assert processed[0].terms == ["mid", "edge2", "edge4"]
    # Original positions: common(0), mid(1), edge2(2), edge4(3), rare(4)
    assert processed[0].positions == [1, 2, 3]

    # Query processing uses fitted T2 vocabulary
    q_terms = selector.process_query("the common rare mid unknownterm")
    assert q_terms == ["mid"]


def test_empty_document_and_empty_query() -> None:
    docs = [Document(doc_id="empty", title="", text="")]
    selector = TermSelector(strategy="T1")
    processed, stats = selector.fit_transform(docs)
    assert processed[0].terms == []
    assert processed[0].positions == []
    assert processed[0].doc_length == 0
    assert stats.selected_vocab_size == 0
    assert selector.process_query("") == []
    assert selector.process_query("the and of") == []
