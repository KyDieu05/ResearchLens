from researchlens.schema import Document
from researchlens.stats_day1 import report, t1_docs_for
from researchlens.loaders import load, EXPECTED_COUNTS
from researchlens.preprocess import (
    build_t2_vocabulary,
    preprocess_t1,
    preprocess_t2,
    tokenize_raw,
)


def test_cranfield_counts():
    docs, queries, qrels = load("cranfield")
    n_docs, n_queries, n_qrels = EXPECTED_COUNTS["cranfield"]
    assert len(docs) == n_docs
    assert len(queries) == n_queries
    assert len(qrels) == n_qrels
    assert all(isinstance(d.doc_id, str) and isinstance(q.query_id, str) for d in docs for q in queries)
    assert all(d.title is not None and d.text is not None for d in docs)


def test_litsearch_counts():
    docs, queries, qrels = load("litsearch")
    n_docs, n_queries, n_qrels = EXPECTED_COUNTS["litsearch"]
    assert len(docs) == n_docs
    assert len(queries) == n_queries
    assert len(qrels) == n_qrels
    assert all(d.text is not None for d in docs)


def test_t1_hyphen_and_punctuation_split():
    assert preprocess_t1("multi-task") == ["multi", "task"]
    assert preprocess_t1("state-of-the-art") == ["state", "art"]  # 'of', 'the' stopwords
    assert preprocess_t1("tasks.However") == ["task", "howev"]
    assert preprocess_t1("boundary-layer") == ["boundari", "layer"]
    assert preprocess_t1("3D-aware") == ["awar"]  # '3' dropped as number, 'd' is a stopword
    assert preprocess_t1("GPT-4") == ["gpt"]


def test_t1_unicode_letters():
    toks = tokenize_raw("Schütze naïve")
    assert "schütze" in toks and "naïve" in toks
    assert len(preprocess_t1("naïve")) == 1
    assert preprocess_t1("Schütze") == [__import__("nltk").stem.porter.PorterStemmer().stem("schütze")]


def test_t1_drops_numbers():
    assert preprocess_t1("run 42 times") == ["run", "time"]
    assert preprocess_t1("2024") == []


def test_t1_basic():
    toks = preprocess_t1("The quick-brown foxes are running, and they can't stop!")
    assert "fox" in toks          # stemmed from foxes
    assert "run" in toks          # stemmed from running
    assert "the" not in toks      # stopword removed
    assert "are" not in toks      # stopword removed
    assert all(t == t.lower() for t in toks)
    assert all(t.isalnum() for t in toks)


def test_t1_empty_doc_kept():
    assert preprocess_t1("") == []
    assert preprocess_t1("the a of and") == []  # all stopwords


def test_t2_vocabulary_filters():
    t1_docs = [["cat", "dog"], ["cat", "fish"], ["cat", "dog"], ["zebra"], ["bird"]]
    vocab = build_t2_vocabulary(t1_docs, df_threshold=2, max_df_ratio=0.85)
    assert vocab["cat"] == 3
    assert vocab["dog"] == 2  # DF=2, 2/5 = 0.4
    assert "fish" not in vocab  # DF=1 < 2
    assert "zebra" not in vocab
    assert "bird" not in vocab

    # DF/N > 0.85 gets dropped even with high DF
    t1_docs2 = [["x", "y"], ["x", "y"], ["x", "y"], ["x", "z"], ["x", "z"]]
    vocab2 = build_t2_vocabulary(t1_docs2, df_threshold=2, max_df_ratio=0.85)
    assert "x" not in vocab2  # DF=5/5 = 1.0 > 0.85
    assert "y" in vocab2 and "z" in vocab2


def test_t2_uses_document_vocabulary():
    vocab = build_t2_vocabulary(
        [["aerodynam", "wing"], ["aerodynam"], ["wing"], ["cat"]], df_threshold=2, max_df_ratio=0.99
    )
    toks = preprocess_t2("Aerodynamic wing design", vocab)
    assert "aerodynam" in toks and "wing" in toks
    assert "design" not in toks  # not in vocabulary


def test_query_shares_document_vocab():
    docs, queries, qrels = load("cranfield")
    t1 = t1_docs_for(docs[:50], "cranfield")
    assert t1[docs[0].doc_id] == preprocess_t1(docs[0].text)
    vocab = build_t2_vocabulary(list(t1.values()))
    q = preprocess_t2(queries[0].text, vocab)
    assert q == [t for t in preprocess_t1(queries[0].text) if t in vocab]


def test_t2_removal_counts_all_occurrences():
    docs = [
        Document("1", "ignored", "wing rare rare"),
        Document("2", "ignored", "wing"),
        Document("3", "ignored", ""),
    ]
    stats = report("cranfield", docs, [], [])
    assert stats["vocab_after_t2"] == 1
    assert stats["t2_removed_token_pct"] == 0.5
