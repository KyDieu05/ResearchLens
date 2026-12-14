"""Tests for tokenization, stopword handling, stemming, and term selection."""

import csv
import json
import math

from preprocessing import preprocess_text
from preprocessing.stemmer import stem_tokens
from preprocessing.stopwords import remove_stopwords
from preprocessing.term_selector import (
    calculate_term_statistics,
    select_t1,
    select_terms,
)
from preprocessing.tokenizer import tokenize
from preprocessing.vocabulary import process_dataset
from ingestion.schema import DatasetBundle, Document, Query


def test_tokenize_normalizes_case_and_splits_punctuation() -> None:
    assert tokenize("Quick, Brown-fox 42!") == ["quick", "brown", "fox"]


def test_tokenize_handles_empty_none_and_special_characters() -> None:
    assert tokenize(None) == []
    assert tokenize("") == []
    assert tokenize("  \n\t ") == []
    assert tokenize("@#$ 123 XYZ") == ["xyz"]


def test_remove_stopwords_supports_defaults_and_custom_words() -> None:
    assert remove_stopwords(["the", "quick", "fox"]) == ["quick", "fox"]
    assert remove_stopwords(["Keep", "DROP"], {"drop"}) == ["Keep"]


def test_stem_tokens_uses_porter_stemming() -> None:
    assert stem_tokens(["studies", "running"]) == ["studi", "run"]


def test_unified_preprocessing_pipeline() -> None:
    assert preprocess_text("The Studies are running quickly!") == [
        "studi",
        "run",
        "quickli",
    ]


def test_t1_and_t2_document_frequency_selection() -> None:
    documents = {
        "D1": ["machine", "learn", "model", "rare"],
        "D2": ["machine", "learn", "model"],
        "D3": ["machine", "learn", "model", "noise"],
    }

    assert select_t1(documents) == {
        "machine",
        "learn",
        "model",
        "rare",
        "noise",
    }
    assert select_terms(documents, min_df=2, max_df_ratio=0.85) == set()


def test_t2_retains_terms_between_document_frequency_thresholds() -> None:
    documents = {
        "D1": ["common", "kept"],
        "D2": ["common", "kept"],
        "D3": ["common", "other"],
        "D4": ["common", "other"],
        "D5": ["other"],
    }
    assert select_terms(documents, min_df=2, max_df_ratio=0.85) == {
        "common",
        "kept",
        "other",
    }


def test_term_statistics_use_tf_df_idf_and_sorting() -> None:
    documents = {
        "D1": ["machine", "machine", "rare"],
        "D2": ["machine", "learn"],
        "D3": ["learn", "learn"],
    }
    t1 = select_t1(documents)
    t2 = select_terms(documents, min_df=2, max_df_ratio=0.85)
    rows = calculate_term_statistics(documents, t1, t2)

    by_term = {row["term"]: row for row in rows}
    assert by_term["machine"]["tf"] == 3
    assert by_term["machine"]["df"] == 2
    assert by_term["machine"]["df_ratio"] == 2 / 3
    assert by_term["machine"]["idf"] == math.log(4 / 3) + 1

    assert rows == sorted(
        rows,
        key=lambda row: (
            -int(row["df"]),
            -int(row["tf"]),
            str(row["term"]),
        ),
    )


def test_query_filtering_uses_document_vocabulary(tmp_path) -> None:
    bundle = DatasetBundle(
        name="synthetic",
        documents=[
            Document("D1", "machine learn"),
            Document("D2", "machine learn"),
            Document("D3", "other"),
        ],
        queries=[Query("Q001", "machine rare")],
        qrels=[],
    )
    result = process_dataset(
        bundle,
        tmp_path,
        min_df=2,
        max_df_ratio=0.85,
    )

    assert result["query_tokens_t1"]["Q001"] == ["machin", "rare"]
    assert result["query_tokens_t2"]["Q001"] == ["machin"]
    assert "machin" in result["vocabulary_t2"]
    assert "rare" not in result["vocabulary_t2"]


def test_vocabulary_and_statistics_serialization(tmp_path) -> None:
    bundle = DatasetBundle(
        name="synthetic",
        documents=[
            Document("D001", "machine machine rare"),
            Document("D002", "machine learn"),
        ],
        queries=[],
        qrels=[],
    )
    result = process_dataset(
        bundle,
        tmp_path,
        min_df=2,
        max_df_ratio=0.85,
    )

    t1_json = tmp_path / "T1" / "vocabulary.json"
    t2_csv = tmp_path / "T2" / "term_statistics.csv"
    assert t1_json.is_file()
    assert t2_csv.is_file()

    metadata = json.loads(t1_json.read_text(encoding="utf-8"))
    assert metadata["dataset_name"] == "synthetic"
    assert metadata["terms"] == sorted(metadata["terms"])

    with t2_csv.open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == len(result["vocabulary_t1"])
    assert {row["term"] for row in rows} == result["vocabulary_t1"]
