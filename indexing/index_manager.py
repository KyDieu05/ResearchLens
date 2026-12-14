"""Build and independently validate saved ResearchLens index configurations."""

from __future__ import annotations

import gc
import hashlib
import json
import math
import time
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from indexing.index_storage import load_index as load_saved_index
from indexing.index_storage import save_index
from indexing.inverted_index import InvertedIndex
from indexing.positional_index import PositionalIndex

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INDEX_CONFIGURATIONS = (
    ("T1", "II"),
    ("T1", "PII"),
    ("T2", "II"),
    ("T2", "PII"),
)
_INDEX_CLASSES: dict[str, type[InvertedIndex]] = {
    "II": InvertedIndex,
    "PII": PositionalIndex,
}


@dataclass(slots=True)
class _ExpectedTerm:
    df: int = 0
    total_tf: int = 0
    postings: int = 0
    fingerprint: int = 0


@dataclass(slots=True)
class _ExpectedIndex:
    document_lengths: dict[str, int]
    terms: dict[str, _ExpectedTerm]
    total_terms: int
    total_postings: int
    positional: bool


def _posting_fingerprint(
    term: str,
    doc_id: str,
    tf: int,
    positions: list[int] | None,
    positional: bool,
) -> int:
    """Create an order-independent check of each independently observed posting."""
    digest = hashlib.blake2b(digest_size=16)
    for value in (term, doc_id):
        encoded = value.encode("utf-8")
        digest.update(len(encoded).to_bytes(4, "big"))
        digest.update(encoded)
    digest.update(tf.to_bytes(8, "big"))
    if positional:
        if positions is None:
            raise ValueError(f"Missing positions for positional posting {term!r}")
        for position in positions:
            digest.update(position.to_bytes(8, "big"))
    return int.from_bytes(digest.digest(), "big")


class IndexManager:
    """Build, persist, load, and validate indexes from T1 token JSONL.

    The source token stream is read once for independent expected statistics
    and once by the index builder. Only one corpus index is held at a time.
    """

    def __init__(
        self,
        processed_dir: str | Path | None = None,
        index_dir: str | Path | None = None,
    ) -> None:
        self.processed_dir = Path(
            processed_dir
            if processed_dir is not None
            else PROJECT_ROOT / "data" / "processed"
        )
        self.index_dir = Path(
            index_dir
            if index_dir is not None
            else PROJECT_ROOT / "data" / "indexes"
        )

    def _dataset_dir(self, dataset: str) -> Path:
        if not isinstance(dataset, str) or not dataset:
            raise ValueError("dataset must be a non-empty string")
        return self.processed_dir / dataset

    @staticmethod
    def _load_vocabulary(
        path: Path,
        dataset: str,
        selection: str,
    ) -> tuple[set[str], dict[str, Any]]:
        if not path.is_file():
            raise FileNotFoundError(f"Vocabulary artifact not found: {path}")
        try:
            with path.open("r", encoding="utf-8") as file:
                data = json.load(file)
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid JSON in {path}: {error}") from error
        if not isinstance(data, dict):
            raise ValueError(f"{path}: expected a JSON object")
        if (
            data.get("dataset_name") != dataset
            or data.get("configuration_name") != selection
        ):
            raise ValueError(
                f"{path}: vocabulary identity does not match "
                f"{dataset}/{selection}"
            )
        terms = data.get("terms")
        if not isinstance(terms, list) or any(
            not isinstance(term, str) for term in terms
        ):
            raise ValueError(f"{path}: terms must be a string array")
        vocabulary = set(terms)
        if len(vocabulary) != len(terms):
            raise ValueError(f"{path}: duplicate terms")
        if data.get("vocabulary_size") != len(vocabulary):
            raise ValueError(f"{path}: vocabulary_size mismatch")
        if selection == "T2":
            parameters = data.get("t2_parameters")
            if not isinstance(parameters, dict):
                raise ValueError(f"{path}: T2 vocabulary requires t2_parameters")
            min_df = parameters.get("min_df")
            max_df_ratio = parameters.get("max_df_ratio")
            if type(min_df) is not int or min_df < 1:
                raise ValueError(f"{path}: invalid T2 min_df")
            if (
                type(max_df_ratio) not in {int, float}
                or not math.isfinite(max_df_ratio)
                or not 0 <= max_df_ratio <= 1
            ):
                raise ValueError(f"{path}: invalid T2 max_df_ratio")
        return vocabulary, data

    @staticmethod
    def _iter_document_tokens(
        path: Path,
    ) -> Iterator[tuple[str, list[str]]]:
        if not path.is_file():
            raise FileNotFoundError(f"Document-token artifact not found: {path}")
        try:
            with path.open("r", encoding="utf-8") as file:
                for line_number, line in enumerate(file, start=1):
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError as error:
                        raise ValueError(
                            f"Invalid JSON at {path}, line {line_number}: {error}"
                        ) from error
                    if not isinstance(record, dict) or set(record) != {
                        "doc_id",
                        "tokens",
                    }:
                        raise ValueError(
                            f"{path}, line {line_number}: expected doc_id and tokens"
                        )
                    doc_id = record["doc_id"]
                    tokens = record["tokens"]
                    if not isinstance(doc_id, str):
                        raise ValueError(
                            f"{path}, line {line_number}: doc_id must be a string"
                        )
                    if not isinstance(tokens, list) or any(
                        not isinstance(token, str) for token in tokens
                    ):
                        raise ValueError(
                            f"{path}, line {line_number}: "
                            "tokens must be a string array"
                        )
                    yield doc_id, tokens
        except UnicodeDecodeError as error:
            raise ValueError(f"Invalid UTF-8 in {path}: {error}") from error

    def _expected_index(
        self,
        token_path: Path,
        t1_vocabulary: set[str],
        selected_vocabulary: set[str] | None,
        positional: bool,
    ) -> _ExpectedIndex:
        document_lengths: dict[str, int] = {}
        terms: dict[str, _ExpectedTerm] = {}
        total_terms = 0
        total_postings = 0

        for doc_id, tokens in self._iter_document_tokens(token_path):
            if doc_id in document_lengths:
                raise ValueError(f"{token_path}: duplicate document ID {doc_id!r}")
            term_positions: dict[str, list[int]] = {}
            term_counts: dict[str, int] = {}
            for position, term in enumerate(tokens):
                if term not in t1_vocabulary:
                    raise ValueError(
                        f"{token_path}: token {term!r} is absent from T1 vocabulary"
                    )
                if selected_vocabulary is not None and term not in selected_vocabulary:
                    continue
                if positional:
                    term_positions.setdefault(term, []).append(position)
                else:
                    term_counts[term] = term_counts.get(term, 0) + 1

            per_document = (
                term_positions if positional else term_counts
            )
            length = sum(
                len(value) if isinstance(value, list) else value
                for value in per_document.values()
            )
            document_lengths[doc_id] = length
            total_terms += length
            for term, value in per_document.items():
                positions = value if isinstance(value, list) else None
                tf = len(value) if isinstance(value, list) else value
                expected = terms.setdefault(term, _ExpectedTerm())
                expected.df += 1
                expected.total_tf += tf
                expected.postings += 1
                expected.fingerprint = (
                    expected.fingerprint
                    + _posting_fingerprint(
                        term,
                        doc_id,
                        tf,
                        positions,
                        positional,
                    )
                ) % (1 << 128)
                total_postings += 1

        return _ExpectedIndex(
            document_lengths=document_lengths,
            terms=terms,
            total_terms=total_terms,
            total_postings=total_postings,
            positional=positional,
        )

    @staticmethod
    def _validate_loaded_index(
        index: InvertedIndex,
        expected: _ExpectedIndex,
        dataset: str,
        selection: str,
        index_type: str,
        t2_parameters: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        if (index_type == "PII") != isinstance(index, PositionalIndex):
            raise ValueError("Loaded index type does not match requested type")
        if index.document_lengths != expected.document_lengths:
            raise ValueError(
                "Loaded document lengths differ from token-derived lengths"
            )
        if set(index.inverted_index) != set(expected.terms):
            raise ValueError(
                "Loaded vocabulary differs from token-derived vocabulary"
            )

        calculated_postings = 0
        empty_documents = sum(
            length == 0 for length in index.document_lengths.values()
        )
        for term, postings in index.inverted_index.items():
            term_expected = expected.terms[term]
            if index.get_df(term) != term_expected.df:
                raise ValueError(f"Document frequency mismatch for {term!r}")
            if index.term_frequencies[term] != term_expected.total_tf:
                raise ValueError(f"Term frequency mismatch for {term!r}")
            if any(
                postings[position - 1].doc_id >= postings[position].doc_id
                for position in range(1, len(postings))
            ):
                raise ValueError(f"Posting order is invalid for {term!r}")
            fingerprint = 0
            for posting in postings:
                if posting.doc_id not in index.document_lengths:
                    raise ValueError(
                        f"Posting references unknown document {posting.doc_id!r}"
                    )
                if expected.positional:
                    positions = posting.positions
                    if positions is None:
                        raise ValueError(
                            f"PII posting for {term!r} is missing positions"
                        )
                    if positions != sorted(set(positions)):
                        raise ValueError(
                            f"PII positions are not sorted and unique for {term!r}"
                        )
                    if posting.tf != len(positions):
                        raise ValueError(
                            f"PII tf/position count mismatch for {term!r}"
                        )
                else:
                    positions = None
                    if posting.positions is not None:
                        raise ValueError(
                            f"II posting for {term!r} unexpectedly has positions"
                        )
                fingerprint = (
                    fingerprint
                    + _posting_fingerprint(
                        term,
                        posting.doc_id,
                        posting.tf,
                        positions,
                        expected.positional,
                    )
                ) % (1 << 128)
                calculated_postings += 1
            if fingerprint != term_expected.fingerprint:
                raise ValueError(
                    f"Posting data differs from source tokens for {term!r}"
                )

        length_sum = sum(index.document_lengths.values())
        if length_sum != expected.total_terms or index.total_terms != length_sum:
            raise ValueError("Document length sum or total indexed terms mismatch")
        if calculated_postings != expected.total_postings:
            raise ValueError("Total posting count mismatch")
        if index.document_count != len(expected.document_lengths):
            raise ValueError("Document count mismatch")
        if index.vocabulary_size != len(expected.terms):
            raise ValueError("Vocabulary size mismatch")
        average_length = (
            length_sum / index.document_count if index.document_count else 0.0
        )
        if not math.isclose(
            index.average_document_length,
            average_length,
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            raise ValueError("Average document length mismatch")
        metadata = index.metadata
        if not isinstance(metadata, dict):
            raise ValueError("Loaded index has no metadata")
        if (
            metadata.get("dataset") != dataset
            or metadata.get("term_selection") != selection
            or metadata.get("index_type") != index_type
        ):
            raise ValueError("Loaded index metadata does not match configuration")
        if selection == "T2" and metadata.get("t2_parameters") != t2_parameters:
            raise ValueError(
                "Loaded T2 parameters do not match vocabulary artifact"
            )

        return {
            "dataset": dataset,
            "configuration": f"{selection}-{index_type}",
            "document_count": index.document_count,
            "vocabulary_size": index.vocabulary_size,
            "total_terms": index.total_terms,
            "total_postings": calculated_postings,
            "average_document_length": index.average_document_length,
            "empty_document_count": empty_documents,
        }

    def index_path(self, dataset: str, configuration: str) -> Path:
        allowed = {
            f"{selection}-{index_type}"
            for selection, index_type in INDEX_CONFIGURATIONS
        }
        if configuration not in allowed:
            raise ValueError(f"Unsupported index configuration: {configuration}")
        return self.index_dir / dataset / configuration

    def load_index(self, dataset: str, configuration: str) -> InvertedIndex:
        """Load an index directory and verify its dataset/configuration identity."""
        loaded = load_saved_index(self.index_path(dataset, configuration))
        metadata = loaded.metadata
        selection, index_type = configuration.split("-", maxsplit=1)
        if (
            metadata is None
            or metadata.get("dataset") != dataset
            or metadata.get("term_selection") != selection
            or metadata.get("index_type") != index_type
        ):
            raise ValueError(
                f"Index metadata does not match {dataset}/{configuration}"
            )
        return loaded

    def build_index(
        self,
        dataset: str,
        term_selection: str,
        index_type: str,
    ) -> dict[str, Any]:
        """Build, save, reload, and independently validate one configuration."""
        if (term_selection, index_type) not in INDEX_CONFIGURATIONS:
            raise ValueError(
                f"Unsupported configuration: {term_selection}-{index_type}"
            )
        dataset_dir = self._dataset_dir(dataset)
        token_path = dataset_dir / "document_tokens" / "T1.jsonl"

        t1_vocabulary, _ = self._load_vocabulary(
            dataset_dir / "vocabulary" / "T1" / "vocabulary.json",
            dataset,
            "T1",
        )
        selected_vocabulary: set[str] | None = None
        t2_parameters: dict[str, Any] | None = None
        if term_selection == "T2":
            selected_vocabulary, t2_data = self._load_vocabulary(
                dataset_dir / "vocabulary" / "T2" / "vocabulary.json",
                dataset,
                "T2",
            )
            t2_parameters = t2_data["t2_parameters"]

        positional = index_type == "PII"
        validation_started = time.perf_counter()
        expected = self._expected_index(
            token_path,
            t1_vocabulary,
            selected_vocabulary,
            positional,
        )
        independent_validation_seconds = time.perf_counter() - validation_started

        index = _INDEX_CLASSES[index_type]()
        build_started = time.perf_counter()
        index.build(
            self._iter_document_tokens(token_path),
            vocabulary=selected_vocabulary,
        )
        build_seconds = time.perf_counter() - build_started

        configuration = f"{term_selection}-{index_type}"
        output_path = self.index_path(dataset, configuration)
        metadata: dict[str, object] = {
            "dataset": dataset,
            "term_selection": term_selection,
            "index_type": index_type,
        }
        if t2_parameters is not None:
            metadata["t2_parameters"] = t2_parameters
        save_started = time.perf_counter()
        save_index(index, output_path, metadata)
        save_seconds = time.perf_counter() - save_started
        del index
        gc.collect()

        load_started = time.perf_counter()
        loaded = self.load_index(dataset, configuration)
        load_seconds = time.perf_counter() - load_started
        result = self._validate_loaded_index(
            loaded,
            expected,
            dataset,
            term_selection,
            index_type,
            t2_parameters,
        )
        result.update({
            "build_seconds": build_seconds,
            "save_seconds": save_seconds,
            "load_seconds": load_seconds,
            "independent_validation_seconds": independent_validation_seconds,
            "artifact_size_bytes": sum(
                path.stat().st_size
                for path in output_path.iterdir()
                if path.is_file()
            ),
            "validation": "passed",
            "output_dir": str(output_path),
        })
        del loaded
        gc.collect()
        return result

    def build_dataset(self, dataset: str) -> list[dict[str, Any]]:
        """Build all four configurations sequentially to bound peak memory."""
        return [
            self.build_index(dataset, selection, index_type)
            for selection, index_type in INDEX_CONFIGURATIONS
        ]
