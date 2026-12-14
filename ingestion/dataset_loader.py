
from __future__ import annotations

from pathlib import Path
from typing import Any

from datasets import load_from_disk

from ingestion.schema import (
    Document,
    Query,
    Qrel,
    DatasetBundle,
)


# ============================================================
# PATH CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CRANFIELD_DIR = (
    PROJECT_ROOT / "data" / "raw" / "cranfield"
)

DEFAULT_LITSEARCH_DIR = (
    PROJECT_ROOT / "data" / "raw" / "litsearch"
)


# ============================================================
# COMMON UTILITIES
# ============================================================

MISSING_VALUES = {
    "",
    "none",
    "null",
    "nan",
    "''",
    '""',
}


def clean_text(value: Any) -> str:
    """
    Convert a source value into clean text.

    Missing values become an empty string.
    Other values are converted to strings and stripped.
    """
    if value is None:
        return ""

    if not isinstance(value, str):
        value = str(value)

    value = value.strip()

    if value.lower() in MISSING_VALUES:
        return ""

    return value


def join_text_fields(*values: Any) -> str:
    """Join non-empty text fields with a newline."""
    cleaned = [
        clean_text(value)
        for value in values
    ]

    return "\n".join(
        value for value in cleaned if value
    )


def normalize_id(value: Any) -> str:
    """
    Normalize an ID without removing meaningful leading zeros.

    IDs are treated as strings to preserve source identity.
    """
    if value is None:
        raise ValueError("ID cannot be None.")

    result = str(value).strip()

    if not result:
        raise ValueError("ID cannot be empty.")

    return result


# ============================================================
# CRANFIELD PARSER
# ============================================================

def parse_medline_file(
    filepath: Path,
) -> list[dict[str, Any]]:
    """
    Parse Cranfield .all or .qry files.

    Supported markers:
        .I : record ID
        .T : title
        .A : author
        .B : bibliography
        .W : main text / query text

    Unknown markers are retained in `other_fields`.
    """
    records = []
    current = None
    current_field = None

    filepath = Path(filepath)

    if not filepath.exists():
        raise FileNotFoundError(
            f"Cranfield file not found: {filepath}"
        )

    with open(
        filepath,
        "r",
        encoding="latin-1",
    ) as file:
        for raw_line in file:
            line = raw_line.rstrip("\r\n")

            if line.startswith(".I "):
                if current is not None:
                    records.append(current)

                current = {
                    "id": line[3:].strip(),
                    "title": "",
                    "author": "",
                    "bibliography": "",
                    "text": "",
                    "other_fields": {},
                }

                current_field = None
                continue

            if current is None:
                continue

            if line.startswith(".") and len(line) >= 2:
                marker = line[:2]

                field_mapping = {
                    ".T": "title",
                    ".A": "author",
                    ".B": "bibliography",
                    ".W": "text",
                }

                if marker in field_mapping:
                    current_field = field_mapping[marker]
                else:
                    current_field = marker

                    current["other_fields"].setdefault(
                        marker, []
                    )

                # Preserve text written on the marker line,
                # if any.
                remainder = line[2:].strip()

                if remainder:
                    if current_field in {
                        "title",
                        "author",
                        "bibliography",
                        "text",
                    }:
                        current[current_field] += (
                            remainder + "\n"
                        )
                    else:
                        current["other_fields"][
                            current_field
                        ].append(remainder)

                continue

            if current_field is None:
                continue

            if current_field in {
                "title",
                "author",
                "bibliography",
                "text",
            }:
                current[current_field] += line + "\n"
            else:
                current["other_fields"].setdefault(
                    current_field, []
                ).append(line)

    if current is not None:
        records.append(current)

    # Clean parsed fields.
    for record in records:
        for field in [
            "title",
            "author",
            "bibliography",
            "text",
        ]:
            record[field] = clean_text(
                record[field]
            )

        record["id"] = normalize_id(record["id"])

    return records


def load_cranfield(
    data_dir: Path | str | None = None,
) -> DatasetBundle:
    """
    Load the Cranfield collection.

    Files:
        cran.all.1400
        cran.qry
        cranqrel

    Query ID mapping:
        Original IDs in cran.qry are not contiguous.
        cranqrel uses sequential IDs 1..225.

    Therefore:
        First query in cran.qry -> qrel ID 1
        Second query            -> qrel ID 2
        ...
    """
    data_dir = Path(
        data_dir or DEFAULT_CRANFIELD_DIR
    )

    documents_path = data_dir / "cran.all.1400"
    queries_path = data_dir / "cran.qry"
    qrels_path = data_dir / "cranqrel"

    # --------------------------------------------------------
    # Documents
    # --------------------------------------------------------

    raw_documents = parse_medline_file(
        documents_path
    )

    documents = []

    for record in raw_documents:
        document_text = record["text"]

        documents.append(
            Document(
                doc_id=record["id"],
                text=document_text,
                title=record["title"],
                metadata={
                    "author": record["author"],
                    "bibliography": record[
                        "bibliography"
                    ],
                    "source": "cranfield",
                    "original_id": record["id"],
                    "is_empty": not bool(
                        document_text.strip()
                    ),
                    "other_fields": record[
                        "other_fields"
                    ],
                },
            )
        )

    # --------------------------------------------------------
    # Queries
    # --------------------------------------------------------

    raw_queries = parse_medline_file(
        queries_path
    )

    queries = []

    # Original query IDs are preserved in metadata.
    # Canonical query IDs follow qrels numbering.
    for index, record in enumerate(
        raw_queries,
        start=1,
    ):
        canonical_id = str(index)

        queries.append(
            Query(
                query_id=canonical_id,
                text=record["text"],
                metadata={
                    "source": "cranfield",
                    "original_id": record["id"],
                    "original_index": index,
                },
            )
        )

    # --------------------------------------------------------
    # Qrels
    # --------------------------------------------------------

    qrels = []

    if not qrels_path.exists():
        raise FileNotFoundError(
            f"Cranfield qrels not found: {qrels_path}"
        )

    with open(
        qrels_path,
        "r",
        encoding="latin-1",
    ) as file:
        for line_number, line in enumerate(
            file,
            start=1,
        ):
            parts = line.split()

            if not parts:
                continue

            if len(parts) != 3:
                raise ValueError(
                    "Invalid Cranfield qrel at "
                    f"line {line_number}: {line!r}"
                )

            query_id, doc_id, relevance = parts

            qrels.append(
                Qrel(
                    query_id=normalize_id(query_id),
                    doc_id=normalize_id(doc_id),
                    relevance=int(relevance),
                )
            )

    # --------------------------------------------------------
    # Structural consistency checks
    # --------------------------------------------------------

    if len(raw_queries) != 225:
        raise ValueError(
            "Unexpected Cranfield query count: "
            f"{len(raw_queries)} (expected 225)."
        )

    expected_qrel_ids = {
        str(index)
        for index in range(1, len(raw_queries) + 1)
    }

    actual_qrel_ids = {
        qrel.query_id for qrel in qrels
    }

    if actual_qrel_ids != expected_qrel_ids:
        missing = sorted(
            expected_qrel_ids - actual_qrel_ids,
            key=int,
        )
        unexpected = sorted(
            actual_qrel_ids - expected_qrel_ids,
            key=int,
        )

        raise ValueError(
            "Cranfield query/qrel ID mismatch. "
            f"Missing={missing}, "
            f"unexpected={unexpected}"
        )

    return DatasetBundle(
        name="cranfield",
        documents=documents,
        queries=queries,
        qrels=qrels,
    )


# ============================================================
# LITSEARCH LOADER
# ============================================================

def load_hf_dataset(path: Path):
    """
    Load a Hugging Face dataset saved with save_to_disk.

    Supports Dataset and DatasetDict.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"LitSearch dataset path not found: {path}"
        )

    dataset = load_from_disk(str(path))

    # DatasetDict normally contains a train split.
    if hasattr(dataset, "keys"):
        splits = list(dataset.keys())

        if "train" in splits:
            dataset = dataset["train"]
        elif len(splits) == 1:
            dataset = dataset[splits[0]]
        else:
            raise ValueError(
                f"Unexpected dataset splits: {splits}"
            )

    return dataset


def load_litsearch(
    data_dir: Path | str | None = None,
) -> DatasetBundle:
    """
    Load LitSearch.

    Expected structure:
        litsearch/
            corpus/
            queries/

    Document text:
        title + abstract

    Full paper is preserved in metadata but is not
    automatically included in retrieval text.
    """
    data_dir = Path(
        data_dir or DEFAULT_LITSEARCH_DIR
    )

    corpus_path = data_dir / "corpus"
    queries_path = data_dir / "queries"

    corpus_ds = load_hf_dataset(
        corpus_path
    )

    queries_ds = load_hf_dataset(
        queries_path
    )

    required_corpus_fields = {
        "corpusid",
        "title",
        "abstract",
        "citations",
        "full_paper",
    }

    required_query_fields = {
        "query",
        "corpusids",
    }

    missing_corpus_fields = (
        required_corpus_fields
        - set(corpus_ds.column_names)
    )

    missing_query_fields = (
        required_query_fields
        - set(queries_ds.column_names)
    )

    if missing_corpus_fields:
        raise ValueError(
            "LitSearch corpus is missing fields: "
            f"{sorted(missing_corpus_fields)}"
        )

    if missing_query_fields:
        raise ValueError(
            "LitSearch queries are missing fields: "
            f"{sorted(missing_query_fields)}"
        )

    # --------------------------------------------------------
    # Documents
    # --------------------------------------------------------

    documents = []

    for row in corpus_ds:
        doc_id = normalize_id(
            row["corpusid"]
        )

        title = clean_text(
            row.get("title")
        )

        abstract = clean_text(
            row.get("abstract")
        )

        full_paper = clean_text(
            row.get("full_paper")
        )

        # Retrieval text uses title and abstract only.
        document_text = join_text_fields(
            title,
            abstract,
        )

        documents.append(
            Document(
                doc_id=doc_id,
                text=document_text,
                title=title,
                metadata={
                    "source": "litsearch",
                    "corpusid": doc_id,
                    "abstract": abstract,
                    "citations": row.get("citations"),
                    "has_title": bool(title),
                    "has_abstract": bool(abstract),
                    "has_full_paper": bool(full_paper),
                    "full_paper_length": len(full_paper),
                    "is_empty": not bool(document_text.strip()),
                    "text_source": (
                        "title_abstract"
                        if document_text
                        else "none"
                    ),
                },
            )
        )

    # --------------------------------------------------------
    # Queries and Qrels
    # --------------------------------------------------------

    queries = []
    qrels = []

    for index, row in enumerate(
        queries_ds,
        start=1,
    ):
        query_id = f"litsearch_{index:04d}"

        query_text = clean_text(
            row.get("query")
        )

        queries.append(
            Query(
                query_id=query_id,
                text=query_text,
                metadata={
                    "source": "litsearch",
                    "original_index": index,
                    "query_set": row.get("query_set"),
                    "specificity": row.get("specificity"),
                    "quality": row.get("quality"),
                },
            )
        )

        relevant_corpus_ids = (
            row.get("corpusids") or []
        )

        # Remove duplicate document IDs within a query.
        unique_relevant_ids = dict.fromkeys(
            normalize_id(doc_id)
            for doc_id in relevant_corpus_ids
        )

        for doc_id in unique_relevant_ids:
            qrels.append(
                Qrel(
                    query_id=query_id,
                    doc_id=doc_id,
                    relevance=1,
                )
            )

    return DatasetBundle(
        name="litsearch",
        documents=documents,
        queries=queries,
        qrels=qrels,
    )


# ============================================================
# UNIFIED LOADER
# ============================================================

def load_dataset_bundle(
    dataset_name: str,
    data_dir: Path | str | None = None,
) -> DatasetBundle:
    """
    Unified entry point for supported datasets.
    """
    normalized_name = dataset_name.strip().lower()

    if normalized_name == "cranfield":
        return load_cranfield(data_dir)

    if normalized_name == "litsearch":
        return load_litsearch(data_dir)

    raise ValueError(
        f"Unsupported dataset: {dataset_name}. "
        "Supported datasets: cranfield, litsearch."
    )


def load_all_datasets(
) -> dict[str, DatasetBundle]:
    """Load both supported datasets."""
    return {
        "cranfield": load_cranfield(),
        "litsearch": load_litsearch(),
    }


# ============================================================
# DATASET VALIDATION
# ============================================================


from collections import Counter
from typing import Any


def validate_dataset(
    dataset: DatasetBundle,
) -> dict[str, Any]:
    """Validate IDs, empty content, and qrel references."""

    doc_ids = [doc.doc_id for doc in dataset.documents]
    query_ids = [query.query_id for query in dataset.queries]

    doc_id_set = set(doc_ids)
    query_id_set = set(query_ids)

    doc_counts = Counter(doc_ids)
    query_counts = Counter(query_ids)

    duplicate_doc_ids = sorted(
        key for key, count in doc_counts.items()
        if count > 1
    )

    duplicate_query_ids = sorted(
        key for key, count in query_counts.items()
        if count > 1
    )

    empty_documents = [
        doc.doc_id for doc in dataset.documents
        if not doc.text.strip()
    ]

    empty_queries = [
        query.query_id for query in dataset.queries
        if not query.text.strip()
    ]

    qrel_query_counts = Counter(
        qrel.query_id for qrel in dataset.qrels
    )

    invalid_qrels = [
        qrel for qrel in dataset.qrels
        if (
            qrel.query_id not in query_id_set
            or qrel.doc_id not in doc_id_set
        )
    ]

    queries_without_qrels = sorted(
        query_id for query_id in query_id_set
        if qrel_query_counts[query_id] == 0
    )

    return {
        "dataset": dataset.name,
        "documents": len(dataset.documents),
        "queries": len(dataset.queries),
        "qrels": len(dataset.qrels),
        "duplicate_document_ids": duplicate_doc_ids,
        "duplicate_query_ids": duplicate_query_ids,
        "empty_documents": len(empty_documents),
        "empty_document_ids": empty_documents,
        "empty_queries": len(empty_queries),
        "empty_query_ids": empty_queries,
        "invalid_qrels": len(invalid_qrels),
        "invalid_qrel_examples": invalid_qrels[:10],
        "queries_without_qrels": len(queries_without_qrels),
        "queries_without_qrel_ids": queries_without_qrels,
    }
