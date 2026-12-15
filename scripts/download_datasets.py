"""Download, normalize, validate, and persist Cranfield and LitSearch datasets."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ingestion.data_validator import validate_and_normalize, write_manifest
from ingestion.dataset_loader import load_cranfield_raw, load_litsearch_raw
from ingestion.schema import (
    write_documents_jsonl,
    write_qrels_tsv,
    write_queries_jsonl,
)

EXPECTED_COUNTS = {
    "cranfield": {"documents": 1400, "queries": 225, "qrels": 1837},
    "litsearch": {"documents": 64183, "queries": 597, "qrels": 639},
}


def load_settings(path: Path | str = REPO_ROOT / "configs" / "settings.yaml") -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def ingest_dataset(dataset: str, settings: dict[str, Any]) -> None:
    ds_cfg = settings["datasets"][dataset]
    processed_dir = REPO_ROOT / settings["paths"]["processed_dir"] / dataset
    eval_dir = REPO_ROOT / settings["paths"]["evaluation_dir"] / dataset

    if dataset == "cranfield":
        docs, queries, qrels, source_info = load_cranfield_raw(ds_cfg["dataset_id"])
    elif dataset == "litsearch":
        docs, queries, qrels, source_info = load_litsearch_raw(
            dataset_id=ds_cfg["dataset_id"],
            revision=ds_cfg["revision"],
            corpus_config=ds_cfg["corpus_config"],
            query_config=ds_cfg["query_config"],
            split=ds_cfg["split"],
        )
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    clean_docs, clean_queries, clean_qrels, report = validate_and_normalize(
        dataset_name=dataset,
        documents=docs,
        queries=queries,
        qrels=qrels,
        expected_counts=EXPECTED_COUNTS.get(dataset),
    )

    docs_path = processed_dir / "documents.jsonl"
    queries_path = eval_dir / "queries.jsonl"
    qrels_path = eval_dir / "qrels.tsv"
    manifest_path = processed_dir / "manifest.json"

    write_documents_jsonl(clean_docs, docs_path)
    write_queries_jsonl(clean_queries, queries_path)
    write_qrels_tsv(clean_qrels, qrels_path)
    manifest = write_manifest(
        manifest_path=manifest_path,
        dataset_name=dataset,
        source_info=source_info,
        file_paths={
            "documents": docs_path,
            "queries": queries_path,
            "qrels": qrels_path,
        },
        report=report,
    )

    print(
        f"[download_datasets] {dataset}: docs={report.valid_doc_count}, "
        f"queries={report.valid_query_count}, qrels={report.valid_qrel_count}, "
        f"exclusions={len(report.exclusions)}, "
        f"discrepancies={report.count_discrepancies or 'none'}"
    )
    print(f"  relevance_distribution={report.relevance_distribution}")
    print(f"  manifest={manifest_path} (docs sha256={manifest['checksums_sha256']['documents'][:12]}...)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and normalize Cranfield & LitSearch.")
    parser.add_argument("--datasets", nargs="+", default=["cranfield", "litsearch"])
    args = parser.parse_args()

    settings = load_settings()
    for ds in args.datasets:
        ingest_dataset(ds, settings)


if __name__ == "__main__":
    main()
