"""Build and persist all 8 indexes (datasets x T1/T2 x II/PII) and record metrics."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

# Ensure repo root is on sys.path when invoked as a script
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from indexing.index_manager import build_and_save_index, get_rss_mb, prepare_corpus_terms
from ingestion.schema import read_documents_jsonl


def load_settings(path: Path | str = REPO_ROOT / "configs" / "settings.yaml") -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def build_indexes_for_dataset(
    dataset: str,
    settings: dict[str, Any],
    strategies: list[str] | None = None,
    index_types: list[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build T1/T2 x II/PII indexes for a dataset and return vocab & index metric rows."""
    processed_dir = REPO_ROOT / settings["paths"]["processed_dir"]
    indexes_dir = REPO_ROOT / settings["paths"]["indexes_dir"]
    schema_version = settings["indexing"]["schema_version"]

    docs_path = processed_dir / dataset / "documents.jsonl"
    manifest_path = processed_dir / dataset / "manifest.json"
    if not docs_path.exists() or not manifest_path.exists():
        raise FileNotFoundError(
            f"Missing normalized dataset files for {dataset!r}. Run scripts/download_datasets.py first."
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    corpus_fp = manifest["checksums_sha256"]["documents"]
    documents = read_documents_jsonl(docs_path)

    prep_cfg = settings["preprocessing"]
    strat_list = strategies or list(prep_cfg["term_strategies"].keys())
    idx_list = index_types or list(settings["indexing"]["index_types"])

    vocab_rows: list[dict[str, Any]] = []
    index_rows: list[dict[str, Any]] = []

    for strat in strat_list:
        s_cfg = prep_cfg["term_strategies"][strat]
        rss_before_prep = get_rss_mb()
        processed_docs, selector, stats = prepare_corpus_terms(
            dataset=dataset,
            term_strategy=strat,
            documents=documents,
            min_df=int(s_cfg["min_df"]),
            max_df_ratio=float(s_cfg["max_df_ratio"]),
            stopword_source=prep_cfg["stopword_source"],
            indexes_dir=indexes_dir,
        )
        rss_after_prep = get_rss_mb()

        vocab_row = stats.to_dict()
        vocab_row["dataset"] = dataset
        vocab_row["rss_after_prep_mb"] = round(rss_after_prep, 2)
        vocab_rows.append(vocab_row)

        index_cfg = {
            "term_strategy": strat,
            "min_df": int(s_cfg["min_df"]),
            "max_df_ratio": float(s_cfg["max_df_ratio"]),
            "stopword_source": prep_cfg["stopword_source"],
            "tokenizer_pattern": prep_cfg["tokenizer_pattern"],
            "field_boundary_gap": int(prep_cfg["field_boundary_gap"]),
        }

        for idx_type in idx_list:
            rss_before_idx = get_rss_mb()
            bundle = build_and_save_index(
                dataset=dataset,
                term_strategy=strat,
                index_type=idx_type,
                processed_docs=processed_docs,
                selector=selector,
                corpus_fingerprint=corpus_fp,
                config=index_cfg,
                indexes_dir=indexes_dir,
                schema_version=schema_version,
            )
            rss_after_idx = get_rss_mb()
            index_rows.append(
                {
                    "dataset": dataset,
                    "term_strategy": strat,
                    "index_type": idx_type,
                    "corpus_size": bundle.metadata.corpus_size,
                    "vocabulary_size": bundle.metadata.vocabulary_size,
                    "total_postings": bundle.metadata.total_postings,
                    "avg_doc_length": round(bundle.metadata.avg_doc_length, 4),
                    "build_time_sec": round(bundle.metadata.build_time_sec, 6),
                    "serialized_bytes": bundle.serialized_bytes,
                    "serialized_mb": round(bundle.serialized_bytes / (1024.0 * 1024.0), 4),
                    "rss_before_mb": round(rss_before_idx, 2),
                    "rss_after_mb": round(rss_after_idx, 2),
                    "corpus_fingerprint": corpus_fp,
                }
            )
            print(
                f"[build_index] {dataset}/{strat}/{idx_type}: "
                f"vocab={bundle.metadata.vocabulary_size}, "
                f"build={bundle.metadata.build_time_sec:.3f}s, "
                f"size={bundle.serialized_bytes / (1024*1024):.2f} MB, "
                f"RSS={rss_after_idx:.1f} MB"
            )

    return vocab_rows, index_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Build II and PII indexes for Cranfield and LitSearch.")
    parser.add_argument("--datasets", nargs="+", default=["cranfield", "litsearch"])
    parser.add_argument("--strategies", nargs="+", default=None)
    parser.add_argument("--index-types", nargs="+", default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    settings = load_settings()
    all_vocab: list[dict[str, Any]] = []
    all_idx: list[dict[str, Any]] = []

    for ds in args.datasets:
        v_rows, i_rows = build_indexes_for_dataset(
            ds, settings, strategies=args.strategies, index_types=args.index_types
        )
        all_vocab.extend(v_rows)
        all_idx.extend(i_rows)

    out_dir = args.output_dir or (REPO_ROOT / settings["paths"]["indexes_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    if all_vocab:
        flat_vocab = []
        for row in all_vocab:
            r = dict(row)
            r["sample_removed_low_df"] = json.dumps(r["sample_removed_low_df"])
            r["sample_removed_high_df"] = json.dumps(r["sample_removed_high_df"])
            flat_vocab.append(r)
        pd.DataFrame(flat_vocab).to_csv(out_dir / "vocabulary_stats.csv", index=False)

    if all_idx:
        pd.DataFrame(all_idx).to_csv(out_dir / "index_build_metrics.csv", index=False)


if __name__ == "__main__":
    main()
