"""Run T1/T2 preprocessing for Cranfield and LitSearch."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ingestion.dataset_loader import load_dataset_bundle
from preprocessing.vocabulary import process_dataset


def main() -> int:
    for dataset_name in ("cranfield", "litsearch"):
        bundle = load_dataset_bundle(dataset_name)
        output_dir = PROJECT_ROOT / "data" / "processed" / dataset_name / "vocabulary"
        result = process_dataset(
            bundle,
            output_dir,
            document_tokens_path=output_dir.parent / "document_tokens.jsonl",
        )
        print(
            f"{bundle.name}: T1={len(result['vocabulary_t1'])}, "
            f"T2={len(result['vocabulary_t2'])}, "
            f"empty_documents={result['empty_document_count']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
