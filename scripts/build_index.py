"""Build and validate ResearchLens II/PII indexes from processed artifacts."""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from indexing.index_manager import INDEX_CONFIGURATIONS, IndexManager


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=("cranfield", "litsearch"),
        help="build only this dataset (default: both)",
    )
    parser.add_argument(
        "--configuration",
        choices=tuple(
            f"{selection}-{index_type}"
            for selection, index_type in INDEX_CONFIGURATIONS
        ),
        help="build one configuration; requires --dataset",
    )
    arguments = parser.parse_args()
    if arguments.configuration and not arguments.dataset:
        parser.error("--configuration requires --dataset")

    manager = IndexManager()
    datasets = (
        [arguments.dataset]
        if arguments.dataset
        else ["cranfield", "litsearch"]
    )
    for dataset in datasets:
        if arguments.configuration:
            selection, index_type = arguments.configuration.split("-", maxsplit=1)
            results = [manager.build_index(dataset, selection, index_type)]
        else:
            results = manager.build_dataset(dataset)
        for result in results:
            print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
