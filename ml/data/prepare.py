"""CLI entrypoint to download, validate, and preprocess NASA C-MAPSS data.

Example (PowerShell):
    .\\.venv\\Scripts\\python.exe -m ml.data.prepare --subset FD001
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from ml.data.config import DataPipelineError, load_dataset_config
from ml.data.download import ensure_raw_dataset
from ml.data.preprocess import run_preprocessing

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download, validate, and preprocess a NASA C-MAPSS subset."
    )
    parser.add_argument(
        "--subset",
        default=None,
        help="Subset identifier (default from configs/app_config.yaml, e.g. FD001).",
    )
    parser.add_argument(
        "--local-archive",
        type=Path,
        default=None,
        help="Optional path to a local NASA C-MAPSS zip archive for offline extraction.",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Validate and preprocess existing raw files only (fail if missing).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download/re-extract raw files even if they already exist.",
    )
    parser.add_argument(
        "--keep-archive",
        action="store_true",
        help="Retain the downloaded zip archive inside data/interim/.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = load_dataset_config(subset=args.subset)
        raw_paths = None
        if not args.skip_download:
            raw_paths = ensure_raw_dataset(
                config=config,
                local_archive=args.local_archive,
                force=args.force,
                keep_archive=args.keep_archive,
            )

        result = run_preprocessing(config=config, raw_paths=raw_paths)
        logger.info("Validation report written to %s", result.report_path)
        logger.info(
            "Subset %s ready: train=%d rows (%d engines), test=%d rows (%d engines)",
            config.subset,
            result.report["train_summary"]["row_count"],
            result.report["train_summary"]["engine_count"],
            result.report["test_summary"]["row_count"],
            result.report["test_summary"]["engine_count"],
        )
        return 0
    except DataPipelineError as exc:
        logger.error("Data pipeline failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
