"""Safe download and extraction utilities for the NASA C-MAPSS dataset."""

from __future__ import annotations

import logging
import shutil
import tempfile
import zipfile
from pathlib import Path

import httpx

from ml.data.config import DatasetConfig, DatasetDownloadError

logger = logging.getLogger(__name__)


def _is_within_directory(base_dir: Path, target_path: Path) -> bool:
    """Protect against Zip Slip path traversal attacks."""
    base_resolved = base_dir.resolve()
    target_resolved = target_path.resolve()
    try:
        target_resolved.relative_to(base_resolved)
        return True
    except ValueError:
        return False


def _safe_extract_zip(archive_path: Path, destination_dir: Path) -> list[Path]:
    """Safely extract zip contents into destination_dir, blocking path traversal."""
    extracted: list[Path] = []
    try:
        with zipfile.ZipFile(archive_path, "r") as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                target_path = destination_dir / member.filename
                if not _is_within_directory(destination_dir, target_path):
                    raise DatasetDownloadError(
                        f"Refusing to extract unsafe zip member path: {member.filename}"
                    )
                target_path.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member, "r") as src, target_path.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                extracted.append(target_path)
    except zipfile.BadZipFile as exc:
        raise DatasetDownloadError(f"Corrupt or invalid zip archive: {archive_path}") from exc
    return extracted


def _extract_recursive_zips(search_dir: Path, max_depth: int = 2) -> None:
    """Extract nested zip archives if the NASA bundle wraps CMAPSSData.zip."""
    extracted_archives: set[Path] = set()
    for _ in range(max_depth):
        nested_zips = [p for p in search_dir.rglob("*.zip") if p not in extracted_archives]
        if not nested_zips:
            break
        for nested in nested_zips:
            logger.info("Extracting nested archive: %s", nested.name)
            nested_dest = nested.parent / f"{nested.stem}_extracted"
            nested_dest.mkdir(parents=True, exist_ok=True)
            _safe_extract_zip(nested, nested_dest)
            extracted_archives.add(nested)


def download_archive(url: str, dest_path: Path, timeout_seconds: float = 120.0) -> Path:
    """Stream-download archive atomically to dest_path."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
    logger.info("Downloading NASA C-MAPSS archive from %s", url)

    try:
        with (
            httpx.Client(follow_redirects=True, timeout=timeout_seconds) as client,
            client.stream("GET", url) as response,
        ):
            if response.status_code != 200:
                raise DatasetDownloadError(
                    f"Download failed with HTTP {response.status_code} from {url}"
                )
            bytes_written = 0
            with tmp_path.open("wb") as handle:
                for chunk in response.iter_bytes(chunk_size=1024 * 64):
                    handle.write(chunk)
                    bytes_written += len(chunk)
            if bytes_written == 0:
                raise DatasetDownloadError(f"Downloaded archive is empty: {url}")
        tmp_path.replace(dest_path)
        logger.info("Downloaded %d bytes to %s", bytes_written, dest_path)
        return dest_path
    except httpx.HTTPError as exc:
        raise DatasetDownloadError(f"Network error while downloading {url}: {exc}") from exc
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _atomic_copy(src: Path, dst: Path) -> None:
    """Copy src to dst atomically via a temporary file in dst's directory."""
    tmp_dst = dst.with_suffix(dst.suffix + ".tmp")
    try:
        shutil.copy2(src, tmp_dst)
        tmp_dst.replace(dst)
    finally:
        if tmp_dst.exists():
            tmp_dst.unlink(missing_ok=True)


def _should_skip_existing(path: Path, force: bool) -> bool:
    """Preserve existing non-empty files unless force is enabled; replace 0-byte leftovers."""
    return not force and path.exists() and path.stat().st_size > 0


def extract_subset_files(
    archive_path: Path,
    config: DatasetConfig,
    force: bool = False,
) -> dict[str, Path]:
    """Extract required subset files (train, test, RUL) from archive into raw_dir."""
    if not archive_path.exists():
        raise DatasetDownloadError(f"Archive file does not exist: {archive_path}")

    required_names = [
        config.subset_files.train_file,
        config.subset_files.test_file,
        config.subset_files.rul_file,
    ]
    config.raw_dir.mkdir(parents=True, exist_ok=True)
    config.interim_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="cmapss_extract_", dir=config.interim_dir) as tmp_dir:
        tmp_root = Path(tmp_dir)
        _safe_extract_zip(archive_path, tmp_root)
        _extract_recursive_zips(tmp_root, max_depth=2)

        available_by_lower: dict[str, Path] = {}
        for path in tmp_root.rglob("*"):
            if path.is_file():
                available_by_lower[path.name.lower()] = path

        missing = [name for name in required_names if name.lower() not in available_by_lower]
        if missing:
            raise DatasetDownloadError(
                f"Archive {archive_path} is missing required files for {config.subset}: "
                f"{', '.join(missing)}"
            )

        resolved_outputs: dict[str, Path] = {}
        for name in required_names:
            src = available_by_lower[name.lower()]
            dst = config.raw_dir / name
            if _should_skip_existing(dst, force=force):
                logger.info("Keeping existing raw file (use --force to overwrite): %s", dst)
            else:
                if dst.exists() and dst.stat().st_size == 0 and not force:
                    logger.info("Replacing zero-byte leftover file: %s", dst)
                _atomic_copy(src, dst)
                logger.info("Extracted %s -> %s", src.name, dst)
            resolved_outputs[name] = dst

        # Extract dataset readme atomically if present for provenance reference
        readme_src = available_by_lower.get("readme.txt")
        if readme_src is not None:
            readme_dst = config.raw_dir / "readme.txt"
            if _should_skip_existing(readme_dst, force=force):
                logger.info("Keeping existing readme file: %s", readme_dst)
            else:
                _atomic_copy(readme_src, readme_dst)

    return resolved_outputs


def ensure_raw_dataset(
    config: DatasetConfig,
    local_archive: Path | None = None,
    force: bool = False,
    keep_archive: bool = False,
) -> dict[str, Path]:
    """Ensure required FD001 raw files exist locally, downloading if needed."""
    expected_paths = {
        config.subset_files.train_file: config.raw_dir / config.subset_files.train_file,
        config.subset_files.test_file: config.raw_dir / config.subset_files.test_file,
        config.subset_files.rul_file: config.raw_dir / config.subset_files.rul_file,
    }

    if not force and all(
        path.exists() and path.stat().st_size > 0 for path in expected_paths.values()
    ):
        logger.info("All required %s raw files already exist in %s", config.subset, config.raw_dir)
        return expected_paths

    if local_archive is not None:
        return extract_subset_files(local_archive, config=config, force=force)

    archive_path = config.interim_dir / "nasa_cmapss.zip"
    try:
        download_archive(
            url=config.archive_url,
            dest_path=archive_path,
            timeout_seconds=config.request_timeout_seconds,
        )
        return extract_subset_files(archive_path, config=config, force=force)
    finally:
        if not keep_archive and archive_path.exists():
            archive_path.unlink(missing_ok=True)
