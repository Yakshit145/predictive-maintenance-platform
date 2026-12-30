"""Reproducible packager for frozen Phase 3 ML artifacts (Phase R5.1).

Strictly read-only on artifacts/ — verifies every manifest checksum before writing a
deterministic .tar.gz archive (sorted POSIX entries, mtime=0, uid/gid=0, empty gzip name)
and verifies round-trip extraction through backend.app.cli.fetch_artifacts.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import sys
import tarfile
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.cli.fetch_artifacts import safe_extract_artifacts_tar  # noqa: E402


class ArtifactPackagingError(RuntimeError):
    """Raised when required frozen artifacts or manifest checksums fail verification."""


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect_verified_bundle_files(
    artifacts_dir: Path,
    rul_version: str = "rul-FD001-v1",
    anomaly_version: str = "anom-FD001-v1",
) -> tuple[list[tuple[str, Path]], dict[str, str]]:
    """Verify manifests and return sorted (archive_posix_path, host_path) pairs."""
    bundles = [
        ("rul", rul_version, "rul_regressor"),
        ("anomaly", anomaly_version, "anomaly_detector"),
    ]
    files: list[tuple[str, Path]] = []
    manifest_hashes: dict[str, str] = {}

    for kind, version, expected_model_type in bundles:
        bundle_dir = artifacts_dir / kind / version
        manifest_path = bundle_dir / "manifest.json"
        if not manifest_path.is_file():
            raise ArtifactPackagingError(f"Missing manifest: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("model_type") != expected_model_type:
            raise ArtifactPackagingError(
                f"Expected model_type='{expected_model_type}' in {manifest_path}, "
                f"got {manifest.get('model_type')!r}."
            )
        checksums = manifest.get("checksums_sha256")
        if not isinstance(checksums, dict) or not checksums:
            raise ArtifactPackagingError(f"Missing checksums_sha256 map in {manifest_path}")

        manifest_hashes[kind] = _sha256_file(manifest_path)
        files.append((f"artifacts/{kind}/{version}/manifest.json", manifest_path))

        for rel_name, expected_sha in sorted(checksums.items()):
            file_path = bundle_dir / rel_name
            if not file_path.is_file():
                raise ArtifactPackagingError(f"Missing listed artifact file: {file_path}")
            actual_sha = _sha256_file(file_path)
            if actual_sha.lower() != str(expected_sha).strip().lower():
                raise ArtifactPackagingError(
                    f"SHA-256 mismatch for {file_path}: expected {expected_sha}, got {actual_sha}"
                )
            files.append((f"artifacts/{kind}/{version}/{rel_name}", file_path))

    files.sort(key=lambda item: item[0])
    return files, manifest_hashes


def build_deterministic_tar_gz(files: list[tuple[str, Path]]) -> bytes:
    """Create a bit-for-bit reproducible gzipped tar archive from verified files."""
    raw_buf = io.BytesIO()
    with (
        gzip.GzipFile(filename="", mode="wb", fileobj=raw_buf, mtime=0) as gz,
        tarfile.open(fileobj=gz, mode="w", format=tarfile.USTAR_FORMAT) as tf,
    ):
        for arc_name, host_path in sorted(files, key=lambda item: item[0]):
            data = host_path.read_bytes()
            info = tarfile.TarInfo(name=arc_name)
            info.size = len(data)
            info.mode = 0o644
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            info.mtime = 0
            tf.addfile(info, io.BytesIO(data))
    return raw_buf.getvalue()


def package_frozen_artifacts(
    *,
    artifacts_dir: Path,
    output_path: Path,
    rul_version: str = "rul-FD001-v1",
    anomaly_version: str = "anom-FD001-v1",
) -> dict[str, object]:
    """Verify, package reproducibly, round-trip test, and write archive to output_path."""
    files, manifest_hashes = collect_verified_bundle_files(
        artifacts_dir,
        rul_version=rul_version,
        anomaly_version=anomaly_version,
    )
    archive_bytes = build_deterministic_tar_gz(files)
    archive_sha256 = hashlib.sha256(archive_bytes).hexdigest()

    # Round-trip verification using the exact production bootstrap extractor.
    with tempfile.TemporaryDirectory(prefix="pdm_pkg_verify_") as tmp:
        extracted = safe_extract_artifacts_tar(
            archive_bytes,
            expected_sha256=archive_sha256,
            target_artifacts_dir=Path(tmp) / "artifacts",
        )
        expected_rel = sorted(arc.split("/", 1)[1] for arc, _ in files)
        if extracted != expected_rel:
            raise ArtifactPackagingError(
                f"Round-trip extraction mismatch: expected {expected_rel}, got {extracted}"
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(archive_bytes)

    uncompressed_bytes = sum(p.stat().st_size for _, p in files)
    return {
        "output_path": str(output_path),
        "file_count": len(files),
        "files": [arc for arc, _ in files],
        "uncompressed_bytes": uncompressed_bytes,
        "compressed_bytes": len(archive_bytes),
        "ARTIFACTS_ARCHIVE_SHA256": archive_sha256,
        "EXPECTED_RUL_MANIFEST_SHA256": manifest_hashes["rul"],
        "EXPECTED_ANOMALY_MANIFEST_SHA256": manifest_hashes["anomaly"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Package frozen ML artifacts reproducibly.")
    parser.add_argument("--artifacts-dir", type=Path, default=REPO_ROOT / "artifacts")
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "tmp" / "pdm-artifacts-fd001-v1.tar.gz",
    )
    parser.add_argument("--rul-version", default="rul-FD001-v1")
    parser.add_argument("--anomaly-version", default="anom-FD001-v1")
    args = parser.parse_args(argv)

    try:
        summary = package_frozen_artifacts(
            artifacts_dir=args.artifacts_dir,
            output_path=args.output,
            rul_version=args.rul_version,
            anomaly_version=args.anomaly_version,
        )
    except ArtifactPackagingError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
