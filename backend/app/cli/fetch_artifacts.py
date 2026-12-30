"""Opt-in startup bootstrap for frozen ML artifacts on ephemeral hosts (e.g., Render Free).

Local Docker Compose mounts ./artifacts read-only and leaves ARTIFACTS_ARCHIVE_URL unset, so
this script is a fast no-op locally. On Render Free (where .dockerignore excludes /artifacts),
set ARTIFACTS_ARCHIVE_URL (HTTPS) and ARTIFACTS_ARCHIVE_SHA256 (64-char hex digest) to fetch,
verify, and safely extract the frozen rul-FD001-v1 and anom-FD001-v1 bundles before Uvicorn
loads them (ModelManager still verifies manifest SHA-256 digests before joblib unpickling).
"""

from __future__ import annotations

import hashlib
import io
import os
import re
import shutil
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
from pathlib import Path, PurePosixPath

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_DEFAULT_MAX_ARCHIVE_BYTES = 50 * 1024 * 1024  # 50 MiB safety cap
_ALLOWED_ARCHIVE_PREFIXES = (
    "artifacts/rul/",
    "artifacts/anomaly/",
)


class ArtifactBootstrapError(RuntimeError):
    """Raised when artifact download, checksum verification, or safe extraction fails."""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _validate_archive_url(url: str) -> str:
    cleaned = url.strip()
    if not cleaned.startswith("https://"):
        raise ArtifactBootstrapError("ARTIFACTS_ARCHIVE_URL must use https://.")
    # Reject embedded credentials in URL (e.g. https://user:pass@host/...).
    authority = cleaned[len("https://") :].split("/", 1)[0]
    if "@" in authority:
        raise ArtifactBootstrapError("ARTIFACTS_ARCHIVE_URL must not contain embedded credentials.")
    return cleaned


def _validate_expected_sha256(expected: str | None) -> str:
    digest = (expected or "").strip().lower()
    if not _SHA256_HEX_RE.match(digest):
        raise ArtifactBootstrapError(
            "ARTIFACTS_ARCHIVE_SHA256 must be a 64-character hex digest when "
            "ARTIFACTS_ARCHIVE_URL is set."
        )
    return digest


def _validate_member_path(raw_name: str) -> PurePosixPath:
    normalized = raw_name.replace("\\", "/")
    if normalized.startswith("./"):
        normalized = normalized[2:]
    rel = PurePosixPath(normalized)
    if not normalized or rel.is_absolute() or ".." in rel.parts:
        raise ArtifactBootstrapError(f"Unsafe archive entry path rejected: {raw_name!r}")
    # Strip trailing slash semantics by checking POSIX string.
    posix_str = rel.as_posix()
    if not any(
        posix_str == p.rstrip("/") or posix_str.startswith(p) for p in _ALLOWED_ARCHIVE_PREFIXES
    ):
        raise ArtifactBootstrapError(
            f"Archive entry outside allowlisted artifact prefixes rejected: {raw_name!r}"
        )
    return rel


def safe_extract_artifacts_tar(
    archive_bytes: bytes,
    *,
    expected_sha256: str,
    target_artifacts_dir: Path,
    max_extracted_bytes: int = 100 * 1024 * 1024,
) -> list[str]:
    """Verify SHA-256 BEFORE reading tar and extract only safe regular files."""
    expected = _validate_expected_sha256(expected_sha256)
    actual = _sha256_bytes(archive_bytes)
    if actual != expected:
        raise ArtifactBootstrapError(
            f"Artifact archive SHA-256 mismatch "
            f"(expected {expected[:12]}..., got {actual[:12]}...)."
        )

    extracted: list[str] = []
    total_written = 0
    dest_root = target_artifacts_dir.resolve()

    with tempfile.TemporaryDirectory(prefix="pdm_artifacts_") as tmp:
        stage_root = Path(tmp).resolve()
        try:
            with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:*") as tf:
                members = tf.getmembers()
                for member in members:
                    if member.issym() or member.islnk() or member.isdev():
                        raise ArtifactBootstrapError(
                            f"Unsupported archive entry type (link/device) rejected: "
                            f"{member.name!r}"
                        )
                    if member.isdir():
                        # Allow directory records strictly matching allowlisted prefixes.
                        if member.name.strip("./") not in {"", "artifacts"}:
                            _validate_member_path(member.name)
                        continue
                    if not member.isfile():
                        raise ArtifactBootstrapError(
                            f"Non-regular archive entry rejected: {member.name!r}"
                        )
                    rel = _validate_member_path(member.name)
                    if member.size < 0 or (total_written + member.size) > max_extracted_bytes:
                        raise ArtifactBootstrapError("Extracted artifact size limit exceeded.")

                    # Strip leading 'artifacts/' because stage_root maps to target_artifacts_dir.
                    sub_rel = PurePosixPath(*rel.parts[1:])
                    out_path = (stage_root / Path(*sub_rel.parts)).resolve()
                    try:
                        out_path.relative_to(stage_root)
                    except ValueError as exc:
                        raise ArtifactBootstrapError(
                            f"Archive entry escapes staging directory: {member.name!r}"
                        ) from exc

                    src = tf.extractfile(member)
                    if src is None:
                        raise ArtifactBootstrapError(f"Could not read archive entry: {member.name}")
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    with src, out_path.open("wb") as dst:
                        data = src.read()
                        dst.write(data)
                        total_written += len(data)
                    extracted.append(sub_rel.as_posix())
        except tarfile.TarError as exc:
            raise ArtifactBootstrapError("Artifact archive is not a valid tar archive.") from exc

        if not extracted:
            raise ArtifactBootstrapError("Artifact archive contained no extractable files.")

        dest_root.mkdir(parents=True, exist_ok=True)
        for rel_str in extracted:
            src_file = stage_root / Path(*PurePosixPath(rel_str).parts)
            dst_file = (dest_root / Path(*PurePosixPath(rel_str).parts)).resolve()
            dst_file.relative_to(dest_root)
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_file, dst_file)

    return sorted(extracted)


def download_archive_bytes(
    url: str,
    *,
    bearer_token: str | None = None,
    timeout_s: float = 30.0,
    max_bytes: int = _DEFAULT_MAX_ARCHIVE_BYTES,
) -> bytes:
    """Download an HTTPS artifact archive with optional Bearer token and hard byte cap."""
    validated_url = _validate_archive_url(url)
    headers = {
        "Accept": "application/octet-stream",
        "User-Agent": "pdm-artifact-bootstrap/1.0",
    }
    if bearer_token and bearer_token.strip():
        headers["Authorization"] = f"Bearer {bearer_token.strip()}"
    req = urllib.request.Request(url=validated_url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310
            chunks: list[bytes] = []
            total = 0
            while True:
                chunk = resp.read(64 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise ArtifactBootstrapError(
                        f"Artifact archive exceeds max allowed size ({max_bytes} bytes)."
                    )
                chunks.append(chunk)
            return b"".join(chunks)
    except urllib.error.HTTPError as exc:
        raise ArtifactBootstrapError(f"Artifact download failed with HTTP {exc.code}.") from exc
    except urllib.error.URLError as exc:
        raise ArtifactBootstrapError("Artifact download connection failed.") from exc


def fetch_artifacts_if_configured() -> int:
    """Run opt-in artifact bootstrap from environment variables; safe no-op when unset."""
    archive_url = (os.environ.get("ARTIFACTS_ARCHIVE_URL") or "").strip()
    if not archive_url:
        print("ARTIFACTS_ARCHIVE_URL not set; skipping remote artifact bootstrap.")
        return 0

    expected_sha256 = _validate_expected_sha256(os.environ.get("ARTIFACTS_ARCHIVE_SHA256"))
    artifacts_dir = Path(os.environ.get("ARTIFACTS_DIR") or "/app/artifacts")
    token = os.environ.get("ARTIFACTS_DOWNLOAD_TOKEN")

    print("Downloading frozen model artifact archive...")
    raw_bytes = download_archive_bytes(archive_url, bearer_token=token)
    files = safe_extract_artifacts_tar(
        raw_bytes,
        expected_sha256=expected_sha256,
        target_artifacts_dir=artifacts_dir,
    )
    print(f"Verified and extracted {len(files)} frozen artifact file(s) into {artifacts_dir}.")
    return len(files)


def main() -> int:
    try:
        fetch_artifacts_if_configured()
    except ArtifactBootstrapError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
