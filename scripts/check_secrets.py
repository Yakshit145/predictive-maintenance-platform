"""Repository secret & runtime-file hygiene scanner used by GitHub Actions CI and tests."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

SKIP_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".gif", ".ico", ".joblib", ".zip"})

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("private_key", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{36,}\b")),
    (
        "openai_compatible_key",
        re.compile(r"\bsk-(?:proj-|ant-|or-v1-)?[A-Za-z0-9_-]{32,}\b"),
    ),
    ("google_ai_studio_key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("google_aq_api_key", re.compile(r"\bAQ\.Ab8[0-9A-Za-z_-]{20,}\b")),
)


def is_forbidden_tracked_path(rel_path: str) -> bool:
    """Return True if a tracked path should never be committed to Git."""
    norm = rel_path.replace("\\", "/")
    name = Path(norm).name
    if name == ".env" or (name.startswith(".env.") and name != ".env.example"):
        return True
    if norm.startswith(("data/raw/", "data/processed/", "data/interim/", "artifacts/")):
        return name != ".gitkeep"
    return False


def scan_text_for_secrets(text: str) -> list[str]:
    """Return rule labels matching potential hardcoded credentials inside text."""
    return [label for label, pat in SECRET_PATTERNS if pat.search(text)]


def scan_repository(root: Path | None = None) -> tuple[list[str], list[tuple[str, str]]]:
    """Scan all git-tracked files for forbidden paths and secret patterns."""
    repo_root = root or Path.cwd()
    tracked = subprocess.check_output(
        ["git", "ls-files"],
        cwd=repo_root,
        text=True,
    ).splitlines()

    forbidden_files: list[str] = []
    secret_hits: list[tuple[str, str]] = []
    for rel in tracked:
        if is_forbidden_tracked_path(rel):
            forbidden_files.append(rel.replace("\\", "/"))
        path = repo_root / rel
        if path.suffix.lower() in SKIP_SUFFIXES or not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for label in scan_text_for_secrets(text):
            secret_hits.append((rel, label))
    return forbidden_files, secret_hits


def main() -> int:
    forbidden, hits = scan_repository()
    if forbidden:
        print(f"ERROR: Disallowed tracked runtime/secret files: {forbidden}", file=sys.stderr)
        return 1
    if hits:
        print(
            f"ERROR: Potential hardcoded credentials detected (file, rule): {hits}",
            file=sys.stderr,
        )
        return 1
    tracked_count = len(subprocess.check_output(["git", "ls-files"], text=True).splitlines())
    print(f"Hygiene OK across {tracked_count} tracked files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
