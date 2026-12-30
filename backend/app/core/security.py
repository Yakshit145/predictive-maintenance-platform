"""Cryptographic helpers for Argon2id, opaque sessions, PKCE encryption, and rate limiting."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import re
import secrets
import threading
import time
from collections import deque
from typing import Any
from uuid import UUID, uuid4

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError
from cryptography.fernet import Fernet, InvalidToken, MultiFernet
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from email_validator import EmailNotValidError, validate_email

# Argon2id tuned for responsive yet strong password hashing (RFC 9106 / OWASP guidance).
# Bound concurrent 64 MiB hashes to keep peak RAM safe on 512 MB hosts (e.g., Render Free)
# without weakening Argon2id parameters or blocking the asyncio event loop.
_ARGON2_SEMAPHORE = threading.BoundedSemaphore(value=2)
_PASSWORD_HASHER = PasswordHasher(
    time_cost=2,
    memory_cost=65536,  # 64 MiB
    parallelism=2,
    hash_len=32,
    salt_len=16,
)

# Precomputed dummy hash for constant-time login failure paths (prevents email enumeration)
_DUMMY_PASSWORD_HASH = _PASSWORD_HASHER.hash(secrets.token_urlsafe(32))

# Keys scrubbed automatically from audit metadata and error details
_SENSITIVE_KEY_RE = re.compile(
    r"(password|passwd|secret|token|authorization|cookie|api_key|apikey|code_verifier|id_token|access_token|refresh_token|client_secret)",
    re.IGNORECASE,
)


def normalize_email(raw_email: str) -> str:
    """Validate and normalize email address using email-validator (no DNS check)."""
    try:
        info = validate_email(raw_email.strip(), check_deliverability=False)
        return info.normalized.lower()
    except EmailNotValidError as exc:
        raise ValueError(str(exc)) from exc


def validate_password_strength(password: str) -> None:
    """Enforce baseline password policy (minimum 10 chars, max 256)."""
    if len(password) < 10:
        raise ValueError("Password must be at least 10 characters long.")
    if len(password) > 256:
        raise ValueError("Password must not exceed 256 characters.")


def hash_password(password: str) -> str:
    """Hash a plaintext password using Argon2id with bounded memory concurrency."""
    with _ARGON2_SEMAPHORE:
        return _PASSWORD_HASHER.hash(password)


def verify_password(password: str, password_hash: str | None) -> tuple[bool, bool]:
    """Verify password in constant time with bounded memory concurrency.

    Returns (is_valid, needs_rehash). Always executes Argon2id verification even when
    password_hash is None to mitigate timing-based account enumeration.
    """
    target_hash = password_hash if password_hash else _DUMMY_PASSWORD_HASH
    try:
        with _ARGON2_SEMAPHORE:
            _PASSWORD_HASHER.verify(target_hash, password)
        if not password_hash:
            return False, False
        return True, _PASSWORD_HASHER.check_needs_rehash(target_hash)
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False, False


def generate_opaque_token(nbytes: int = 32) -> str:
    """Generate a URL-safe cryptographically secure token (>= 256 bits entropy)."""
    if nbytes < 32:
        raise ValueError("Opaque tokens must have at least 32 bytes (256 bits) of entropy.")
    return secrets.token_urlsafe(nbytes)


def sha256_hex(value: str) -> str:
    """Return lowercase hex SHA-256 digest of a UTF-8 string."""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def constant_time_hash_equals(raw_value: str, expected_sha256_hex: str) -> bool:
    """Compare SHA-256(raw_value) against expected hex digest in constant time."""
    actual = sha256_hex(raw_value)
    return hmac.compare_digest(actual, expected_sha256_hex.strip().lower())


def generate_pkce_pair() -> tuple[str, str]:
    """Return (code_verifier, code_challenge_S256) per RFC 7636."""
    verifier = secrets.token_urlsafe(48)
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return verifier, challenge


def _derive_fernet(secret_material: str) -> Fernet:
    """Derive a 256-bit Fernet key using HKDF-SHA256 with domain separation."""
    if not secret_material or len(secret_material) < 32:
        raise ValueError("Encryption secret material must be at least 32 characters.")
    hkdf = HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=None,
        info=b"pdm-oauth-pkce-v1",
    )
    key_bytes = hkdf.derive(secret_material.encode("utf-8"))
    return Fernet(base64.urlsafe_b64encode(key_bytes))


def encrypt_secret(plaintext: str, secret_material: str) -> str:
    """Encrypt short-lived secrets (e.g., OAuth PKCE code_verifier) with HKDF + Fernet."""
    return _derive_fernet(secret_material).encrypt(plaintext.encode("utf-8")).decode("ascii")


def decrypt_secret(
    ciphertext: str,
    secret_material: str,
    *,
    previous_secret_material: str | None = None,
) -> str:
    """Decrypt a Fernet ciphertext supporting optional rotation fallback key."""
    keys = [_derive_fernet(secret_material)]
    if previous_secret_material and len(previous_secret_material) >= 32:
        keys.append(_derive_fernet(previous_secret_material))
    try:
        return MultiFernet(keys).decrypt(ciphertext.encode("ascii")).decode("utf-8")
    except (InvalidToken, ValueError) as exc:
        raise ValueError("Unable to decrypt stored OAuth secret.") from exc


def sanitize_metadata(metadata: dict[str, Any] | None) -> dict[str, Any]:
    """Recursively redact secret-like keys before persisting audit metadata."""
    if not metadata:
        return {}
    cleaned: dict[str, Any] = {}
    for key, value in metadata.items():
        if _SENSITIVE_KEY_RE.search(str(key)):
            cleaned[str(key)] = "[REDACTED]"
        elif isinstance(value, dict):
            cleaned[str(key)] = sanitize_metadata(value)
        elif isinstance(value, list):
            cleaned[str(key)] = [
                sanitize_metadata(item) if isinstance(item, dict) else item for item in value
            ]
        else:
            cleaned[str(key)] = value
    return cleaned


class SlidingWindowRateLimiter:
    """Thread-safe bounded in-memory sliding-window rate limiter with lazy expiry pruning."""

    def __init__(
        self,
        *,
        max_buckets: int = 10_000,
        prune_interval_ops: int = 256,
    ) -> None:
        self._lock = threading.Lock()
        self._max_buckets = max(1, int(max_buckets))
        self._prune_interval_ops = max(1, int(prune_interval_ops))
        self._ops_since_prune = 0
        self._buckets: dict[str, deque[float]] = {}
        self._bucket_windows: dict[str, float] = {}

    def _prune_expired_locked(self, now: float) -> int:
        """Drop expired timestamps and delete completely empty bucket keys."""
        removed = 0
        for key in list(self._buckets.keys()):
            bucket = self._buckets[key]
            win = self._bucket_windows.get(key, 0.0)
            cutoff = now - win
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if not bucket:
                self._buckets.pop(key, None)
                self._bucket_windows.pop(key, None)
                removed += 1
        return removed

    def check_and_record(self, key: str, max_attempts: int, window_s: int) -> bool:
        """Return True if attempt is allowed, False if rate limit exceeded or limiter is full."""
        now = time.monotonic()
        win = max(0.0, float(window_s))
        cutoff = now - win
        with self._lock:
            self._ops_since_prune += 1
            if self._ops_since_prune >= self._prune_interval_ops:
                self._ops_since_prune = 0
                self._prune_expired_locked(now)

            bucket = self._buckets.get(key)
            if bucket is not None:
                while bucket and bucket[0] <= cutoff:
                    bucket.popleft()
                if not bucket:
                    self._buckets.pop(key, None)
                    self._bucket_windows.pop(key, None)
                    bucket = None

            if max_attempts <= 0:
                return False

            if bucket is None:
                if len(self._buckets) >= self._max_buckets:
                    # Prune expired buckets immediately before failing closed.
                    self._prune_expired_locked(now)
                    if len(self._buckets) >= self._max_buckets:
                        return False
                bucket = deque()
                self._buckets[key] = bucket

            self._bucket_windows[key] = max(self._bucket_windows.get(key, 0.0), win)
            if len(bucket) >= max_attempts:
                return False
            bucket.append(now)
            return True

    @property
    def bucket_count(self) -> int:
        with self._lock:
            return len(self._buckets)

    def prune_expired(self) -> int:
        """Explicitly prune expired/empty buckets (useful for tests & maintenance)."""
        with self._lock:
            return self._prune_expired_locked(time.monotonic())

    def reset(self, key: str | None = None) -> None:
        with self._lock:
            if key is None:
                self._buckets.clear()
                self._bucket_windows.clear()
                self._ops_since_prune = 0
            else:
                self._buckets.pop(key, None)
                self._bucket_windows.pop(key, None)


login_rate_limiter = SlidingWindowRateLimiter()
assistant_rate_limiter = SlidingWindowRateLimiter()
demo_login_rate_limiter = SlidingWindowRateLimiter()
demo_what_if_rate_limiter = SlidingWindowRateLimiter()
demo_reset_rate_limiter = SlidingWindowRateLimiter()

DEMO_TOKEN_PREFIX = "demo."
_DEMO_SIGN_DOMAIN = b"pdm-demo-session-v1:"
_DEMO_REVOKED_LOCK = threading.Lock()
_DEMO_REVOKED_SIDS: dict[str, float] = {}
_DEMO_REVOKED_MAX = 10_000


def _derive_demo_signing_key(secret_material: str) -> bytes:
    """Derive domain-separated HMAC-SHA256 signing key for read-only demo sessions."""
    if not secret_material or len(secret_material) < 32:
        raise ValueError("Demo signing secret must be at least 32 characters.")
    return hashlib.sha256(_DEMO_SIGN_DOMAIN + secret_material.encode("utf-8")).digest()


def _prune_revoked_demo_locked(now: float) -> None:
    for sid in [k for k, exp_ts in _DEMO_REVOKED_SIDS.items() if exp_ts <= now]:
        _DEMO_REVOKED_SIDS.pop(sid, None)


def revoke_demo_sid(sid: str, expires_at_ts: float) -> None:
    """Record a revoked demo session ID in bounded memory until its token expires."""
    now = time.time()
    with _DEMO_REVOKED_LOCK:
        _prune_revoked_demo_locked(now)
        if expires_at_ts <= now:
            return
        if len(_DEMO_REVOKED_SIDS) >= _DEMO_REVOKED_MAX:
            oldest_sid = min(_DEMO_REVOKED_SIDS, key=lambda k: _DEMO_REVOKED_SIDS[k])
            _DEMO_REVOKED_SIDS.pop(oldest_sid, None)
        _DEMO_REVOKED_SIDS[sid] = float(expires_at_ts)


def is_demo_sid_revoked(sid: str) -> bool:
    """Check whether a demo session ID has been explicitly revoked."""
    now = time.time()
    with _DEMO_REVOKED_LOCK:
        exp_ts = _DEMO_REVOKED_SIDS.get(sid)
        if exp_ts is None:
            return False
        if exp_ts <= now:
            _DEMO_REVOKED_SIDS.pop(sid, None)
            return False
        return True


def reset_revoked_demo_sids() -> None:
    """Clear revoked demo SIDs (for test isolation)."""
    with _DEMO_REVOKED_LOCK:
        _DEMO_REVOKED_SIDS.clear()


def create_demo_token(secret_material: str, *, ttl_minutes: int) -> tuple[str, str, int, int]:
    """Create HMAC-SHA256-signed read-only demo token returning (token, sid, iat, exp)."""
    signing_key = _derive_demo_signing_key(secret_material)
    sid = str(uuid4())
    iat = int(time.time())
    exp = iat + max(60, int(ttl_minutes) * 60)
    payload_bytes = json.dumps(
        {"sid": sid, "role": "demo", "iat": iat, "exp": exp},
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    payload_b64 = base64.urlsafe_b64encode(payload_bytes).rstrip(b"=").decode("ascii")
    sig_bytes = hmac.new(signing_key, payload_b64.encode("ascii"), hashlib.sha256).digest()
    sig_b64 = base64.urlsafe_b64encode(sig_bytes).rstrip(b"=").decode("ascii")
    return f"{DEMO_TOKEN_PREFIX}{payload_b64}.{sig_b64}", sid, iat, exp


def verify_demo_token(raw_token: str, secret_material: str) -> tuple[str, int, int] | None:
    """Verify demo token signature and structure returning (sid, iat, exp) or None."""
    if not raw_token or not raw_token.startswith(DEMO_TOKEN_PREFIX):
        return None
    parts = raw_token.split(".")
    if len(parts) != 3:
        return None
    _prefix, payload_b64, sig_b64 = parts
    if not payload_b64 or not sig_b64:
        return None
    try:
        signing_key = _derive_demo_signing_key(secret_material)
    except ValueError:
        return None
    expected_sig = hmac.new(signing_key, payload_b64.encode("ascii"), hashlib.sha256).digest()
    expected_b64 = base64.urlsafe_b64encode(expected_sig).rstrip(b"=").decode("ascii")
    if not hmac.compare_digest(sig_b64, expected_b64):
        return None
    try:
        pad = "=" * (-len(payload_b64) % 4)
        payload = json.loads(base64.urlsafe_b64decode(payload_b64 + pad).decode("utf-8"))
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    sid = payload.get("sid")
    iat = payload.get("iat")
    exp = payload.get("exp")
    if (
        not isinstance(sid, str)
        or not sid
        or payload.get("role") != "demo"
        or not isinstance(iat, int)
        or isinstance(iat, bool)
        or not isinstance(exp, int)
        or isinstance(exp, bool)
    ):
        return None
    try:
        parsed_sid = UUID(sid)
    except ValueError:
        return None
    if str(parsed_sid) != sid:
        return None
    return sid, iat, exp
