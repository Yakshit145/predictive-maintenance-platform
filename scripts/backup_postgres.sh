#!/usr/bin/env bash
# Non-destructive PostgreSQL custom-format backup & verification script (Phase D2).
# Never drops, truncates, resets, or modifies any database or Docker volume.
#
# Usage (Docker mode - default):
#   PG_CONTAINER=pdm-platform-postgres-1 PG_USER=pdm_user PG_DB=pdm_db \
#     BACKUP_DIR=/var/backups/pdm ./scripts/backup_postgres.sh
#
# Usage (direct connection mode - e.g., managed PostgreSQL):
#   BACKUP_MODE=direct DATABASE_URL="postgresql://..." BACKUP_DIR=/var/backups/pdm \
#     ./scripts/backup_postgres.sh

set -euo pipefail
umask 077

BACKUP_MODE="${BACKUP_MODE:-docker}"
BACKUP_DIR="${BACKUP_DIR:-./backups}"
PG_CONTAINER="${PG_CONTAINER:-pdm-platform-postgres-1}"
PG_USER="${PG_USER:-pdm_user}"
PG_DB="${PG_DB:-pdm_db}"
TIMESTAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUT_FILE="${BACKUP_DIR}/pdm_${PG_DB}_${TIMESTAMP}.dump"
TMP_FILE="${OUT_FILE}.tmp"

cleanup() {
  rm -f "${TMP_FILE}"
}
trap cleanup EXIT

fail() {
  echo "ERROR: $*" >&2
  exit 1
}

if [[ ! "${PG_DB}" =~ ^[A-Za-z0-9_.-]+$ ]]; then
  fail "Invalid PG_DB identifier."
fi

if [[ ! "${PG_USER}" =~ ^[A-Za-z0-9_.-]+$ ]]; then
  fail "Invalid PG_USER identifier."
fi

mkdir -p "${BACKUP_DIR}"
chmod 700 "${BACKUP_DIR}"

if [[ "${BACKUP_MODE}" == "docker" ]]; then
  command -v docker >/dev/null 2>&1 || fail "docker CLI not found."
  docker inspect "${PG_CONTAINER}" >/dev/null 2>&1 || fail "Container '${PG_CONTAINER}' not found."
  echo "Creating custom-format backup from container '${PG_CONTAINER}' (db='${PG_DB}')..."
  docker exec "${PG_CONTAINER}" pg_dump -U "${PG_USER}" -d "${PG_DB}" -Fc --no-owner > "${TMP_FILE}"
  [[ -s "${TMP_FILE}" ]] || fail "Backup file is empty."
  echo "Verifying archive table of contents with pg_restore --list..."
  docker exec -i "${PG_CONTAINER}" pg_restore --list < "${TMP_FILE}" >/dev/null
elif [[ "${BACKUP_MODE}" == "direct" ]]; then
  [[ -n "${DATABASE_URL:-}" ]] || fail "DATABASE_URL is required when BACKUP_MODE=direct."
  command -v pg_dump >/dev/null 2>&1 || fail "pg_dump CLI not found."
  command -v pg_restore >/dev/null 2>&1 || fail "pg_restore CLI not found."
  echo "Creating custom-format backup via direct pg_dump connection..."
  pg_dump "${DATABASE_URL}" -Fc --no-owner -f "${TMP_FILE}"
  [[ -s "${TMP_FILE}" ]] || fail "Backup file is empty."
  echo "Verifying archive table of contents with pg_restore --list..."
  pg_restore --list "${TMP_FILE}" >/dev/null
else
  fail "Unsupported BACKUP_MODE '${BACKUP_MODE}'. Expected 'docker' or 'direct'."
fi

mv "${TMP_FILE}" "${OUT_FILE}"
chmod 600 "${OUT_FILE}"

SIZE_BYTES="$(wc -c < "${OUT_FILE}" | tr -d ' ')"
if command -v sha256sum >/dev/null 2>&1; then
  SHA256="$(sha256sum "${OUT_FILE}" | awk '{print $1}')"
elif command -v shasum >/dev/null 2>&1; then
  SHA256="$(shasum -a 256 "${OUT_FILE}" | awk '{print $1}')"
else
  SHA256="unavailable"
fi

echo "Backup verified successfully:"
echo "  file=${OUT_FILE}"
echo "  bytes=${SIZE_BYTES}"
echo "  sha256=${SHA256}"
