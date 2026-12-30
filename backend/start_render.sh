#!/bin/sh
set -e

python -m backend.app.cli.fetch_artifacts

exec uvicorn backend.app.main:app \
  --host 0.0.0.0 \
  --port "${PORT:-10000}" \
  --workers 1 \
  --no-access-log \
  --proxy-headers \
  --forwarded-allow-ips="*"
