#!/usr/bin/env bash
set -euo pipefail

: "${PORT:=8000}"
: "${WEB_CONCURRENCY:=2}"

# Ensure storage directory exists and is writable
: "${STORAGE_DIR:=/app/storage}"
mkdir -p "$STORAGE_DIR"

exec uvicorn app.main:app \
  --host 0.0.0.0 \
  --port "${PORT}" \
  --workers "${WEB_CONCURRENCY}" \
  --proxy-headers \
  --forwarded-allow-ips='*'
