#!/bin/sh
set -eu

if [ ! -f "${VECTOR_DB_PATH:-/app/backend/vector_store/finbase.sqlite3}" ]; then
  python -m app.ingestion
fi

exec uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-8000}"
