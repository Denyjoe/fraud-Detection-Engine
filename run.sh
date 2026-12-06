#!/usr/bin/env bash
# Starts the pamostore Fraud Detection Engine (macOS / Linux).
#
# Usage:
#   bash run.sh                 # http://127.0.0.1:8000
#   PORT=8080 bash run.sh       # custom port
#   MODERATION_API_KEY=... HOST=0.0.0.0 bash run.sh
#                               # reachable from other machines: refuses to start
#                               # without MODERATION_API_KEY
set -euo pipefail
cd "$(dirname "$0")"

VENV_PY=".venv/bin/python"
PORT="${PORT:-8000}"
HOST="${HOST:-127.0.0.1}"

if [[ ! -x "$VENV_PY" ]]; then
  echo "ERROR: Virtual environment not found. Run setup first:  bash setup.sh" >&2
  exit 1
fi

if [[ "$HOST" != "127.0.0.1" && "$HOST" != "localhost" ]]; then
  # Reachable from other machines: the API key is required, not optional.
  export MODERATION_REQUIRE_API_KEY=1
  if [[ -z "${MODERATION_API_KEY:-}" ]]; then
    echo "ERROR: HOST=$HOST exposes the API. Set MODERATION_API_KEY (openssl rand -hex 32) first." >&2
    exit 1
  fi
fi

if [[ ! -f "models/fraud_model.joblib" ]]; then
  echo "No trained model found - training one now (takes a few seconds)..."
  "$VENV_PY" generate_synthetic_data.py
fi

# Load every model before the first request, so the first seller to save a
# listing does not wait ~10 s for them (MODERATION_WARMUP=0 to start faster).
export MODERATION_WARMUP="${MODERATION_WARMUP:-1}"

echo "Starting server on http://$HOST:$PORT  (press Ctrl+C to stop)"
echo "Loading the models first (about 30 s); it answers once 'Application startup complete' shows."
exec "$VENV_PY" -m uvicorn main:app --host "$HOST" --port "$PORT"
