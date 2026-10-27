#!/usr/bin/env bash
# Run the FastAPI backend in development mode.
# Make sure you have activated the correct Python environment first.
set -e

cd "$(dirname "$0")"
uvicorn main:app --reload --host 0.0.0.0 --port 8000
