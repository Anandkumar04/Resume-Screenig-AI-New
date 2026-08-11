#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [ ! -f "models/resume_classifier.pkl" ]; then
  echo "Model artifact missing. Training classifier before startup..."
  python -m models.train_model
fi

exec gunicorn wsgi:app --bind "0.0.0.0:${PORT:-5000}" --workers 1 --timeout 180
