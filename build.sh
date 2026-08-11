#!/usr/bin/env bash
set -euo pipefail

echo "Installing dependencies..."
pip install -r resume_screening_api/requirements-prod.txt

echo "Training resume classifier..."
cd resume_screening_api
python -m models.train_model

echo "Build complete."
