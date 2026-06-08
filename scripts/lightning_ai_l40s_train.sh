#!/usr/bin/env bash
set -euo pipefail

MANIFEST="${1:-data/manifests/realrf_1pct.csv}"

python scripts/check_lightning_env.py \
  --manifest "$MANIFEST" \
  --expect-gpu L40S \
  --strict-measured-only \
  --require-splits train,val,test

python scripts/summarize_manifest.py --manifest "$MANIFEST" --out-dir runs/paper_tables
python scripts/train.py --config configs/lightning_l40s_1pct.yaml
python scripts/train.py --config configs/lightning_l40s_classification_1pct.yaml
python scripts/summarize_runs.py --runs-dir runs --out-dir runs/paper_tables
