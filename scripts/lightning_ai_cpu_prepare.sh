#!/usr/bin/env bash
set -euo pipefail

SOURCE="${1:?Usage: scripts/lightning_ai_cpu_prepare.sh <source> <input_dir> [manifest_out]}"
INPUT_DIR="${2:?Usage: scripts/lightning_ai_cpu_prepare.sh <source> <input_dir> [manifest_out]}"
MANIFEST_OUT="${3:-data/manifests/${SOURCE}_1pct.csv}"

if ! python scripts/discover_source_links.py \
  --source "$SOURCE" \
  --out "data/manifests/${SOURCE}_source_links.json"; then
  echo "WARNING: source-link discovery failed; continuing with local input directory." >&2
fi

python scripts/prepare_data.py \
  --source "$SOURCE" \
  --input-dir "$INPUT_DIR" \
  --fraction 0.01 \
  --signal-length 1024 \
  --cpu-only \
  --manifest-out "$MANIFEST_OUT"

python scripts/validate_data.py \
  --manifest "$MANIFEST_OUT" \
  --strict-measured-only

python scripts/summarize_manifest.py \
  --manifest "$MANIFEST_OUT" \
  --out-dir "runs/paper_tables/${SOURCE}"
