#!/usr/bin/env bash
set -euo pipefail

python scripts/download_from_report.py --report 'data/manifests/caez_source_links.json' --download-root 'data/realrf_fm/raw' --indices '3'
python scripts/download_from_report.py --report 'data/manifests/migou_mod_source_links.json' --download-root 'data/realrf_fm/raw' --indices '0'
