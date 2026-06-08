# Lightning AI Runbook

This runbook keeps the CPU download/indexing phase separate from the NVIDIA L40S training phase.

## 1. Install Dependencies

```bash
pip install -r requirements-realrf.txt
```

Before installing GPU dependencies on a laptop, run the dependency-light smoke check:

```bash
python scripts/local_smoke_check.py --out runs/local_smoke_check.json --min-free-disk-gb 5
```

## 2. CPU Runtime: Discover Sources

```bash
python scripts/discover_source_links.py --source caez --out data/manifests/caez_source_links.json
python scripts/discover_source_links.py --source aerpaw --follow-pages --max-follow-pages 20 --out data/manifests/aerpaw_source_links.json
python scripts/discover_source_links.py --source deeprfsoc --out data/manifests/deeprfsoc_source_links.json
python scripts/discover_source_links.py --source migou_mod --out data/manifests/migou_mod_source_links.json
```

Review each `*_source_links.json` and download only measured RF files. Do not download ray-tracing, simulation, synthetic, generated, RadioML, HisarMod, RadChar, or DeepMIMO files for main experiments.

## 2.5 CPU Runtime: Plan And Download Reviewed Files

Create a no-download plan with filenames and provider-reported sizes:

```bash
python scripts/plan_downloads.py \
  --report data/manifests/caez_source_links.json \
  --report data/manifests/aerpaw_source_links.json \
  --out-json data/manifests/download_plan.json \
  --out-csv data/manifests/download_plan.csv \
  --out-script data/manifests/download_measured_sources.sh \
  --max-file-gb 50
```

The generated shell script excludes probed files above `--max-file-gb` and excludes links whose size probe failed unless `--include-probe-errors` is passed. This protects small workspaces from accidentally downloading hundreds of GB.

After reviewing `data/manifests/download_plan.csv`, run the generated downloader or download one report at a time:

```bash
bash data/manifests/download_measured_sources.sh
python scripts/download_from_report.py --report data/manifests/aerpaw_source_links.json --download-root data/realrf_fm/raw
```

## 3. CPU Runtime: Build Per-Source Manifests

```bash
python scripts/prepare_data.py --source caez --input-dir data/realrf_fm/raw/caez --extract-archives --fraction 0.01 --cpu-only --manifest-out data/manifests/caez_1pct.csv
python scripts/prepare_data.py --source aerpaw --input-dir data/realrf_fm/raw/aerpaw --extract-archives --fraction 0.01 --cpu-only --manifest-out data/manifests/aerpaw_1pct.csv
python scripts/prepare_data.py --source deeprfsoc --input-dir data/realrf_fm/raw/deeprfsoc --extract-archives --fraction 0.01 --cpu-only --manifest-out data/manifests/deeprfsoc_1pct.csv
python scripts/prepare_data.py --source migou_mod --input-dir data/realrf_fm/raw/migou_mod --extract-archives --fraction 0.01 --cpu-only --manifest-out data/manifests/migou_mod_1pct.csv
```

## 4. CPU Runtime: Merge And Validate

```bash
python scripts/merge_manifests.py \
  --manifest data/manifests/caez_1pct.csv \
  --manifest data/manifests/aerpaw_1pct.csv \
  --manifest data/manifests/deeprfsoc_1pct.csv \
  --manifest data/manifests/migou_mod_1pct.csv \
  --out data/manifests/realrf_1pct.csv \
  --strict-measured-only

python scripts/validate_data.py --manifest data/manifests/realrf_1pct.csv --strict-measured-only --require-splits train,val,test
python scripts/summarize_manifest.py --manifest data/manifests/realrf_1pct.csv --out-dir runs/paper_tables
```

## 5. Switch To L40S Runtime

```bash
python scripts/check_lightning_env.py \
  --manifest data/manifests/realrf_1pct.csv \
  --expect-gpu L40S \
  --strict-measured-only \
  --require-splits train,val,test \
  --min-free-disk-gb 20
```

## 6. L40S Runtime: Train And Export

```bash
python scripts/train.py --config configs/lightning_l40s_1pct.yaml
python scripts/train.py --config configs/lightning_l40s_classification_1pct.yaml
python scripts/summarize_runs.py --runs-dir runs --out-dir runs/paper_tables
```

## 7. Expected Outputs

- `runs/<run_id>/metrics.jsonl`
- `runs/<run_id>/metrics.csv`
- `runs/<run_id>/summary.json`
- `runs/<run_id>/classification_report.json`
- `runs/<run_id>/confusion_matrix.csv`
- `runs/<run_id>/environment_report.json`
- `runs/<run_id>/gpu_profile.json`
- `runs/<run_id>/manifest_hash.json`
- `runs/<run_id>/source_snapshot.json`
- `runs/paper_tables/*.csv`

Fill `paper/realrf_fm_ieee.tex` from `runs/paper_tables` after the runs complete.
