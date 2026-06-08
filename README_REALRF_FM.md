# RealRF-FM

Unified measured-RF foundation-model pipeline for deterministic 1% dataset preparation, validation, pretraining, downstream classification, and local/free metrics export.

For a command-by-command Lightning AI CPU-to-L40S workflow, use `docs/LIGHTNING_AI_RUNBOOK.md`.

## Install

On Lightning AI or a local machine with Python installed:

```bash
pip install -r requirements-realrf.txt
```

Your current Windows `python` command points to the Microsoft Store alias, so local training needs either a real Python install, a project venv, or the Lightning AI environment.

Laptop-safe checks that do not download data or run training:

```bash
python scripts/local_smoke_check.py --out runs/local_smoke_check.json --min-free-disk-gb 5
```

## CPU Dataset Phase

Use this while the Lightning AI Studio is on CPU. Pass an already downloaded measured dataset folder, or one or more direct downloadable URLs when the provider supports direct links.

First discover official provider links without downloading large files:

```bash
python scripts/discover_source_links.py --source caez --out data/manifests/caez_source_links.json
python scripts/discover_source_links.py --source aerpaw --out data/manifests/aerpaw_source_links.json
python scripts/discover_source_links.py --source deeprfsoc --out data/manifests/deeprfsoc_source_links.json
python scripts/discover_source_links.py --source migou_mod --out data/manifests/migou_mod_source_links.json
```

For repository-style sources, add bounded page following to discover dataset landing-page file streams:

```bash
python scripts/discover_source_links.py --source aerpaw --follow-pages --max-follow-pages 20 --out data/manifests/aerpaw_source_links.json
```

Create a no-download transfer plan before pulling large files:

```bash
python scripts/plan_downloads.py \
  --report data/manifests/caez_source_links.json \
  --report data/manifests/aerpaw_source_links.json \
  --out-json data/manifests/download_plan.json \
  --out-csv data/manifests/download_plan.csv \
  --out-script data/manifests/download_measured_sources.sh \
  --max-file-gb 50
```

Then download reviewed measured links:

```bash
bash data/manifests/download_measured_sources.sh
```

The generated script excludes probed files above the size cap and excludes links whose size probe failed unless you explicitly pass `--include-probe-errors`.

For CAEZ, the source catalog includes official direct ETH Zurich archive URLs, so this is also available when you intentionally want to download all catalogued direct archives:

```bash
python scripts/prepare_data.py --source caez --download-known --extract-archives --fraction 0.01 --cpu-only --manifest-out data/manifests/caez_1pct.csv
```

For all sources, you can download selected direct links explicitly:

```bash
python scripts/prepare_data.py \
  --source migou_mod \
  --input-dir /teamspace/studios/this_studio/data/raw/migou_mod \
  --fraction 0.01 \
  --signal-length 1024 \
  --cpu-only \
  --manifest-out data/manifests/realrf_1pct.csv
```

Repeat that command per measured source, writing one manifest per source:

```bash
python scripts/prepare_data.py --source migou_mod --input-dir data/raw/migou_mod --fraction 0.01 --cpu-only --manifest-out data/manifests/migou_mod_1pct.csv
python scripts/prepare_data.py --source deeprfsoc --input-dir data/raw/deeprfsoc --fraction 0.01 --cpu-only --manifest-out data/manifests/deeprfsoc_1pct.csv
python scripts/prepare_data.py --source techrec --input-dir data/raw/techrec --fraction 0.01 --cpu-only --manifest-out data/manifests/techrec_1pct.csv
```

Then merge them into the multi-source manifest used by training:

```bash
python scripts/merge_manifests.py \
  --manifest data/manifests/migou_mod_1pct.csv \
  --manifest data/manifests/deeprfsoc_1pct.csv \
  --manifest data/manifests/techrec_1pct.csv \
  --out data/manifests/realrf_1pct.csv \
  --strict-measured-only
```

Validate before switching to GPU:

```bash
python scripts/validate_data.py \
  --manifest data/manifests/realrf_1pct.csv \
  --strict-measured-only \
  --require-splits train,val,test
```

The validator rejects Git LFS pointer files, missing files, hash mismatches, synthetic/generated records, and disallowed main-experiment sources such as RadioML, HisarMod, RadChar, DeepMIMO, or ray-traced datasets.
If a provider supplies train/test splits but no validation split, `prepare_data.py` carves a deterministic validation subset from sampled training records by default; disable this with `--no-ensure-val-split` only when you intentionally do not need validation.

## L40S Training Phase

After the manifest validates, switch the Lightning AI runtime to an NVIDIA L40S and run:

```bash
python scripts/check_lightning_env.py \
  --manifest data/manifests/realrf_1pct.csv \
  --expect-gpu L40S \
  --strict-measured-only \
  --require-splits train,val,test \
  --min-free-disk-gb 20

python scripts/summarize_manifest.py --manifest data/manifests/realrf_1pct.csv --out-dir runs/paper_tables
python scripts/train.py --config configs/lightning_l40s_1pct.yaml
python scripts/train.py --config configs/lightning_l40s_classification_1pct.yaml
```

The L40S config enables BF16 mixed precision, TF32 matmul, optional Lightning Fabric, optional `torch.compile`, fused AdamW when available, gradient clipping, and automatic batch-size probing toward high VRAM utilization.

The classification config uses `pretrained_checkpoint: auto`, which resolves to the newest pretraining checkpoint under `runs/`.

## Outputs

Each run writes to `runs/<run_id>/`:

- `metrics.jsonl`
- `metrics.csv`
- `summary.json`
- `environment_report.json`
- `gpu_profile.json`
- `manifest_hash.json`
- `manifest_validation.json`
- `source_snapshot.json`
- `config.resolved.yaml`
- `manifest.csv`
- `last_checkpoint.pt`
- `classification_report.json` and `confusion_matrix.csv` for classification runs

Aggregate completed runs into paper-table files with:

```bash
python scripts/summarize_runs.py --runs-dir runs --out-dir runs/paper_tables
```

This writes `run_summaries.csv`, `all_metrics.csv`, `classification_by_class.csv`, and `paper_summary.json`.
Dataset table inputs are generated with:

```bash
python scripts/summarize_manifest.py --manifest data/manifests/realrf_1pct.csv --out-dir runs/paper_tables
```

## Supported Measured Sources

The source catalog is generated at `data/manifests/measured_sources.json` when `prepare_data.py` runs. Current measured-source adapters are:

- `migou_mod`
- `deeprfsoc`
- `caez`
- `aerpaw`
- `techrec`
- `rf_matid`

Supported measured file formats include `.npy`, `.npz`, `.h5`, `.hdf5`, `.mat`, `.csv`, float32 `.bin/.dat`, and SigMF `.sigmf-data` with optional `.sigmf-meta`.
Downloaded `.zip`, `.tar`, `.tar.gz`, `.tgz`, and `.tar.zstd` archives can be unpacked during preparation with `--extract-archives`; `.tar.zstd` extraction requires system `tar` with zstd support, which is normally available on Linux-based Lightning AI images.

Use measured datasets for main paper results. Synthetic or ray-traced datasets should only be added later as explicitly labeled ablations.

The paper protocol and expected tables are documented in `paper/REALRF_FM_EXPERIMENT_PLAN.md`.
An IEEE manuscript scaffold and BibTeX file are available at `paper/realrf_fm_ieee.tex` and `paper/references.bib`; fill the result tables after the Lightning AI L40S runs export metrics.
