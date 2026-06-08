# RealRF-FM Experiment Plan

## Paper Claim

RealRF-FM studies data-efficient foundation modeling for measured RF communication signals. The main experiment uses deterministic 1% subsets of public measured datasets and excludes synthetic, ray-traced, and generated datasets from primary results.
SpectrumFM, ContraWiMAE, TS-DDAE, and LWM-Spectro motivate the architecture and objectives; LWM-Spectro is cited as architectural context only because its released description includes generated/ray-tracing-derived training data, which is outside the main RealRF-FM measured-only protocol.

## Main Datasets

- MIGOU-MOD for over-the-air modulation recognition.
- DeepRFSoC for RFSoC-transmitted and recorded modulation recognition.
- CAEZ 5G/Wi-Fi for measured CSI/device/channel transfer tasks.
- AERPAW I/Q datasets for measured UAV/RF environment or channel tasks.
- TechRec-compatible measured captures when available locally.
- RF-MatID only as an optional measured transfer/OOD task.

## Protocol

1. Run source discovery on the Lightning AI CPU runtime, using bounded dataset-page following for repository-style sources.
2. Download official measured files only, using provider pages or direct report links.
3. Build one 1% manifest per source with `scripts/prepare_data.py`.
4. Merge per-source manifests into `data/manifests/realrf_1pct.csv`.
5. Validate strict measured-only policy and required splits.
6. Switch the Lightning AI runtime to an NVIDIA L40S.
7. Run pretraining with `configs/lightning_l40s_1pct.yaml`.
8. Run downstream classification with `configs/lightning_l40s_classification_1pct.yaml`.
9. Aggregate dataset tables with `scripts/summarize_manifest.py`.
10. Aggregate local metrics with `scripts/summarize_runs.py`.
11. Fill `paper/realrf_fm_ieee.tex` from exported CSV/JSON tables.

## Tables

- Dataset table: source, task, original split policy, selected 1% train/val/test counts, labels, license.
- Pretraining table: masked-IQ loss, masked-spectrogram loss, contrastive loss, batch size, precision, peak VRAM.
- Downstream table: accuracy, macro-F1, per-class F1, confusion matrix path.
- Reproducibility table: config hash, manifest path, run directory, torch/CUDA versions, GPU model.

## Commands

```bash
python scripts/discover_source_links.py --source caez --out data/manifests/caez_source_links.json
python scripts/discover_source_links.py --source aerpaw --follow-pages --max-follow-pages 20 --out data/manifests/aerpaw_source_links.json
python scripts/plan_downloads.py --report data/manifests/caez_source_links.json --report data/manifests/aerpaw_source_links.json --out-json data/manifests/download_plan.json --out-csv data/manifests/download_plan.csv --max-file-gb 50
python scripts/prepare_data.py --source caez --input-dir data/realrf_fm/raw/caez --extract-archives --fraction 0.01 --cpu-only --manifest-out data/manifests/caez_1pct.csv
python scripts/prepare_data.py --source aerpaw --input-dir data/realrf_fm/raw/aerpaw --fraction 0.01 --cpu-only --manifest-out data/manifests/aerpaw_1pct.csv
python scripts/merge_manifests.py --manifest data/manifests/caez_1pct.csv --manifest data/manifests/aerpaw_1pct.csv --out data/manifests/realrf_1pct.csv --strict-measured-only
python scripts/validate_data.py --manifest data/manifests/realrf_1pct.csv --strict-measured-only --require-splits train,val,test
python scripts/check_lightning_env.py --manifest data/manifests/realrf_1pct.csv --expect-gpu L40S --strict-measured-only
python scripts/summarize_manifest.py --manifest data/manifests/realrf_1pct.csv --out-dir runs/paper_tables
python scripts/train.py --config configs/lightning_l40s_1pct.yaml
python scripts/train.py --config configs/lightning_l40s_classification_1pct.yaml
python scripts/summarize_runs.py --runs-dir runs --out-dir runs/paper_tables
```

## Non-Main Ablations

RadioML, HisarMod, RadChar, DeepMIMO, ray-traced data, and generated data are not allowed in main results. They may only be introduced later as explicitly labeled ablations.
