#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from realrf_fm.adapters import build_records_from_files, discover_files, download_urls, write_source_catalog
from realrf_fm.archives import discover_archives, extract_archives
from realrf_fm.fetchers import built_in_download_urls
from realrf_fm.manifest import assign_splits, deterministic_sample, ensure_validation_split, write_manifest
from realrf_fm.sources import MEASURED_SOURCES


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare deterministic measured-RF 1% manifests for RealRF-FM.")
    parser.add_argument("--source", required=True, choices=sorted(MEASURED_SOURCES), help="Measured dataset source name.")
    parser.add_argument("--input-dir", help="Directory or file containing already downloaded measured data.")
    parser.add_argument("--download-url", action="append", default=[], help="Direct downloadable URL. Can be repeated.")
    parser.add_argument("--download-known", action="store_true", help="Download direct catalogue URLs for this source when available.")
    parser.add_argument("--extract-archives", action="store_true", help="Extract downloaded or local archives before scanning for measured RF files.")
    parser.add_argument("--output-root", default="data/realrf_fm", help="Root directory for downloaded/raw data.")
    parser.add_argument("--manifest-out", default="data/manifests/realrf_1pct.csv")
    parser.add_argument("--fraction", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--signal-length", type=int, default=1024)
    parser.add_argument("--task", default=None, help="Override task label in the manifest.")
    parser.add_argument("--ensure-val-split", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--cpu-only", action="store_true", help="Documented flag: this command never requires GPU.")
    parser.add_argument("--catalog-out", default="data/manifests/measured_sources.json")
    args = parser.parse_args()

    write_source_catalog(args.catalog_out)
    raw_dir = Path(args.output_root) / "raw" / args.source
    downloaded_paths: list[Path] = []
    if args.download_known:
        known_urls = built_in_download_urls(args.source)
        if not known_urls:
            raise SystemExit(f"No direct catalogue download URLs are known for {args.source}. Use scripts/discover_source_links.py or --download-url.")
        downloaded_paths.extend(download_urls(known_urls, raw_dir))
    if args.download_url:
        downloaded_paths.extend(download_urls(args.download_url, raw_dir))

    scan_root = Path(args.input_dir) if args.input_dir else raw_dir
    if args.extract_archives:
        archives = downloaded_paths or discover_archives(scan_root)
        if archives:
            extract_archives(archives, scan_root / "extracted")
    files = discover_files(scan_root)
    if not files:
        raise SystemExit(
            f"No measured RF files found under {scan_root}. "
            "Download the dataset manually or pass direct --download-url values, then rerun."
        )

    records = build_records_from_files(files, args.source, args.signal_length, args.task)
    sampled = deterministic_sample(records, args.fraction, args.seed)
    if all(not record.split for record in sampled):
        sampled = assign_splits(sampled, args.seed)
    if args.ensure_val_split:
        sampled = ensure_validation_split(sampled, args.seed)
    write_manifest(sampled, args.manifest_out)
    print(f"Wrote {len(sampled)} sampled measured records to {args.manifest_out}")


if __name__ == "__main__":
    main()
