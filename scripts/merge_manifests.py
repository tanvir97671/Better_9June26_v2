#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from realrf_fm.manifest import merge_records, validate_manifest, write_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge per-source RealRF-FM manifests into one multi-source manifest.")
    parser.add_argument("--manifest", action="append", required=True, help="Input manifest. Repeat for each source.")
    parser.add_argument("--out", default="data/manifests/realrf_1pct.csv")
    parser.add_argument("--strict-measured-only", action="store_true")
    parser.add_argument("--require-splits", default="train,val,test")
    parser.add_argument("--skip-hash-check", action="store_true")
    args = parser.parse_args()

    records = merge_records(args.manifest)
    required_splits = {item.strip() for item in args.require_splits.split(",") if item.strip()} or None
    errors, counts = validate_manifest(
        records,
        strict_measured_only=args.strict_measured_only,
        check_hashes=not args.skip_hash_check,
        required_splits=required_splits,
    )
    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
    write_manifest(records, args.out)
    print(f"Wrote {len(records)} merged records to {args.out}")
    for key in sorted(counts):
        print(f"{key}: {counts[key]}")


if __name__ == "__main__":
    main()
