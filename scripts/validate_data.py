#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from realrf_fm.manifest import read_manifest, validate_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate RealRF-FM measured-data manifests.")
    parser.add_argument("--manifest", default="data/manifests/realrf_1pct.csv")
    parser.add_argument("--strict-measured-only", action="store_true")
    parser.add_argument("--skip-hash-check", action="store_true")
    parser.add_argument("--require-splits", default="", help="Comma-separated required splits, e.g. train,val,test.")
    parser.add_argument("--summary-out", default=None)
    args = parser.parse_args()

    records = read_manifest(args.manifest)
    required_splits = {item.strip() for item in args.require_splits.split(",") if item.strip()} or None
    errors, counts = validate_manifest(
        records,
        strict_measured_only=args.strict_measured_only,
        check_hashes=not args.skip_hash_check,
        required_splits=required_splits,
    )
    summary = {"manifest": args.manifest, "valid": not errors, "errors": errors, "counts": counts}
    if args.summary_out:
        output = Path(args.summary_out)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
