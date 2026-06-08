#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from realrf_fm.manifest import read_manifest, validate_manifest
from realrf_fm.reproducibility import source_snapshot


def main() -> None:
    parser = argparse.ArgumentParser(description="Check Lightning AI CPU/GPU environment before RealRF-FM training.")
    parser.add_argument("--manifest", default="data/manifests/realrf_1pct.csv")
    parser.add_argument("--expect-gpu", default="", help="Substring expected in GPU name, e.g. L40S.")
    parser.add_argument("--strict-measured-only", action="store_true")
    parser.add_argument("--require-splits", default="train,val,test")
    parser.add_argument("--min-free-disk-gb", type=float, default=5.0)
    parser.add_argument("--out", default="runs/environment_preflight.json")
    args = parser.parse_args()

    errors: list[str] = []
    required_splits = {item.strip() for item in args.require_splits.split(",") if item.strip()} or None
    records = read_manifest(args.manifest)
    manifest_errors, counts = validate_manifest(
        records,
        strict_measured_only=args.strict_measured_only,
        check_hashes=True,
        required_splits=required_splits,
    )
    errors.extend(manifest_errors)

    torch_report = _torch_report(args.expect_gpu)
    errors.extend(torch_report.pop("errors", []))
    disk_report = _disk_report(Path.cwd(), args.min_free_disk_gb)
    errors.extend(disk_report.pop("errors", []))
    report = {
        "valid": not errors,
        "errors": errors,
        "manifest": args.manifest,
        "counts": counts,
        "torch": torch_report,
        "disk": disk_report,
        "source_snapshot": source_snapshot(),
    }
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    if errors:
        raise SystemExit(1)


def _torch_report(expect_gpu: str) -> dict:
    errors: list[str] = []
    try:
        import torch
    except Exception as exc:
        return {"available": False, "errors": [f"torch import failed: {exc}"]}

    report = {
        "available": True,
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "bf16_supported": bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported()),
    }
    if torch.cuda.is_available():
        device = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(device)
        report.update(
            {
                "device_index": device,
                "device_name": props.name,
                "total_vram_gb": props.total_memory / (1024 ** 3),
            }
        )
        if expect_gpu and expect_gpu.lower() not in props.name.lower():
            errors.append(f"expected GPU containing {expect_gpu!r}, found {props.name!r}")
    elif expect_gpu:
        errors.append("CUDA is not available but a GPU was expected")
    report["errors"] = errors
    return report


def _disk_report(path: Path, min_free_gb: float) -> dict:
    usage = shutil.disk_usage(path)
    free_gb = usage.free / (1024 ** 3)
    errors: list[str] = []
    if free_gb < min_free_gb:
        errors.append(f"free disk {free_gb:.2f} GB is below required {min_free_gb:.2f} GB")
    return {
        "path": str(path),
        "total_gb": usage.total / (1024 ** 3),
        "used_gb": usage.used / (1024 ** 3),
        "free_gb": free_gb,
        "min_free_gb": min_free_gb,
        "errors": errors,
    }


if __name__ == "__main__":
    main()
