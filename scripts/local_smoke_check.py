#!/usr/bin/env python
from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from realrf_fm.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run laptop-safe RealRF-FM checks without dataset download or training.")
    parser.add_argument("--out", default="runs/local_smoke_check.json")
    parser.add_argument("--min-free-disk-gb", type=float, default=5.0)
    args = parser.parse_args()

    errors: list[str] = []
    report = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "disk": _disk_report(Path.cwd(), args.min_free_disk_gb),
        "dependencies": _dependency_report(),
        "configs": _config_report(errors),
        "source_reports": _source_report_summary(),
        "note": "This check does not download datasets, create synthetic data, import torch training modules, or run GPU work.",
    }
    errors.extend(report["disk"].pop("errors", []))
    report["valid"] = not errors
    report["errors"] = errors
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    if errors:
        raise SystemExit(1)


def _disk_report(path: Path, min_free_gb: float) -> dict:
    usage = shutil.disk_usage(path)
    free_gb = usage.free / (1024 ** 3)
    errors = []
    if free_gb < min_free_gb:
        errors.append(f"free disk {free_gb:.2f} GB is below required {min_free_gb:.2f} GB")
    return {
        "path": str(path),
        "total_gb": usage.total / (1024 ** 3),
        "free_gb": free_gb,
        "min_free_gb": min_free_gb,
        "errors": errors,
    }


def _dependency_report() -> dict:
    packages = ["numpy", "yaml", "h5py", "scipy", "torch", "lightning", "tensorboard"]
    return {package: importlib.util.find_spec(package) is not None for package in packages}


def _config_report(errors: list[str]) -> dict:
    paths = [
        "configs/local_smoke.yaml",
        "configs/lightning_l40s_1pct.yaml",
        "configs/lightning_l40s_classification_1pct.yaml",
    ]
    result = {}
    for path in paths:
        try:
            cfg = load_config(path)
            result[path] = {
                "task": cfg["training"]["task"],
                "batch_size": cfg["training"]["batch_size"],
                "precision": cfg["training"]["precision"],
                "require_splits": cfg["data"].get("require_splits", []),
            }
        except Exception as exc:
            errors.append(f"config failed: {path}: {exc}")
            result[path] = {"error": str(exc)}
    return result


def _source_report_summary() -> dict:
    summaries = {}
    for path in sorted(Path("data/manifests").glob("*_source_links.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            summaries[str(path)] = {"error": str(exc)}
            continue
        summaries[str(path)] = {
            "source": payload.get("source", ""),
            "downloadable_count": payload.get("downloadable_count", 0),
            "page_error_count": len(payload.get("page_errors", {})),
            "excluded_count": sum(1 for item in payload.get("links", []) if item.get("kind") == "excluded_page"),
        }
    return summaries


if __name__ == "__main__":
    main()
