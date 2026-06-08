#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize RealRF-FM runs into paper-table CSV/JSON artifacts.")
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--out-dir", default="runs/paper_tables")
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_dirs = sorted(path for path in runs_dir.iterdir() if path.is_dir()) if runs_dir.exists() else []

    summaries: list[dict[str, Any]] = []
    all_metrics: list[dict[str, Any]] = []
    class_rows: list[dict[str, Any]] = []

    for run_dir in run_dirs:
        summary_path = run_dir / "summary.json"
        metrics_path = run_dir / "metrics.csv"
        report_path = run_dir / "classification_report.json"
        if summary_path.exists():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            summaries.append(_summary_row(run_dir, summary))
        if metrics_path.exists():
            all_metrics.extend(_metrics_rows(run_dir, metrics_path))
        if report_path.exists():
            class_rows.extend(_classification_rows(run_dir, report_path))

    _write_csv(out_dir / "run_summaries.csv", summaries)
    _write_csv(out_dir / "all_metrics.csv", all_metrics)
    _write_csv(out_dir / "classification_by_class.csv", class_rows)
    payload = {
        "runs_dir": str(runs_dir),
        "run_count": len(summaries),
        "metrics_row_count": len(all_metrics),
        "classification_row_count": len(class_rows),
        "outputs": {
            "run_summaries": str(out_dir / "run_summaries.csv"),
            "all_metrics": str(out_dir / "all_metrics.csv"),
            "classification_by_class": str(out_dir / "classification_by_class.csv"),
        },
    }
    (out_dir / "paper_summary.json").write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))


def _summary_row(run_dir: Path, summary: dict[str, Any]) -> dict[str, Any]:
    test = summary.get("test", {}) if isinstance(summary.get("test"), dict) else {}
    return {
        "run_id": run_dir.name,
        "run_dir": str(run_dir),
        "task": summary.get("task", ""),
        "batch_size": summary.get("batch_size", ""),
        "test_loss": test.get("loss", ""),
        "test_accuracy": test.get("accuracy", ""),
        "test_macro_f1": test.get("macro_f1", ""),
    }


def _metrics_rows(run_dir: Path, metrics_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with metrics_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            row = dict(row)
            row["run_id"] = run_dir.name
            rows.append(row)
    return rows


def _classification_rows(run_dir: Path, report_path: Path) -> list[dict[str, Any]]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for label, metrics in sorted(report.get("classes", {}).items()):
        rows.append(
            {
                "run_id": run_dir.name,
                "label": label,
                "precision": metrics.get("precision", ""),
                "recall": metrics.get("recall", ""),
                "f1": metrics.get("f1", ""),
                "support": metrics.get("support", ""),
                "overall_accuracy": report.get("accuracy", ""),
                "macro_f1": report.get("macro_f1", ""),
            }
        )
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
