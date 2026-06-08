#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from realrf_fm.manifest import read_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize a RealRF-FM manifest for paper dataset tables.")
    parser.add_argument("--manifest", default="data/manifests/realrf_1pct.csv")
    parser.add_argument("--out-dir", default="runs/paper_tables")
    args = parser.parse_args()

    records = read_manifest(args.manifest)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    source_rows = _source_rows(records)
    label_rows = _label_rows(records)
    _write_csv(out_dir / "dataset_by_source.csv", source_rows)
    _write_csv(out_dir / "dataset_by_label.csv", label_rows)
    summary = {
        "manifest": args.manifest,
        "total_records": len(records),
        "source_count": len({record.source_dataset for record in records}),
        "label_count": len({record.label for record in records}),
        "outputs": {
            "dataset_by_source": str(out_dir / "dataset_by_source.csv"),
            "dataset_by_label": str(out_dir / "dataset_by_label.csv"),
        },
    }
    (out_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))


def _source_rows(records):
    grouped = defaultdict(list)
    for record in records:
        grouped[record.source_dataset].append(record)
    rows = []
    for source, group in sorted(grouped.items()):
        splits = defaultdict(int)
        labels = set()
        files = set()
        for record in group:
            splits[record.split] += 1
            labels.add(record.label)
            files.add(record.path)
        first = group[0]
        rows.append(
            {
                "source_dataset": source,
                "task": first.task,
                "source_url": first.source_url,
                "license": first.license,
                "records": len(group),
                "files": len(files),
                "labels": len(labels),
                "train": splits["train"],
                "val": splits["val"],
                "test": splits["test"],
                "other_split": sum(count for split, count in splits.items() if split not in {"train", "val", "test"}),
            }
        )
    return rows


def _label_rows(records):
    grouped = defaultdict(int)
    for record in records:
        grouped[(record.source_dataset, record.split, record.label)] += 1
    return [
        {"source_dataset": source, "split": split, "label": label, "records": count}
        for (source, split, label), count in sorted(grouped.items())
    ]


def _write_csv(path: Path, rows: list[dict]) -> None:
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
