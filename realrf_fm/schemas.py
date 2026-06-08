from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any


MANIFEST_FIELDS = [
    "sample_id",
    "source_dataset",
    "source_url",
    "license",
    "split",
    "task",
    "label",
    "path",
    "format",
    "array_key",
    "label_key",
    "offset",
    "length",
    "sha256",
    "measured",
    "synthetic",
    "generated",
    "metadata_json",
]


@dataclass
class SampleRecord:
    sample_id: str
    source_dataset: str
    source_url: str
    license: str
    split: str
    task: str
    label: str
    path: str
    format: str
    array_key: str = ""
    label_key: str = ""
    offset: int = 0
    length: int = 0
    sha256: str = ""
    measured: bool = True
    synthetic: bool = False
    generated: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_row(self) -> dict[str, str]:
        return {
            "sample_id": self.sample_id,
            "source_dataset": self.source_dataset,
            "source_url": self.source_url,
            "license": self.license,
            "split": self.split,
            "task": self.task,
            "label": self.label,
            "path": self.path,
            "format": self.format,
            "array_key": self.array_key,
            "label_key": self.label_key,
            "offset": str(self.offset),
            "length": str(self.length),
            "sha256": self.sha256,
            "measured": str(bool(self.measured)).lower(),
            "synthetic": str(bool(self.synthetic)).lower(),
            "generated": str(bool(self.generated)).lower(),
            "metadata_json": json.dumps(self.metadata, sort_keys=True),
        }

    @classmethod
    def from_row(cls, row: dict[str, str]) -> "SampleRecord":
        metadata_raw = row.get("metadata_json") or "{}"
        try:
            metadata = json.loads(metadata_raw)
        except json.JSONDecodeError:
            metadata = {"raw_metadata_json": metadata_raw}
        return cls(
            sample_id=row["sample_id"],
            source_dataset=row["source_dataset"],
            source_url=row.get("source_url", ""),
            license=row.get("license", ""),
            split=row.get("split", "train"),
            task=row.get("task", "pretrain"),
            label=row.get("label", ""),
            path=row["path"],
            format=row.get("format", ""),
            array_key=row.get("array_key", ""),
            label_key=row.get("label_key", ""),
            offset=int(row.get("offset") or 0),
            length=int(row.get("length") or 0),
            sha256=row.get("sha256", ""),
            measured=_to_bool(row.get("measured", "true")),
            synthetic=_to_bool(row.get("synthetic", "false")),
            generated=_to_bool(row.get("generated", "false")),
            metadata=metadata,
        )


def _to_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    return value.strip().lower() in {"1", "true", "yes", "y"}

