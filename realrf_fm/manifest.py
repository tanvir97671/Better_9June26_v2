from __future__ import annotations

import csv
import hashlib
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Iterable

from .schemas import MANIFEST_FIELDS, SampleRecord
from .sources import is_disallowed_source


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_lfs_pointer(path: str | Path) -> bool:
    p = Path(path)
    if not p.exists() or p.stat().st_size > 1024:
        return False
    try:
        head = p.read_text(encoding="utf-8", errors="ignore")[:128]
    except OSError:
        return False
    return head.startswith("version https://git-lfs.github.com/spec/v1")


def write_manifest(records: Iterable[SampleRecord], path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for record in records:
            writer.writerow(record.to_row())


def read_manifest(path: str | Path) -> list[SampleRecord]:
    with Path(path).open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = [field for field in MANIFEST_FIELDS if field not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"Manifest {path} is missing required fields: {missing}")
        return [SampleRecord.from_row(row) for row in reader]


def deterministic_sample(records: list[SampleRecord], fraction: float, seed: int) -> list[SampleRecord]:
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in the range (0, 1]")
    grouped: dict[tuple[str, str, str], list[SampleRecord]] = defaultdict(list)
    for record in records:
        grouped[(record.source_dataset, record.split, record.label)].append(record)

    selected: list[SampleRecord] = []
    for key, group in sorted(grouped.items()):
        rng = random.Random(f"{seed}:{key}")
        group_copy = list(group)
        rng.shuffle(group_copy)
        keep = max(1, math.ceil(len(group_copy) * fraction))
        selected.extend(group_copy[:keep])
    selected.sort(key=lambda item: item.sample_id)
    return selected


def assign_splits(records: list[SampleRecord], seed: int, train: float = 0.70, val: float = 0.15) -> list[SampleRecord]:
    grouped: dict[str, list[SampleRecord]] = defaultdict(list)
    for record in records:
        grouped[record.label].append(record)

    assigned: list[SampleRecord] = []
    for label, group in sorted(grouped.items()):
        rng = random.Random(f"{seed}:split:{label}")
        group_copy = list(group)
        rng.shuffle(group_copy)
        n = len(group_copy)
        train_end = max(1, int(round(n * train))) if n > 1 else n
        val_end = min(n, train_end + max(1, int(round(n * val)))) if n > 2 else train_end
        for idx, record in enumerate(group_copy):
            if idx < train_end:
                record.split = "train"
            elif idx < val_end:
                record.split = "val"
            else:
                record.split = "test"
            assigned.append(record)
    assigned.sort(key=lambda item: item.sample_id)
    return assigned


def validate_manifest(
    records: list[SampleRecord],
    strict_measured_only: bool = True,
    check_hashes: bool = True,
    required_splits: set[str] | None = None,
) -> tuple[list[str], dict[str, int]]:
    errors: list[str] = []
    counts: dict[str, int] = defaultdict(int)
    hash_cache: dict[Path, str] = {}

    for record in records:
        counts["total"] += 1
        counts[f"split:{record.split}"] += 1
        counts[f"source:{record.source_dataset}"] += 1
        counts[f"label:{record.label}"] += 1
        if strict_measured_only:
            descriptor = f"{record.source_dataset} {record.path} {record.label} {record.metadata}"
            if is_disallowed_source(descriptor):
                errors.append(f"{record.sample_id}: disallowed main-experiment source or path marker in {record.source_dataset!r}")
            if not record.measured or record.synthetic or record.generated:
                errors.append(f"{record.sample_id}: record is not strict measured-only")
        path = Path(record.path)
        if not path.exists():
            errors.append(f"{record.sample_id}: missing file {path}")
            continue
        if is_lfs_pointer(path):
            errors.append(f"{record.sample_id}: file is a Git LFS pointer, not downloaded data: {path}")
        if check_hashes and record.sha256:
            resolved = path.resolve()
            if resolved not in hash_cache:
                hash_cache[resolved] = sha256_file(path)
            actual = hash_cache[resolved]
            if actual != record.sha256:
                errors.append(f"{record.sample_id}: sha256 mismatch for {path}")
    if required_splits:
        present = {record.split for record in records}
        missing = sorted(required_splits - present)
        if missing:
            errors.append(f"manifest is missing required split(s): {', '.join(missing)}")
    return errors, dict(counts)


def ensure_validation_split(records: list[SampleRecord], seed: int, val_fraction: float = 0.15) -> list[SampleRecord]:
    present = {record.split for record in records if record.split}
    if "val" in present or "train" not in present:
        return records
    grouped: dict[str, list[SampleRecord]] = defaultdict(list)
    for record in records:
        if record.split == "train":
            grouped[record.label].append(record)
    for label, group in sorted(grouped.items()):
        if len(group) < 2:
            continue
        rng = random.Random(f"{seed}:ensure-val:{label}")
        group_copy = list(group)
        rng.shuffle(group_copy)
        n_val = max(1, int(round(len(group_copy) * val_fraction)))
        n_val = min(n_val, len(group_copy) - 1)
        for record in group_copy[:n_val]:
            record.split = "val"
            record.metadata = dict(record.metadata)
            record.metadata["split_policy"] = "validation_carved_from_train_after_1pct_sampling"
    records.sort(key=lambda item: item.sample_id)
    return records


def merge_records(manifests: list[str | Path]) -> list[SampleRecord]:
    merged: list[SampleRecord] = []
    seen: set[str] = set()
    for manifest in manifests:
        for record in read_manifest(manifest):
            if record.sample_id in seen:
                raise ValueError(f"Duplicate sample_id while merging manifests: {record.sample_id}")
            seen.add(record.sample_id)
            merged.append(record)
    merged.sort(key=lambda item: (item.source_dataset, item.split, item.label, item.sample_id))
    return merged
