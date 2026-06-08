from __future__ import annotations

import csv
import json
import os
import platform
import time
from collections import defaultdict
from pathlib import Path
from typing import Any


class MetricsWriter:
    def __init__(self, run_dir: str | Path, tensorboard: bool = True, wandb_mode: str | bool = "auto"):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.run_dir / "metrics.jsonl"
        self.csv_path = self.run_dir / "metrics.csv"
        self._rows: list[dict[str, Any]] = []
        self._tb = None
        self._wandb = None
        if tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter

                self._tb = SummaryWriter(str(self.run_dir / "tensorboard"))
            except Exception as exc:
                (self.run_dir / "tensorboard_error.txt").write_text(str(exc), encoding="utf-8")
        if _wandb_enabled(wandb_mode):
            try:
                import wandb

                self._wandb = wandb
                wandb.init(project=os.environ.get("WANDB_PROJECT", "realrf-fm"), dir=str(self.run_dir), reinit=True)
            except Exception as exc:
                (self.run_dir / "wandb_error.txt").write_text(str(exc), encoding="utf-8")

    def log(self, row: dict[str, Any]) -> None:
        row = dict(row)
        row.setdefault("time", time.time())
        self._rows.append(row)
        with self.jsonl_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
        self._write_csv()
        self._write_tensorboard(row)
        if self._wandb:
            self._wandb.log(row, step=int(row.get("step") or max(0, len(self._rows) - 1)))

    def summary(self, payload: dict[str, Any]) -> None:
        (self.run_dir / "summary.json").write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        if self._tb:
            self._tb.add_text("summary", json.dumps(payload, indent=2, sort_keys=True))
        if self._wandb:
            self._wandb.summary.update(payload)

    def close(self) -> None:
        if self._tb:
            self._tb.flush()
            self._tb.close()
        if self._wandb:
            self._wandb.finish()

    def _write_csv(self) -> None:
        if not self._rows:
            return
        fields: list[str] = sorted({key for row in self._rows for key in row})
        with self.csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(self._rows)

    def _write_tensorboard(self, row: dict[str, Any]) -> None:
        if not self._tb:
            return
        step = int(row.get("step") or max(0, len(self._rows) - 1))
        split = str(row.get("split") or "events")
        for key, value in row.items():
            if key in {"step", "time"} or isinstance(value, bool):
                continue
            if isinstance(value, (int, float)):
                self._tb.add_scalar(f"{split}/{key}", value, step)
        if "event" in row:
            self._tb.add_text("events", json.dumps(row, sort_keys=True), step)


def _wandb_enabled(mode: str | bool) -> bool:
    if not os.environ.get("WANDB_API_KEY"):
        return False
    if isinstance(mode, bool):
        return mode
    return str(mode).strip().lower() not in {"0", "false", "no", "off", "disabled"}


def make_run_dir(base_dir: str | Path, run_name: str) -> Path:
    safe_name = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in run_name)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    return Path(base_dir) / f"{safe_name}_{timestamp}"


def environment_report() -> dict[str, Any]:
    report = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cwd": os.getcwd(),
    }
    try:
        import torch

        report.update(
            {
                "torch": torch.__version__,
                "cuda_available": torch.cuda.is_available(),
                "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            }
        )
    except Exception as exc:
        report["torch_error"] = str(exc)
    return report


def classification_outputs(y_true: list[int], y_pred: list[int], classes: list[str]) -> tuple[dict[str, Any], list[list[int]]]:
    n = len(classes)
    confusion = [[0 for _ in range(n)] for _ in range(n)]
    for truth, pred in zip(y_true, y_pred):
        confusion[truth][pred] += 1
    report: dict[str, Any] = {"accuracy": 0.0, "classes": {}}
    total = sum(sum(row) for row in confusion)
    correct = sum(confusion[i][i] for i in range(n))
    report["accuracy"] = correct / total if total else 0.0
    macro_f1 = 0.0
    for idx, name in enumerate(classes):
        tp = confusion[idx][idx]
        fp = sum(confusion[row][idx] for row in range(n) if row != idx)
        fn = sum(confusion[idx][col] for col in range(n) if col != idx)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        support = sum(confusion[idx])
        macro_f1 += f1
        report["classes"][name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
    report["macro_f1"] = macro_f1 / n if n else 0.0
    return report, confusion


def write_classification_files(run_dir: str | Path, report: dict[str, Any], confusion: list[list[int]], classes: list[str]) -> None:
    output = Path(run_dir)
    (output / "classification_report.json").write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    with (output / "confusion_matrix.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["label"] + classes)
        for label, row in zip(classes, confusion):
            writer.writerow([label] + row)
