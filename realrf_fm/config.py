from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping


DEFAULT_CONFIG: dict[str, Any] = {
    "seed": 2026,
    "run_name": "realrf_fm",
    "data": {
        "manifest_path": "data/manifests/realrf_1pct.csv",
        "signal_length": 1024,
        "num_workers": 0,
        "pin_memory": True,
        "strict_measured_only": True,
        "require_splits": ["train", "val", "test"],
    },
    "model": {
        "embed_dim": 256,
        "raw_patch_size": 16,
        "depth": 6,
        "num_heads": 8,
        "dropout": 0.1,
        "mask_ratio": 0.35,
        "spec_n_fft": 128,
        "spec_hop_length": 32,
        "spec_patch": [8, 4],
        "projection_dim": 128,
    },
    "training": {
        "task": "pretrain",
        "batch_size": 8,
        "epochs": 1,
        "max_steps": None,
        "lr": 3.0e-4,
        "weight_decay": 0.01,
        "gradient_clip_val": 1.0,
        "precision": "32-true",
        "fabric": "auto",
        "compile": False,
        "auto_batch_size": False,
        "target_vram_utilization": 0.88,
        "max_batch_size": 4096,
        "min_contrastive_batch_size": 2,
        "log_every_n_steps": 10,
        "save_every_n_epochs": 1,
        "accumulate_grad_batches": 1,
        "pretrained_checkpoint": None,
        "freeze_backbone": False,
    },
    "metrics": {
        "output_dir": "runs",
        "tensorboard": True,
        "wandb": "auto",
    },
}


def _load_yaml_or_json(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        return json.loads(text)
    try:
        import yaml
    except ImportError:
        return _minimal_yaml_load(text)
    loaded = yaml.safe_load(text)
    return loaded or {}


def _minimal_yaml_load(text: str) -> dict[str, Any]:
    """Small YAML subset parser for dependency-free config validation.

    This supports the mapping/scalar/list subset used by the bundled configs.
    Full YAML files should still use PyYAML in the real training environment.
    """
    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()
        if ":" not in stripped:
            raise ValueError(f"Unsupported YAML line: {raw_line}")
        key, value = stripped.split(":", 1)
        key = key.strip()
        value = value.strip()
        while stack and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if value == "":
            child: dict[str, Any] = {}
            parent[key] = child
            stack.append((indent, child))
        else:
            parent[key] = _parse_scalar(value)
    return root


def _parse_scalar(value: str) -> Any:
    if value in {"null", "Null", "NULL", "~"}:
        return None
    if value.lower() == "true":
        return True
    if value.lower() == "false":
        return False
    if value.startswith("[") and value.endswith("]"):
        body = value[1:-1].strip()
        if not body:
            return []
        return [_parse_scalar(part.strip()) for part in body.split(",")]
    if (value.startswith('"') and value.endswith('"')) or (value.startswith("'") and value.endswith("'")):
        return value[1:-1]
    try:
        if any(ch in value for ch in ".eE"):
            return float(value)
        return int(value)
    except ValueError:
        return value


def deep_update(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(result.get(key), dict):
            result[key] = deep_update(result[key], value)
        else:
            result[key] = value
    return result


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    return deep_update(DEFAULT_CONFIG, _load_yaml_or_json(config_path))


def save_config(config: Mapping[str, Any], path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix.lower() == ".json":
        output.write_text(json.dumps(config, indent=2, sort_keys=True), encoding="utf-8")
        return
    try:
        import yaml
    except ImportError:
        output.write_text(json.dumps(config, indent=2, sort_keys=True), encoding="utf-8")
        return
    output.write_text(yaml.safe_dump(dict(config), sort_keys=False), encoding="utf-8")
