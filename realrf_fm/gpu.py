from __future__ import annotations

from copy import deepcopy
from typing import Callable


def configure_torch_performance() -> None:
    import torch

    torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True


def cuda_memory_report() -> dict[str, float | str | int | bool]:
    import torch

    report: dict[str, float | str | int | bool] = {"cuda_available": torch.cuda.is_available()}
    if not torch.cuda.is_available():
        return report
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    report.update(
        {
            "device_index": device,
            "device_name": props.name,
            "total_vram_gb": props.total_memory / (1024 ** 3),
            "allocated_gb": torch.cuda.memory_allocated(device) / (1024 ** 3),
            "reserved_gb": torch.cuda.memory_reserved(device) / (1024 ** 3),
            "max_allocated_gb": torch.cuda.max_memory_allocated(device) / (1024 ** 3),
            "max_reserved_gb": torch.cuda.max_memory_reserved(device) / (1024 ** 3),
        }
    )
    return report


def tune_batch_size(
    config: dict,
    model_factory: Callable[[], object],
    signal_length: int,
    sample_iq=None,
) -> int:
    import torch

    requested = int(config["training"]["batch_size"])
    if not torch.cuda.is_available():
        return requested
    max_batch = int(config["training"].get("max_batch_size", requested))
    target = float(config["training"].get("target_vram_utilization", 0.88))
    precision = config["training"].get("precision", "bf16-mixed")
    device = torch.device("cuda")
    batch = max(1, requested)
    best = 0

    while batch <= max_batch:
        try:
            torch.cuda.empty_cache()
            model = model_factory().to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
            if sample_iq is not None:
                x = sample_iq.to(device, non_blocking=True)
                if x.ndim == 2:
                    x = x.unsqueeze(0)
                repeats = (batch + x.shape[0] - 1) // x.shape[0]
                x = x.repeat(repeats, 1, 1)[:batch]
            else:
                x = torch.zeros(batch, 2, signal_length, device=device)
            with _autocast(device, precision):
                loss = model(x).loss
            loss.backward()
            optimizer.step()
            total = torch.cuda.get_device_properties(device).total_memory
            util = torch.cuda.max_memory_reserved(device) / total
            best = batch
            del model, optimizer, x, loss
            if util >= target:
                break
            batch *= 2
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            torch.cuda.empty_cache()
            if best:
                break
            if batch <= 1:
                return 1
            batch = max(1, batch // 2)
            max_batch = batch
    return max(1, best)


def _autocast(device, precision: str):
    import contextlib
    import torch

    if str(device) != "cuda" and getattr(device, "type", None) != "cuda":
        return contextlib.nullcontext()
    dtype = torch.bfloat16 if "bf16" in precision else torch.float16
    if precision in {"32", "32-true", "32-true"}:
        return contextlib.nullcontext()
    return torch.autocast(device_type="cuda", dtype=dtype)


def copy_with_batch_size(config: dict, batch_size: int) -> dict:
    updated = deepcopy(config)
    updated["training"]["batch_size"] = int(batch_size)
    return updated
