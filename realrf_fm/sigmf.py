from __future__ import annotations

import json
from pathlib import Path


SIGMF_SCALAR_DTYPES = {
    "cf32_le": ("<f4", 8),
    "cf32_be": (">f4", 8),
    "cf64_le": ("<f8", 16),
    "cf64_be": (">f8", 16),
    "ci16_le": ("<i2", 4),
    "ci16_be": (">i2", 4),
    "cu16_le": ("<u2", 4),
    "cu16_be": (">u2", 4),
    "ci8": ("i1", 2),
    "cu8": ("u1", 2),
}


def sigmf_meta_path(data_path: str | Path) -> Path:
    path = Path(data_path)
    if path.name.endswith(".sigmf-data"):
        return path.with_name(path.name[: -len(".sigmf-data")] + ".sigmf-meta")
    return path.with_suffix(".sigmf-meta")


def read_sigmf_datatype(meta_path: str | Path) -> str:
    path = Path(meta_path)
    if not path.exists():
        return "cf32_le"
    metadata = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
    global_meta = metadata.get("global", {})
    dtype = (
        global_meta.get("core:datatype")
        or global_meta.get("datatype")
        or metadata.get("core:datatype")
        or metadata.get("datatype")
        or "cf32_le"
    )
    return str(dtype).strip().lower()


def sigmf_scalar_dtype(datatype: str) -> str:
    normalized = datatype.strip().lower()
    if normalized not in SIGMF_SCALAR_DTYPES:
        raise ValueError(f"Unsupported SigMF datatype {datatype!r}. Supported: {sorted(SIGMF_SCALAR_DTYPES)}")
    return SIGMF_SCALAR_DTYPES[normalized][0]


def sigmf_bytes_per_complex(datatype: str) -> int:
    normalized = datatype.strip().lower()
    if normalized not in SIGMF_SCALAR_DTYPES:
        raise ValueError(f"Unsupported SigMF datatype {datatype!r}. Supported: {sorted(SIGMF_SCALAR_DTYPES)}")
    return SIGMF_SCALAR_DTYPES[normalized][1]
