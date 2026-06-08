from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from email.message import Message
from pathlib import Path

from .manifest import is_lfs_pointer, sha256_file
from .schemas import SampleRecord
from .sigmf import read_sigmf_datatype, sigmf_bytes_per_complex, sigmf_meta_path
from .sources import MEASURED_SOURCES

SUPPORTED_EXTENSIONS = {".npy", ".npz", ".h5", ".hdf5", ".mat", ".csv", ".bin", ".dat", ".sigmf-data"}
DEFAULT_KEYS = ("iq", "samples", "X", "x", "data", "channels")
DEFAULT_LABEL_KEYS = (
    "label",
    "labels",
    "Y",
    "y",
    "modulation",
    "modulation_type",
    "class",
    "target",
    "signal_type",
    "labels/signal_type",
)


def download_urls(urls: list[str], output_dir: str | Path) -> list[Path]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    downloaded: list[Path] = []
    for url in urls:
        filename = _download_filename(url)
        target = output / filename
        if not target.exists():
            target = _stream_download(url, target)
        downloaded.append(target)
    return downloaded


def discover_files(input_dir: str | Path) -> list[Path]:
    root = Path(input_dir)
    if root.is_file():
        return [root] if root.suffix.lower() in SUPPORTED_EXTENSIONS else []
    return sorted(path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS)


def build_records_from_files(
    files: list[Path],
    source_name: str,
    signal_length: int,
    default_task: str | None = None,
) -> list[SampleRecord]:
    if source_name not in MEASURED_SOURCES:
        raise ValueError(f"Unknown measured source {source_name!r}. Known: {sorted(MEASURED_SOURCES)}")
    source = MEASURED_SOURCES[source_name]
    records: list[SampleRecord] = []
    for file_path in files:
        if is_lfs_pointer(file_path):
            continue
        file_hash = sha256_file(file_path)
        suffix = file_path.suffix.lower().lstrip(".")
        label = infer_label(file_path)
        split = infer_split(file_path)
        task = default_task or source.task
        if suffix in {"npz", "npy"}:
            records.extend(_records_numpy(file_path, source_name, source.url, source.license, task, label, split, signal_length, file_hash))
        elif suffix in {"h5", "hdf5"}:
            records.extend(_records_hdf5(file_path, source_name, source.url, source.license, task, label, split, signal_length, file_hash))
        elif suffix == "mat":
            records.extend(_records_mat(file_path, source_name, source.url, source.license, task, label, split, signal_length, file_hash))
        elif suffix == "sigmf-data":
            records.extend(_records_sigmf(file_path, source_name, source.url, source.license, task, label, split, signal_length, file_hash))
        elif suffix in {"bin", "dat"}:
            records.extend(_records_binary(file_path, source_name, source.url, source.license, task, label, split, signal_length, file_hash))
        elif suffix == "csv":
            records.extend(_records_csv(file_path, source_name, source.url, source.license, task, label, split, signal_length, file_hash))
    return records


def infer_label(path: Path) -> str:
    candidates = [path.parent.name, path.stem]
    known = [
        "bpsk", "qpsk", "8psk", "qam16", "qam64", "pam4", "gfsk", "cpfsk",
        "lte", "wifi", "wi-fi", "wf", "dvbt", "dvb-t",
    ]
    text = "/".join(candidates).lower()
    for label in known:
        if re.search(rf"(^|[^a-z0-9]){re.escape(label)}([^a-z0-9]|$)", text):
            return label.replace("-", "")
    parent = re.sub(r"[^a-zA-Z0-9_+-]+", "_", path.parent.name).strip("_")
    return parent or "unknown"


def infer_split(path: Path) -> str:
    text = "/".join(part.lower() for part in path.parts[-5:])
    if re.search(r"(^|[/_.-])(train|training)([/_.-]|$)", text):
        return "train"
    if re.search(r"(^|[/_.-])(val|valid|validation|dev)([/_.-]|$)", text):
        return "val"
    if re.search(r"(^|[/_.-])(test|testing|eval|evaluation)([/_.-]|$)", text):
        return "test"
    return ""


def _records_numpy(
    file_path: Path,
    source_name: str,
    source_url: str,
    license_name: str,
    task: str,
    label: str,
    split: str,
    signal_length: int,
    file_hash: str,
) -> list[SampleRecord]:
    import numpy as np

    records: list[SampleRecord] = []
    if file_path.suffix.lower() == ".npz":
        with np.load(file_path, allow_pickle=False) as data:
            array_key = _select_key(data.files, DEFAULT_KEYS) or data.files[0]
            label_key = _select_key(data.files, DEFAULT_LABEL_KEYS) or ""
            n_samples = _sample_count(data[array_key], signal_length)
            labels = data[label_key] if label_key else None
    else:
        arr = np.load(file_path, mmap_mode="r", allow_pickle=False)
        array_key = ""
        label_key = ""
        n_samples = _sample_count(arr, signal_length)
        labels = None
    for offset in range(n_samples):
        sample_label = _label_at(labels, offset, label)
        records.append(_record(file_path, source_name, source_url, license_name, task, sample_label, split, "npz" if file_path.suffix.lower() == ".npz" else "npy", array_key, label_key, offset, signal_length, file_hash))
    return records


def _records_hdf5(
    file_path: Path,
    source_name: str,
    source_url: str,
    license_name: str,
    task: str,
    label: str,
    split: str,
    signal_length: int,
    file_hash: str,
) -> list[SampleRecord]:
    import h5py

    with h5py.File(file_path, "r") as handle:
        dataset_paths = _h5_dataset_paths(handle)
        array_key = _select_key(dataset_paths, DEFAULT_KEYS) or dataset_paths[0]
        label_key = _select_key(dataset_paths, DEFAULT_LABEL_KEYS) or ""
        n_samples = _sample_count(handle[array_key], signal_length)
        labels = handle[label_key][:] if label_key else None
    return [
        _record(file_path, source_name, source_url, license_name, task, _label_at(labels, offset, label), split, "hdf5", array_key, label_key, offset, signal_length, file_hash)
        for offset in range(n_samples)
    ]


def _records_mat(
    file_path: Path,
    source_name: str,
    source_url: str,
    license_name: str,
    task: str,
    label: str,
    split: str,
    signal_length: int,
    file_hash: str,
) -> list[SampleRecord]:
    try:
        import h5py

        if h5py.is_hdf5(file_path):
            return _records_hdf5(file_path, source_name, source_url, license_name, task, label, split, signal_length, file_hash)
    except Exception:
        pass
    try:
        from scipy.io import loadmat
    except ImportError as exc:
        raise RuntimeError("scipy is required to index MATLAB .mat files that are not HDF5-backed") from exc

    data = {key: value for key, value in loadmat(file_path).items() if not key.startswith("__")}
    if not data:
        raise ValueError(f"No MATLAB arrays found in {file_path}")
    keys = list(data)
    array_key = _select_key(keys, DEFAULT_KEYS) or keys[0]
    label_key = _select_key(keys, DEFAULT_LABEL_KEYS) or ""
    n_samples = _sample_count(data[array_key], signal_length)
    labels = data[label_key] if label_key else None
    return [
        _record(file_path, source_name, source_url, license_name, task, _label_at(labels, offset, label), split, "mat", array_key, label_key, offset, signal_length, file_hash)
        for offset in range(n_samples)
    ]


def _records_sigmf(
    file_path: Path,
    source_name: str,
    source_url: str,
    license_name: str,
    task: str,
    label: str,
    split: str,
    signal_length: int,
    file_hash: str,
) -> list[SampleRecord]:
    meta_path = sigmf_meta_path(file_path)
    datatype = read_sigmf_datatype(meta_path)
    bytes_per_complex = sigmf_bytes_per_complex(datatype)
    n_samples = max(0, file_path.stat().st_size // (bytes_per_complex * signal_length))
    metadata = {
        "sigmf_meta": str(meta_path.resolve()) if meta_path.exists() else "",
        "sigmf_datatype": datatype,
    }
    return [
        _record(file_path, source_name, source_url, license_name, task, label, split, "sigmf", datatype, "", offset, signal_length, file_hash, metadata)
        for offset in range(n_samples)
    ]


def _records_binary(
    file_path: Path,
    source_name: str,
    source_url: str,
    license_name: str,
    task: str,
    label: str,
    split: str,
    signal_length: int,
    file_hash: str,
) -> list[SampleRecord]:
    bytes_per_float32 = 4
    floats = file_path.stat().st_size // bytes_per_float32
    n_samples = max(0, floats // (2 * signal_length))
    return [
        _record(file_path, source_name, source_url, license_name, task, label, split, "bin_float32_iq", "", "", offset, signal_length, file_hash)
        for offset in range(n_samples)
    ]


def _records_csv(
    file_path: Path,
    source_name: str,
    source_url: str,
    license_name: str,
    task: str,
    label: str,
    split: str,
    signal_length: int,
    file_hash: str,
) -> list[SampleRecord]:
    rows = max(0, sum(1 for _ in file_path.open("r", encoding="utf-8", errors="ignore")) - 1)
    n_samples = max(1, rows // signal_length) if rows else 1
    return [
        _record(file_path, source_name, source_url, license_name, task, label, split, "csv_iq", "", "", offset, signal_length, file_hash)
        for offset in range(n_samples)
    ]


def _record(
    file_path: Path,
    source_name: str,
    source_url: str,
    license_name: str,
    task: str,
    label: str,
    split: str,
    fmt: str,
    array_key: str,
    label_key: str,
    offset: int,
    length: int,
    file_hash: str,
    metadata_extra: dict | None = None,
) -> SampleRecord:
    sample_id = f"{source_name}:{file_path.stem}:{file_hash[:12]}:{offset:08d}"
    metadata = {"source_notes": MEASURED_SOURCES[source_name].notes}
    if metadata_extra:
        metadata.update(metadata_extra)
    return SampleRecord(
        sample_id=sample_id,
        source_dataset=source_name,
        source_url=source_url,
        license=license_name,
        split=split,
        task=task,
        label=label,
        path=str(file_path.resolve()),
        format=fmt,
        array_key=array_key,
        label_key=label_key,
        offset=offset,
        length=length,
        sha256=file_hash,
        measured=True,
        synthetic=False,
        generated=False,
        metadata=metadata,
    )


def _sample_count(array, signal_length: int) -> int:
    shape = tuple(array.shape)
    if not shape:
        return 0
    if _is_complex_array(array):
        if len(shape) == 1:
            return max(1, shape[0] // signal_length)
        if len(shape) >= 2:
            return int(shape[0])
    if len(shape) >= 3:
        return int(shape[0])
    if len(shape) == 2 and 2 in shape:
        other = shape[1] if shape[0] == 2 else shape[0]
        return max(1, other // signal_length)
    return max(1, shape[0] // (2 * signal_length))


def _is_complex_array(array) -> bool:
    dtype = getattr(array, "dtype", None)
    return bool(dtype is not None and getattr(dtype, "kind", "") == "c")


def _label_at(labels, offset: int, fallback: str) -> str:
    if labels is None:
        return fallback
    try:
        value = labels[offset]
    except Exception:
        return fallback
    if hasattr(value, "shape") and getattr(value, "shape", None):
        try:
            import numpy as np

            if value.ndim > 0 and value.size > 1:
                value = int(np.argmax(value))
        except Exception:
            pass
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="ignore")
    return str(value)


def _h5_dataset_paths(handle) -> list[str]:
    paths: list[str] = []

    def visitor(name, obj):
        if hasattr(obj, "shape"):
            paths.append(name)

    handle.visititems(visitor)
    if not paths:
        raise ValueError("No HDF5 datasets found")
    return paths


def _select_key(keys: list[str] | tuple[str, ...], candidates: tuple[str, ...]) -> str | None:
    by_lower = {key.lower(): key for key in keys}
    by_base = {key.split("/")[-1].lower(): key for key in keys}
    for candidate in candidates:
        lowered = candidate.lower()
        if lowered in by_lower:
            return by_lower[lowered]
        if lowered in by_base:
            return by_base[lowered]
    return None


def write_source_catalog(path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    catalog = {name: spec.__dict__ for name, spec in sorted(MEASURED_SOURCES.items())}
    output.write_text(json.dumps(catalog, indent=2, sort_keys=True), encoding="utf-8")


def _download_filename(url: str) -> str:
    request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "RealRF-FM/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            filename = _filename_from_headers(response.headers)
            if filename:
                return filename
    except Exception:
        pass
    parsed_name = Path(urllib.parse.urlparse(url).path).name
    return parsed_name or "downloaded_rf_data"


def _stream_download(url: str, target: Path, chunk_size: int = 1 << 20) -> Path:
    request = urllib.request.Request(url, headers={"User-Agent": "RealRF-FM/1.0"})
    with urllib.request.urlopen(request, timeout=120) as response:
        filename = _filename_from_headers(response.headers)
        if filename and (target.name == "downloaded_rf_data" or not target.suffix):
            target = target.with_name(filename)
        temp = target.with_suffix(target.suffix + ".part")
        with temp.open("wb") as handle:
            while True:
                chunk = response.read(chunk_size)
                if not chunk:
                    break
                handle.write(chunk)
        temp.replace(target)
    return target


def _filename_from_headers(headers: Message) -> str:
    disposition = headers.get("content-disposition", "")
    match = re.search(r"filename\*=UTF-8''([^;]+)", disposition, flags=re.IGNORECASE)
    if match:
        return Path(urllib.parse.unquote(match.group(1))).name
    match = re.search(r'filename="?([^";]+)"?', disposition, flags=re.IGNORECASE)
    if match:
        return Path(match.group(1)).name
    return ""
