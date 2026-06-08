from __future__ import annotations

from pathlib import Path
from typing import Any

from .manifest import read_manifest
from .schemas import SampleRecord
from .sigmf import sigmf_bytes_per_complex, sigmf_scalar_dtype


class LabelEncoder:
    def __init__(self, labels: list[str]):
        self.classes = sorted(set(labels))
        self.to_index = {label: idx for idx, label in enumerate(self.classes)}

    def encode(self, label: str) -> int:
        return self.to_index[label]


def build_datasets(manifest_path: str | Path, signal_length: int, split: str | None = None):
    records = read_manifest(manifest_path)
    if split:
        records = [record for record in records if record.split == split]
    return RFManifestDataset(records, signal_length)


class RFManifestDataset:
    def __init__(self, records: list[SampleRecord], signal_length: int, label_encoder: LabelEncoder | None = None):
        if not records:
            raise ValueError("No records available for dataset")
        self.records = records
        self.signal_length = signal_length
        self.label_encoder = label_encoder or LabelEncoder([record.label for record in records])

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        import torch

        record = self.records[idx]
        iq = load_iq(record, self.signal_length)
        label_index = self.label_encoder.encode(record.label)
        return {
            "iq": torch.as_tensor(iq, dtype=torch.float32),
            "label": torch.tensor(label_index, dtype=torch.long),
            "label_name": record.label,
            "sample_id": record.sample_id,
            "source_dataset": record.source_dataset,
        }


def collate_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    import torch

    return {
        "iq": torch.stack([item["iq"] for item in batch], dim=0),
        "label": torch.stack([item["label"] for item in batch], dim=0),
        "label_name": [item["label_name"] for item in batch],
        "sample_id": [item["sample_id"] for item in batch],
        "source_dataset": [item["source_dataset"] for item in batch],
    }


def load_iq(record: SampleRecord, signal_length: int):
    import numpy as np

    path = Path(record.path)
    fmt = record.format.lower()
    if fmt == "npz":
        with np.load(path, allow_pickle=False) as data:
            key = record.array_key or data.files[0]
            array = data[key]
            label = _label_from_array(data, record)
            iq = _slice_array(array, record.offset, signal_length)
            if label is not None:
                record.label = str(label)
    elif fmt == "npy":
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        iq = _slice_array(array, record.offset, signal_length)
    elif fmt == "hdf5":
        import h5py

        with h5py.File(path, "r") as handle:
            array = handle[record.array_key]
            iq = _slice_array(array, record.offset, signal_length)
    elif fmt == "mat":
        iq = _load_mat_iq(path, record, signal_length)
    elif fmt == "sigmf":
        iq = _load_sigmf_iq(path, record.array_key or record.metadata.get("sigmf_datatype", "cf32_le"), record.offset, signal_length)
    elif fmt == "bin_float32_iq":
        raw = np.fromfile(path, dtype=np.float32)
        start = record.offset * 2 * signal_length
        chunk = raw[start:start + (2 * signal_length)]
        iq = chunk.reshape(2, -1)
    elif fmt == "csv_iq":
        iq = _load_csv_iq(path, record.offset, signal_length)
    else:
        raise ValueError(f"Unsupported manifest format {record.format!r}")
    return normalize_iq_shape(iq, signal_length)


def _label_from_array(data, record: SampleRecord):
    if not record.label_key or record.label_key not in data:
        return None
    labels = data[record.label_key]
    if len(labels.shape) == 0:
        return labels.item()
    return labels[record.offset].item() if hasattr(labels[record.offset], "item") else labels[record.offset]


def _slice_array(array, offset: int, signal_length: int):
    import numpy as np

    shape = tuple(array.shape)
    if np.issubdtype(getattr(array, "dtype", np.dtype("float32")), np.complexfloating):
        if len(shape) == 1:
            start = offset * signal_length
            sample = array[start:start + signal_length]
        else:
            sample = array[offset]
    elif len(shape) >= 3:
        sample = array[offset]
    elif len(shape) == 2 and 2 in shape:
        if shape[0] == 2:
            start = offset * signal_length
            sample = array[:, start:start + signal_length]
        else:
            start = offset * signal_length
            sample = array[start:start + signal_length, :]
    else:
        flat = np.asarray(array).reshape(-1)
        start = offset * 2 * signal_length
        sample = flat[start:start + (2 * signal_length)].reshape(2, -1)
    return sample


def _load_mat_iq(path: Path, record: SampleRecord, signal_length: int):
    try:
        import h5py

        if h5py.is_hdf5(path):
            with h5py.File(path, "r") as handle:
                key = record.array_key or next(iter(handle.keys()))
                return _slice_array(handle[key], record.offset, signal_length)
    except Exception:
        pass
    from scipy.io import loadmat

    data = {key: value for key, value in loadmat(path).items() if not key.startswith("__")}
    key = record.array_key or next(iter(data))
    return _slice_array(data[key], record.offset, signal_length)


def _load_sigmf_iq(path: Path, datatype: str, offset: int, signal_length: int):
    import numpy as np

    scalar_dtype = np.dtype(sigmf_scalar_dtype(datatype))
    bytes_per_complex = sigmf_bytes_per_complex(datatype)
    start = offset * signal_length * bytes_per_complex
    count = signal_length * 2
    with path.open("rb") as handle:
        handle.seek(start)
        raw = handle.read(count * scalar_dtype.itemsize)
    values = np.frombuffer(raw, dtype=scalar_dtype, count=count)
    if values.size < count:
        values = np.pad(values, (0, count - values.size))
    return values.reshape(-1, 2).T


def _load_csv_iq(path: Path, offset: int, signal_length: int):
    import numpy as np

    data = np.genfromtxt(path, delimiter=",", names=True, dtype=np.float32)
    if data.dtype.names and {"i", "q"}.issubset({name.lower() for name in data.dtype.names}):
        names = {name.lower(): name for name in data.dtype.names}
        iq = np.stack([data[names["i"]], data[names["q"]]], axis=0)
    else:
        arr = np.genfromtxt(path, delimiter=",", dtype=np.float32)
        iq = arr[:, :2].T
    start = offset * signal_length
    return iq[:, start:start + signal_length]


def normalize_iq_shape(iq, signal_length: int):
    import numpy as np

    arr = np.asarray(iq)
    arr = np.squeeze(arr)
    if np.iscomplexobj(arr):
        arr = np.stack([arr.real, arr.imag], axis=0)
    elif arr.ndim == 1:
        arr = arr[: 2 * signal_length].reshape(2, -1)
    elif arr.ndim == 2:
        if arr.shape[0] != 2 and arr.shape[1] == 2:
            arr = arr.T
        elif arr.shape[0] > 2 and arr.shape[1] > 2:
            arr = arr[:2]
    elif arr.ndim >= 3:
        arr = arr.reshape(-1, arr.shape[-1])[:2]
    if arr.shape[0] != 2:
        raise ValueError(f"Expected IQ array with 2 channels, got shape {arr.shape}")
    if arr.shape[1] < signal_length:
        pad = np.zeros((2, signal_length - arr.shape[1]), dtype=np.float32)
        arr = np.concatenate([arr, pad], axis=1)
    else:
        arr = arr[:, :signal_length]
    return arr.astype("float32", copy=False)
