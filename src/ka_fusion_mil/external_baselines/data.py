"""Frozen feature-bag datasets for external MIL comparisons."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


FEATURE_CACHE_VERSION = 1


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def load_feature_index(feature_root: str | Path) -> dict:
    root = Path(feature_root).expanduser().resolve()
    index_path = root / "index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"Feature cache index not found: {index_path}")
    payload = json.loads(index_path.read_text(encoding="utf-8"))
    if payload.get("version") != FEATURE_CACHE_VERSION:
        raise ValueError(
            f"Unsupported feature cache version {payload.get('version')!r}; "
            f"expected {FEATURE_CACHE_VERSION}"
        )
    return payload


class FeatureBagDataset(Dataset):
    """Load feature bags in the exact patient order recorded by a split manifest."""

    def __init__(self, feature_root: str | Path, manifest_path: str | Path, split: str) -> None:
        self.root = Path(feature_root).expanduser().resolve()
        self.index = load_feature_index(self.root)
        self.manifest_path = Path(manifest_path).expanduser().resolve()
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if split not in manifest.get("splits", {}):
            raise ValueError(f"Unknown manifest split {split!r}")

        indexed = {str(record["patient_id"]): record for record in self.index["samples"]}
        self.records = []
        for manifest_record in manifest["splits"][split]:
            patient_id = str(manifest_record["patient_id"])
            if patient_id not in indexed:
                raise ValueError(f"Patient {patient_id} is missing from feature cache")
            feature_record = indexed[patient_id]
            label = int(manifest_record["label"])
            if int(feature_record["label"]) != label:
                raise ValueError(f"Label mismatch for patient {patient_id}")
            relative_path = Path(feature_record["file"])
            if relative_path.is_absolute() or ".." in relative_path.parts:
                raise ValueError(f"Unsafe feature path for patient {patient_id}: {relative_path}")
            feature_path = self.root / relative_path
            if not feature_path.is_file():
                raise FileNotFoundError(f"Feature bag not found: {feature_path}")
            self.records.append((feature_path, label, patient_id))

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, str]:
        path, label, patient_id = self.records[index]
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        if array.ndim != 2 or array.dtype != np.float32:
            raise ValueError(
                f"Invalid feature bag for {patient_id}: shape={array.shape}, dtype={array.dtype}"
            )
        return torch.from_numpy(np.asarray(array).copy()), label, patient_id
