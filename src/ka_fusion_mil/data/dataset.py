"""DICOM discovery and patient-level multi-window CT datasets."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
import pydicom
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


SERIES_POLICIES = ("largest", "all")
DICOM_SORT_MODES = ("metadata", "path")
CACHE_VERSION = 1
CACHE_INDEX_NAME = "index.json"
DEFAULT_WINDOW_SETTINGS = {
    "lung": (-600, 1500),
    "mediastinal": (40, 400),
    "bone": (400, 1800),
}


def apply_window(image, window_center, window_width):
    """Apply a CT window and return an unsigned 8-bit image."""
    window_min = window_center - window_width // 2
    window_max = window_center + window_width // 2
    windowed = np.clip(image, window_min, window_max)
    windowed = (windowed - window_min) / (window_max - window_min) * 255.0
    return np.uint8(windowed)


def render_windowed_patient(
    dcm_paths,
    input_size=224,
    window_settings=None,
):
    """Decode one patient bag into the exact uint8 pseudo-RGB model input."""
    settings = window_settings or DEFAULT_WINDOW_SETTINGS
    rendered_slices = []
    for path in dcm_paths:
        dicom = pydicom.dcmread(path)
        image = dicom.pixel_array.astype(np.float32)

        if hasattr(dicom, "RescaleSlope") and hasattr(dicom, "RescaleIntercept"):
            image = image * dicom.RescaleSlope + dicom.RescaleIntercept

        lung_img = apply_window(image, *settings["lung"])
        mediastinal_img = apply_window(image, *settings["mediastinal"])
        bone_img = apply_window(image, *settings["bone"])

        lung_pil = Image.fromarray(lung_img).convert("L").resize((input_size, input_size))
        mediastinal_pil = Image.fromarray(mediastinal_img).convert("L").resize((input_size, input_size))
        bone_pil = Image.fromarray(bone_img).convert("L").resize((input_size, input_size))
        merged = Image.merge("RGB", (lung_pil, mediastinal_pil, bone_pil))
        rendered_slices.append(np.asarray(merged, dtype=np.uint8))

    return np.stack(rendered_slices, axis=0)


def _natural_key(path: Path) -> tuple:
    """Return a deterministic, numeric-aware path key."""
    return tuple(
        (0, int(part)) if part.isdigit() else (1, part.casefold())
        for part in re.split(r"(\d+)", path.as_posix())
    )


def discover_dicom_series(patient_dir: str | Path) -> dict[Path, list[Path]]:
    """Group a patient's DICOM files by their containing series directory."""
    patient_path = Path(patient_dir)
    series: dict[Path, list[Path]] = defaultdict(list)
    for path in patient_path.rglob("*"):
        if path.is_file() and path.suffix.casefold() == ".dcm":
            series[path.parent].append(path)
    return dict(series)


def _regroup_flat_series_by_uid(
    patient_path: Path,
    series: dict[Path, list[Path]],
) -> dict[Path, list[Path]]:
    """Recover series boundaries after legacy preprocessing flattened a patient.

    The archived preprocessing moved every DICOM below a patient into the patient
    directory. When that layout is detected, use the DICOM SeriesInstanceUID to
    reconstruct the original series groups without modifying the source files.
    """
    if set(series) != {patient_path}:
        return series

    grouped: dict[str, list[Path]] = defaultdict(list)
    for path in series[patient_path]:
        try:
            dataset = pydicom.dcmread(
                str(path),
                stop_before_pixels=True,
                force=True,
                specific_tags=["SeriesInstanceUID"],
            )
            series_uid = str(getattr(dataset, "SeriesInstanceUID", "")).strip()
        except (OSError, TypeError, ValueError, pydicom.errors.InvalidDicomError):
            return series
        if not series_uid:
            return series
        grouped[series_uid].append(path)

    if len(grouped) <= 1:
        return series
    marker = patient_path / "__series_uid__"
    return {marker / uid: paths for uid, paths in grouped.items()}


def _float_sequence(value: object, length: int) -> tuple[float, ...] | None:
    try:
        values = tuple(float(item) for item in value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return values if len(values) >= length else None


def _dicom_metadata_key(path: Path) -> tuple:
    """Sort slices anatomically, with safe fallbacks for incomplete headers."""
    fallback = _natural_key(path)
    try:
        dataset = pydicom.dcmread(
            str(path),
            stop_before_pixels=True,
            force=True,
            specific_tags=[
                "ImagePositionPatient",
                "ImageOrientationPatient",
                "SliceLocation",
                "InstanceNumber",
            ],
        )
        instance_number = float(getattr(dataset, "InstanceNumber", 0) or 0)
        position = _float_sequence(getattr(dataset, "ImagePositionPatient", None), 3)
        orientation = _float_sequence(getattr(dataset, "ImageOrientationPatient", None), 6)
        if position is not None and orientation is not None:
            row = np.asarray(orientation[:3], dtype=np.float64)
            column = np.asarray(orientation[3:6], dtype=np.float64)
            normal = np.cross(row, column)
            coordinate = float(np.dot(np.asarray(position[:3]), normal))
            if np.isfinite(coordinate):
                return (0, coordinate, instance_number, fallback)

        slice_location = getattr(dataset, "SliceLocation", None)
        if slice_location is not None:
            coordinate = float(slice_location)
            if np.isfinite(coordinate):
                return (1, coordinate, instance_number, fallback)

        if hasattr(dataset, "InstanceNumber"):
            return (2, instance_number, 0.0, fallback)
    except (OSError, TypeError, ValueError, pydicom.errors.InvalidDicomError):
        pass
    return (3, 0.0, 0.0, fallback)


def sort_dicom_paths(paths: Iterable[Path], mode: str = "metadata") -> list[Path]:
    """Sort DICOM paths using spatial metadata or a natural path fallback."""
    if mode not in DICOM_SORT_MODES:
        raise ValueError(f"Unknown DICOM sort mode {mode!r}; choose from {DICOM_SORT_MODES}")
    key = _dicom_metadata_key if mode == "metadata" else _natural_key
    return sorted(paths, key=key)


def select_patient_dicom_files(
    patient_dir: str | Path,
    series_policy: str = "largest",
    sort_mode: str = "metadata",
) -> tuple[list[Path], int, str]:
    """Select one DICOM series, or pool all series for legacy compatibility."""
    if series_policy not in SERIES_POLICIES:
        raise ValueError(f"Unknown series policy {series_policy!r}; choose from {SERIES_POLICIES}")

    patient_path = Path(patient_dir)
    series = _regroup_flat_series_by_uid(
        patient_path,
        discover_dicom_series(patient_path),
    )
    if not series:
        return [], 0, ""

    if series_policy == "all":
        selected = [path for paths in series.values() for path in paths]
        selected_series = "all"
    else:
        selected_dir, selected = sorted(
            series.items(),
            key=lambda item: (-len(item[1]), _natural_key(item[0].relative_to(patient_path))),
        )[0]
        relative = selected_dir.relative_to(patient_path)
        selected_series = "." if not relative.parts else relative.as_posix()

    return sort_dicom_paths(selected, mode=sort_mode), len(series), selected_series


class LungCTDataset(Dataset):
    """Patient-level dataset supporting flat and hierarchical DICOM layouts."""

    def __init__(
        self,
        root_dir,
        transform=None,
        slices_per_patient=7,
        input_size=224,
        series_policy="largest",
        dicom_sort="metadata",
        cache_dir=None,
        input_view="triwindow",
    ):
        self.samples = []
        self.cache_files = {}
        self.transform = transform
        self.slices_per_patient = slices_per_patient
        self.class_counts = Counter()
        self.patient_ids = []
        self.patient_to_samples = defaultdict(list)
        self.input_size = input_size
        self.series_policy = series_policy
        self.dicom_sort = dicom_sort
        self.discovery_stats = Counter()
        if input_view not in {"triwindow", "lung", "mediastinal", "bone"}:
            raise ValueError(f"Unsupported input view: {input_view}")
        self.input_view = input_view

        self.window_settings = dict(DEFAULT_WINDOW_SETTINGS)
        self.cache_dir = None
        if cache_dir is not None:
            self.cache_dir = Path(cache_dir).expanduser().resolve()
            self._load_cache_index()
            return


        root_path = Path(root_dir).expanduser().resolve()
        seen_patient_ids: set[str] = set()
        for label, class_name in enumerate(("yang", "ying")):
            class_path = root_path / class_name
            if not class_path.is_dir():
                raise FileNotFoundError(f"Missing class directory: {class_path}")

            patient_dirs = sorted(
                (path for path in class_path.iterdir() if path.is_dir()),
                key=lambda path: _natural_key(path),
            )
            self.discovery_stats[f"{class_name}_patient_dirs"] = len(patient_dirs)
            for patient_path in patient_dirs:
                patient_id = patient_path.name
                if patient_id in seen_patient_ids:
                    raise ValueError(f"Patient identifier appears in both classes: {patient_id}")
                seen_patient_ids.add(patient_id)

                dcm_files, series_count, _ = select_patient_dicom_files(
                    patient_path,
                    series_policy=series_policy,
                    sort_mode=dicom_sort,
                )
                if series_count > 1:
                    self.discovery_stats["multi_series_patients"] += 1
                if len(dcm_files) < slices_per_patient:
                    self.discovery_stats[f"{class_name}_insufficient_slices"] += 1
                    continue

                middle = len(dcm_files) // 2
                start = max(0, middle - slices_per_patient // 2)
                selected = [str(path) for path in dcm_files[start:start + slices_per_patient]]
                self.samples.append((selected, label, patient_id))
                self.class_counts[label] += 1

                index = len(self.samples) - 1
                self.patient_to_samples[patient_id].append(index)
                self.patient_ids.append(patient_id)

        if not self.samples:
            raise ValueError(
                f"No eligible patients found under {root_path}; expected "
                "<root>/{yang,ying}/<patient>/(optional study/series)/*.dcm"
            )
    def _load_cache_index(self):
        index_path = self.cache_dir / CACHE_INDEX_NAME
        if not index_path.is_file():
            raise FileNotFoundError(f"Input cache index not found: {index_path}")
        payload = json.loads(index_path.read_text(encoding="utf-8"))
        if payload.get("version") != CACHE_VERSION:
            raise ValueError(
                f"Unsupported input cache version {payload.get('version')!r}; "
                f"expected {CACHE_VERSION}"
            )

        configuration = payload.get("configuration", {})
        expected = {
            "slices_per_patient": self.slices_per_patient,
            "input_size": self.input_size,
            "series_policy": self.series_policy,
            "dicom_sort": self.dicom_sort,
        }
        mismatches = {
            key: (configuration.get(key), value)
            for key, value in expected.items()
            if configuration.get(key) != value
        }
        cached_windows = {
            key: tuple(value)
            for key, value in configuration.get("window_settings", {}).items()
        }
        if cached_windows != self.window_settings:
            mismatches["window_settings"] = (cached_windows, self.window_settings)
        if mismatches:
            raise ValueError(f"Input cache configuration mismatch: {mismatches}")

        seen_patient_ids = set()
        for record in payload.get("samples", []):
            patient_id = str(record["patient_id"])
            label = int(record["label"])
            relative_path = Path(record["file"])
            if relative_path.is_absolute() or ".." in relative_path.parts:
                raise ValueError(f"Unsafe cache path for patient {patient_id}: {relative_path}")
            if patient_id in seen_patient_ids:
                raise ValueError(f"Duplicate patient in input cache: {patient_id}")
            if label not in (0, 1):
                raise ValueError(f"Invalid cached label for patient {patient_id}: {label}")

            cache_path = self.cache_dir / relative_path
            if not cache_path.is_file():
                raise FileNotFoundError(f"Cached patient array not found: {cache_path}")
            seen_patient_ids.add(patient_id)
            self.samples.append((str(cache_path), label, patient_id))
            self.class_counts[label] += 1
            index = len(self.samples) - 1
            self.cache_files[index] = cache_path
            self.patient_to_samples[patient_id].append(index)
            self.patient_ids.append(patient_id)

        self.discovery_stats.update(payload.get("discovery_statistics", {}))
        self.cache_metadata = payload
        if not self.samples:
            raise ValueError(f"Input cache contains no patients: {index_path}")


    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        source, label, patient_id = self.samples[idx]
        if idx in self.cache_files:
            rendered = np.load(self.cache_files[idx], mmap_mode="r", allow_pickle=False)
        else:
            rendered = render_windowed_patient(
                source,
                input_size=self.input_size,
                window_settings=self.window_settings,
            )

        expected_shape = (self.slices_per_patient, self.input_size, self.input_size, 3)
        if rendered.shape != expected_shape or rendered.dtype != np.uint8:
            raise ValueError(
                f"Invalid patient input for {patient_id}: shape={rendered.shape}, "
                f"dtype={rendered.dtype}; expected shape={expected_shape}, dtype=uint8"
            )
        if self.input_view != "triwindow":
            channel = {"lung": 0, "mediastinal": 1, "bone": 2}[self.input_view]
            rendered = np.repeat(rendered[..., channel : channel + 1], 3, axis=-1)
        slice_images = [Image.fromarray(np.asarray(image)) for image in rendered]

        if self.transform:
            transformed_slices = [self.transform(img) for img in slice_images]
        else:
            transformed_slices = [transforms.ToTensor()(img) for img in slice_images]

        return transformed_slices, label, patient_id


def slice_collate_fn(batch):
    """Stack patient bags into (batch, slices, channels, height, width)."""
    slices_list, labels, patient_ids = zip(*batch)
    batch_slices = [torch.stack(slices) for slices in slices_list]
    return torch.stack(batch_slices), torch.tensor(labels, dtype=torch.long), patient_ids
