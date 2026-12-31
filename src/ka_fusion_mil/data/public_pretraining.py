"""Controlled intake for public CT data used only for domain pretraining."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from .dataset import (
    DEFAULT_WINDOW_SETTINGS,
    _natural_key,
    render_windowed_patient,
    select_patient_dicom_files,
)


PUBLIC_DATASET_NAME = "COVID-CT-MD"
PUBLIC_DATASET_DOI = "10.6084/m9.figshare.12991592.v1"
PUBLIC_DATA_PAPER_DOI = "10.1038/s41597-021-00900-3"
PUBLIC_DATA_LICENSE = "CC0-1.0"
PUBLIC_ARCHIVE_BYTES = 11_273_767_727
PUBLIC_ARCHIVE_MD5 = "7cd2a4fdc7b1348c093b9a384d4b2240"
PUBLIC_PRETRAINING_SEED = 20_260_804
PUBLIC_CLASS_DIRECTORIES = {
    "COVID-19 subjects": (0, "covid19"),
    "Cap subjects": (1, "cap"),
    "Normal subjects": (2, "normal"),
}
PUBLIC_FULL_CLASS_DIRECTORIES = {
    "COVID-19 Cases": (0, "covid19"),
    "Cap Cases": (1, "cap"),
    "Normal Cases": (2, "normal"),
}
PUBLIC_CLASS_DIRECTORY_LAYOUTS = (
    PUBLIC_CLASS_DIRECTORIES,
    PUBLIC_FULL_CLASS_DIRECTORIES,
)
PUBLIC_EXPECTED_CLASS_COUNTS = {"covid19": 169, "cap": 60, "normal": 76}
PUBLIC_AUTHOR_SAMPLE_CLASS_COUNTS = {"covid19": 2, "cap": 2, "normal": 2}

ALLOWED_PUBLIC_DATA_ROLES = frozenset(
    {"infection_domain_pretraining", "out_of_domain_robustness"}
)


@dataclass(frozen=True)
class PublicCTSample:
    """One de-identified public patient bag."""

    patient_id: str
    label: int
    class_name: str
    dcm_paths: tuple[Path, ...]


def validate_public_data_role(role: str) -> str:
    """Fail closed when heterogeneous public labels are misused as Gram labels."""
    if role not in ALLOWED_PUBLIC_DATA_ROLES:
        allowed = ", ".join(sorted(ALLOWED_PUBLIC_DATA_ROLES))
        raise ValueError(
            f"COVID-CT-MD role {role!r} is not allowed; choose from {allowed}. "
            "Its CAP labels do not establish Gram-positive/Gram-negative status."
        )
    return role


def _center_slice(paths: list[Path], slices_per_patient: int) -> tuple[Path, ...]:
    middle = len(paths) // 2
    start = max(0, middle - slices_per_patient // 2)
    return tuple(paths[start : start + slices_per_patient])


def _select_public_class_layout(root: Path) -> dict[str, tuple[int, str]]:
    matches = [
        layout
        for layout in PUBLIC_CLASS_DIRECTORY_LAYOUTS
        if all((root / directory).is_dir() for directory in layout)
    ]
    if not matches:
        expected = " or ".join(
            "{" + ", ".join(layout) + "}" for layout in PUBLIC_CLASS_DIRECTORY_LAYOUTS
        )
        raise FileNotFoundError(
            f"Missing public class directory layout under {root}; expected {expected}"
        )
    if len(matches) != 1:
        raise ValueError(f"Ambiguous public class directory layouts under {root}")
    return matches[0]

def discover_public_ct_samples(
    root_dir: str | Path,
    *,
    slices_per_patient: int = 55,
    series_policy: str = "largest",
    dicom_sort: str = "metadata",
) -> tuple[list[PublicCTSample], Counter]:
    """Discover COVID-CT-MD without changing its files or target labels."""
    if slices_per_patient < 1:
        raise ValueError("slices_per_patient must be positive")
    root = Path(root_dir).expanduser().resolve()
    samples: list[PublicCTSample] = []
    statistics: Counter = Counter()
    seen_patient_ids: set[str] = set()

    class_directories = _select_public_class_layout(root)
    for directory_name, (label, class_name) in class_directories.items():
        class_path = root / directory_name
        patient_dirs = sorted(
            (path for path in class_path.iterdir() if path.is_dir()),
            key=_natural_key,
        )
        statistics[f"{class_name}_patient_dirs"] = len(patient_dirs)
        for patient_path in patient_dirs:
            patient_id = patient_path.name
            identity_key = patient_id.casefold()
            if identity_key in seen_patient_ids:
                raise ValueError(f"Duplicate public patient identifier: {patient_id}")
            seen_patient_ids.add(identity_key)
            paths, series_count, _ = select_patient_dicom_files(
                patient_path,
                series_policy=series_policy,
                sort_mode=dicom_sort,
            )
            if series_count > 1:
                statistics["multi_series_patients"] += 1
            if len(paths) < slices_per_patient:
                statistics[f"{class_name}_insufficient_slices"] += 1
                continue
            samples.append(
                PublicCTSample(
                    patient_id=patient_id,
                    label=label,
                    class_name=class_name,
                    dcm_paths=_center_slice(paths, slices_per_patient),
                )
            )
            statistics[f"{class_name}_eligible"] += 1

    if not samples:
        raise ValueError(f"No eligible COVID-CT-MD patients found under {root}")
    return samples, statistics


def split_public_pretraining_samples(
    samples: list[PublicCTSample],
    *,
    validation_fraction: float = 0.2,
    seed: int = PUBLIC_PRETRAINING_SEED,
) -> tuple[list[PublicCTSample], list[PublicCTSample]]:
    """Create a deterministic stratified patient-level pretraining split."""
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between zero and one")
    grouped: dict[int, list[PublicCTSample]] = defaultdict(list)
    for sample in samples:
        grouped[sample.label].append(sample)
    if set(grouped) != {0, 1, 2}:
        raise ValueError("Public pretraining requires all three COVID-CT-MD classes")

    rng = np.random.default_rng(seed)
    training: list[PublicCTSample] = []
    validation: list[PublicCTSample] = []
    for label in sorted(grouped):
        group = sorted(grouped[label], key=lambda sample: sample.patient_id.casefold())
        if len(group) < 2:
            raise ValueError(f"Class {label} needs at least two patients for splitting")
        order = rng.permutation(len(group))
        validation_count = min(
            len(group) - 1,
            max(1, int(round(len(group) * validation_fraction))),
        )
        validation_indices = set(int(index) for index in order[:validation_count])
        for index, sample in enumerate(group):
            (validation if index in validation_indices else training).append(sample)
    return training, validation

def validate_public_cohort_identity(
    samples: list[PublicCTSample], *, author_sample: bool = False
) -> str:
    """Require the exact official full cohort or exact author-repository sample."""
    observed = dict(Counter(sample.class_name for sample in samples))
    expected = (
        PUBLIC_AUTHOR_SAMPLE_CLASS_COUNTS
        if author_sample
        else PUBLIC_EXPECTED_CLASS_COUNTS
    )
    if observed != expected:
        scope = "author sample" if author_sample else "full public cohort"
        raise ValueError(
            f"COVID-CT-MD {scope} count mismatch: observed={observed}, expected={expected}"
        )
    return "author_repository_sample" if author_sample else "full_public_cohort"


def aggregate_public_cohort(
    samples: list[PublicCTSample],
    statistics: Counter,
    *,
    slices_per_patient: int,
    input_size: int,
    role: str = "infection_domain_pretraining",
    scope: str = "full_public_cohort",
) -> dict:
    """Return a distributable aggregate record with no patient identifiers."""
    validate_public_data_role(role)
    fingerprint_rows = sorted(
        f"{sample.class_name}:{sample.patient_id}" for sample in samples
    )
    counts = Counter(sample.class_name for sample in samples)
    return {
        "schema_version": 1,
        "dataset": PUBLIC_DATASET_NAME,
        "dataset_doi": PUBLIC_DATASET_DOI,
        "data_paper_doi": PUBLIC_DATA_PAPER_DOI,
        "license": PUBLIC_DATA_LICENSE,
        "official_archive": {
            "bytes": PUBLIC_ARCHIVE_BYTES,
            "md5": PUBLIC_ARCHIVE_MD5,
        },
        "role": role,
        "scope": scope,
        "prohibited_claim": "Gram-positive/Gram-negative external validation",
        "configuration": {
            "slices_per_patient": int(slices_per_patient),
            "input_size": int(input_size),
            "series_policy": "largest",
            "dicom_sort": "metadata",
            "window_settings": {
                key: list(value) for key, value in DEFAULT_WINDOW_SETTINGS.items()
            },
            "split_seed": PUBLIC_PRETRAINING_SEED,
            "validation_fraction": 0.2,
        },
        "eligible_patients": len(samples),
        "eligible_class_counts": dict(sorted(counts.items())),
        "discovery_statistics": dict(sorted(statistics.items())),
        "cohort_fingerprint_sha256": hashlib.sha256(
            "\n".join(fingerprint_rows).encode("utf-8")
        ).hexdigest(),
        "contains_patient_identifiers": False,
    }


class PublicCTPretrainingDataset(Dataset):
    """Render fixed COVID-CT-MD patient bags with the study's three CT windows."""

    def __init__(self, samples, transform=None, input_size: int = 224, cache_dir=None):
        self.samples = list(samples)
        self.transform = transform
        self.input_size = int(input_size)
        self.cache_dir = (
            None if cache_dir is None else Path(cache_dir).expanduser().resolve()
        )
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        if not self.samples:
            raise ValueError("PublicCTPretrainingDataset requires at least one sample")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        cache_path = None
        if self.cache_dir is not None:
            identity = "\n".join(
                [sample.class_name, sample.patient_id, str(self.input_size)]
                + [str(path) for path in sample.dcm_paths]
            )
            cache_path = self.cache_dir / (
                hashlib.sha256(identity.encode("utf-8")).hexdigest() + ".npy"
            )
        if cache_path is not None and cache_path.is_file():
            rendered = np.load(cache_path, allow_pickle=False)
        else:
            rendered = render_windowed_patient(
                sample.dcm_paths,
                input_size=self.input_size,
                window_settings=DEFAULT_WINDOW_SETTINGS,
            )
            if cache_path is not None:
                temporary = cache_path.with_suffix(".tmp.npy")
                np.save(temporary, rendered, allow_pickle=False)
                temporary.replace(cache_path)
        expected = (len(sample.dcm_paths), self.input_size, self.input_size, 3)
        if rendered.shape != expected or rendered.dtype != np.uint8:
            raise ValueError(
                f"Invalid public patient input: shape={rendered.shape}, "
                f"dtype={rendered.dtype}; expected {expected}, uint8"
            )
        convert = self.transform or transforms.ToTensor()
        slices = [convert(Image.fromarray(image)) for image in rendered]
        return slices, sample.label, sample.patient_id


def public_cohort_json(payload: dict) -> str:
    """Serialize the aggregate record deterministically."""
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
