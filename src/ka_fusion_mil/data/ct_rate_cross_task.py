"""Aggregate-only CT-RATE label intake over the existing RadGenome cache."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sqlite3
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .radgenome import load_radgenome_repository_metadata

CT_RATE_REVISION = "deeca4d89e9f978d4d1bccd88a55071ddbb146bb"
DEVELOPMENT_SALT = "ct-rate-triwin-development-20260814"
NUM_LABELS = 18


class CtRateIntakeError(ValueError):
    pass


def _require(value: bool, check: str) -> None:
    if not value:
        raise CtRateIntakeError(check)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_volume_name(value: str) -> str:
    name = value.strip()
    if name.endswith(".nii.gz"):
        name = name[:-7]
    _require(
        re.fullmatch(r"(?:train|valid)_\d+_[A-Za-z0-9]+_\d+", name) is not None,
        "volume_name_schema",
    )
    return name


def patient_key_from_volume_name(volume_name: str) -> str:
    name = normalize_volume_name(volume_name)
    prefix, patient_number, *_ = name.split("_")
    return f"{prefix}_{patient_number}"


def load_ct_rate_label_csv(
    path: str | Path,
    *,
    expected_prefix: str,
) -> tuple[dict[str, np.ndarray], tuple[str, ...]]:
    """Load an official label table in memory without exporting row data."""

    _require(expected_prefix in {"train", "valid"}, "expected_prefix")
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = tuple(reader.fieldnames or ())
        _require("VolumeName" in fields, "volume_name_column")
        label_names = tuple(field for field in fields if field != "VolumeName")
        _require(len(label_names) == NUM_LABELS, "label_count")
        _require(len(set(label_names)) == NUM_LABELS, "duplicate_label_name")
        rows: dict[str, np.ndarray] = {}
        for row in reader:
            name = normalize_volume_name(row["VolumeName"])
            _require(name.startswith(expected_prefix + "_"), "official_split_prefix")
            _require(name not in rows, "duplicate_volume_name")
            values = []
            for label in label_names:
                value = str(row[label]).strip()
                _require(value in {"0", "1", "0.0", "1.0"}, "binary_label_schema")
                values.append(int(float(value)))
            rows[name] = np.asarray(values, dtype=np.uint8)
    _require(bool(rows), "empty_label_file")
    return rows, label_names


def iterative_patient_development_split(
    patient_labels: dict[str, np.ndarray],
    *,
    development_fraction: float = 0.10,
) -> tuple[dict[str, str], dict]:
    """Deterministic two-fold iterative multilabel patient stratification."""

    _require(bool(patient_labels), "empty_patient_labels")
    _require(0.0 < development_fraction < 0.5, "development_fraction")
    patients = sorted(patient_labels)
    matrix = np.stack([np.asarray(patient_labels[patient]) for patient in patients])
    _require(matrix.shape[1] == NUM_LABELS, "patient_label_width")
    _require(np.all((matrix == 0) | (matrix == 1)), "patient_label_binary")
    total = len(patients)
    development_target = round(total * development_fraction)
    split_targets = np.asarray([development_target, total - development_target], dtype=int)
    desired_samples = split_targets.astype(float)
    positives = matrix.sum(axis=0).astype(float)
    desired_labels = np.stack(
        (positives * development_fraction, positives * (1.0 - development_fraction))
    )
    assignment_index = np.full(total, -1, dtype=np.int8)
    remaining = np.ones(total, dtype=bool)
    assigned_counts = np.zeros(2, dtype=int)

    def patient_digest(index: int) -> str:
        return hashlib.sha256(
            (DEVELOPMENT_SALT + "\0" + patients[index]).encode()
        ).hexdigest()

    while True:
        remaining_positive_counts = matrix[remaining].sum(axis=0)
        available_labels = np.flatnonzero(remaining_positive_counts > 0)
        if len(available_labels) == 0:
            break
        label = min(
            available_labels,
            key=lambda index: (remaining_positive_counts[index], index),
        )
        candidates = np.flatnonzero(remaining & (matrix[:, label] == 1))
        for patient_index in sorted(candidates.tolist(), key=patient_digest):
            allowed = [
                split for split in (0, 1)
                if assigned_counts[split] < split_targets[split]
            ]
            _require(bool(allowed), "split_capacity")
            split = max(
                allowed,
                key=lambda value: (
                    desired_labels[value, label], desired_samples[value], -value
                ),
            )
            assignment_index[patient_index] = split
            remaining[patient_index] = False
            assigned_counts[split] += 1
            desired_samples[split] -= 1
            desired_labels[split] -= matrix[patient_index]

    for patient_index in sorted(np.flatnonzero(remaining).tolist(), key=patient_digest):
        allowed = [
            split for split in (0, 1)
            if assigned_counts[split] < split_targets[split]
        ]
        split = max(allowed, key=lambda value: (desired_samples[value], -value))
        assignment_index[patient_index] = split
        assigned_counts[split] += 1
        desired_samples[split] -= 1
    _require(np.all(assignment_index >= 0), "incomplete_assignment")
    _require(np.array_equal(assigned_counts, split_targets), "split_target_drift")

    assignment = {
        patient: ("development" if assignment_index[index] == 0 else "training")
        for index, patient in enumerate(patients)
    }
    development_mask = assignment_index == 0
    audit = {
        "patient_counts": {
            "training": int((~development_mask).sum()),
            "development": int(development_mask.sum()),
        },
        "patient_positive_counts": {
            "training": matrix[~development_mask].sum(axis=0).astype(int).tolist(),
            "development": matrix[development_mask].sum(axis=0).astype(int).tolist(),
        },
        "assignment_sha256": hashlib.sha256(
            json.dumps(sorted(assignment.items()), separators=(",", ":")).encode()
        ).hexdigest(),
        "salt": DEVELOPMENT_SALT,
        "contains_identifiers": False,
    }
    return assignment, audit


@dataclass(frozen=True)
class CtRateRuntimeEntry:
    partition: str
    cache_path: Path
    labels: np.ndarray
    #: Official volume name.  ``cache_path`` is named by content hash, so this
    #: is the only key that joins a runtime entry to the released metadata.
    volume_name: str = ""


def load_ct_rate_runtime_entries(
    *,
    repository_metadata: str | Path,
    cache_root: str | Path,
    training_labels_csv: str | Path,
    validation_labels_csv: str | Path,
) -> tuple[list[CtRateRuntimeEntry], dict]:
    """Join official labels to completed cache arrays and return aggregate audit."""

    training_rows, training_names = load_ct_rate_label_csv(
        training_labels_csv, expected_prefix="train"
    )
    validation_rows, validation_names = load_ct_rate_label_csv(
        validation_labels_csv, expected_prefix="valid"
    )
    _require(training_names == validation_names, "label_name_order")
    _, volumes = load_radgenome_repository_metadata(repository_metadata)
    volume_by_key = {volume.cache_key: volume for volume in volumes}
    volume_by_name = {
        normalize_volume_name(Path(volume.repository_path).name): volume for volume in volumes
    }
    _require(len(volume_by_name) == len(volumes), "manifest_volume_name_uniqueness")
    labels_by_name = {**training_rows, **validation_rows}
    _require(len(labels_by_name) == len(training_rows) + len(validation_rows), "cross_split_label_name")
    unmatched_labels = set(labels_by_name) - set(volume_by_name)
    manifest_only = set(volume_by_name) - set(labels_by_name)
    # CT-RATE v2 extends the official label tables beyond the older CT-RATE
    # image subset mirrored by the pinned RadGenome release.  Rows for those
    # newer images are expected to be absent from this image cache and must be
    # reported, not treated as a failed join.  Conversely, nearly every image
    # in the older pinned manifest must still have an official label.
    _require(bool(set(labels_by_name) & set(volume_by_name)), "empty_label_manifest_join")
    _require(len(manifest_only) <= 1, "manifest_only_volume_count")

    root = Path(cache_root).resolve()
    connection = sqlite3.connect(
        root.joinpath("build_state.sqlite3").as_uri() + "?mode=ro", uri=True
    )
    connection.execute("PRAGMA query_only=ON")
    try:
        state_rows = connection.execute(
            "SELECT cache_key, split, status, record_json FROM volume_state ORDER BY ordinal"
        ).fetchall()
    finally:
        connection.close()
    _require(len(state_rows) == len(volumes), "cache_state_coverage")

    completed = []
    completed_patient_vectors: dict[str, np.ndarray] = {}
    patient_official_split: dict[str, str] = {}
    status_counts: Counter[tuple[str, str]] = Counter()
    seen = set()
    for cache_key, split, status, record_json in state_rows:
        key = str(cache_key)
        _require(key in volume_by_key and key not in seen, "cache_key_binding")
        seen.add(key)
        volume = volume_by_key[key]
        _require(str(split) == volume.split, "cache_split_binding")
        status_counts[(volume.split, str(status))] += 1
        volume_name = normalize_volume_name(Path(volume.repository_path).name)
        if volume_name not in labels_by_name:
            continue
        expected_split = "training" if volume_name.startswith("train_") else "validation"
        _require(volume.split == expected_split, "label_manifest_split")
        patient = patient_key_from_volume_name(volume_name)
        _require(
            patient not in patient_official_split
            or patient_official_split[patient] == volume.split,
            "patient_official_split_overlap",
        )
        patient_official_split[patient] = volume.split
        labels = labels_by_name[volume_name]
        if str(status) == "completed":
            payload = json.loads(str(record_json))
            _require(payload.get("cache_file") == f"samples/{key}.npy", "cache_file_binding")
            if patient in completed_patient_vectors:
                completed_patient_vectors[patient] = np.maximum(
                    completed_patient_vectors[patient], labels
                )
            else:
                completed_patient_vectors[patient] = labels.copy()
            completed.append(
                (patient, volume.split, root / "samples" / f"{key}.npy", labels, volume_name)
            )
    _require(seen == set(volume_by_key), "cache_manifest_coverage")

    training_patient_labels = {
        patient: labels for patient, labels in completed_patient_vectors.items()
        if patient_official_split[patient] == "training"
    }
    validation_patients = {
        patient for patient in completed_patient_vectors
        if patient_official_split[patient] == "validation"
    }
    _require(
        not (set(training_patient_labels) & validation_patients),
        "official_patient_overlap",
    )
    assignment, split_audit = iterative_patient_development_split(training_patient_labels)
    runtime_entries = []
    volume_counts = Counter()
    volume_positives = defaultdict(lambda: np.zeros(NUM_LABELS, dtype=np.int64))
    for patient, official_split, cache_path, labels, volume_name in completed:
        partition = "validation" if official_split == "validation" else assignment[patient]
        runtime_entries.append(
            CtRateRuntimeEntry(partition, cache_path, labels, volume_name)
        )
        volume_counts[partition] += 1
        volume_positives[partition] += labels
    for partition in ("training", "development", "validation"):
        _require(volume_counts[partition] > 0, f"empty_{partition}")
        _require(
            np.all(volume_positives[partition] > 0)
            and np.all(volume_positives[partition] < volume_counts[partition]),
            f"degenerate_labels_{partition}",
        )

    audit = {
        "schema_version": 1,
        "protocol": "ct-rate-triwin-cross-task-intake",
        "status": "passed",
        "ct_rate_revision": CT_RATE_REVISION,
        "label_file_sha256": {
            "training": sha256_file(training_labels_csv),
            "validation": sha256_file(validation_labels_csv),
        },
        "label_names": list(training_names),
        "label_count": NUM_LABELS,
        "official_label_row_counts": {
            "training": len(training_rows), "validation": len(validation_rows)
        },
        "manifest_volume_count": len(volumes),
        "manifest_only_volume_count": len(manifest_only),
        "label_manifest_join_counts": {
            "training": len(set(training_rows) & set(volume_by_name)),
            "validation": len(set(validation_rows) & set(volume_by_name)),
        },
        "label_rows_outside_pinned_image_manifest": {
            "training": len(set(training_rows) - set(volume_by_name)),
            "validation": len(set(validation_rows) - set(volume_by_name)),
            "total": len(unmatched_labels),
        },
        "cache_status_counts": {
            f"{split}_{status}": count
            for (split, status), count in sorted(status_counts.items())
        },
        "eligible_volume_counts": {
            partition: volume_counts[partition]
            for partition in ("training", "development", "validation")
        },
        "eligible_volume_positive_counts": {
            partition: volume_positives[partition].astype(int).tolist()
            for partition in ("training", "development", "validation")
        },
        "eligible_patient_counts_after_completed_cache_join": {
            "training": len(training_patient_labels),
            "validation": len(validation_patients),
        },
        "internal_split_audit": split_audit,
        "official_validation_used_for_representation": False,
        "official_validation_used_for_checkpoint_selection": False,
        "contains_identifiers": False,
        "scientific_result": False,
    }
    return runtime_entries, audit


__all__ = [
    "CT_RATE_REVISION",
    "CtRateIntakeError",
    "CtRateRuntimeEntry",
    "iterative_patient_development_split",
    "load_ct_rate_label_csv",
    "load_ct_rate_runtime_entries",
    "normalize_volume_name",
    "patient_key_from_volume_name",
]
