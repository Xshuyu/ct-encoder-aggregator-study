"""Identifier-safe manifest checks for public patient-level CT benchmarks.

The validator may inspect identifiers in memory to detect leakage, but its
returned audit contains aggregate counts and a one-way fingerprint only.  It
therefore provides a safe boundary between dataset intake and experiment logs.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from typing import Literal, Sequence


TaskKind = Literal["binary", "multiclass", "multilabel"]
ALLOWED_TASK_KINDS = frozenset({"binary", "multiclass", "multilabel"})
ALLOWED_SPLITS = frozenset({"train", "development", "validation"})


@dataclass(frozen=True)
class PublicBenchmarkRecord:
    """One public examination and its patient-level split assignment."""

    record_key: str
    patient_key: str
    split: str
    label: int | tuple[int, ...]


def _validate_task(task_kind: str, num_classes: int) -> None:
    if task_kind not in ALLOWED_TASK_KINDS:
        raise ValueError(f"unsupported task kind: {task_kind}")
    if not isinstance(num_classes, int) or num_classes < 2:
        raise ValueError("num_classes must be an integer greater than one")
    if task_kind == "binary" and num_classes != 2:
        raise ValueError("binary tasks require exactly two classes")


def _validated_label(
    label: int | tuple[int, ...], task_kind: str, num_classes: int,
) -> int | tuple[int, ...]:
    if task_kind == "multilabel":
        if not isinstance(label, (tuple, list)) or len(label) != num_classes:
            raise ValueError("multilabel targets must have num_classes entries")
        normalized = tuple(label)
        if any(not isinstance(value, int) or value not in (0, 1) for value in normalized):
            raise ValueError("multilabel targets must contain only integer 0/1 values")
        return normalized
    if not isinstance(label, int) or isinstance(label, bool):
        raise ValueError("single-label targets must be integer class indices")
    if not 0 <= label < num_classes:
        raise ValueError("single-label target is outside the configured class range")
    return label


def audit_public_manifest(
    records: Sequence[PublicBenchmarkRecord],
    *,
    task_kind: TaskKind,
    num_classes: int,
) -> dict:
    """Validate a public benchmark manifest and return aggregates only.

    Patient keys must be confined to one split. Record keys must be unique.
    The returned mapping deliberately contains neither key nor row-level data.
    """

    _validate_task(task_kind, num_classes)
    if not records:
        raise ValueError("public benchmark manifest is empty")

    seen_records: set[str] = set()
    patient_splits: dict[str, str] = {}
    split_records: Counter[str] = Counter()
    split_patients: dict[str, set[str]] = defaultdict(set)
    single_counts: dict[str, Counter[int]] = defaultdict(Counter)
    positive_counts: dict[str, list[int]] = defaultdict(
        lambda: [0] * num_classes,
    )
    canonical_rows: list[tuple[str, str, str, int | tuple[int, ...]]] = []

    for record in records:
        if not record.record_key or not record.patient_key:
            raise ValueError("record and patient keys must be non-empty")
        if record.record_key in seen_records:
            raise ValueError("duplicate public benchmark record key")
        seen_records.add(record.record_key)
        if record.split not in ALLOWED_SPLITS:
            raise ValueError(f"unsupported split: {record.split}")

        previous_split = patient_splits.setdefault(record.patient_key, record.split)
        if previous_split != record.split:
            raise ValueError("patient leakage detected across public benchmark splits")

        label = _validated_label(record.label, task_kind, num_classes)
        split_records[record.split] += 1
        split_patients[record.split].add(record.patient_key)
        if task_kind == "multilabel":
            for index, value in enumerate(label):
                positive_counts[record.split][index] += value
        else:
            single_counts[record.split][label] += 1
        canonical_rows.append(
            (record.record_key, record.patient_key, record.split, label),
        )

    canonical = json.dumps(
        sorted(canonical_rows), separators=(",", ":"), ensure_ascii=True,
    ).encode("utf-8")
    audit: dict = {
        "schema_version": 1,
        "task_kind": task_kind,
        "num_classes": num_classes,
        "record_count": len(records),
        "patient_count": len(patient_splits),
        "split_record_counts": dict(sorted(split_records.items())),
        "split_patient_counts": {
            split: len(patients)
            for split, patients in sorted(split_patients.items())
        },
        "manifest_sha256": hashlib.sha256(canonical).hexdigest(),
        "contains_identifiers": False,
        "patient_overlap_count": 0,
    }
    if task_kind == "multilabel":
        audit["split_positive_counts"] = {
            split: counts for split, counts in sorted(positive_counts.items())
        }
    else:
        audit["split_class_counts"] = {
            split: [counts.get(index, 0) for index in range(num_classes)]
            for split, counts in sorted(single_counts.items())
        }
    return audit


__all__ = [
    "ALLOWED_SPLITS",
    "ALLOWED_TASK_KINDS",
    "PublicBenchmarkRecord",
    "TaskKind",
    "audit_public_manifest",
]
