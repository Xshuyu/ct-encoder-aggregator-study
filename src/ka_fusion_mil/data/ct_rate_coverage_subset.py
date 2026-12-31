"""Frozen subset rule for the CT-RATE axial-coverage study.

Re-streaming the whole cohort to render a second slice rule costs 1.17 TB of
transfer, so the coverage comparison runs on a subset.  The selection is a
deterministic rule rather than a stored list: the builder re-derives it, and the
frozen record keeps only the rule, the aggregate counts, and a fingerprint over
the sorted selection, so no volume identifier is ever published.

The official validation partition is excluded outright.  The comparison is
evaluated on the development partition, which keeps the one-shot official
validation budget intact.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import dataclass

from .ct_rate_cross_task import CtRateIntakeError, patient_key_from_volume_name
from .ct_rate_spacing import VolumeGeometry

SUBSET_SALT = "ct-rate-axial-coverage-20260816"
TRAINING_VOLUME_TARGET = 3000
EVALUATION_PARTITION = "development"


def _require(value: bool, check: str) -> None:
    if not value:
        raise CtRateIntakeError(check)


@dataclass(frozen=True)
class CoverageSubset:
    training: tuple[str, ...]
    evaluation: tuple[str, ...]

    @property
    def all_volumes(self) -> tuple[str, ...]:
        return tuple(sorted(self.training + self.evaluation))


def _patient_rank(patient: str) -> str:
    return hashlib.sha256(f"{SUBSET_SALT}:{patient}".encode()).hexdigest()


def select_coverage_subset(
    partitions: dict[str, list[str]],
    geometry: dict[str, VolumeGeometry],
    *,
    training_volume_target: int = TRAINING_VOLUME_TARGET,
) -> CoverageSubset:
    """Return the frozen subset: all evaluation volumes plus stratified training.

    Training volumes are drawn patient-disjointly and proportionally within each
    acquisition regime, so the subset keeps the cohort's spacing mix instead of
    drifting toward whichever regime happens to sort first.
    """

    _require(EVALUATION_PARTITION in partitions, "missing_evaluation_partition")
    _require(training_volume_target > 0, "non_positive_training_target")
    evaluation = tuple(sorted(partitions[EVALUATION_PARTITION]))
    _require(bool(evaluation), "empty_evaluation_partition")

    training = partitions.get("training", [])
    _require(bool(training), "empty_training_partition")
    missing = [name for name in training + list(evaluation) if name not in geometry]
    _require(not missing, "volumes_without_released_geometry")

    by_regime: dict[float, list[str]] = defaultdict(list)
    for name in training:
        by_regime[geometry[name].z_spacing_mm].append(name)

    total = len(training)
    selected: list[str] = []
    # Largest-remainder allocation keeps the regime mix and the total exact.
    quotas = {
        regime: training_volume_target * len(names) / total
        for regime, names in by_regime.items()
    }
    floors = {regime: int(quota) for regime, quota in quotas.items()}
    remainder = training_volume_target - sum(floors.values())
    ordered = sorted(quotas, key=lambda r: (-(quotas[r] - floors[r]), r))
    for regime in ordered[:remainder]:
        floors[regime] += 1

    for regime, names in by_regime.items():
        quota = min(floors[regime], len(names))
        if quota <= 0:
            continue
        # Rank whole patients so a patient never lands half in, half out.
        patients: dict[str, list[str]] = defaultdict(list)
        for name in names:
            patients[patient_key_from_volume_name(name)].append(name)
        taken: list[str] = []
        for patient in sorted(patients, key=_patient_rank):
            if len(taken) >= quota:
                break
            taken.extend(sorted(patients[patient]))
        selected.extend(taken[:quota] if len(taken) > quota else taken)

    return CoverageSubset(tuple(sorted(selected)), evaluation)


SELECTION_FRACTION = 0.15


def split_training_for_selection(
    training: tuple[str, ...],
    *,
    fraction: float = SELECTION_FRACTION,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Carve a patient-disjoint selection split out of the subset's training set.

    Checkpoint selection must never touch the evaluation partition, so the
    coverage comparison selects on held-out training patients and spends the
    evaluation partition exactly once, at the end.
    """

    _require(0.0 < fraction < 0.5, "selection_fraction")
    patients: dict[str, list[str]] = defaultdict(list)
    for name in training:
        patients[patient_key_from_volume_name(name)].append(name)
    ordered = sorted(patients, key=lambda p: _patient_rank(p + ":selection"))
    target = max(1, int(round(fraction * len(training))))
    selection: list[str] = []
    for patient in ordered:
        if len(selection) >= target:
            break
        selection.extend(sorted(patients[patient]))
    held = set(selection)
    fit = tuple(sorted(name for name in training if name not in held))
    _require(bool(fit) and bool(selection), "degenerate_selection_split")
    return fit, tuple(sorted(selection))


def subset_fingerprint(subset: CoverageSubset) -> str:
    digest = hashlib.sha256()
    for name in subset.all_volumes:
        digest.update(name.encode())
        digest.update(b"\n")
    return digest.hexdigest()


def summarize_subset(
    subset: CoverageSubset,
    geometry: dict[str, VolumeGeometry],
    partitions: dict[str, list[str]],
) -> dict[str, object]:
    """Aggregate-only description of the frozen subset."""

    def regime_counts(names: tuple[str, ...] | list[str]) -> dict[str, int]:
        counts: dict[str, int] = defaultdict(int)
        for name in names:
            counts[f"{geometry[name].z_spacing_mm:.2f}"] += 1
        return dict(sorted(counts.items(), key=lambda item: -item[1]))

    training_patients = {patient_key_from_volume_name(n) for n in subset.training}
    evaluation_patients = {patient_key_from_volume_name(n) for n in subset.evaluation}
    return {
        "salt": SUBSET_SALT,
        "evaluation_partition": EVALUATION_PARTITION,
        "official_validation_excluded": True,
        "training_volumes": len(subset.training),
        "evaluation_volumes": len(subset.evaluation),
        "total_streamed_volumes": len(subset.all_volumes),
        "training_patients": len(training_patients),
        "evaluation_patients": len(evaluation_patients),
        "patient_overlap": len(training_patients & evaluation_patients),
        "training_regime_counts": regime_counts(subset.training),
        "cohort_training_regime_counts": regime_counts(partitions["training"]),
        "evaluation_regime_counts": regime_counts(subset.evaluation),
        "subset_fingerprint_sha256": subset_fingerprint(subset),
    }


__all__ = [
    "EVALUATION_PARTITION",
    "SELECTION_FRACTION",
    "SUBSET_SALT",
    "TRAINING_VOLUME_TARGET",
    "CoverageSubset",
    "patient_key_from_volume_name",
    "select_coverage_subset",
    "split_training_for_selection",
    "subset_fingerprint",
    "summarize_subset",
]
