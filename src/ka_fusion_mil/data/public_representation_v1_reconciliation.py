"""Aggregate-only patient/split reconciliation for public representation V1."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path, PurePosixPath

from .radgenome import RADGENOME_REVISION, RadGenomeVolume, load_radgenome_repository_metadata

AUDIT_SHA256 = "0d9aba1c1de22eae899ccd30256bb87c2934ef481fe769967ab5c08979e3ba62"
METADATA_SHA256 = "f74f980a20f1a4680f670fdb403e359949454083ef05cb002774da68767f5f05"
SPLIT_SALT = "public-representation-v1-20260810"
EXPECTED_SPLIT_VOLUMES = {"training": 24_129, "validation": 1_564}
RECONCILIATION_SHA256 = "87cdda90a0d46373ce3256ae48ef7a5e33f681dabc2aaabcbed33001ef791de4"


class ReconciliationError(ValueError):
    """A fail-closed reconciliation error safe for aggregate reporting."""


def _require(condition: bool, check: str) -> None:
    if not condition:
        raise ReconciliationError(check)


def sha256_file(path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def patient_key_from_repository_path(repository_path: str, split: str) -> str:
    """Derive the official CT-RATE patient token without returning it in audits."""

    path = PurePosixPath(repository_path)
    _require(split in {"training", "validation"}, "official_split")
    prefix = "train" if split == "training" else "valid"
    _require(path.suffixes[-2:] == [".nii", ".gz"], "repository_suffix")
    stem = path.name[:-7]
    parts = stem.split("_")
    _require(len(parts) >= 4 and parts[0] == prefix, "volume_name_schema")
    _require(parts[1].isdigit(), "patient_token_schema")
    _require(parts[-1].isdigit(), "examination_token_schema")
    # CT-RATE VolumeName is <split>_<patient number>_<study token>_<exam number>.
    # The split prefix is retained so identically numbered train/valid patients
    # cannot be conflated before the explicit overlap audit.
    return f"{prefix}_{parts[1]}"


def _component_digest(members: list[str]) -> str:
    return hashlib.sha256((SPLIT_SALT + "\0" + "\0".join(members)).encode()).hexdigest()


def reconcile_representation_records(
    rows: Iterable[tuple[str, str, str, str]],
) -> tuple[dict[str, str], dict]:
    """Reconcile `(patient, split, status, source_sha256)` rows in memory.

    The first return value is intake-internal. Only the aggregate second value
    is eligible for serialization.
    """

    normalized = list(rows)
    _require(bool(normalized), "empty_records")
    patients_by_split: dict[str, set[str]] = defaultdict(set)
    source_patients: dict[str, set[str]] = defaultdict(set)
    status_counts: Counter[str] = Counter()
    patient_volume_counts: Counter[str] = Counter()
    completed_training_patients: set[str] = set()
    validation_completed = 0
    canonical: list[tuple[str, str, str, str]] = []

    for patient, split, status, source_sha256 in normalized:
        _require(patient and split in EXPECTED_SPLIT_VOLUMES, "record_schema")
        _require(status in {"completed", "skipped_insufficient_depth"}, "record_status")
        _require(
            len(source_sha256) == 64
            and all(character in "0123456789abcdef" for character in source_sha256),
            "source_sha256",
        )
        patients_by_split[split].add(patient)
        source_patients[source_sha256].add(patient)
        status_counts[status] += 1
        patient_volume_counts[patient] += 1
        if split == "training" and status == "completed":
            completed_training_patients.add(patient)
        if split == "validation" and status == "completed":
            validation_completed += 1
        canonical.append((patient, split, status, source_sha256))

    overlap = patients_by_split["training"] & patients_by_split["validation"]
    _require(not overlap, "official_split_patient_overlap")
    duplicate_components = [patients for patients in source_patients.values() if len(patients) > 1]
    cross_split_duplicates = sum(
        bool(component & patients_by_split["training"])
        and bool(component & patients_by_split["validation"])
        for component in duplicate_components
    )
    _require(cross_split_duplicates == 0, "cross_split_source_duplicate")
    _require(validation_completed >= 0, "validation_count")

    # Exact-source duplicate-connected patients are indivisible. Build a small
    # union-find without exporting any member.
    parent = {patient: patient for patient in completed_training_patients}

    def find(patient: str) -> str:
        while parent[patient] != patient:
            parent[patient] = parent[parent[patient]]
            patient = parent[patient]
        return patient

    def union(first: str, second: str) -> None:
        left, right = find(first), find(second)
        if left != right:
            parent[max(left, right)] = min(left, right)

    for component in duplicate_components:
        admitted = sorted(component & completed_training_patients)
        for patient in admitted[1:]:
            union(admitted[0], patient)
    groups: dict[str, list[str]] = defaultdict(list)
    for patient in sorted(completed_training_patients):
        groups[find(patient)].append(patient)

    target_selection = round(len(completed_training_patients) * 0.10)
    selection_count = 0
    assignment: dict[str, str] = {}
    ordered_groups = sorted(
        (sorted(members) for members in groups.values()),
        key=lambda members: (_component_digest(members), members),
    )
    for members in ordered_groups:
        train_deficit = (len(completed_training_patients) - target_selection) - (
            len(assignment) - selection_count
        )
        selection_deficit = target_selection - selection_count
        split = "selection" if selection_deficit > train_deficit else "representation_training"
        for patient in members:
            assignment[patient] = split
        if split == "selection":
            selection_count += len(members)

    fingerprint = hashlib.sha256(
        json.dumps(sorted(assignment.items()), separators=(",", ":")).encode()
    ).hexdigest()
    audit = {
        "schema_version": 1,
        "audit_name": "public_representation_v1_patient_split_reconciliation",
        "audit_status": "passed",
        "repository_revision": RADGENOME_REVISION,
        "split_salt": SPLIT_SALT,
        "official_volume_counts": dict(sorted(Counter(split for _, split, _, _ in normalized).items())),
        "status_counts": dict(sorted(status_counts.items())),
        "official_patient_counts": {
            split: len(patients_by_split[split]) for split in ("training", "validation")
        },
        "official_split_patient_overlap_count": 0,
        "exact_source_duplicate_group_count": len(duplicate_components),
        "cross_split_exact_source_duplicate_group_count": 0,
        "maximum_volumes_per_patient": max(patient_volume_counts.values()),
        "representation_patient_counts": {
            "training": sum(value == "representation_training" for value in assignment.values()),
            "selection": sum(value == "selection" for value in assignment.values()),
        },
        "representation_split_assignment_sha256": fingerprint,
        "official_validation_completed_volume_count": validation_completed,
        "official_validation_used_for_representation": False,
        "contains_identifiers": False,
        "target_task_labels_used": False,
        "authorizes_label_access": False,
        "scientific_result": False,
    }
    return assignment, audit


def reconcile_public_representation_v1(
    *,
    repository_metadata: str | Path,
    cache_root: str | Path,
    cache_audit: str | Path,
) -> dict:
    """Run the full reconciliation from pinned metadata and read-only SQLite."""

    metadata_path = Path(repository_metadata).expanduser().resolve()
    cache_root = Path(cache_root).expanduser().resolve()
    audit_path = Path(cache_audit).expanduser().resolve()
    _require(sha256_file(metadata_path) == METADATA_SHA256, "repository_metadata_sha256")
    _require(sha256_file(audit_path) == AUDIT_SHA256, "cache_audit_sha256")
    audit_payload = json.loads(audit_path.read_text(encoding="utf-8"))
    _require(audit_payload.get("audit_status") == "passed", "cache_audit_status")
    _, volumes = load_radgenome_repository_metadata(metadata_path)
    volume_by_key = {volume.cache_key: volume for volume in volumes}
    _require(len(volume_by_key) == len(volumes), "cache_key_uniqueness")

    state_path = cache_root / "build_state.sqlite3"
    connection = sqlite3.connect(state_path.resolve().as_uri() + "?mode=ro", uri=True)
    connection.execute("PRAGMA query_only=ON")
    try:
        records = connection.execute(
            "SELECT cache_key, split, status, record_json FROM volume_state ORDER BY ordinal"
        ).fetchall()
    finally:
        connection.close()
    _require(len(records) == len(volumes), "sqlite_volume_coverage")
    rows = []
    seen_keys: set[str] = set()
    for cache_key, split, status, record_json in records:
        key = str(cache_key)
        _require(key not in seen_keys and key in volume_by_key, "sqlite_cache_key_binding")
        seen_keys.add(key)
        volume: RadGenomeVolume = volume_by_key[key]
        _require(str(split) == volume.split, "sqlite_split_binding")
        payload = json.loads(str(record_json))
        _require(payload.get("source_sha256") == volume.sha256, "sqlite_source_binding")
        patient = patient_key_from_repository_path(volume.repository_path, volume.split)
        rows.append((patient, volume.split, str(status), volume.sha256))
    _require(seen_keys == set(volume_by_key), "manifest_sqlite_binding")
    _, result = reconcile_representation_records(rows)
    _require(result["official_volume_counts"] == EXPECTED_SPLIT_VOLUMES, "official_volume_counts")
    result["repository_metadata_sha256"] = METADATA_SHA256
    result["cache_completion_audit_sha256"] = AUDIT_SHA256
    return result


def load_reconciled_training_cache(
    *,
    repository_metadata: str | Path,
    cache_root: str | Path,
    cache_audit: str | Path,
    reconciliation_audit: str | Path,
) -> tuple[list[tuple[str, Path]], dict]:
    """Return internal `(partition, cache_path)` entries after all frozen gates.

    The paths and source identifiers returned here are runtime-only and must not
    be serialized. The second value is identifier-free aggregate evidence.
    """

    reconciliation_path = Path(reconciliation_audit).expanduser().resolve()
    _require(
        sha256_file(reconciliation_path) == RECONCILIATION_SHA256,
        "reconciliation_audit_sha256",
    )
    frozen_reconciliation = json.loads(reconciliation_path.read_text(encoding="utf-8"))
    _require(frozen_reconciliation.get("audit_status") == "passed", "reconciliation_status")

    observed_reconciliation = reconcile_public_representation_v1(
        repository_metadata=repository_metadata,
        cache_root=cache_root,
        cache_audit=cache_audit,
    )
    _require(observed_reconciliation == frozen_reconciliation, "reconciliation_drift")

    metadata_path = Path(repository_metadata).expanduser().resolve()
    cache_root_path = Path(cache_root).expanduser().resolve()
    _, volumes = load_radgenome_repository_metadata(metadata_path)
    volume_by_key = {volume.cache_key: volume for volume in volumes}
    state_path = cache_root_path / "build_state.sqlite3"
    connection = sqlite3.connect(state_path.resolve().as_uri() + "?mode=ro", uri=True)
    connection.execute("PRAGMA query_only=ON")
    try:
        records = connection.execute(
            "SELECT cache_key, split, status, record_json FROM volume_state ORDER BY ordinal"
        ).fetchall()
    finally:
        connection.close()

    reconciliation_rows: list[tuple[str, str, str, str]] = []
    completed_rows: list[tuple[str, str]] = []
    for cache_key, split, status, record_json in records:
        key = str(cache_key)
        _require(key in volume_by_key, "runtime_cache_key_binding")
        volume = volume_by_key[key]
        payload = json.loads(str(record_json))
        patient = patient_key_from_repository_path(volume.repository_path, volume.split)
        reconciliation_rows.append((patient, volume.split, str(status), volume.sha256))
        if str(status) == "completed" and volume.split == "training":
            _require(payload.get("cache_file") == f"samples/{key}.npy", "runtime_cache_file_binding")
            completed_rows.append((patient, key))

    assignment, recomputed = reconcile_representation_records(reconciliation_rows)
    _require(
        recomputed["representation_split_assignment_sha256"]
        == frozen_reconciliation["representation_split_assignment_sha256"],
        "runtime_assignment_drift",
    )
    runtime_entries: list[tuple[str, Path]] = []
    volume_counts: Counter[str] = Counter()
    for patient, cache_key in completed_rows:
        partition = assignment[patient]
        cache_path = cache_root_path / "samples" / f"{cache_key}.npy"
        _require(cache_path.is_file(), "runtime_cache_file_missing")
        runtime_entries.append((partition, cache_path))
        volume_counts[partition] += 1

    _require(bool(runtime_entries), "runtime_empty_training_cache")
    aggregate = {
        "representation_volume_counts": {
            "training": volume_counts["representation_training"],
            "selection": volume_counts["selection"],
        },
        "representation_patient_counts": frozen_reconciliation["representation_patient_counts"],
        "representation_split_assignment_sha256": frozen_reconciliation[
            "representation_split_assignment_sha256"
        ],
        "official_validation_used_for_representation": False,
        "contains_identifiers": False,
    }
    return runtime_entries, aggregate


def aggregate_failure(check: str) -> dict:
    return {
        "schema_version": 1,
        "audit_name": "public_representation_v1_patient_split_reconciliation",
        "audit_status": "failed",
        "failed_check": check,
        "contains_identifiers": False,
        "target_task_labels_used": False,
        "authorizes_label_access": False,
        "scientific_result": False,
    }


__all__ = [
    "ReconciliationError",
    "aggregate_failure",
    "load_reconciled_training_cache",
    "patient_key_from_repository_path",
    "reconcile_public_representation_v1",
    "reconcile_representation_records",
]
