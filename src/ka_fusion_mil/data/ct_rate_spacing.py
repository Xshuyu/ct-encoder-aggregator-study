"""Aggregate-only CT-RATE acquisition-geometry intake.

The official CT-RATE metadata tables carry the physical z-spacing that the
RadGenome cache does not preserve (its NIfTI header records a placeholder
``pixdim`` of ``(1, 1, 1)``).  This module joins that geometry onto the frozen
volume names so that axial position can be expressed in millimetres rather than
in instance rank.

.. warning::
   These figures describe the **released series**, not the cached arrays.  The
   RadGenome mirror resamples volumes to a fixed 3.0 mm section spacing
   (interquartile ratio 1.01 across all 23,559 paired volumes), so released
   ``ZSpacing`` must never be used to describe, stratify, or condition on the
   geometry of the cache.  See ``CT_RATE_CACHED_GEOMETRY_CORRECTION.md``.

Nothing here reads a label, a prediction, or an official validation partition,
and no per-volume row is ever returned to a caller that only asks for a summary.
"""

from __future__ import annotations

import csv
import statistics
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .ct_rate_cross_task import (
    CtRateIntakeError,
    normalize_volume_name,
    sha256_file,
)

#: The cache renders a centred contiguous slab, so the distance between two
#: neighbouring instances equals the acquisition z-spacing exactly.
CACHE_SLICE_COUNT = 55

REQUIRED_COLUMNS = ("VolumeName", "ZSpacing", "NumberofSlices", "XYSpacing")


def _require(value: bool, check: str) -> None:
    if not value:
        raise CtRateIntakeError(check)


@dataclass(frozen=True)
class VolumeGeometry:
    """Physical acquisition geometry for a single cached volume."""

    z_spacing_mm: float
    num_slices: int

    @property
    def bag_extent_mm(self) -> float:
        """Anatomical extent covered by the cached centred slab."""

        return self.z_spacing_mm * CACHE_SLICE_COUNT

    @property
    def series_extent_mm(self) -> float:
        return self.z_spacing_mm * self.num_slices


def load_ct_rate_geometry_csv(
    path: str | Path,
    *,
    expected_prefix: str,
) -> tuple[dict[str, VolumeGeometry], int]:
    """Load one official metadata table keyed by normalized volume name.

    A handful of released rows carry a blank ``ZSpacing``.  Those volumes are
    returned as an explicit count rather than dropped silently, because a
    physically conditioned model must declare which volumes it cannot place.
    """

    _require(expected_prefix in {"train", "valid"}, "expected_prefix")
    rows: dict[str, VolumeGeometry] = {}
    seen: set[str] = set()
    missing = 0
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = tuple(reader.fieldnames or ())
        for column in REQUIRED_COLUMNS:
            _require(column in fields, f"missing_column_{column}")
        for row in reader:
            name = normalize_volume_name(row["VolumeName"])
            _require(name.startswith(expected_prefix + "_"), "official_split_prefix")
            _require(name not in seen, "duplicate_volume_name")
            seen.add(name)
            raw_spacing = str(row["ZSpacing"]).strip()
            raw_slices = str(row["NumberofSlices"]).strip()
            if not raw_spacing or not raw_slices:
                missing += 1
                continue
            z_spacing = float(raw_spacing)
            num_slices = int(float(raw_slices))
            _require(z_spacing > 0.0, "non_positive_z_spacing")
            _require(num_slices >= CACHE_SLICE_COUNT, "series_shorter_than_cache_slab")
            rows[name] = VolumeGeometry(z_spacing_mm=z_spacing, num_slices=num_slices)
    _require(bool(rows), "empty_metadata_file")
    return rows, missing


def centred_axial_positions_mm(
    geometry: VolumeGeometry,
    *,
    slices: int = CACHE_SLICE_COUNT,
) -> np.ndarray:
    """Return millimetre offsets of the cached slab, centred on its midpoint.

    Mirrors :func:`ka_fusion_mil.data.radgenome.centered_slice_indices`: the
    cache keeps ``slices`` contiguous sections, so offsets are a uniform ramp of
    step ``z_spacing_mm``.  Centring makes the encoding invariant to where the
    slab sits inside the series, which is what the frozen index-based encoding
    already assumes.
    """

    _require(slices >= 1, "non_positive_slice_count")
    ramp = np.arange(slices, dtype=np.float64)
    ramp -= ramp.mean()
    return ramp * float(geometry.z_spacing_mm)


def axial_positions_for_indices(
    geometry: VolumeGeometry,
    indices: np.ndarray,
    *,
    reference_extent_mm: float,
) -> np.ndarray:
    """Physically normalized positions for an arbitrary subset of the slab.

    ``indices`` are positions inside the cached ``CACHE_SLICE_COUNT`` slab, so a
    strided subset keeps the slab's full extent while a contiguous subset keeps
    only part of it.  Centring uses the slab midpoint rather than the subset
    midpoint, so the two selections stay on a common physical frame.
    """

    _require(reference_extent_mm > 0.0, "non_positive_reference_extent")
    order = np.asarray(indices, dtype=np.float64)
    _require(order.ndim == 1 and order.size > 0, "empty_index_selection")
    centre = 0.5 * (CACHE_SLICE_COUNT - 1)
    millimetres = (order - centre) * float(geometry.z_spacing_mm)
    return millimetres / (0.5 * float(reference_extent_mm))


def normalized_axial_positions(
    geometry: VolumeGeometry,
    *,
    slices: int = CACHE_SLICE_COUNT,
    reference_extent_mm: float,
) -> np.ndarray:
    """Map physical offsets onto the ``[-1, 1]`` range used by the encoder.

    ``reference_extent_mm`` is a single cohort-level constant, so a bag acquired
    at a coarse z-spacing spans a proportionally wider slice of the range than a
    fine-spacing bag.  That contrast is precisely what the index-based encoding
    discards, and it must never be derived from a held-out partition.
    """

    _require(reference_extent_mm > 0.0, "non_positive_reference_extent")
    positions = centred_axial_positions_mm(geometry, slices=slices)
    return positions / (0.5 * float(reference_extent_mm))


def summarize_geometry(
    geometries: dict[str, VolumeGeometry],
) -> dict[str, object]:
    """Return aggregate-only geometry statistics with no volume name attached."""

    _require(bool(geometries), "empty_geometry_set")
    spacings = sorted(g.z_spacing_mm for g in geometries.values())
    extents = sorted(g.bag_extent_mm for g in geometries.values())
    series = sorted(g.series_extent_mm for g in geometries.values())

    def _quantile(values: list[float], fraction: float) -> float:
        if len(values) == 1:
            return float(values[0])
        position = fraction * (len(values) - 1)
        low = int(np.floor(position))
        high = int(np.ceil(position))
        weight = position - low
        return float(values[low] * (1.0 - weight) + values[high] * weight)

    regimes: dict[str, int] = {}
    for value in spacings:
        key = f"{value:.2f}"
        regimes[key] = regimes.get(key, 0) + 1
    dominant = sorted(regimes.items(), key=lambda item: (-item[1], item[0]))[:6]

    return {
        "volumes": len(geometries),
        "cache_slice_count": CACHE_SLICE_COUNT,
        "sampling_rule": "centred_contiguous",
        "z_spacing_mm": {
            "min": float(spacings[0]),
            "p05": _quantile(spacings, 0.05),
            "p25": _quantile(spacings, 0.25),
            "median": float(statistics.median(spacings)),
            "p75": _quantile(spacings, 0.75),
            "p95": _quantile(spacings, 0.95),
            "max": float(spacings[-1]),
            "distinct_values": len(regimes),
            "interquartile_ratio": _quantile(spacings, 0.75) / _quantile(spacings, 0.25),
            "p05_p95_ratio": _quantile(spacings, 0.95) / _quantile(spacings, 0.05),
        },
        "bag_extent_mm": {
            "p05": _quantile(extents, 0.05),
            "median": float(statistics.median(extents)),
            "p95": _quantile(extents, 0.95),
            "p05_p95_ratio": _quantile(extents, 0.95) / _quantile(extents, 0.05),
        },
        "series_extent_mm": {
            "p05": _quantile(series, 0.05),
            "median": float(statistics.median(series)),
            "p95": _quantile(series, 0.95),
        },
        "median_cached_fraction_of_series": float(
            statistics.median(extents) / statistics.median(series)
        ),
        "dominant_regimes": [
            {
                "z_spacing_mm": float(value),
                "volumes": count,
                "fraction": count / len(geometries),
                "bag_extent_mm": float(value) * CACHE_SLICE_COUNT,
            }
            for value, count in ((float(k), v) for k, v in dominant)
        ],
    }


def load_and_summarize(
    train_metadata: str | Path,
    validation_metadata: str | Path,
    *,
    cohort_volume_names: set[str] | None = None,
) -> dict[str, object]:
    """Load both official tables and return an aggregate-only audit record.

    ``cohort_volume_names`` restricts an additional section to the volumes that
    were actually cached and used.  The released tables cover more volumes than
    the cache admits, and their spacing distributions differ, so any statement
    about the study cohort must come from the restricted section.
    """

    train, train_missing = load_ct_rate_geometry_csv(
        train_metadata, expected_prefix="train"
    )
    validation, validation_missing = load_ct_rate_geometry_csv(
        validation_metadata, expected_prefix="valid"
    )
    overlap = set(train) & set(validation)
    _require(not overlap, "official_partition_overlap")
    combined = {**train, **validation}
    return {
        "protocol": "ct-rate-acquisition-geometry-audit",
        "schema_version": 1,
        "contains_identifiers": False,
        "predictions_exported": False,
        "source_sha256": {
            "train_metadata": sha256_file(train_metadata),
            "validation_metadata": sha256_file(validation_metadata),
        },
        "volumes_without_released_geometry": {
            "official_training": train_missing,
            "official_validation": validation_missing,
        },
        "official_training": summarize_geometry(train),
        "official_validation": summarize_geometry(validation),
        "combined": summarize_geometry(combined),
        **_cohort_section(combined, cohort_volume_names),
    }


def _cohort_section(
    combined: dict[str, VolumeGeometry],
    cohort_volume_names: set[str] | None,
) -> dict[str, object]:
    if cohort_volume_names is None:
        return {}
    unreleased = sorted(cohort_volume_names - set(combined))
    cohort = {
        name: geometry
        for name, geometry in combined.items()
        if name in cohort_volume_names
    }
    _require(bool(cohort), "empty_cohort_intersection")
    return {
        "cached_cohort": {
            "requested_volumes": len(cohort_volume_names),
            "volumes_absent_from_released_metadata": len(unreleased),
            **summarize_geometry(cohort),
        }
    }


#: Selections that hold the instance count fixed while trading anatomical
#: extent against sampling density inside the frozen slab.
SLICE_SELECTIONS: dict[str, np.ndarray] = {
    "full": np.arange(CACHE_SLICE_COUNT, dtype=np.int64),
    "sparse_extent": np.arange(0, CACHE_SLICE_COUNT, 2, dtype=np.int64),
    "dense_centre": np.arange(
        (CACHE_SLICE_COUNT - len(range(0, CACHE_SLICE_COUNT, 2))) // 2,
        (CACHE_SLICE_COUNT - len(range(0, CACHE_SLICE_COUNT, 2))) // 2
        + len(range(0, CACHE_SLICE_COUNT, 2)),
        dtype=np.int64,
    ),
}


def slice_selection(name: str) -> np.ndarray:
    _require(name in SLICE_SELECTIONS, "slice_selection")
    return SLICE_SELECTIONS[name].copy()


__all__ = [
    "CACHE_SLICE_COUNT",
    "SLICE_SELECTIONS",
    "VolumeGeometry",
    "axial_positions_for_indices",
    "centred_axial_positions_mm",
    "slice_selection",
    "load_and_summarize",
    "load_ct_rate_geometry_csv",
    "normalized_axial_positions",
    "summarize_geometry",
]
