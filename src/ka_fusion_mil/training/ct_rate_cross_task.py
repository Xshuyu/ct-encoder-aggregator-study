"""Feature-bag training runner for the activated CT-RATE cross-task study."""

from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from ka_fusion_mil.data.ct_rate_cross_task import (
    CtRateRuntimeEntry,
    load_ct_rate_runtime_entries,
    normalize_volume_name,
)
from ka_fusion_mil.evaluation import count_parameters
from ka_fusion_mil.evaluation.public_benchmark import evaluate_multilabel
from ka_fusion_mil.external_baselines import build_public_feature_model, public_training_loss
from ka_fusion_mil.data.ct_rate_coverage_subset import (
    EVALUATION_PARTITION as COVERAGE_EVALUATION_PARTITION,
    split_training_for_selection,
)
from ka_fusion_mil.data.ct_rate_spacing import (
    VolumeGeometry,
    axial_positions_for_indices,
    load_ct_rate_geometry_csv,
    slice_selection,
)
from ka_fusion_mil.models.sequence_baselines import (
    SEQUENCE_BASELINES,
    build_sequence_baseline,
)
from ka_fusion_mil.models.triwin_context_mil import TriWinContextMIL
from ka_fusion_mil.training.public_v1 import EarliestBestCheckpoint
from ka_fusion_mil.utils import set_seed

PRIMARY_METHOD = "triwin_context_mil"
BASELINE_METHODS = ("mean_pooling", "gated_abmil", "transmil", "dtfd_mil")
#: Ordered-sequence operators sharing the primary pooling and head, so any
#: difference between them isolates the sequence operator itself.
SEQUENCE_METHODS = tuple(sorted(SEQUENCE_BASELINES))
METHODS = (PRIMARY_METHOD,) + BASELINE_METHODS + SEQUENCE_METHODS
#: What this study's own encoder emits. A cache built by another encoder
#: declares its own width in its audit, and that is what the run uses.
DEFAULT_FEATURE_DIM = 2048
PRIMARY_SEEDS = (7, 42, 2025)
CONTROL_SEED = 7
EPOCH_CAP = 120
PATIENCE = 25
BATCH_SIZE = 4
NUM_LABELS = 18


class CtRateRunError(RuntimeError):
    pass


def _require(value: bool, check: str) -> None:
    if not value:
        raise CtRateRunError(check)


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


#: Fixed constant used to map millimetres onto the encoder's [-1, 1] range.
#: It is a declared protocol number, never fitted and never derived from a
#: held-out partition, so physical conditioning cannot leak validation signal.
REFERENCE_EXTENT_MM = 100.0


class CtRateFeatureBagDataset(Dataset):
    def __init__(
        self,
        entries: list[CtRateRuntimeEntry],
        *,
        partition: str,
        feature_root: str | Path,
        geometry: dict[str, VolumeGeometry] | None = None,
        position_mode: str = "index",
        selection: str = "full",
        feature_dim: int = DEFAULT_FEATURE_DIM,
    ) -> None:
        root = Path(feature_root).resolve()
        # The width is a property of the cache, not of this study: a second
        # encoder emits a different one and the schema check must follow it.
        self.feature_dim = int(feature_dim)
        if position_mode not in {"index", "physical"}:
            raise ValueError("position_mode")
        if position_mode == "physical" and geometry is None:
            raise ValueError("physical_position_requires_geometry")
        self.position_mode = position_mode
        self.selection = slice_selection(selection)
        self.rows = tuple(
            (root / "features" / f"{entry.cache_path.stem}.npy", entry.labels.copy())
            for entry in entries if entry.partition == partition
        )
        if not self.rows:
            raise ValueError("empty CT-RATE partition")
        # cache_path is named by content hash, so geometry joins on volume_name.
        names = tuple(
            entry.volume_name for entry in entries if entry.partition == partition
        )
        if geometry is None:
            self.geometry: tuple[VolumeGeometry | None, ...] = (None,) * len(names)
        else:
            if not all(names):
                raise ValueError("runtime_entries_without_volume_name")
            # Fail loudly if the join key is ever swapped back to the content
            # hash: a hash does not parse as an official volume name, so this
            # turns a silent all-miss join into an immediate error.
            for name in names:
                normalize_volume_name(name)
            missing = [name for name in names if name not in geometry]
            if position_mode == "physical" and missing:
                raise ValueError("volumes_without_released_geometry_in_physical_mode")
            self.geometry = tuple(geometry.get(name) for name in names)
        # Rank positions reproduce the frozen encoding exactly (see the
        # bit-identity test in tests/test_triwin_context_mil.py).
        self._rank = np.linspace(-1.0, 1.0, len(self.selection), dtype=np.float32)

    def __len__(self) -> int:
        return len(self.rows)

    def regime_millimetres(self) -> np.ndarray:
        """Per-row acquisition z-spacing, or NaN where geometry was not released."""

        return np.asarray(
            [np.nan if g is None else g.z_spacing_mm for g in self.geometry],
            dtype=np.float64,
        )

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        path, labels = self.rows[index]
        features = np.load(path, mmap_mode="r", allow_pickle=False)
        if features.shape != (55, self.feature_dim) or features.dtype != np.float16:
            raise ValueError("CT-RATE feature schema mismatch")
        selected = np.asarray(features, dtype=np.float32)[self.selection]
        if self.position_mode == "physical":
            positions = axial_positions_for_indices(
                self.geometry[index],
                self.selection,
                reference_extent_mm=REFERENCE_EXTENT_MM,
            ).astype(np.float32)
        else:
            positions = self._rank
        return (
            torch.from_numpy(selected),
            torch.from_numpy(positions.copy()),
            torch.from_numpy(labels.astype(np.float32, copy=True)),
        )


def _build_model(
    *, method: str, use_position: bool, third_party_root: str | Path,
    feature_dim: int = DEFAULT_FEATURE_DIM,
) -> nn.Module:
    if method == PRIMARY_METHOD:
        return TriWinContextMIL(
            input_dim=feature_dim,
            num_classes=NUM_LABELS,
            num_heads=8,
            pooling_hidden_dim=256,
            use_position=use_position,
        )
    if method in SEQUENCE_METHODS:
        return build_sequence_baseline(
            method, input_dim=feature_dim, num_classes=NUM_LABELS,
        )
    return build_public_feature_model(
        method,
        input_dim=feature_dim,
        num_classes=NUM_LABELS,
        third_party_root=third_party_root,
    )


class _PositionBoundModel:
    """Callable proxy that supplies per-batch axial positions.

    ``public_training_loss`` is shared with the frozen baselines and must not
    change, so the physical path binds positions here instead.  The proxy holds
    no parameters and registers no module, leaving ``state_dict`` untouched, and
    it delegates attribute lookups so the frozen ``forward_training`` dispatch
    still resolves correctly.
    """

    def __init__(self, model: nn.Module, positions: torch.Tensor) -> None:
        self._model = model
        self._positions = positions

    def __call__(self, features: torch.Tensor) -> torch.Tensor:
        return self._model(features, axial_positions=self._positions)

    def __getattr__(self, name: str):
        return getattr(self._model, name)


def _forward(
    model: nn.Module,
    features: torch.Tensor,
    positions: torch.Tensor | None,
) -> torch.Tensor:
    """Call the model, passing axial positions only when physically conditioned.

    In index mode the call signature is byte-for-byte the one that produced the
    frozen results, so no existing number can move.
    """

    output = model(features) if positions is None else model(features, axial_positions=positions)
    return output[0] if isinstance(output, (tuple, list)) else output


def _prediction_arrays(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    pass_positions: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    labels, probabilities = [], []
    with torch.inference_mode():
        for features, positions, target in loader:
            features = features.to(device, non_blocking=True)
            forwarded = positions.to(device, non_blocking=True) if pass_positions else None
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = _forward(model, features, forwarded)
            labels.append(target.numpy())
            probabilities.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(labels), np.concatenate(probabilities)


def _metrics(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    pass_positions: bool = False,
) -> dict:
    labels, probabilities = _prediction_arrays(
        model, loader, device, pass_positions=pass_positions
    )
    return evaluate_multilabel(labels, probabilities)


def _regime_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    spacings: np.ndarray,
    *,
    minimum_volumes: int = 200,
) -> list[dict]:
    """Macro metrics within each dominant acquisition regime.

    A bag's anatomical extent is ``55 x z-spacing``, so stratifying by spacing
    stratifies by how much anatomy the model was shown.  Prevalence is reported
    alongside, because the regimes need not be label-balanced.
    """

    summaries = []
    for value in sorted({s for s in spacings if np.isfinite(s)}):
        mask = spacings == value
        if int(mask.sum()) < minimum_volumes:
            continue
        subset_labels = labels[mask]
        keep = (subset_labels.sum(axis=0) > 0) & (subset_labels.sum(axis=0) < mask.sum())
        if not bool(keep.any()):
            continue
        summaries.append(
            {
                "z_spacing_mm": float(value),
                "bag_extent_mm": float(value) * 55.0,
                "volumes": int(mask.sum()),
                "evaluable_labels": int(keep.sum()),
                "mean_label_prevalence": float(subset_labels[:, keep].mean()),
                **{
                    key: value_
                    for key, value_ in evaluate_multilabel(
                        subset_labels[:, keep], probabilities[mask][:, keep]
                    ).items()
                    if key in {"macro_roc_auc", "macro_average_precision", "macro_f1_at_0_5"}
                },
            }
        )
    return summaries


def remap_entries_for_coverage(
    entries: list[CtRateRuntimeEntry],
    *,
    fit: set[str],
    selection: set[str],
    evaluation: set[str],
) -> list[CtRateRuntimeEntry]:
    """Re-tag a frozen subset onto the runner's three dataset roles.

    The runner fits on ``training``, selects checkpoints on ``development`` and
    reports once on ``validation``.  Remapping rather than adding a parallel
    code path means the coverage comparison inherits the same guarantees, and
    makes it structurally impossible for the reporting set to be selected on.
    """

    overlaps = (fit & selection) | (fit & evaluation) | (selection & evaluation)
    _require(not overlaps, "coverage_role_overlap")
    _require(bool(fit) and bool(selection) and bool(evaluation), "empty_coverage_role")
    roles = {name: "training" for name in fit}
    roles.update({name: "development" for name in selection})
    roles.update({name: "validation" for name in evaluation})
    remapped = [
        replace(entry, partition=roles[entry.volume_name])
        for entry in entries
        if entry.volume_name in roles
    ]
    covered = {entry.volume_name for entry in remapped}
    _require(covered == set(roles), "coverage_volumes_absent_from_intake")
    return remapped


def _validate_run_matrix(
    method: str,
    seed: int,
    input_view: str,
    use_position: bool,
    position_mode: str = "index",
    selection: str = "full",
    holdout_report: bool = False,
) -> None:
    _require(method in METHODS, "method")
    _require(input_view in {"triwindow", "lung"}, "input_view")
    _require(position_mode in {"index", "physical"}, "position_mode")
    if holdout_report:
        # Holdout mode never touches official validation, so the seed
        # rationing that protects it does not apply; every configuration is
        # estimated over the full seed set instead.
        #
        # A single-window view is admitted here, which it was not originally.
        # The restriction to `triwindow` existed to stop a single-seed control
        # being read as a ranking on official validation, and in holdout mode
        # there is no official-validation reporting to protect and no single-seed
        # control: the full seed set is required below. Admitting `lung` is what
        # lets the window contrast be measured as a paired three-seed difference
        # on development rather than inherited from the frozen campaign.
        # Position encoding may also be switched off here, for the same reason:
        # the control that was rationed to one seed was rationed because it
        # reported on official validation. On development it is a paired arm.
        _require(input_view in {"triwindow", "lung"}, "holdout_input_view")
        _require(seed in PRIMARY_SEEDS, "holdout_seed")
        return
    geometry_variant = position_mode != "index" or selection != "full"
    if geometry_variant:
        # The effects under study here are smaller than the seed-to-seed spread
        # observed on this benchmark, so a geometry variant is only ever
        # estimated over the full primary seed set, never from a single run.
        _require(method == PRIMARY_METHOD, "geometry_variant_primary_method_only")
        _require(input_view == "triwindow" and use_position, "geometry_variant_configuration")
        _require(seed in PRIMARY_SEEDS, "geometry_variant_seed")
        return
    if method in SEQUENCE_METHODS:
        # These answer whether ordered modelling helps at all, and the gaps at
        # stake are smaller than this benchmark's seed spread, so they are only
        # ever estimated over the full seed set.
        _require(input_view == "triwindow" and use_position, "sequence_configuration")
        _require(seed in PRIMARY_SEEDS, "sequence_seed")
        return
    if method == PRIMARY_METHOD and input_view == "triwindow" and use_position:
        _require(seed in PRIMARY_SEEDS, "primary_seed")
    else:
        _require(seed == CONTROL_SEED, "control_seed")
    if method != PRIMARY_METHOD:
        _require(input_view == "triwindow" and use_position, "baseline_configuration")


def run_ct_rate_cross_task(
    *,
    repository_metadata: str | Path,
    image_cache_root: str | Path,
    feature_cache_root: str | Path,
    training_labels_csv: str | Path,
    validation_labels_csv: str | Path,
    method: str,
    seed: int,
    output_dir: str | Path,
    third_party_root: str | Path,
    input_view: str = "triwindow",
    use_position: bool = True,
    position_mode: str = "index",
    selection: str = "full",
    train_metadata_csv: str | Path | None = None,
    validation_metadata_csv: str | Path | None = None,
    coverage_subset_path: str | Path | None = None,
    holdout_report: bool = False,
    device_name: str = "cuda:0",
    workers: int = 4,
) -> dict:
    _validate_run_matrix(
        method, seed, input_view, use_position, position_mode, selection, holdout_report
    )
    geometry: dict[str, VolumeGeometry] | None = None
    if position_mode == "physical" or selection != "full":
        _require(
            train_metadata_csv is not None and validation_metadata_csv is not None,
            "geometry_variant_requires_metadata",
        )
    if train_metadata_csv is not None and validation_metadata_csv is not None:
        # Geometry is also loaded for ordinary runs so that every run reports the
        # acquisition-regime breakdown, which needs no change to the model.
        training_geometry, _ = load_ct_rate_geometry_csv(
            train_metadata_csv, expected_prefix="train"
        )
        official_geometry, _ = load_ct_rate_geometry_csv(
            validation_metadata_csv, expected_prefix="valid"
        )
        geometry = {**training_geometry, **official_geometry}
    feature_root = Path(feature_cache_root).resolve()
    feature_audit_path = feature_root / "FEATURE_CACHE_AUDIT.json"
    feature_audit = json.loads(feature_audit_path.read_text(encoding="utf-8"))
    _require(feature_audit.get("status") == "passed", "feature_cache_status")
    _require(feature_audit.get("input_view") == input_view, "feature_input_view")
    _require(feature_audit.get("target_labels_accessed") is False, "feature_label_leakage")
    feature_shape = feature_audit.get("feature_shape") or [55, DEFAULT_FEATURE_DIM]
    feature_dim = int(feature_shape[1])
    encoder_kind = str(feature_audit.get("encoder_kind", "simclr_resnet50"))
    entries, intake_audit = load_ct_rate_runtime_entries(
        repository_metadata=repository_metadata,
        cache_root=image_cache_root,
        training_labels_csv=training_labels_csv,
        validation_labels_csv=validation_labels_csv,
    )
    coverage_record: dict | None = None
    if coverage_subset_path is not None or holdout_report:
        if coverage_subset_path is not None:
            listed = json.loads(Path(coverage_subset_path).read_text(encoding="utf-8"))
            wanted: set[str] | None = set(listed["volumes"])
            fingerprint = listed["subset_fingerprint_sha256"]
        else:
            # Holdout mode without a subset: keep the whole cohort, but still
            # report on development so official validation is not spent again.
            wanted = None
            fingerprint = None
        by_partition: dict[str, list[str]] = {}
        for entry in entries:
            by_partition.setdefault(entry.partition, []).append(entry.volume_name)
        keep = (lambda n: True) if wanted is None else (lambda n: n in wanted)
        training = tuple(
            sorted(n for n in by_partition.get("training", []) if keep(n))
        )
        evaluation = tuple(
            sorted(
                n
                for n in by_partition.get(COVERAGE_EVALUATION_PARTITION, [])
                if keep(n)
            )
        )
        # Deliberately not named `selection`: that is the slice-selection
        # parameter, and shadowing it silently reconfigured the dataset.
        fit_volumes, selection_volumes = split_training_for_selection(training)
        entries = remap_entries_for_coverage(
            entries,
            fit=set(fit_volumes),
            selection=set(selection_volumes),
            evaluation=set(evaluation),
        )
        coverage_record = {
            "subset_fingerprint_sha256": fingerprint,
            "evaluation_partition": COVERAGE_EVALUATION_PARTITION,
            "official_validation_accessed": False,
            "fit_volumes": len(fit_volumes),
            "selection_volumes": len(selection_volumes),
            "evaluation_volumes": len(evaluation),
        }
    _require(isinstance(selection, str), "slice_selection_type")
    output = Path(output_dir).resolve()
    _require(not output.exists(), "output_not_new")
    output.mkdir(parents=True)
    _atomic_json(output / "INTAKE_AUDIT.json", intake_audit)
    device = torch.device(device_name)
    _require(device.type == "cuda" and torch.cuda.is_available(), "cuda")
    configuration = {
        "schema_version": 1,
        "protocol": "ct-rate-triwin-cross-task-run",
        "method": method,
        "seed": seed,
        "input_view": input_view,
        "use_position": bool(use_position),
        "position_mode": position_mode,
        "slice_selection": selection,
        "coverage_subset": coverage_record,
        "reference_extent_mm": REFERENCE_EXTENT_MM,
        "num_labels": NUM_LABELS,
        "feature_dim": feature_dim,
        "encoder_kind": encoder_kind,
        "feature_cache_audit_sha256": _sha256_file(feature_audit_path),
        "intake_audit_sha256": _sha256_file(output / "INTAKE_AUDIT.json"),
        "encoder_policy": "frozen_label_free_representation_feature_cache",
        "effective_patient_batch_size": BATCH_SIZE,
        "official_validation_access": "once_after_development_checkpoint_freeze",
        "contains_identifiers": False,
    }
    _atomic_json(output / "RUN_STARTED.json", configuration)
    set_seed(seed)
    dataset_options = {
        "feature_root": feature_root,
        "geometry": geometry,
        "position_mode": position_mode,
        "selection": selection,
        "feature_dim": feature_dim,
    }
    train_data = CtRateFeatureBagDataset(entries, partition="training", **dataset_options)
    development_data = CtRateFeatureBagDataset(entries, partition="development", **dataset_options)
    validation_data = CtRateFeatureBagDataset(entries, partition="validation", **dataset_options)
    pass_positions = position_mode == "physical"
    train_loader = DataLoader(
        train_data, batch_size=BATCH_SIZE, shuffle=True, num_workers=workers,
        pin_memory=True, generator=torch.Generator().manual_seed(seed),
    )
    development_loader = DataLoader(
        development_data, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=workers, pin_memory=True,
    )
    validation_loader = DataLoader(
        validation_data, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=workers, pin_memory=True,
    )
    model = _build_model(
        method=method, use_position=use_position, third_party_root=third_party_root,
        feature_dim=feature_dim,
    ).to(device)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    parameter_counts = count_parameters(model)
    training_labels = np.stack([labels for _, labels in train_data.rows])
    positives = torch.from_numpy(training_labels.sum(axis=0)).to(device=device, dtype=torch.float32)
    negatives = len(train_data) - positives
    _require(bool(torch.all(positives > 0) and torch.all(negatives > 0)), "training_label_balance")
    pos_weight = negatives / positives
    optimizer = torch.optim.AdamW(
        parameters, lr=1e-4, weight_decay=1e-4, betas=(0.9, 0.999), eps=1e-8
    )
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    selector = EarliestBestCheckpoint(patience=PATIENCE)
    checkpoint = output / "best_development_checkpoint.pt"
    started = time.perf_counter()
    best_development_metrics = None
    for epoch in range(1, EPOCH_CAP + 1):
        if epoch <= 5:
            learning_rate = 1e-4 * epoch / 5
        else:
            progress = (epoch - 5) / (EPOCH_CAP - 5)
            learning_rate = 1e-6 + 0.5 * (1e-4 - 1e-6) * (
                1 + math.cos(math.pi * progress)
            )
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        model.train()
        loss_sum = 0.0
        for features, positions, target in train_loader:
            features = features.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            objective = model
            if pass_positions:
                objective = _PositionBoundModel(
                    model, positions.to(device, non_blocking=True)
                )
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=True):
                loss = public_training_loss(
                    objective, features, target,
                    task_kind="multilabel", num_classes=NUM_LABELS,
                    pos_weight=pos_weight,
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.detach()) * len(target)
        development_metrics = _metrics(
            model, development_loader, device, pass_positions=pass_positions
        )
        improved = selector.consider(
            epoch, float(development_metrics["checkpoint_score"])
        )
        if improved:
            best_development_metrics = development_metrics
            temporary = output / f".checkpoint.tmp-{os.getpid()}.pt"
            torch.save(model.state_dict(), temporary)
            os.replace(temporary, checkpoint)
        progress_payload = {
            "epoch": epoch,
            "mean_training_loss": loss_sum / len(train_data),
            "development_metrics": development_metrics,
            "selected": improved,
            **selector.aggregate_state(),
            "learning_rate": learning_rate,
            "official_validation_accessed": False,
            "contains_identifiers": False,
        }
        _atomic_json(output / "PROGRESS.json", progress_payload)
        print(json.dumps(progress_payload, sort_keys=True), flush=True)
        if selector.should_stop:
            break

    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    torch.cuda.reset_peak_memory_stats(device)
    validation_started = time.perf_counter()
    validation_labels, validation_probabilities = _prediction_arrays(
        model, validation_loader, device, pass_positions=pass_positions
    )
    validation_seconds = time.perf_counter() - validation_started
    validation_metrics = evaluate_multilabel(validation_labels, validation_probabilities)
    validation_metrics["acquisition_regime_breakdown"] = _regime_metrics(
        validation_labels,
        validation_probabilities,
        validation_data.regime_millimetres(),
    )
    training_prevalence = training_labels.mean(axis=0)
    no_skill_probabilities = np.broadcast_to(
        training_prevalence, validation_labels.shape
    ).copy()
    completion = {
        **configuration,
        **selector.aggregate_state(),
        "status": "completed",
        "epochs_completed": epoch,
        "checkpoint_sha256": _sha256_file(checkpoint),
        "elapsed_seconds": time.perf_counter() - started,
        "best_development_metrics": best_development_metrics,
        "validation_metrics": validation_metrics,
        "training_prevalence_no_skill_baseline": evaluate_multilabel(
            validation_labels, no_skill_probabilities
        ),
        "complexity": {
            **parameter_counts,
            "peak_allocated_cuda_bytes_during_validation": int(
                torch.cuda.max_memory_allocated(device)
            ),
            "validation_seconds_per_examination": validation_seconds / len(validation_data),
        },
        # Derived, not asserted. This was written as an unconditional True, which
        # made it useless: holdout and subset runs report on development, and a
        # reader had to reconstruct that from `coverage_subset`. A geometry matrix
        # was described in the manuscript as reporting on development on the
        # strength of this field's uninformativeness.
        "reporting_partition": (
            "official_validation" if coverage_record is None
            else coverage_record["evaluation_partition"]
        ),
        "official_validation_accessed": coverage_record is None,
        "predictions_exported": False,
        "contains_identifiers": False,
    }
    _atomic_json(output / "COMPLETED.json", completion)
    return completion


__all__ = [
    "CtRateFeatureBagDataset",
    "CtRateRunError",
    "METHODS",
    "PRIMARY_SEEDS",
    "run_ct_rate_cross_task",
]
