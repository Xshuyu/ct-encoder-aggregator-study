#!/usr/bin/env python3
"""Re-infer missing holdout probabilities from frozen checkpoints; never train."""

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ka_fusion_mil.data.ct_rate_cross_task import (
    load_ct_rate_runtime_entries, patient_key_from_volume_name,
)
from ka_fusion_mil.data.ct_rate_coverage_subset import split_training_for_selection
from ka_fusion_mil.evaluation.public_benchmark import evaluate_multilabel
from ka_fusion_mil.training.ct_rate_cross_task import (
    CtRateFeatureBagDataset, _build_model, _prediction_arrays,
    remap_entries_for_coverage,
)

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "simclr_clean"
PREV = ROOT.parent / "validation_selected"
DATA = Path("/path/to/local-study-data/public_data")
SOURCE = Path("/path/to/local-study-data/outputs")
ORIGINAL = {
    "imagenet_resnet50": SOURCE / "ct_rate_multi_encoder/imagenet_resnet50/main",
    "simclr_resnet50": SOURCE / "ct_rate_sequence_v1",
    "dinov2_vitb14": SOURCE / "ct_rate_second_encoder",
    "raddino_vitb14": SOURCE / "ct_rate_multi_encoder/raddino_vitb14/main",
    "dinov3_vitl16": SOURCE / "ct_rate_multi_encoder/dinov3_vitl16/main",
}
ENCODERS = tuple(ORIGINAL) + ("simclr_clean",)
AGGREGATORS = (
    "mean_pooling", "gated_abmil", "transmil", "dtfd_mil",
    "triwin_context_mil", "bilstm", "bigru", "temporal_cnn",
    "axial_transformer",
)
REUSED_METHODS = frozenset(("bilstm", "dtfd_mil", "mean_pooling", "transmil"))
SEEDS = (7, 42, 2025)
CAP_SECONDS = 24 * 3600
CAP_BYTES = 25_000_000_000
PRED = ROOT / "PREDICTIONS_RESTRICTED"
MANIFEST = ROOT / "PREDICTION_CACHE_MANIFEST.json"
LEDGER = ROOT / "GPU_INFERENCE_LEDGER.json"


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def run_dir(encoder, method, seed):
    if encoder == "simclr_clean":
        parent = OLD if method in ("triwin_context_mil", "bigru") else ROOT
        return parent / "downstream" / f"triwindow_{method}_seed{seed}"
    prefix = "" if encoder == "simclr_resnet50" else "triwindow_"
    return ORIGINAL[encoder] / f"{prefix}{method}_seed{seed}"


def cache_map():
    result = {}
    for path in DATA.iterdir():
        audit = path / "FEATURE_CACHE_AUDIT.json"
        if audit.is_file():
            result[sha(audit)] = path
    return result


def holdout_data():
    entries, intake = load_ct_rate_runtime_entries(
        repository_metadata=DATA / "radgenome_chestct_manifest/repository_api_9f7043ea.json",
        cache_root=DATA / "radgenome_chestct_cache_v29",
        training_labels_csv=DATA / "ct_rate_labels/train_predicted_labels.csv",
        validation_labels_csv=DATA / "ct_rate_labels/valid_predicted_labels.csv",
    )
    bypart = {}
    for entry in entries:
        bypart.setdefault(entry.partition, []).append(entry.volume_name)
    fit, selection = split_training_for_selection(tuple(sorted(bypart["training"])))
    remap = remap_entries_for_coverage(
        entries, fit=set(fit), selection=set(selection),
        evaluation=set(bypart["development"]),
    )
    test = [entry for entry in remap if entry.partition == "validation"]
    names = [entry.volume_name for entry in test]
    patients = [patient_key_from_volume_name(name) for name in names]
    labels = np.stack([entry.labels for entry in test]).astype(np.int64)
    assert len(fit) == 16917 and len(selection) == 2985
    assert len(test) == 2216 and len(set(names)) == 2216
    assert len(set(patients)) == 1843 and labels.shape == (2216, 18)
    assert np.isfinite(labels).all() and set(np.unique(labels)) == {0, 1}
    assert all(0 < labels[:, j].sum() < len(test) for j in range(18))
    assert intake["eligible_volume_counts"]["validation"] == 1441
    return remap, test, labels, {
        "test_examinations": len(test), "test_patients": len(set(patients)),
        "fit_examinations": len(fit), "selection_examinations": len(selection),
        "official_eligible_examinations": 1441,
        "examination_order_sha256": hashlib.sha256("\n".join(names).encode()).hexdigest(),
        "label_matrix_sha256": hashlib.sha256(labels.tobytes()).hexdigest(),
        "label_names": intake["label_names"],
        "contains_identifiers": False,
    }


def main():
    assert torch.cuda.is_available(), "CUDA inference required to reproduce training autocast"
    torch.set_num_threads(4)
    PRED.mkdir(mode=0o700, exist_ok=True)
    PRED.chmod(0o700)
    remap, test, truth, cohort = holdout_data()
    cache_lookup = cache_map()
    old_training = json.loads((ROOT / "EXTENSION_LEDGER.json").read_text())
    assert old_training["status"] == "COMPLETED_VERIFIED"
    training_seconds = old_training["prior_gpu_seconds"] + old_training["new_gpu_seconds"]
    manifest = json.loads(MANIFEST.read_text()) if MANIFEST.is_file() else {
        "status": "in_progress", "cohort": cohort, "entries": {},
        "gpu_inference_mode": "original _prediction_arrays on cuda:0 with torch.amp.autocast(cuda)",
    }
    assert manifest["cohort"] == cohort, "cohort or label order changed"
    ledger = json.loads(LEDGER.read_text()) if LEDGER.is_file() else {
        "training_gpu_seconds": training_seconds,
        "prior_probe_gpu_seconds": 3.460690887644887,
        "reconstruction_gpu_seconds": 0.0,
        "cap_gpu_seconds": CAP_SECONDS, "disk_cap_bytes": CAP_BYTES,
        "stages": [], "status": "running",
    }
    assert abs(ledger["training_gpu_seconds"] - training_seconds) < 1e-6
    device = torch.device("cuda:0")
    planned = [
        (encoder, method, seed)
        for encoder in ENCODERS for method in AGGREGATORS for seed in SEEDS
        if encoder == "simclr_clean" or method not in REUSED_METHODS
    ]
    assert len(planned) == 102
    for encoder, method, seed in planned:
        key = f"{encoder}/{method}/{seed}"
        run = run_dir(encoder, method, seed)
        record_path = run / "COMPLETED.json"
        checkpoint = run / "best_development_checkpoint.pt"
        record = json.loads(record_path.read_text())
        assert record["status"] == "completed" and record["method"] == method
        assert record["seed"] == seed and record["input_view"] == "triwindow"
        assert record["position_mode"] == "index" and record["use_position"]
        assert record["coverage_subset"]["evaluation_partition"] == "development"
        assert record["coverage_subset"]["fit_volumes"] == 16917
        assert record["coverage_subset"]["selection_volumes"] == 2985
        assert record["coverage_subset"]["evaluation_volumes"] == 2216
        assert not record["coverage_subset"]["official_validation_accessed"]
        assert record["best_development_metrics"]["sample_count"] == 2985
        assert record["validation_metrics"]["sample_count"] == 2216
        if encoder == "simclr_resnet50":
            # All 27 historical records predate the reporting_partition fix.
            # Their top-level official_validation_accessed=True is stale;
            # coverage_subset and exact re-inference establish the real role.
            assert "reporting_partition" not in record
            assert record["official_validation_accessed"] is True
        else:
            assert record["reporting_partition"] == "development"
            assert not record["official_validation_accessed"]
        checkpoint_sha = sha(checkpoint)
        assert checkpoint_sha == record["checkpoint_sha256"]
        cache = OLD / "features_triwindow" if encoder == "simclr_clean" else cache_lookup[record["feature_cache_audit_sha256"]]
        assert sha(cache / "FEATURE_CACHE_AUDIT.json") == record["feature_cache_audit_sha256"]
        path = PRED / f"predictions_{encoder}_{method}_seed{seed}.npz"
        existing = manifest["entries"].get(key)
        if existing is not None:
            assert existing["checkpoint_sha256"] == checkpoint_sha
            assert existing["record_sha256"] == sha(record_path)
            assert path.is_file() and sha(path) == existing["prediction_file_sha256"]
            with np.load(path) as cache_data:
                probabilities = cache_data["probabilities"]
            assert probabilities.shape == (2216, 18) and np.isfinite(probabilities).all()
            continue
        remaining = CAP_SECONDS - training_seconds - ledger["prior_probe_gpu_seconds"] - ledger["reconstruction_gpu_seconds"]
        assert remaining > 120, f"GPU inference budget exhausted: {remaining:.1f} s"
        cache_bytes = sum(p.stat().st_size for p in PRED.glob("*.npz"))
        assert old_training["final_disk_bytes"] + cache_bytes < CAP_BYTES
        stage = {"key": key, "status": "running", "start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        ledger["stages"].append(stage)
        save(LEDGER, ledger)
        started = time.perf_counter()
        try:
            audit = json.loads((cache / "FEATURE_CACHE_AUDIT.json").read_text())
            dim = int(audit["feature_shape"][1])
            dataset = CtRateFeatureBagDataset(
                remap, partition="validation", feature_root=cache,
                position_mode="index", selection="full", feature_dim=dim,
            )
            expected_labels = np.stack([row[1] for row in dataset.rows]).astype(np.int64)
            assert expected_labels.shape == truth.shape and np.array_equal(expected_labels, truth)
            expected_stems = [entry.cache_path.stem + ".npy" for entry in test]
            assert [row[0].name for row in dataset.rows] == expected_stems
            model = _build_model(
                method=method, use_position=True,
                third_party_root="/path/to/local-resource",
                feature_dim=dim,
            ).to(device)
            model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
            y, probabilities = _prediction_arrays(
                model, DataLoader(dataset, batch_size=4, shuffle=False, num_workers=1), device
            )
            del model
            torch.cuda.empty_cache()
            assert y.shape == truth.shape and np.array_equal(y, truth)
            assert probabilities.shape == (2216, 18)
            assert np.isfinite(probabilities).all() and np.all((0 <= probabilities) & (probabilities <= 1))
            measured = evaluate_multilabel(y, probabilities)
            deltas = {metric: measured[metric] - record["validation_metrics"][metric]
                      for metric in ("macro_roc_auc", "macro_average_precision")}
            # Keep source-record point estimates unchanged. CUDA inference
            # reproduces AUC more closely than AP: tiny score-order changes
            # around near ties can move AP at the 1e-5 scale. Every delta is
            # retained; a larger discrepancy stops the reconstruction.
            assert abs(deltas["macro_roc_auc"]) < 1e-5, (key, deltas)
            assert abs(deltas["macro_average_precision"]) < 5e-5, (key, deltas)
            temporary = path.with_suffix(".npz.tmp")
            with temporary.open("wb") as handle:
                np.savez_compressed(handle, probabilities=probabilities)
            os.chmod(temporary, 0o600)
            os.replace(temporary, path)
            entry = {
                "encoder": encoder, "aggregator": method, "seed": seed,
                "checkpoint_sha256": checkpoint_sha,
                "record_sha256": sha(record_path),
                "feature_cache_audit_sha256": record["feature_cache_audit_sha256"],
                "prediction_file": str(path),
                "prediction_file_sha256": sha(path),
                "shape": list(probabilities.shape), "metric_deltas": deltas,
                "contains_identifiers": False,
            }
            manifest["entries"][key] = entry
            save(MANIFEST, manifest)
            stage["status"] = "verified"
            print(json.dumps({"verified": key, "metric_deltas": deltas}), flush=True)
        except Exception as error:
            stage["status"] = "failed"
            stage["error"] = repr(error)
            raise
        finally:
            elapsed = time.perf_counter() - started
            ledger["reconstruction_gpu_seconds"] += elapsed
            stage["elapsed_gpu_seconds"] = elapsed
            stage["end_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            save(LEDGER, ledger)
    assert len(manifest["entries"]) == len(planned)
    manifest["status"] = "complete_from_verified_frozen_checkpoints"
    ledger["status"] = "complete"
    save(MANIFEST, manifest)
    save(LEDGER, ledger)
    print(json.dumps({"models": len(planned), "gpu_inference_seconds": ledger["reconstruction_gpu_seconds"],
                      "cumulative_gpu_hours": (training_seconds + ledger["prior_probe_gpu_seconds"] + ledger["reconstruction_gpu_seconds"]) / 3600}), flush=True)


if __name__ == "__main__":
    main()
