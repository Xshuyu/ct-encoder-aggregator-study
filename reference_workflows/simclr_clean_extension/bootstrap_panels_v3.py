#!/usr/bin/env python3
"""Shared patient-cluster bootstrap for Original, Clean and Excluded panels.

All model fits and validation selections are frozen.  This script performs
CPU-only resampling of previously verified GPU inference and reuses the
original four-method draw arrays where their shared indices are identical.
"""

import argparse
import csv
import hashlib
import json
import multiprocessing
import os
import statistics
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, rankdata
from sklearn.metrics import average_precision_score

from reconstruct_predictions_v3 import (
    ROOT, OLD, PREV, ENCODERS, AGGREGATORS, REUSED_METHODS, SEEDS,
    PRED, MANIFEST, run_dir, holdout_data, sha,
)

RELEASE = ROOT.parent.parent.parent / "PRL_FINAL_V3_RELEASE"
SEED = 20261225
METRICS = ("auroc", "ap")
FIELDS = {"auroc": "macro_roc_auc", "ap": "macro_average_precision"}
COMMON = ("imagenet_resnet50", "dinov2_vitb14", "raddino_vitb14", "dinov3_vitl16")
PANELS = {
    "Original": ("imagenet_resnet50", "simclr_resnet50", "dinov2_vitb14", "raddino_vitb14", "dinov3_vitl16"),
    "Clean": ("imagenet_resnet50", "simclr_clean", "dinov2_vitb14", "raddino_vitb14", "dinov3_vitl16"),
    "Excluded": COMMON,
}
_TRUTH = None
_SAMPLES = None
_TARGET_DIR = None
_PRED_MANIFEST = None
_MEANS = None


def auc(y, p):
    count = len(y)
    values = []
    for j in range(y.shape[1]):
        positives = int(y[:, j].sum())
        if positives == 0 or positives == count:
            raise ValueError(f"undefined bootstrap AUROC for label {j}")
        ranks = rankdata(p[:, j])
        values.append((ranks[y[:, j] == 1].sum() - positives * (positives + 1) / 2)
                      / (positives * (count - positives)))
    return float(np.mean(values))


def ap(y, p):
    if any(int(y[:, j].sum()) in (0, len(y)) for j in range(y.shape[1])):
        raise ValueError("undefined bootstrap AP: single-class label")
    return float(np.mean([
        average_precision_score(y[:, j], p[:, j]) for j in range(y.shape[1])
    ]))


def interval(point, draws):
    draws = np.asarray(draws)
    assert draws.ndim == 1 and len(draws) > 0 and np.isfinite(draws).all()
    low, high = np.percentile(draws, (2.5, 97.5))
    return {"point": float(point), "ci_low": float(low), "ci_high": float(high)}


def make_samples(test, truth, n):
    from ka_fusion_mil.data.ct_rate_cross_task import patient_key_from_volume_name
    patients = [patient_key_from_volume_name(entry.volume_name) for entry in test]
    _, inverse = np.unique(patients, return_inverse=True)
    groups = [np.flatnonzero(inverse == i) for i in range(inverse.max() + 1)]
    assert len(groups) == 1843
    rng = np.random.default_rng(SEED)
    samples = []
    rejected = 0
    while len(samples) < n:
        ix = np.concatenate([groups[i] for i in rng.integers(0, len(groups), size=len(groups))])
        label_totals = truth[ix].sum(axis=0)
        if np.any((label_totals == 0) | (label_totals == len(ix))):
            rejected += 1
            continue
        samples.append(ix)
    # Historical draw arrays can only be reused if the original RNG sequence
    # was unchanged. If a rejection occurs, abort and reconstruct all reused
    # methods under the resampled index set before any scientific output.
    if rejected:
        raise RuntimeError(f"{rejected} invalid patient draws; historical arrays cannot be spliced")
    return samples, rejected


def load_means():
    means = {}
    sources = []
    for encoder in ENCODERS:
        means[encoder] = {}
        for method in AGGREGATORS:
            records = []
            for seed in SEEDS:
                path = run_dir(encoder, method, seed) / "COMPLETED.json"
                data = json.loads(path.read_text())
                assert data["status"] == "completed" and data["method"] == method and data["seed"] == seed
                assert data["input_view"] == "triwindow"
                assert data["coverage_subset"]["evaluation_partition"] == "development"
                assert data["coverage_subset"]["fit_volumes"] == 16917
                assert data["coverage_subset"]["selection_volumes"] == 2985
                assert data["coverage_subset"]["evaluation_volumes"] == 2216
                assert not data["coverage_subset"]["official_validation_accessed"]
                assert data["best_development_metrics"]["sample_count"] == 2985
                assert data["validation_metrics"]["sample_count"] == 2216
                if encoder == "simclr_resnet50":
                    assert "reporting_partition" not in data
                    assert data["official_validation_accessed"] is True
                else:
                    assert data["reporting_partition"] == "development"
                    assert not data["official_validation_accessed"]
                cp = path.parent / "best_development_checkpoint.pt"
                assert sha(cp) == data["checkpoint_sha256"]
                records.append(data)
                sources.append({"encoder": encoder, "aggregator": method, "seed": seed,
                                "record": str(path), "record_sha256": sha(path),
                                "checkpoint_sha256": data["checkpoint_sha256"]})
            means[encoder][method] = {
                "validation": {metric: statistics.mean(d["best_development_metrics"][field] for d in records)
                               for metric, field in FIELDS.items()},
                "test": {metric: statistics.mean(d["validation_metrics"][field] for d in records)
                         for metric, field in FIELDS.items()},
            }
    assert len(sources) == 162
    clean_matrix = json.loads((ROOT / "CLEAN_FULL_MATRIX.json").read_text())
    assert clean_matrix["status"] == "complete_from_verified_records"
    for encoder in PANELS["Clean"]:
        for method in AGGREGATORS:
            for partition in ("validation", "test"):
                for metric in METRICS:
                    assert abs(means[encoder][method][partition][metric]
                               - clean_matrix["means"][encoder][method][partition][metric]) < 1e-12
    return means, sources


def compute_missing(encoder, method):
    global _TRUTH, _SAMPLES, _TARGET_DIR, _PRED_MANIFEST, _MEANS
    outfile = _TARGET_DIR / f"BOOTSTRAP_{encoder}_{method}.npz"
    if outfile.is_file():
        with np.load(outfile) as data:
            draws = data["draws"]
        assert draws.shape == (len(_SAMPLES), 2) and np.isfinite(draws).all()
        return encoder, method, str(outfile), sha(outfile), "reused_local_stage"
    probabilities = []
    for seed in SEEDS:
        key = f"{encoder}/{method}/{seed}"
        item = _PRED_MANIFEST["entries"][key]
        path = PRED / f"predictions_{encoder}_{method}_seed{seed}.npz"
        assert sha(path) == item["prediction_file_sha256"]
        with np.load(path) as data:
            p = data["probabilities"]
        assert p.shape == _TRUTH.shape and np.isfinite(p).all()
        probabilities.append(p)
    points = {"auroc": statistics.mean(auc(_TRUTH, p) for p in probabilities),
              "ap": statistics.mean(ap(_TRUTH, p) for p in probabilities)}
    point_deltas = {m: points[m] - _MEANS[encoder][method]["test"][m] for m in METRICS}
    assert abs(point_deltas["auroc"]) < 1e-5 and abs(point_deltas["ap"]) < 5e-5, (
        encoder, method, point_deltas
    )
    draws = np.empty((len(_SAMPLES), 2), dtype=np.float32)
    for i, ix in enumerate(_SAMPLES):
        y = _TRUTH[ix]
        draws[i, 0] = statistics.mean(auc(y, p[ix]) for p in probabilities)
        draws[i, 1] = statistics.mean(ap(y, p[ix]) for p in probabilities)
    assert np.isfinite(draws).all()
    temporary = outfile.with_suffix(".npz.tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, draws=draws)
    os.replace(temporary, outfile)
    return encoder, method, str(outfile), sha(outfile), "computed"


def load_reused(n, means):
    result = {}
    provenance = []
    for encoder in tuple(COMMON) + ("simclr_resnet50",):
        meta_path = PREV / f"BOOTSTRAP_{encoder}.json"
        data_path = PREV / f"BOOTSTRAP_{encoder}.npz"
        meta = json.loads(meta_path.read_text())
        with np.load(data_path) as file:
            arr = file["draws"]
        assert meta["resamples"] == 2000 and meta["bootstrap_seed"] == SEED
        assert arr.shape == (2000, 4, 2)
        assert set(meta["methods"]) == REUSED_METHODS
        for j, method in enumerate(meta["methods"]):
            for k, metric in enumerate(METRICS):
                assert abs(meta["points"][method][metric] - means[encoder][method]["test"][metric]) < 1e-5
            result[encoder, method] = arr[:n, j, :].copy()
        provenance.append({"path": str(data_path), "sha256": sha(data_path),
                           "encoder": encoder, "reused_methods": meta["methods"]})
    return result, provenance


def score(means, encoder, method, partition, metric):
    return means[encoder][method][partition][metric]


def panel_analysis(name, encoders, means, draws, n):
    point = np.asarray([[
        [score(means, encoder, method, "test", metric) for metric in METRICS]
        for method in AGGREGATORS] for encoder in encoders], dtype=float)
    boot = np.stack([np.stack([draws[encoder, method] for method in AGGREGATORS], axis=1)
                     for encoder in encoders], axis=1)
    assert boot.shape == (n, len(encoders), 9, 2) and np.isfinite(boot).all()
    result = {"encoders": list(encoders), "aggregators": list(AGGREGATORS),
              "seeds": list(SEEDS), "matrix": {}, "metrics": {}, "selection": {}}
    for i, encoder in enumerate(encoders):
        result["matrix"][encoder] = {}
        for j, method in enumerate(AGGREGATORS):
            result["matrix"][encoder][method] = {
                "validation": means[encoder][method]["validation"],
                "test": {metric: interval(point[i, j, k], boot[:, i, j, k])
                         for k, metric in enumerate(METRICS)},
            }
    for k, metric in enumerate(METRICS):
        x = point[:, :, k]
        b = boot[:, :, :, k]
        spans = np.ptp(x, axis=1)
        b_spans = np.ptp(b, axis=2)
        ranges = np.ptp(x, axis=0)
        b_ranges = np.ptp(b, axis=1)
        contrast = ranges.min() - spans.max()
        b_contrast = b_ranges.min(axis=1) - b_spans.max(axis=1)
        tau = np.eye(len(encoders))
        tau_boot = np.ones((n, len(encoders), len(encoders)))
        for i in range(len(encoders)):
            for j in range(i + 1, len(encoders)):
                tau[i, j] = tau[j, i] = kendalltau(x[i], x[j]).statistic
                for z in range(n):
                    tau_boot[z, i, j] = tau_boot[z, j, i] = kendalltau(b[z, i], b[z, j]).statistic
        pair_indices = [(i, j) for i in range(len(encoders)) for j in range(i + 1, len(encoders))]
        tau_median = float(np.median([tau[i, j] for i, j in pair_indices]))
        b_tau_median = np.median(np.stack([tau_boot[:, i, j] for i, j in pair_indices]), axis=0)
        oracle = np.zeros_like(tau)
        b_oracle = np.zeros_like(tau_boot)
        best = np.argmax(x, axis=1)
        b_best = np.argmax(b, axis=2)
        for source in range(len(encoders)):
            for target in range(len(encoders)):
                oracle[source, target] = x[target].max() - x[target, best[source]]
                b_oracle[:, source, target] = b[:, target, :].max(axis=1) - b[np.arange(n), target, b_best[:, source]]
        assert np.isfinite(tau_boot).all() and np.isfinite(b_oracle).all()
        assert (oracle >= -1e-12).all() and (b_oracle >= -1e-7).all()
        off = [(i, j) for i in range(len(encoders)) for j in range(len(encoders)) if i != j]
        oracle_points = np.asarray([oracle[i, j] for i, j in off])
        oracle_draws = np.stack([b_oracle[:, i, j] for i, j in off], axis=1)
        result["metrics"][metric] = {
            "kendall_tau_b": {"matrix": tau.tolist(),
                              "median": interval(tau_median, b_tau_median),
                              "pairwise": {f"{encoders[i]}->{encoders[j]}": interval(tau[i, j], tau_boot[:, i, j])
                                           for i, j in pair_indices}},
            "within_encoder_span": {encoders[i]: interval(spans[i], b_spans[:, i])
                                    for i in range(len(encoders))},
            "cross_encoder_range": {AGGREGATORS[j]: interval(ranges[j], b_ranges[:, j])
                                    for j in range(len(AGGREGATORS))},
            "range_minus_span": interval(contrast, b_contrast),
            "oracle_regret": {
                "matrix": oracle.tolist(),
                "pairs": {f"{encoders[i]}->{encoders[j]}": interval(oracle[i, j], b_oracle[:, i, j])
                          for i, j in off},
                "mean": interval(oracle_points.mean(), oracle_draws.mean(axis=1)),
                "median": interval(np.median(oracle_points), np.median(oracle_draws, axis=1)),
                "maximum": interval(oracle_points.max(), oracle_draws.max(axis=1)),
            },
        }
    for selection_metric in METRICS:
        target_choice = {encoder: max(AGGREGATORS, key=lambda method: score(means, encoder, method, "validation", selection_metric))
                         for encoder in encoders}
        universal = max(AGGREGATORS, key=lambda method: statistics.mean(
            score(means, encoder, method, "validation", selection_metric) for encoder in encoders))
        leave_out = {target: max(AGGREGATORS, key=lambda method: statistics.mean(
            score(means, encoder, method, "validation", selection_metric)
            for encoder in encoders if encoder != target)) for target in encoders}
        strategies = {}
        pairs = []
        for target in encoders:
            strategies[target] = {}
            for label, method in (("target_specific", target_choice[target]),
                                  ("universal", universal), ("leave_target_out", leave_out[target]),
                                  ("mean_pooling", "mean_pooling")):
                strategies[target][label] = {"aggregator": method, **{
                    metric: interval(score(means, target, method, "test", metric),
                                     draws[target, method][:, METRICS.index(metric)])
                    for metric in METRICS}}
            for source in encoders:
                if source == target:
                    continue
                target_method = target_choice[target]
                transferred = target_choice[source]
                row = {"source": source, "target": target,
                       "target_aggregator": target_method, "source_aggregator": transferred}
                for metric in METRICS:
                    j = METRICS.index(metric)
                    gap = score(means, target, target_method, "test", metric) - score(means, target, transferred, "test", metric)
                    paired = draws[target, target_method][:, j] - draws[target, transferred][:, j]
                    row[metric] = interval(gap, paired)
                pairs.append(row)
        summary = {}
        for metric in METRICS:
            points = np.asarray([row[metric]["point"] for row in pairs])
            j = METRICS.index(metric)
            arrays = np.stack([draws[row["target"], row["target_aggregator"]][:, j]
                               - draws[row["target"], row["source_aggregator"]][:, j]
                               for row in pairs], axis=1)
            summary[metric] = {
                "directed_pairs": len(pairs),
                "mean": interval(points.mean(), arrays.mean(axis=1)),
                "median": interval(np.median(points), np.median(arrays, axis=1)),
                "maximum": interval(points.max(), arrays.max(axis=1)),
                "minimum": interval(points.min(), arrays.min(axis=1)),
                "negative_point_pairs": int((points < 0).sum()),
            }
        result["selection"][selection_metric] = {
            "choices": {"target": target_choice, "universal": universal,
                        "leave_target_out": leave_out,
                        "tie_rule": "first aggregator in fixed AGGREGATORS order"},
            "strategies": strategies, "directed_pairs": pairs,
            "gap_summary": summary,
        }
    return result


def main():
    global _TRUTH, _SAMPLES, _TARGET_DIR, _PRED_MANIFEST, _MEANS
    parser = argparse.ArgumentParser()
    parser.add_argument("--resamples", type=int, required=True, choices=(10, 100, 2000))
    args = parser.parse_args()
    n = args.resamples
    started = time.perf_counter()
    _PRED_MANIFEST = json.loads(MANIFEST.read_text())
    assert _PRED_MANIFEST["status"] == "complete_from_verified_frozen_checkpoints"
    assert len(_PRED_MANIFEST["entries"]) == 102
    _, test, truth, cohort = holdout_data()
    assert cohort == _PRED_MANIFEST["cohort"]
    _TRUTH = truth
    _SAMPLES, rejected = make_samples(test, truth, n)
    _MEANS, sources = load_means()
    draws, reused = load_reused(n, _MEANS)
    _TARGET_DIR = ROOT if n == 2000 else ROOT / "bootstrap_validation" / str(n)
    _TARGET_DIR.mkdir(parents=True, exist_ok=True)
    missing = [(encoder, method) for encoder in ENCODERS for method in AGGREGATORS
               if encoder == "simclr_clean" or method not in REUSED_METHODS]
    assert len(missing) == 34
    provenance = []
    with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context("fork")) as pool:
        futures = {pool.submit(compute_missing, encoder, method): (encoder, method)
                   for encoder, method in missing}
        for future in as_completed(futures):
            encoder, method, path, digest, status = future.result()
            with np.load(path) as data:
                draw = data["draws"]
            assert draw.shape == (n, 2) and np.isfinite(draw).all()
            draws[encoder, method] = draw
            provenance.append({"encoder": encoder, "aggregator": method,
                               "draws_path": path, "sha256": digest, "status": status})
            print(json.dumps({"resamples": n, "completed_arm": f"{encoder}/{method}",
                              "arms": len(provenance), "of": len(missing)}), flush=True)
    assert len(draws) == 54
    if n < 2000:
        summary = {
            "status": "FUNCTIONAL_TEST_ONLY_NOT_FOR_MANUSCRIPT",
            "resamples": n, "bootstrap_seed": SEED,
            "patient_clusters": 1843, "test_examinations": 2216,
            "invalid_draws_rejected": rejected,
            "all_54_arms_finite": all(np.isfinite(v).all() for v in draws.values()),
            "draw_shapes": sorted({tuple(v.shape) for v in draws.values()}),
            "reused_historical_draws": reused,
            "computed_arms": provenance,
            "elapsed_cpu_wall_seconds": time.perf_counter() - started,
        }
        (_TARGET_DIR / "STAGE_RESULT.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps({"status": summary["status"], "resamples": n,
                          "elapsed_seconds": summary["elapsed_cpu_wall_seconds"]}), flush=True)
        return
    panels = {name: panel_analysis(name, encoders, _MEANS, draws, n)
              for name, encoders in PANELS.items()}
    result = {
        "status": "completed_from_verified_frozen_checkpoints",
        "resamples": n, "bootstrap_seed": SEED,
        "patient_clusters": 1843, "test_examinations": 2216,
        "invalid_draws_rejected": rejected,
        "sampling_unit": "patient; examinations retained within sampled patient",
        "condition": "fixed encoders, checkpoints, three training seeds and validation choices",
        "interval": "percentile 2.5/97.5 from shared patient-cluster draws",
        "selection_partition": "internal 2985-examination checkpoint-selection set",
        "reporting_partition": "internal 2216-examination test set",
        "panels": panels, "source_records": sources,
        "reused_historical_draws": reused, "computed_arms": provenance,
        "inference_manifest_sha256": sha(MANIFEST),
        "elapsed_cpu_wall_seconds": time.perf_counter() - started,
        "contains_identifiers": False,
    }
    output = ROOT / "CLEAN_PANEL_RESULTS.json"
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    (RELEASE / "CLEAN_PANEL_RESULTS.json").write_text(output.read_text())
    clean = panels["Clean"]
    excluded = panels["Excluded"]
    compat = {
        "status": "completed", "selection_metric": "internal_validation_auroc",
        "bootstrap_seed": SEED, "resamples": n, "patients": 1843,
        "test_examinations": 2216,
        "selection_choices": clean["selection"]["auroc"]["choices"],
        "needed_methods": list(AGGREGATORS),
        "strategies": clean["selection"]["auroc"]["strategies"],
        "directed_pairs": clean["selection"]["auroc"]["directed_pairs"],
        "summaries": {
            "all": clean["selection"]["auroc"]["gap_summary"],
            "no_simclr": excluded["selection"]["auroc"]["gap_summary"],
        },
        "proof": provenance + reused, "invalid_draws_rejected": rejected,
        "elapsed_cpu_seconds": result["elapsed_cpu_wall_seconds"],
        "contains_identifiers": False, "predictions_exported": False,
    }
    (ROOT / "CLEAN_TRANSFER_BOOTSTRAP.json").write_text(json.dumps(compat, indent=2, sort_keys=True) + "\n")
    panel_compat = {}
    for label, name in (("all", "Clean"), ("no_simclr", "Excluded"), ("original", "Original")):
        metric = panels[name]["metrics"]["auroc"]
        reg = metric["oracle_regret"]
        panel_compat[label] = {
            "median_kendall_tau": metric["kendall_tau_b"]["median"],
            "range_minus_span": metric["range_minus_span"],
            "oracle_regret_mean": reg["mean"],
            "oracle_regret_median": reg["median"],
            "oracle_regret_max": reg["maximum"],
        }
    panel_compat.update({"resamples": n, "bootstrap_seed": SEED, "patients": 1843,
                         "condition": result["condition"]})
    (ROOT / "PANEL_BOOTSTRAP_SUMMARY.json").write_text(json.dumps(panel_compat, indent=2, sort_keys=True) + "\n")
    with (ROOT / "CLEAN_ARM_BOOTSTRAP_SUMMARY.tsv").open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(("encoder", "aggregator", "metric", "three_seed_test_mean",
                         "patient_ci_low", "patient_ci_high", "resamples", "patient_clusters"))
        for encoder in PANELS["Clean"]:
            for method in AGGREGATORS:
                for metric in METRICS:
                    value = clean["matrix"][encoder][method]["test"][metric]
                    writer.writerow((encoder, method, metric, value["point"],
                                     value["ci_low"], value["ci_high"], n, 1843))
    print(json.dumps({"status": result["status"], "panels": list(panels),
                      "resamples": n, "elapsed_seconds": result["elapsed_cpu_wall_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
