#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json

from ka_fusion_mil.training.ct_rate_cross_task import run_ct_rate_cross_task


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repository-metadata", required=True)
    parser.add_argument("--image-cache-root", required=True)
    parser.add_argument("--feature-cache-root", required=True)
    parser.add_argument("--training-labels", required=True)
    parser.add_argument("--validation-labels", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--third-party-root", required=True)
    parser.add_argument("--input-view", default="triwindow")
    parser.add_argument("--no-position", action="store_true")
    parser.add_argument("--position-mode", default="index", choices=("index", "physical"))
    parser.add_argument(
        "--slice-selection", default="full", choices=("full", "sparse_extent", "dense_centre")
    )
    parser.add_argument("--train-metadata", default=None)
    parser.add_argument("--validation-metadata", default=None)
    # Coverage mode: fit and select inside the frozen subset's training volumes,
    # report once on the development partition, never touch official validation.
    parser.add_argument("--coverage-subset", default=None)
    # Report on the development partition using a selection split held out of
    # training, leaving official validation unspent.
    parser.add_argument("--holdout-report", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    result = run_ct_rate_cross_task(
        repository_metadata=args.repository_metadata,
        image_cache_root=args.image_cache_root,
        feature_cache_root=args.feature_cache_root,
        training_labels_csv=args.training_labels,
        validation_labels_csv=args.validation_labels,
        method=args.method,
        seed=args.seed,
        output_dir=args.output_dir,
        third_party_root=args.third_party_root,
        input_view=args.input_view,
        use_position=not args.no_position,
        position_mode=args.position_mode,
        selection=args.slice_selection,
        train_metadata_csv=args.train_metadata,
        validation_metadata_csv=args.validation_metadata,
        coverage_subset_path=args.coverage_subset,
        holdout_report=args.holdout_report,
        device_name=args.device,
        workers=args.workers,
    )
    print(json.dumps({
        "status": result["status"], "method": result["method"],
        "seed": result["seed"], "validation_metrics": result["validation_metrics"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
