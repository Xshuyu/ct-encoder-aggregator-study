# Frozen CT encoders and aggregator transfer

Research code and aggregate results accompanying **Window effects and aggregator transfer across frozen CT encoders: a patient-isolated contrastive control**.

This repository contains the CT experiment engine's static Python dependency closure, patient-isolated SimCLR reference workflows, experiment configuration, frozen aggregate results, and a graphical-abstract script. It does not contain CT images, patient identifiers, patient-level predictions, feature caches, pretrained models, or trained checkpoints.

## Reproduce aggregate checks and the graphical abstract

Use Python 3.10 or later. Install `requirements-aggregate.txt` in your own environment, then run:

```sh
python scripts/verify_aggregates.py
python scripts/build_graphical_abstract.py
```

Outputs are written to `generated/`. The verification reads existing frozen summaries; it does not recompute patient-bootstrap confidence intervals, run inference, or train a model. These commands were tested locally. See `VALIDATION.md` for the tested scope.

## Experiment source

- `src/ka_fusion_mil/`: source dependency closure for CT downstream training, feature caching, and the original representation engine.
- `scripts/run_ct_rate_cross_task.py`: original configurable downstream CLI.
- `reference_workflows/simclr_clean/`: patient-isolated pretraining and split derivation.
- `reference_workflows/simclr_clean_extension/`: full-panel aggregate analysis, prediction reconstruction, and paired-bootstrap reference code.
- `configs/`: frozen study settings and the original Clean encoder RUN_STARTED configuration snapshot. Its historical `status: running` describes the start record, not a currently running experiment; no new training was performed for this release.
- `results/`: aggregate matrices and uncertainty summaries; private evidence paths and runtime metadata were removed, without changing scientific values.
- `SOURCE_PROVENANCE.json`: input/output hashes and copy transformations.

The training/reference workflows are research source snapshots, **not a one-command reproduction distribution**. Author-local paths have been replaced by `/path/to/...`; configure paths, install relevant dependencies, and obtain data and third-party implementations independently under their own terms. Historical workflow paths and directory assumptions require adaptation to a new workspace. No end-to-end training, feature extraction, inference, or patient-level bootstrap was rerun for this release. Third-party model implementations and weights are not redistributed. DINOv2 and DINOv3 adapters additionally require their corresponding external packages/checkouts; these are not installed by requirements-engine.txt. Use the model sources recorded in the original adapters and observe their licenses.

For downstream CLI usage, set `PYTHONPATH=src` and use `python scripts/run_ct_rate_cross_task.py --help` in a suitably provisioned environment. Model-specific adapters may require third-party packages/checkouts beyond the declared Python dependencies. `requirements-engine.txt` records dependency lower bounds from the original project; it is not an exact environment lock.

## Data and interpretation

Obtain CT-RATE and RadGenome-Chest CT from their official sources, subject to their access and license terms:

- https://huggingface.co/datasets/ibrahimhamamci/CT-RATE
- https://huggingface.co/datasets/RadGenome/RadGenome-ChestCT

The main Clean panel uses patient-isolated contrastive pretraining. The historical Original SimCLR panel had unlabeled internal-test patient exposure (including checkpoint selection) and is retained as a sensitivity analysis. The official validation split is from the same hospital and had prior pilot use; it is not untouched external validation. Public encoder pretraining overlap cannot be fully excluded. Confidence intervals condition on frozen models, seeds, and validation-selected choices and do not quantify training uncertainty. These are methodological experiments, not a clinical deployment system.

## Reuse and attribution

Preserve existing source notices. No new blanket license is assigned in this release; third-party software, data, and model terms remain applicable. A public repository does not by itself grant an unrestricted software license. Cite the study by title until a verified publication identifier is available; no DOI is fabricated here.
