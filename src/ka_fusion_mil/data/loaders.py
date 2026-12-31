"""Patient-stratified and class-balanced data-loader construction."""

import copy
import json
import os
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from torchvision import transforms

from .dataset import LungCTDataset, slice_collate_fn


def _patient_splits_from_manifest(manifest_path, full_dataset):
    """Load disjoint patient splits and verify every declared label."""
    path = Path(manifest_path).expanduser().resolve()
    payload = json.loads(path.read_text(encoding="utf-8"))
    available = {
        patient_id: int(full_dataset.samples[full_dataset.patient_to_samples[patient_id][0]][1])
        for patient_id in full_dataset.patient_ids
    }
    split_patients = {}
    assigned = set()
    for split in ("train", "validation", "test"):
        records = payload.get("splits", {}).get(split, [])
        patients = []
        for record in records:
            patient_id = str(record["patient_id"])
            label = int(record["label"])
            if patient_id not in available:
                raise ValueError(f"manifest {split} contains unknown patient: {patient_id}")
            if available[patient_id] != label:
                raise ValueError(
                    f"manifest label mismatch for {patient_id}: {label} != {available[patient_id]}"
                )
            if patient_id in assigned:
                raise ValueError(f"patient appears in multiple manifest splits: {patient_id}")
            assigned.add(patient_id)
            patients.append(patient_id)
        split_patients[split] = patients
    if not split_patients["train"] or not split_patients["validation"]:
        raise ValueError("manifest train and validation splits must both be non-empty")
    return split_patients, path


def get_balanced_dataloaders(
    data_root,
    batch_size=4,
    slices_per_patient=7,
    model_type="resnet50",
    series_policy="largest",
    dicom_sort="metadata",
    balance_mode="sampler_and_class_weights",
    sampler_epoch_multiplier=2,
    input_view="triwindow",
):
    """Build leakage-free patient-level train, validation, and test loaders."""
    input_size = 224
    if model_type == "inception_v3":
        input_size = 299
    cache_dir = os.environ.get("BSPC_INPUT_CACHE") or None
    using_cache = cache_dir is not None
    num_workers = int(os.environ.get(
        "BSPC_NUM_WORKERS", "6" if using_cache else "4"
    ))
    prefetch_factor = int(os.environ.get(
        "BSPC_PREFETCH_FACTOR", "4" if using_cache else "2"
    ))
    if num_workers < 1 or prefetch_factor < 1:
        raise ValueError("DataLoader workers and prefetch factor must be positive")

    train_transform = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    evaluation_transform = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    full_dataset = LungCTDataset(
        data_root,
        transform=None,
        slices_per_patient=slices_per_patient,
        input_size=input_size,
        series_policy=series_policy,
        dicom_sort=dicom_sort,
        cache_dir=cache_dir,
        input_view=input_view,
    )

    labels = np.asarray([label for _, label, _ in full_dataset.samples], dtype=np.int64)
    class_counts = np.bincount(labels, minlength=2)
    print(
        f"Eligible patients: yang={class_counts[0]}, ying={class_counts[1]}; "
        f"series_policy={series_policy}, dicom_sort={dicom_sort}"
    )
    print(f"Discovery statistics: {dict(full_dataset.discovery_stats)}")

    print(
        f"Input source: {'cache=' + cache_dir if using_cache else 'direct DICOM'}; "
        f"workers={num_workers}, prefetch_factor={prefetch_factor}, "
        f"persistent_workers={using_cache}"
    )
    patient_ids = full_dataset.patient_ids
    patient_labels = [
        full_dataset.samples[full_dataset.patient_to_samples[patient_id][0]][1]
        for patient_id in patient_ids
    ]

    manifest_path = os.environ.get("BSPC_SPLIT_MANIFEST")
    if manifest_path:
        split_patients, resolved_manifest = _patient_splits_from_manifest(
            manifest_path, full_dataset,
        )
        train_patients = split_patients["train"]
        val_patients = split_patients["validation"]
        test_patients = split_patients["test"]
        print(f"Patient split source: manifest={resolved_manifest}")
    else:
        train_patients, temp_patients, train_labels, temp_labels = train_test_split(
            patient_ids,
            patient_labels,
            test_size=0.2,
            random_state=42,
            stratify=patient_labels,
        )
        val_patients, test_patients, _, _ = train_test_split(
            temp_patients,
            temp_labels,
            test_size=0.5,
            random_state=42,
            stratify=temp_labels,
        )
        print("Patient split source: deterministic fallback seed=42")

    train_indices = [
        index
        for patient_id in train_patients
        for index in full_dataset.patient_to_samples[patient_id]
    ]
    val_indices = [
        index
        for patient_id in val_patients
        for index in full_dataset.patient_to_samples[patient_id]
    ]
    test_indices = [
        index
        for patient_id in test_patients
        for index in full_dataset.patient_to_samples[patient_id]
    ]

    train_labels_array = labels[train_indices]
    train_classes = np.unique(train_labels_array)
    if not np.array_equal(train_classes, np.array([0, 1])):
        raise ValueError(f"training split must contain both classes, found {train_classes.tolist()}")
    class_weights = compute_class_weight(
        "balanced", classes=train_classes, y=train_labels_array,
    )
    sample_weights = np.asarray(
        [class_weights[label] for label in labels], dtype=np.float64,
    )

    train_view = copy.copy(full_dataset)
    validation_view = copy.copy(full_dataset)
    test_view = copy.copy(full_dataset)
    train_view.transform = train_transform
    validation_view.transform = evaluation_transform
    test_view.transform = evaluation_transform

    train_dataset = Subset(train_view, train_indices)
    validation_dataset = Subset(validation_view, val_indices)
    test_dataset = Subset(test_view, test_indices)

    supported_balance_modes = {
        "sampler_and_class_weights",
        "sampler_only",
        "class_weights_only",
    }
    if balance_mode not in supported_balance_modes:
        raise ValueError(
            f"Unsupported balance mode {balance_mode!r}; "
            f"choose from {sorted(supported_balance_modes)}"
        )

    if not isinstance(sampler_epoch_multiplier, int) or sampler_epoch_multiplier < 1:
        raise ValueError("sampler_epoch_multiplier must be a positive integer")

    use_balanced_sampler = balance_mode != "class_weights_only"
    train_sampler = None
    if use_balanced_sampler:
        train_sampler = WeightedRandomSampler(
            weights=sample_weights[train_indices],
            num_samples=len(train_indices) * sampler_epoch_multiplier,
            replacement=True,
        )

    common = {
        "batch_size": batch_size,
        "collate_fn": slice_collate_fn,
        "pin_memory": True,
        "num_workers": num_workers,
        "prefetch_factor": prefetch_factor,
    }
    train_loader = DataLoader(
        train_dataset,
        sampler=train_sampler,
        shuffle=not use_balanced_sampler,
        persistent_workers=using_cache,
        **common,
    )
    val_loader = DataLoader(validation_dataset, shuffle=False, **common)
    test_loader = DataLoader(test_dataset, shuffle=False, **common)

    return train_loader, val_loader, test_loader, class_weights
