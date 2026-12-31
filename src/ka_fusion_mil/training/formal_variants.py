"""Pre-specified single-seed variants for the formal BSPC study."""

from .improved import train_improved_model


FORMAL_VARIANTS = {
    "mean_mlp": {
        "aggregation_type": "mean",
        "use_auxiliary": False,
        "classifier_type": "mlp",
        "use_attention_regularization": False,
    },
    "aux_mean_mlp": {
        "aggregation_type": "mean",
        "use_auxiliary": True,
        "classifier_type": "mlp",
        "use_attention_regularization": False,
    },
    "attention_mlp": {
        "aggregation_type": "hdmil",
        "use_auxiliary": True,
        "classifier_type": "mlp",
        "use_attention_regularization": False,
    },
    "attention_basis": {
        "aggregation_type": "hdmil",
        "use_auxiliary": True,
        "classifier_type": "basis",
        "use_attention_regularization": False,
    },
    "full": {
        "aggregation_type": "hdmil",
        "use_auxiliary": True,
        "classifier_type": "basis",
        "use_attention_regularization": True,
    },
}


def get_formal_variant(name):
    """Return a defensive copy of a registered formal configuration."""
    try:
        return dict(FORMAL_VARIANTS[name])
    except KeyError as error:
        choices = ", ".join(FORMAL_VARIANTS)
        raise ValueError(f"Unknown formal variant {name!r}; choose from {choices}") from error


def train_formal_variant(
    variant,
    data_root="../data",
    epochs=200,
    lr=1e-4,
    slices_per_patient=55,
    patience=30,
    model_type="resnet50",
    series_policy="largest",
    dicom_sort="metadata",
):
    """Train one pre-specified variant with otherwise identical settings."""
    configuration = get_formal_variant(variant)
    print(f"Formal variant: {variant}")
    print(f"Formal variant configuration: {configuration}")
    return train_improved_model(
        data_root=data_root,
        epochs=epochs,
        lr=lr,
        slices_per_patient=slices_per_patient,
        patience=patience,
        model_type=model_type,
        series_policy=series_policy,
        dicom_sort=dicom_sort,
        **configuration,
    )
