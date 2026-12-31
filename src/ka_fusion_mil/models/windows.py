"""Patient-adaptive calibration conditioned by CT window statistics."""

import torch
import torch.nn as nn


class PatientWindowCalibration(nn.Module):
    """Modulate slice descriptors using patient-level CT-window statistics.

    The final projection is zero-initialized, making the initial transform an
    exact identity. Bounded feature scales and biases preserve the pretrained
    representation while allowing joint lung/mediastinal/bone adaptation.
    """

    def __init__(
        self,
        feature_dim,
        channels=3,
        hidden_dim=16,
        max_log_scale=0.10,
        max_bias=0.10,
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.channels = channels
        self.max_log_scale = max_log_scale
        self.max_bias = max_bias
        self.statistics_encoder = nn.Sequential(
            nn.Linear(channels * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, feature_dim * 2),
        )
        nn.init.zeros_(self.statistics_encoder[-1].weight)
        nn.init.zeros_(self.statistics_encoder[-1].bias)

    def calibration_parameters(self, x):
        """Return patient-specific feature scales and biases."""
        if x.ndim != 5 or x.shape[2] != self.channels:
            raise ValueError(
                f"expected [batch, slices, {self.channels}, height, width], "
                f"received {tuple(x.shape)}"
            )
        means = x.mean(dim=(1, 3, 4))
        variances = x.var(dim=(1, 3, 4), unbiased=False)
        statistics = torch.cat((means, torch.log1p(variances)), dim=-1)
        log_scale, bias = self.statistics_encoder(statistics).chunk(2, dim=-1)
        scale = torch.exp(self.max_log_scale * torch.tanh(log_scale))
        bias = self.max_bias * torch.tanh(bias)
        return scale, bias

    def forward(self, x, features):
        if features.ndim != 3 or features.shape[0] != x.shape[0]:
            raise ValueError(
                "features must be [batch, slices, feature_dim] and align with x"
            )
        if features.shape[2] != self.feature_dim:
            raise ValueError(
                f"expected feature dimension {self.feature_dim}, "
                f"received {features.shape[2]}"
            )
        scale, bias = self.calibration_parameters(x)
        return features * scale[:, None, :] + bias[:, None, :]



class WindowSpecificResidualAdapter(nn.Module):
    """Generate a memory-safe residual for the auxiliary CT-window features.

    Lung, mediastinal, and bone channels receive separate low-resolution
    spatial filters. Patient-level mean and variance statistics gate the three
    branches before they are projected to the auxiliary feature dimension.
    The scalar residual gate starts at zero, so enabling this module preserves
    the encoder-matched AB-MIL logits exactly at initialization. Unlike an
    input transform, this side branch does not retain gradients through the
    frozen ImageNet stem.
    """

    def __init__(
        self,
        channels=3,
        features_per_window=8,
        output_dim=64,
        hidden_dim=16,
        spatial_stride=4,
    ):
        super().__init__()
        self.channels = channels
        self.features_per_window = features_per_window
        self.output_dim = output_dim
        self.spatial = nn.Sequential(
            nn.AvgPool2d(kernel_size=spatial_stride, stride=spatial_stride),
            nn.Conv2d(
                channels,
                channels * features_per_window,
                kernel_size=3,
                padding=1,
                groups=channels,
                bias=False,
            ),
            nn.GELU(),
        )
        self.statistics_encoder = nn.Sequential(
            nn.Linear(channels * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, channels),
        )
        descriptor_dim = channels * features_per_window * 2
        self.output_projection = nn.Sequential(
            nn.Linear(descriptor_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.GELU(),
            nn.Linear(output_dim, output_dim),
        )
        self.residual_scale = nn.Parameter(torch.zeros(()))

    def patient_window_gates(self, x):
        if x.ndim != 5 or x.shape[2] != self.channels:
            raise ValueError(
                f"expected [batch, slices, {self.channels}, height, width], "
                f"received {tuple(x.shape)}"
            )
        means = x.mean(dim=(1, 3, 4))
        variances = x.var(dim=(1, 3, 4), unbiased=False)
        statistics = torch.cat((means, torch.log1p(variances)), dim=-1)
        return torch.sigmoid(self.statistics_encoder(statistics))

    def forward(self, x):
        batch_size, num_slices, channels, height, width = x.shape
        if channels != self.channels:
            raise ValueError(
                f"expected {self.channels} windows, received {channels}"
            )
        gates = self.patient_window_gates(x)
        flattened = x.reshape(batch_size * num_slices, channels, height, width)
        spatial = self.spatial(flattened)
        spatial = spatial.reshape(
            batch_size,
            num_slices,
            channels,
            self.features_per_window,
            spatial.shape[-2],
            spatial.shape[-1],
        )
        spatial = spatial * gates[:, None, :, None, None, None]
        average = spatial.mean(dim=(-2, -1))
        maximum = spatial.amax(dim=(-2, -1))
        descriptor = torch.cat((average, maximum), dim=-1).flatten(start_dim=2)
        residual = self.output_projection(descriptor)
        return torch.tanh(self.residual_scale) * residual
class CrossWindowInteractionResidual(nn.Module):
    """Encode deterministic density relations among the three CT windows.

    The fixed ImageNet normalization is reversed before signed and absolute
    pairwise window differences are formed. Separate low-resolution filters and
    a patient-statistics gate summarize those six interaction maps. The branch
    returns a zero-initialized 64-dimensional auxiliary residual and never
    modifies the input to the ImageNet encoder.
    """

    def __init__(
        self,
        channels=3,
        features_per_interaction=4,
        output_dim=64,
        hidden_dim=24,
        spatial_stride=4,
    ):
        super().__init__()
        if channels != 3:
            raise ValueError("cross-window interactions require exactly three windows")
        self.channels = channels
        self.num_interactions = 6
        self.features_per_interaction = features_per_interaction
        self.output_dim = output_dim
        self.register_buffer(
            "imagenet_mean",
            torch.tensor((0.485, 0.456, 0.406)).view(1, 1, 3, 1, 1),
        )
        self.register_buffer(
            "imagenet_std",
            torch.tensor((0.229, 0.224, 0.225)).view(1, 1, 3, 1, 1),
        )
        self.spatial = nn.Sequential(
            nn.AvgPool2d(kernel_size=spatial_stride, stride=spatial_stride),
            nn.Conv2d(
                self.num_interactions,
                self.num_interactions * features_per_interaction,
                kernel_size=3,
                padding=1,
                groups=self.num_interactions,
                bias=False,
            ),
            nn.GELU(),
        )
        self.statistics_encoder = nn.Sequential(
            nn.Linear(self.num_interactions * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, self.num_interactions),
        )
        descriptor_dim = self.num_interactions * features_per_interaction * 2
        self.output_projection = nn.Sequential(
            nn.Linear(descriptor_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.GELU(),
            nn.Linear(output_dim, output_dim),
        )
        self.residual_scale = nn.Parameter(torch.zeros(()))

    def recover_window_renderings(self, x):
        if x.ndim != 5 or x.shape[2] != self.channels:
            raise ValueError(
                f"expected [batch, slices, {self.channels}, height, width], "
                f"received {tuple(x.shape)}"
            )
        return (x * self.imagenet_std + self.imagenet_mean).clamp(0.0, 1.0)

    def interaction_maps(self, x):
        windows = self.recover_window_renderings(x)
        lung, mediastinal, bone = windows.unbind(dim=2)
        signed = (
            lung - mediastinal,
            mediastinal - bone,
            lung - bone,
        )
        absolute = tuple(difference.abs() for difference in signed)
        return torch.stack(signed + absolute, dim=2)

    def patient_interaction_gates(self, interactions):
        means = interactions.mean(dim=(1, 3, 4))
        variances = interactions.var(dim=(1, 3, 4), unbiased=False)
        statistics = torch.cat((means, torch.log1p(variances)), dim=-1)
        return torch.sigmoid(self.statistics_encoder(statistics))

    def forward(self, x):
        batch_size, num_slices = x.shape[:2]
        interactions = self.interaction_maps(x)
        gates = self.patient_interaction_gates(interactions)
        flattened = interactions.flatten(0, 1)
        spatial = self.spatial(flattened)
        spatial = spatial.reshape(
            batch_size,
            num_slices,
            self.num_interactions,
            self.features_per_interaction,
            spatial.shape[-2],
            spatial.shape[-1],
        )
        spatial = spatial * gates[:, None, :, None, None, None]
        average = spatial.mean(dim=(-2, -1))
        maximum = spatial.amax(dim=(-2, -1))
        descriptor = torch.cat((average, maximum), dim=-1).flatten(start_dim=2)
        residual = self.output_projection(descriptor)
        return torch.tanh(self.residual_scale) * residual
