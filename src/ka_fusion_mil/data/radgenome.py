"""Audited streaming intake for the public RadGenome-ChestCT volumes."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import struct
import subprocess
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from urllib.parse import quote

import numpy as np
from PIL import Image

from .dataset import DEFAULT_WINDOW_SETTINGS, apply_window


RADGENOME_DATASET = "RadGenome/RadGenome-ChestCT"
RADGENOME_DOI = "10.57967/hf/5331"
RADGENOME_LICENSE = "CC-BY-4.0"
RADGENOME_REVISION = "9f7043ea46a5bfa1adc5f209be017fd085527b28"
RADGENOME_MIRROR = "https://hf-mirror.com"
RADGENOME_SPLIT_PREFIXES = {
    "dataset/train_preprocessed/": "training",
    "dataset/valid_preprocessed/": "validation",
}


@dataclass(frozen=True)
class RadGenomeVolume:
    """One immutable public repository volume."""

    repository_path: str
    split: str
    sha256: str
    size: int

    @property
    def cache_key(self) -> str:
        identity = (
            f"{RADGENOME_DATASET}@{RADGENOME_REVISION}\n"
            f"{self.repository_path}\n{self.sha256}\n{self.size}"
        )
        return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def _safe_repository_path(value: str) -> str:
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or "\\" in value:
        raise ValueError(f"Unsafe repository path: {value!r}")
    return path.as_posix()


def load_radgenome_repository_metadata(path: str | Path) -> tuple[dict, list[RadGenomeVolume]]:
    """Load a pinned Hugging Face API response and extract only official NIfTI volumes."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("id") != RADGENOME_DATASET:
        raise ValueError(f"Unexpected public repository: {payload.get('id')!r}")
    if payload.get("sha") != RADGENOME_REVISION:
        raise ValueError(
            f"RadGenome revision mismatch: {payload.get('sha')!r} != {RADGENOME_REVISION}"
        )
    if payload.get("private") or payload.get("disabled"):
        raise ValueError("RadGenome repository is not available for public intake")
    license_name = str(payload.get("cardData", {}).get("license", "")).casefold()
    if license_name != "cc-by-4.0":
        raise ValueError(f"Unexpected RadGenome license: {license_name!r}")

    volumes: list[RadGenomeVolume] = []
    seen_paths: set[str] = set()
    for item in payload.get("siblings", []):
        repository_path = _safe_repository_path(str(item.get("rfilename", "")))
        split = next(
            (
                split_name
                for prefix, split_name in RADGENOME_SPLIT_PREFIXES.items()
                if repository_path.startswith(prefix)
            ),
            None,
        )
        if split is None or not repository_path.endswith(".nii.gz"):
            continue
        if repository_path in seen_paths:
            raise ValueError(f"Duplicate RadGenome repository path: {repository_path}")
        seen_paths.add(repository_path)
        lfs = item.get("lfs") or {}
        digest = str(lfs.get("sha256", ""))
        size = int(item.get("size", 0))
        if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
            raise ValueError(f"Missing LFS SHA-256 for {repository_path}")
        if size <= 0 or int(lfs.get("size", -1)) != size:
            raise ValueError(f"Invalid LFS size for {repository_path}")
        volumes.append(RadGenomeVolume(repository_path, split, digest, size))

    counts = {split: sum(volume.split == split for volume in volumes) for split in ("training", "validation")}
    if counts != {"training": 24_129, "validation": 1_564}:
        raise ValueError(f"Unexpected RadGenome volume counts: {counts}")
    volumes.sort(key=lambda volume: volume.repository_path)
    return payload, volumes


def radgenome_aggregate_record(payload: dict, volumes: list[RadGenomeVolume]) -> dict:
    """Return a distributable audit record without public scan identifiers."""
    counts = {split: sum(volume.split == split for volume in volumes) for split in ("training", "validation")}
    byte_counts = {
        split: sum(volume.size for volume in volumes if volume.split == split)
        for split in ("training", "validation")
    }
    fingerprint = hashlib.sha256(
        "\n".join(
            f"{volume.repository_path}\t{volume.sha256}\t{volume.size}"
            for volume in volumes
        ).encode("utf-8")
    ).hexdigest()
    return {
        "schema_version": 1,
        "dataset": RADGENOME_DATASET,
        "dataset_doi": RADGENOME_DOI,
        "license": RADGENOME_LICENSE,
        "repository_revision": RADGENOME_REVISION,
        "repository_private": bool(payload.get("private")),
        "repository_gated": bool(payload.get("gated")),
        "role": "external_unlabelled_chest_ct_pretraining",
        "target_task_labels_used": False,
        "locked_test_accessed": False,
        "prohibited_claim": "Gram-positive/Gram-negative external validation",
        "volume_counts": counts,
        "volume_bytes": byte_counts,
        "volume_manifest_fingerprint_sha256": fingerprint,
        "contains_scan_identifiers": False,
    }


def sha256_file(path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_radgenome_volume(
    volume: RadGenomeVolume,
    destination: str | Path,
    *,
    mirror: str = RADGENOME_MIRROR,
    wget: str = "wget",
) -> Path:
    """Resume one pinned download and require the repository LFS digest."""
    destination = Path(destination).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    escaped_path = quote(volume.repository_path, safe="/")
    url = (
        f"{mirror.rstrip('/')}/datasets/{RADGENOME_DATASET}/resolve/"
        f"{RADGENOME_REVISION}/{escaped_path}"
    )
    subprocess.run(
        [
            wget,
            "--continue",
            "--quiet",
            "--timeout=60",
            "--tries=3",
            "--output-document",
            str(destination),
            url,
        ],
        check=True,
    )
    if destination.stat().st_size != volume.size:
        destination.unlink()
        raise ValueError(
            f"Downloaded size mismatch for {volume.repository_path}: "
            f"{destination.stat().st_size} != {volume.size}"
        )
    observed = sha256_file(destination)
    if observed != volume.sha256:
        destination.unlink()
        raise ValueError(
            f"Downloaded SHA-256 mismatch for {volume.repository_path}: "
            f"{observed} != {volume.sha256}"
        )
    return destination


def load_nifti1_gz(path: str | Path) -> tuple[np.ndarray, dict]:
    """Decode the constrained float32 NIfTI-1 layout used by RadGenome."""
    with gzip.open(path, "rb") as handle:
        raw = handle.read()
    if len(raw) < 352:
        raise ValueError("Truncated NIfTI payload")
    if struct.unpack("<i", raw[:4])[0] == 348:
        endian = "<"
    elif struct.unpack(">i", raw[:4])[0] == 348:
        endian = ">"
    else:
        raise ValueError("Not a NIfTI-1 header")
    dimensions = struct.unpack(endian + "8h", raw[40:56])
    rank = int(dimensions[0])
    shape = tuple(int(value) for value in dimensions[1 : rank + 1])
    datatype = int(struct.unpack(endian + "h", raw[70:72])[0])
    bitpix = int(struct.unpack(endian + "h", raw[72:74])[0])
    pixdim = tuple(float(value) for value in struct.unpack(endian + "8f", raw[76:108])[1 : rank + 1])
    offset = int(round(struct.unpack(endian + "f", raw[108:112])[0]))
    slope = float(struct.unpack(endian + "f", raw[112:116])[0])
    intercept = float(struct.unpack(endian + "f", raw[116:120])[0])
    if rank != 3 or len(shape) != 3 or min(shape) < 1:
        raise ValueError(f"RadGenome input must be a non-empty 3-D NIfTI, got {shape}")
    if datatype != 16 or bitpix != 32:
        raise ValueError(f"Expected float32 NIfTI datatype 16/32, got {datatype}/{bitpix}")
    if offset < 352 or offset % 16 != 0:
        raise ValueError(f"Unexpected NIfTI data offset: {offset}")
    expected_values = int(np.prod(shape, dtype=np.int64))
    expected_bytes = offset + expected_values * 4
    if len(raw) != expected_bytes:
        raise ValueError(f"NIfTI payload size mismatch: {len(raw)} != {expected_bytes}")
    array = np.frombuffer(raw, dtype=endian + "f4", count=expected_values, offset=offset)
    volume = array.reshape(shape, order="F")
    if not np.isfinite(volume).all():
        raise ValueError("NIfTI volume contains non-finite voxels")
    effective_slope = 1.0 if slope == 0.0 else slope
    if effective_slope != 1.0 or intercept != 0.0:
        volume = volume.astype(np.float32) * effective_slope + intercept
    return volume, {
        "shape": list(shape),
        "pixdim": list(pixdim),
        "datatype_code": datatype,
        "bitpix": bitpix,
        "scl_slope": slope,
        "scl_inter": intercept,
    }


def centered_slice_indices(depth: int, slices: int) -> np.ndarray:
    if slices < 1:
        raise ValueError("slices must be positive")
    if depth < slices:
        raise ValueError(f"Volume depth {depth} is smaller than requested slices {slices}")
    start = (depth - slices) // 2
    return np.arange(start, start + slices, dtype=np.int64)


def quantile_slice_indices(depth: int, slices: int) -> np.ndarray:
    """Evenly spaced sections spanning the whole series.

    The centred rule keeps a contiguous slab that covers only about a quarter of
    the scanned extent, and how much anatomy that slab holds varies with the
    acquisition z-spacing.  This rule instead covers every series end to end, at
    the cost of a section spacing that varies between examinations.
    """

    if slices < 1:
        raise ValueError("slices must be positive")
    if depth < slices:
        raise ValueError(f"Volume depth {depth} is smaller than requested slices {slices}")
    positions = np.linspace(0.0, depth - 1.0, slices)
    indices = np.rint(positions).astype(np.int64)
    # Rounding can tie adjacent positions together when depth is close to
    # slices; keeping the sections strictly increasing preserves axial order.
    for position in range(1, slices):
        if indices[position] <= indices[position - 1]:
            indices[position] = indices[position - 1] + 1
    if indices[-1] > depth - 1:
        raise ValueError("quantile selection overflowed the volume depth")
    return indices


SLICE_INDEX_RULES = {
    "centred": centered_slice_indices,
    "quantile": quantile_slice_indices,
}


def render_radgenome_volume(
    volume: np.ndarray,
    *,
    slices: int = 55,
    input_size: int = 224,
    window_settings: dict[str, tuple[int, int]] | None = None,
    slice_rule: str = "centred",
) -> np.ndarray:
    """Render axial slices into the target study's three-window uint8 input.

    ``slice_rule`` defaults to ``centred``, which is what produced every frozen
    cache and result.
    """
    if volume.ndim != 3:
        raise ValueError(f"Expected a 3-D volume, got shape {volume.shape}")
    if input_size < 1:
        raise ValueError("input_size must be positive")
    if slice_rule not in SLICE_INDEX_RULES:
        raise ValueError(f"unknown slice rule: {slice_rule}")
    settings = window_settings or DEFAULT_WINDOW_SETTINGS
    outputs = []
    for index in SLICE_INDEX_RULES[slice_rule](volume.shape[2], slices):
        # NIfTI stores x as its fastest dimension; PIL expects rows then columns.
        axial = np.asarray(volume[:, :, int(index)], dtype=np.float32).T
        channels = []
        for name in ("lung", "mediastinal", "bone"):
            windowed = apply_window(axial, *settings[name])
            resized = Image.fromarray(windowed, mode="L").resize((input_size, input_size))
            channels.append(np.asarray(resized, dtype=np.uint8))
        outputs.append(np.stack(channels, axis=-1))
    return np.stack(outputs, axis=0)


def write_cache_atomically(path: str | Path, rendered: np.ndarray) -> str:
    path = Path(path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}.npy")
    np.save(temporary, rendered, allow_pickle=False)
    os.replace(temporary, path)
    return sha256_file(path)
