"""Deterministic NIfTI dimensionality adaptation for the Hulu-Med worker."""

from __future__ import annotations

import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator


@dataclass(frozen=True)
class PreparedNifti:
    """A processor-compatible NIfTI path plus non-sensitive derivation metadata."""

    image_path: str
    metadata: dict[str, Any]


@contextmanager
def prepare_nifti_for_hulu(
    image_path: str | Path,
    *,
    modality: str,
    work_root: str | Path,
) -> Iterator[PreparedNifti]:
    """Yield a 3D NIfTI without ever changing the uploaded source image.

    Hulu-Med's custom processor treats each NIfTI slice as a 2D image. A slice
    from a 4D input still has three dimensions and is rejected by its image
    processor. All valid 4D inputs are therefore reduced with a finite-value
    mean over every frame. The A-beta policy name matches the quantitative
    pipeline's existing versioned policy; other modalities use an explicit
    Hulu-only policy name rather than silently selecting a frame.
    """

    import nibabel as nib
    import numpy as np

    source = Path(image_path)
    if not source.is_file():
        raise ValueError("HULU_NIFTI_SOURCE_NOT_FOUND")
    try:
        image = nib.load(str(source))
    except Exception as exc:
        raise ValueError(f"HULU_NIFTI_UNREADABLE:{type(exc).__name__}") from exc

    shape = tuple(int(value) for value in image.shape)
    if len(shape) == 3 and all(value > 0 for value in shape):
        yield PreparedNifti(
            image_path=str(source),
            metadata={
                "derived": False,
                "frame_policy": "STATIC_3D",
                "input_shape": list(shape),
                "output_shape": list(shape),
                "selected_frame_indices": [0],
                "all_nonfinite_voxel_count": 0,
                "qc_flags": [],
            },
        )
        return
    if len(shape) != 4 or not all(value > 0 for value in shape):
        raise ValueError(f"HULU_NIFTI_DIMENSION_UNSUPPORTED:ndim={len(shape)}")

    frame_count = shape[3]
    source_data = np.asarray(image.dataobj, dtype=np.float64)
    finite = np.isfinite(source_data)
    finite_count = finite.sum(axis=3)
    finite_sum = np.where(finite, source_data, 0.0).sum(axis=3)
    mean = np.zeros(shape[:3], dtype=np.float64)
    np.divide(finite_sum, finite_count, out=mean, where=finite_count > 0)
    all_nonfinite = int(np.count_nonzero(finite_count == 0))
    qc_flags: list[str] = []
    if all_nonfinite:
        # Hulu's processor cannot normalize NaN/Inf slices. Zero is used only
        # in this temporary visual-model derivative and is explicitly audited.
        qc_flags.append("ALL_FRAMES_NONFINITE_VOXELS_ZERO_FILLED_FOR_HULU")

    root = Path(work_root)
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="hulu-derived-", dir=str(root)) as temporary:
        derived = Path(temporary) / "mean_all_frames.nii.gz"
        header = image.header.copy()
        header.set_data_shape(mean.shape)
        header.set_zooms(image.header.get_zooms()[:3])
        header.set_data_dtype(mean.dtype)
        nib.save(nib.Nifti1Image(mean, image.affine, header=header), str(derived))
        policy = "ABETA_MEAN_ALL_FRAMES_V1" if modality == "ABETA_PET" else "HULU_MEAN_ALL_FRAMES_V1"
        yield PreparedNifti(
            image_path=str(derived),
            metadata={
                "derived": True,
                "frame_policy": policy,
                "input_shape": list(shape),
                "output_shape": list(mean.shape),
                "selected_frame_indices": list(range(frame_count)),
                "all_nonfinite_voxel_count": all_nonfinite,
                "qc_flags": qc_flags,
            },
        )


@contextmanager
def prepare_image_for_hulu(
    image_path: str | Path,
    *,
    modality: str,
    work_root: str | Path,
) -> Iterator[PreparedNifti]:
    source = Path(image_path)
    lowered = source.name.lower()
    if lowered.endswith((".nii", ".nii.gz")):
        with prepare_nifti_for_hulu(source, modality=modality, work_root=work_root) as prepared:
            yield prepared
        return
    if not lowered.endswith((".png", ".jpg", ".jpeg")) or not source.is_file():
        raise ValueError("HULU_IMAGE_FORMAT_UNSUPPORTED")
    try:
        from PIL import Image
        with Image.open(source) as image:
            image.verify()
            size = list(image.size)
    except Exception as exc:
        raise ValueError(f"HULU_2D_IMAGE_UNREADABLE:{type(exc).__name__}") from exc
    yield PreparedNifti(
        image_path=str(source),
        metadata={
            "derived": False,
            "input_type": "2D",
            "format": "PNG" if lowered.endswith(".png") else "JPEG",
            "pixel_size": size,
            "qc_flags": [],
        },
    )
