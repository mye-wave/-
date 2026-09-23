#!/usr/bin/env python3
"""Audit CerebNet-style FastSurfer ROI localization against DeepCERES labels.

DeepCERES native NIfTI headers are not directly comparable with the raw OASIS
T1 headers. The arrays share the native T1 grid. This script determines the
remaining axis permutation and flips from whole-brain masks only, then audits
the cerebellum crop without using lobule labels for localization.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np
import SimpleITK as sitk
from scipy import ndimage


CEREBELLUM_ASEG_LABELS = (7, 8, 46, 47)
DEFAULT_PATCH_SIZE = (128, 128, 128)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--deepceres-native-dir", required=True)
    parser.add_argument("--fastsurfer-output-dir", required=True)
    parser.add_argument("--split-file", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--summary-json", required=True)
    parser.add_argument("--patch-size", nargs=3, type=int, default=DEFAULT_PATCH_SIZE)
    parser.add_argument("--fixed-permutation", nargs=3, type=int, default=(0, 1, 2))
    parser.add_argument("--fixed-flips", nargs=3, type=int, choices=(0, 1), default=(0, 1, 0))
    return parser.parse_args()


def load_subject_ids(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def load_nib_data(path: Path) -> tuple[nib.spatialimages.SpatialImage, np.ndarray]:
    image = nib.load(str(path))
    data = np.asarray(image.dataobj)
    if data.ndim == 4 and data.shape[-1] == 1:
        data = data[..., 0]
    if data.ndim != 3:
        raise ValueError(f"Expected 3D image at {path}, got {data.shape}")
    return image, data


def ras_to_lps_affine(affine: np.ndarray) -> np.ndarray:
    result = np.asarray(affine, dtype=np.float64).copy()
    result[0, :] *= -1.0
    result[1, :] *= -1.0
    return result


def nib_data_to_sitk(
    image: nib.spatialimages.SpatialImage,
    data_xyz: np.ndarray,
    pixel_id: int,
) -> sitk.Image:
    output = sitk.GetImageFromArray(np.transpose(data_xyz, (2, 1, 0)))
    affine = ras_to_lps_affine(image.affine)
    columns = [affine[:3, axis] for axis in range(3)]
    spacing = [math.sqrt(float(sum(value * value for value in column))) for column in columns]
    if min(spacing) <= 0:
        raise ValueError("Invalid affine-derived spacing")
    direction = np.column_stack(
        [column / scale for column, scale in zip(columns, spacing, strict=True)]
    )
    output.SetSpacing(tuple(spacing))
    output.SetOrigin(tuple(float(value) for value in affine[:3, 3]))
    output.SetDirection(tuple(float(value) for value in direction.ravel()))
    return sitk.Cast(output, pixel_id)


def resample_mask_to_reference(
    moving_image: nib.spatialimages.SpatialImage,
    moving_data_xyz: np.ndarray,
    fixed_image: nib.spatialimages.SpatialImage,
    fixed_data_xyz: np.ndarray,
) -> np.ndarray:
    moving = nib_data_to_sitk(moving_image, moving_data_xyz.astype(np.uint8), sitk.sitkUInt8)
    fixed = nib_data_to_sitk(fixed_image, fixed_data_xyz, sitk.sitkFloat32)
    output = sitk.Resample(
        moving,
        fixed,
        sitk.Transform(3, sitk.sitkIdentity),
        sitk.sitkNearestNeighbor,
        0,
        sitk.sitkUInt8,
    )
    return np.transpose(sitk.GetArrayFromImage(output), (2, 1, 0)) > 0


def resample_label_to_reference(
    moving_image: nib.spatialimages.SpatialImage,
    moving_data_xyz: np.ndarray,
    fixed_image: nib.spatialimages.SpatialImage,
    fixed_data_xyz: np.ndarray,
) -> np.ndarray:
    moving = nib_data_to_sitk(moving_image, moving_data_xyz.astype(np.uint8), sitk.sitkUInt8)
    fixed = nib_data_to_sitk(fixed_image, fixed_data_xyz, sitk.sitkFloat32)
    output = sitk.Resample(
        moving,
        fixed,
        sitk.Transform(3, sitk.sitkIdentity),
        sitk.sitkNearestNeighbor,
        0,
        sitk.sitkUInt8,
    )
    return np.transpose(sitk.GetArrayFromImage(output), (2, 1, 0))


def dice(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    denominator = int(mask_a.sum()) + int(mask_b.sum())
    return 0.0 if denominator == 0 else 2.0 * int(np.logical_and(mask_a, mask_b).sum()) / denominator


def orient_array(array: np.ndarray, permutation: tuple[int, int, int], flips: tuple[bool, bool, bool]) -> np.ndarray:
    result = np.transpose(array, permutation)
    for axis, do_flip in enumerate(flips):
        if do_flip:
            result = np.flip(result, axis=axis)
    return result


def infer_native_index_orientation(
    deep_mask: np.ndarray,
    raw_shape: tuple[int, int, int],
    fs_brain_raw: np.ndarray,
) -> tuple[tuple[int, int, int], tuple[bool, bool, bool], float, float]:
    candidates: list[tuple[float, tuple[int, int, int], tuple[bool, bool, bool]]] = []
    for permutation in itertools.permutations((0, 1, 2)):
        if tuple(int(deep_mask.shape[index]) for index in permutation) != raw_shape:
            continue
        for flips in itertools.product((False, True), repeat=3):
            oriented = orient_array(deep_mask, permutation, flips)
            candidates.append((dice(oriented, fs_brain_raw), permutation, flips))
    if not candidates:
        raise ValueError(f"DeepCERES mask shape {deep_mask.shape} cannot map to raw T1 shape {raw_shape}")
    ordered = sorted(candidates, key=lambda item: item[0], reverse=True)
    score, permutation, flips = ordered[0]
    runner_up_score = ordered[1][0] if len(ordered) > 1 else 0.0
    return permutation, flips, score, score - runner_up_score


def largest_component(mask: np.ndarray) -> np.ndarray:
    labeled, count = ndimage.label(mask, structure=np.ones((3, 3, 3), dtype=np.uint8))
    if count == 0:
        raise ValueError("FastSurfer cerebellum mask is empty")
    sizes = np.bincount(labeled.ravel())
    sizes[0] = 0
    return labeled == int(np.argmax(sizes))


def bbox(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    coords = np.argwhere(mask)
    if coords.size == 0:
        raise ValueError("Mask is empty")
    return coords.min(axis=0), coords.max(axis=0) + 1


def cerebnet_offsets(mask: np.ndarray, patch_size: tuple[int, int, int]) -> tuple[int, int, int]:
    start, stop = bbox(mask)
    center = (start + stop - 1) / 2.0
    offsets: list[int] = []
    for center_i, patch_i, image_i in zip(center, patch_size, mask.shape, strict=True):
        offset = max(0, int(round(float(center_i) - patch_i / 2)))
        offsets.append(min(offset, int(image_i) - patch_i))
    if any(offset < 0 for offset in offsets):
        raise ValueError(f"Image {mask.shape} is smaller than patch size {patch_size}")
    return tuple(offsets)


def crop_region(shape: tuple[int, ...], offsets: tuple[int, int, int], patch_size: tuple[int, int, int]) -> np.ndarray:
    region = np.zeros(shape, dtype=np.uint8)
    slices = tuple(slice(offset, offset + size) for offset, size in zip(offsets, patch_size, strict=True))
    region[slices] = 1
    return region


def centroid(mask: np.ndarray) -> np.ndarray:
    coords = np.argwhere(mask)
    if coords.size == 0:
        raise ValueError("Mask is empty")
    return coords.mean(axis=0)


def euclidean_norm(values: np.ndarray) -> float:
    return math.sqrt(float(sum(value * value for value in values)))


def process_subject(
    subject_id: str,
    input_dir: Path,
    deepceres_native_dir: Path,
    fastsurfer_output_dir: Path,
    patch_size: tuple[int, int, int],
    fixed_permutation: tuple[int, int, int],
    fixed_flips: tuple[bool, bool, bool],
) -> dict[str, str]:
    raw_image, raw_data = load_nib_data(input_dir / f"{subject_id}_T1w.nii.gz")
    fs_dir = fastsurfer_output_dir / subject_id / "mri"
    fs_brain_image, fs_brain_data = load_nib_data(fs_dir / "mask.mgz")
    fs_orig_image, fs_orig_data = load_nib_data(fs_dir / "orig.mgz")
    _, fs_aseg_data = load_nib_data(fs_dir / "aparc.DKTatlas+aseg.deep.mgz")

    deep_dir = deepceres_native_dir / subject_id
    _, deep_mask_data = load_nib_data(deep_dir / "native_mask.nii.gz")
    _, deep_structures_data = load_nib_data(deep_dir / "native_structures.nii.gz")

    fs_brain_raw = resample_mask_to_reference(fs_brain_image, fs_brain_data, raw_image, raw_data)
    inferred_permutation, inferred_flips, best_alignment_score, orientation_margin = infer_native_index_orientation(
        deep_mask_data > 0,
        raw_data.shape,
        fs_brain_raw,
    )
    fixed_deep_mask_raw = orient_array(deep_mask_data > 0, fixed_permutation, fixed_flips)
    alignment_score = dice(fixed_deep_mask_raw, fs_brain_raw)
    gt_raw = orient_array(deep_structures_data, fixed_permutation, fixed_flips) > 0
    if not np.any(gt_raw):
        raise ValueError("DeepCERES structures are empty")

    locator_orig = largest_component(np.isin(fs_aseg_data, CEREBELLUM_ASEG_LABELS))
    offsets = cerebnet_offsets(locator_orig, patch_size)
    crop_orig = crop_region(locator_orig.shape, offsets, patch_size)
    locator_raw = resample_mask_to_reference(
        fs_orig_image,
        locator_orig.astype(np.uint8),
        raw_image,
        raw_data,
    )
    crop_raw = resample_mask_to_reference(fs_orig_image, crop_orig, raw_image, raw_data)

    gt_voxels = int(gt_raw.sum())
    spacing = np.asarray(raw_image.header.get_zooms()[:3], dtype=np.float64)
    centroid_delta = (centroid(locator_raw) - centroid(gt_raw)) * spacing
    return {
        "subject_id": subject_id,
        "status": "ok",
        "message": "",
        "fixed_orientation": f"perm={fixed_permutation};flips={fixed_flips}",
        "inferred_orientation": f"perm={inferred_permutation};flips={inferred_flips}",
        "brain_alignment_dice": f"{alignment_score:.8f}",
        "best_brain_alignment_dice": f"{best_alignment_score:.8f}",
        "orientation_margin": f"{orientation_margin:.8f}",
        "gt_coverage": f"{int(np.logical_and(gt_raw, crop_raw).sum()) / gt_voxels:.8f}",
        "centroid_distance_mm": f"{euclidean_norm(centroid_delta):.6f}",
        "coarse_mask_dice": f"{dice(locator_raw, gt_raw):.8f}",
        "crop_offsets_orig": "x".join(str(int(value)) for value in offsets),
    }


def summarize(rows: list[dict[str, str]]) -> dict[str, object]:
    ok = [row for row in rows if row["status"] == "ok"]
    if not ok:
        return {"subjects": len(rows), "ok_subjects": 0, "failed_subjects": len(rows)}
    coverage = np.asarray([float(row["gt_coverage"]) for row in ok])
    distance = np.asarray([float(row["centroid_distance_mm"]) for row in ok])
    coarse_dice = np.asarray([float(row["coarse_mask_dice"]) for row in ok])
    alignment = np.asarray([float(row["brain_alignment_dice"]) for row in ok])
    orientation_margin = np.asarray([float(row["orientation_margin"]) for row in ok])
    orientation_counts = Counter(row["inferred_orientation"] for row in ok)
    dominant_orientation, dominant_orientation_subjects = orientation_counts.most_common(1)[0]
    dominant_orientation_fraction = dominant_orientation_subjects / len(ok)
    return {
        "subjects": len(rows),
        "ok_subjects": len(ok),
        "failed_subjects": len(rows) - len(ok),
        "full_coverage_subjects": int((coverage >= 0.999999).sum()),
        "coverage_min": float(coverage.min()),
        "coverage_median": float(np.median(coverage)),
        "centroid_distance_mm_median": float(np.median(distance)),
        "centroid_distance_mm_max": float(distance.max()),
        "coarse_mask_dice_median": float(np.median(coarse_dice)),
        "coarse_mask_dice_min": float(coarse_dice.min()),
        "brain_alignment_dice_median": float(np.median(alignment)),
        "brain_alignment_dice_min": float(alignment.min()),
        "orientation_margin_median": float(np.median(orientation_margin)),
        "orientation_margin_min": float(orientation_margin.min()),
        "dominant_orientation": dominant_orientation,
        "dominant_orientation_subjects": dominant_orientation_subjects,
        "dominant_orientation_fraction": dominant_orientation_fraction,
        "orientation_counts": dict(sorted(orientation_counts.items())),
        "ready_for_full_dataset": bool(
            len(ok) == len(rows)
            and np.all(coverage >= 0.999999)
            and np.all(alignment >= 0.80)
        ),
    }


def main() -> None:
    args = parse_args()
    rows: list[dict[str, str]] = []
    for subject_id in load_subject_ids(Path(args.split_file)):
        try:
            row = process_subject(
                subject_id,
                Path(args.input_dir),
                Path(args.deepceres_native_dir),
                Path(args.fastsurfer_output_dir),
                tuple(int(value) for value in args.patch_size),
                tuple(int(value) for value in args.fixed_permutation),
                tuple(bool(value) for value in args.fixed_flips),
            )
            print(
                f"{subject_id}: coverage={row['gt_coverage']} "
                f"centroid_mm={row['centroid_distance_mm']} "
                f"brain_dice={row['brain_alignment_dice']} "
                f"margin={row['orientation_margin']} "
                f"fixed={row['fixed_orientation']} "
                f"inferred={row['inferred_orientation']}"
            )
        except Exception as exc:
            row = {"subject_id": subject_id, "status": "failed", "message": str(exc)}
            print(f"{subject_id}: FAILED ({exc})")
        rows.append(row)

    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "subject_id",
        "status",
        "message",
        "fixed_orientation",
        "inferred_orientation",
        "brain_alignment_dice",
        "best_brain_alignment_dice",
        "orientation_margin",
        "gt_coverage",
        "centroid_distance_mm",
        "coarse_mask_dice",
        "crop_offsets_orig",
    ]
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary = summarize(rows)
    summary_json = Path(args.summary_json)
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
