#!/usr/bin/env python3
"""Create a visual overlay for one FastSurfer-to-DeepCERES geometry bridge."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from PIL import Image
from scipy import ndimage

from audit_fastsurfer_cerebnet_roi import (
    CEREBELLUM_ASEG_LABELS,
    cerebnet_offsets,
    crop_region,
    infer_native_index_orientation,
    largest_component,
    load_nib_data,
    nib_data_to_sitk,
    orient_array,
    resample_mask_to_reference,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject-id", required=True)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--deepceres-native-dir", required=True)
    parser.add_argument("--fastsurfer-output-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--patch-size", nargs=3, type=int, default=(128, 128, 128))
    return parser.parse_args()


def mask_bbox(mask: np.ndarray) -> tuple[list[int], list[int]]:
    coords = np.argwhere(mask)
    if coords.size == 0:
        raise ValueError("Mask is empty")
    return coords.min(axis=0).astype(int).tolist(), (coords.max(axis=0) + 1).astype(int).tolist()


def normalize_image(image: np.ndarray) -> np.ndarray:
    finite = image[np.isfinite(image)]
    if finite.size == 0:
        return np.zeros_like(image, dtype=np.float32)
    lower, upper = np.percentile(finite, [1.0, 99.0])
    if upper <= lower:
        return np.zeros_like(image, dtype=np.float32)
    return np.clip((image - lower) / (upper - lower), 0.0, 1.0)


def contour(mask: np.ndarray) -> np.ndarray:
    return np.logical_and(mask, np.logical_not(ndimage.binary_erosion(mask)))


def render_slice(
    axis: int,
    index: int,
    image: np.ndarray,
    gt: np.ndarray,
    locator: np.ndarray,
    crop_mask: np.ndarray,
) -> Image.Image:
    image_slice = np.rot90(np.take(image, index, axis=axis))
    gt_slice = contour(np.rot90(np.take(gt, index, axis=axis)))
    locator_slice = contour(np.rot90(np.take(locator, index, axis=axis)))
    crop_slice = contour(np.rot90(np.take(crop_mask, index, axis=axis)))
    grayscale = np.asarray(np.clip(image_slice * 255.0, 0, 255), dtype=np.uint8)
    rgb = np.repeat(grayscale[..., None], 3, axis=2)
    rgb[gt_slice] = (0, 255, 0)
    rgb[locator_slice] = (255, 0, 0)
    rgb[crop_slice] = (0, 255, 255)
    panel = Image.fromarray(rgb, mode="RGB")
    return panel.resize((panel.width * 3, panel.height * 3), Image.Resampling.NEAREST)


def write_raw_grid_mask(path: Path, raw_image, mask: np.ndarray) -> None:
    image = nib_data_to_sitk(raw_image, mask.astype(np.uint8), sitk.sitkUInt8)
    sitk.WriteImage(image, str(path), True)


def main() -> None:
    args = parse_args()
    subject_id = args.subject_id
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_image, raw_data = load_nib_data(Path(args.input_dir) / f"{subject_id}_T1w.nii.gz")
    raw_arr = normalize_image(np.asarray(raw_data, dtype=np.float32))
    fs_dir = Path(args.fastsurfer_output_dir) / subject_id / "mri"
    fs_brain_image, fs_brain_data = load_nib_data(fs_dir / "mask.mgz")
    fs_orig_image, _ = load_nib_data(fs_dir / "orig.mgz")
    _, fs_aseg_data = load_nib_data(fs_dir / "aparc.DKTatlas+aseg.deep.mgz")
    fs_brain_raw = resample_mask_to_reference(fs_brain_image, fs_brain_data, raw_image, raw_data)

    deep_dir = Path(args.deepceres_native_dir) / subject_id
    _, deep_mask_data = load_nib_data(deep_dir / "native_mask.nii.gz")
    _, deep_structures = load_nib_data(deep_dir / "native_structures.nii.gz")
    permutation, flips, alignment_score, orientation_margin = infer_native_index_orientation(
        deep_mask_data > 0,
        raw_data.shape,
        fs_brain_raw,
    )
    gt_raw = orient_array(deep_structures, permutation, flips) > 0

    locator_orig = largest_component(np.isin(fs_aseg_data, CEREBELLUM_ASEG_LABELS))
    offsets = cerebnet_offsets(locator_orig, tuple(args.patch_size))
    crop_orig = crop_region(locator_orig.shape, offsets, tuple(args.patch_size))
    locator_raw = resample_mask_to_reference(fs_orig_image, locator_orig.astype(np.uint8), raw_image, raw_data)
    crop_raw = resample_mask_to_reference(fs_orig_image, crop_orig, raw_image, raw_data)
    center = np.round(np.argwhere(gt_raw).mean(axis=0)).astype(int)

    panels = [
        render_slice(axis, int(center[axis]), raw_arr, gt_raw, locator_raw, crop_raw)
        for axis in range(3)
    ]
    overlay = Image.new("RGB", (sum(panel.width for panel in panels), max(panel.height for panel in panels)))
    offset = 0
    for panel in panels:
        overlay.paste(panel, (offset, 0))
        offset += panel.width
    overlay.save(output_dir / f"{subject_id}_bridge_overlay.png")
    write_raw_grid_mask(output_dir / f"{subject_id}_deepceres_gt_raw.nii.gz", raw_image, gt_raw)
    write_raw_grid_mask(output_dir / f"{subject_id}_fastsurfer_locator_raw.nii.gz", raw_image, locator_raw)
    write_raw_grid_mask(output_dir / f"{subject_id}_cerebnet_crop_raw.nii.gz", raw_image, crop_raw)

    metadata = {
        "subject_id": subject_id,
        "permutation": list(permutation),
        "flips": list(flips),
        "brain_alignment_dice": float(alignment_score),
        "orientation_margin": float(orientation_margin),
        "deepceres_bbox_raw": mask_bbox(gt_raw),
        "fastsurfer_locator_bbox_raw": mask_bbox(locator_raw),
        "cerebnet_crop_bbox_raw": mask_bbox(crop_raw),
        "cerebnet_crop_offsets_orig": list(offsets),
    }
    (output_dir / f"{subject_id}_bridge.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(metadata, indent=2, sort_keys=True))
    print(f"Wrote overlay: {output_dir / f'{subject_id}_bridge_overlay.png'}")


if __name__ == "__main__":
    main()
