#!/usr/bin/env python3
"""Build geometry-correct FastSurfer-localized DeepCERES ROI training pairs.

DeepCERES native arrays are first placed on the raw OASIS T1 voxel grid with a
single audited index orientation. Labels are then resampled into FastSurfer's
conformed orig.mgz space and cropped with the official CerebNet-style locator.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import SimpleITK as sitk

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_fastsurfer_cerebnet_roi import (
    CEREBELLUM_ASEG_LABELS,
    cerebnet_offsets,
    dice,
    largest_component,
    load_nib_data,
    nib_data_to_sitk,
    orient_array,
    resample_label_to_reference,
    resample_mask_to_reference,
)
from common22_common import remap_dc27_to_common22_array
from deepceres27_common import ALLOWED_SOURCE_LABELS_27, SOURCE_TO_CONTIGUOUS_27


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--deepceres-native-dir", required=True)
    parser.add_argument("--fastsurfer-output-dir", required=True)
    parser.add_argument("--splits-dir", required=True)
    parser.add_argument("--output-subjects-dir", required=True)
    parser.add_argument("--output-splits-dir", required=True)
    parser.add_argument("--manifest-path", required=True)
    parser.add_argument("--patch-size", nargs=3, type=int, default=(128, 128, 128))
    parser.add_argument("--fixed-permutation", nargs=3, type=int, default=(0, 1, 2))
    parser.add_argument("--fixed-flips", nargs=3, type=int, choices=(0, 1), default=(0, 1, 0))
    parser.add_argument("--min-brain-alignment-dice", type=float, default=0.80)
    parser.add_argument("--subjects", nargs="*", default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_subjects(splits_dir: Path) -> dict[str, list[str]]:
    splits: dict[str, list[str]] = {}
    for split in ("train", "val", "test"):
        path = splits_dir / f"{split}.txt"
        splits[split] = [
            line.strip()
            for line in path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()
        ]
    return splits


def remap_source_to_dc27(source: np.ndarray) -> np.ndarray:
    source = np.asarray(source, dtype=np.int32)
    unique = {int(value) for value in np.unique(source)}
    unknown = sorted(unique - ALLOWED_SOURCE_LABELS_27)
    if unknown:
        raise ValueError(f"Unexpected DeepCERES source labels: {unknown}")
    lut = np.zeros(max(ALLOWED_SOURCE_LABELS_27) + 1, dtype=np.uint8)
    for source_label, target_label in SOURCE_TO_CONTIGUOUS_27.items():
        lut[source_label] = np.uint8(target_label)
    return lut[source]


def crop_array(array: np.ndarray, offsets: tuple[int, int, int], size: tuple[int, int, int]) -> np.ndarray:
    slices = tuple(slice(offset, offset + width) for offset, width in zip(offsets, size, strict=True))
    return np.asarray(array[slices])


def zscore_nonzero(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image, dtype=np.float32)
    valid = np.isfinite(image) & (np.abs(image) > 1e-8)
    output = np.zeros_like(image, dtype=np.float32)
    if np.any(valid):
        values = image[valid]
        std = max(float(values.std()), 1e-8)
        output[valid] = (values - float(values.mean())) / std
    return output


def write_crop_like_orig(
    path: Path,
    orig_image: nib.spatialimages.SpatialImage,
    full_data: np.ndarray,
    offsets: tuple[int, int, int],
    size: tuple[int, int, int],
    pixel_id: int,
) -> None:
    image = nib_data_to_sitk(orig_image, full_data, pixel_id)
    cropped = sitk.RegionOfInterest(image, size=size, index=offsets)
    sitk.WriteImage(cropped, str(path), True)


def prepare_subject(
    subject_id: str,
    args: argparse.Namespace,
) -> dict[str, object]:
    subject_dir = Path(args.output_subjects_dir) / subject_id
    metadata_path = subject_dir / "roi_metadata.json"
    expected = [
        subject_dir / "image.nii.gz",
        subject_dir / "image_cerebnet_uint8.nii.gz",
        subject_dir / "label.nii.gz",
        subject_dir / "label_common22.nii.gz",
        metadata_path,
    ]
    if not args.overwrite and all(path.is_file() for path in expected):
        return json.loads(metadata_path.read_text(encoding="utf-8"))

    raw_image, raw_data = load_nib_data(Path(args.input_dir) / f"{subject_id}_T1w.nii.gz")
    fs_dir = Path(args.fastsurfer_output_dir) / subject_id / "mri"
    orig_image, orig_data = load_nib_data(fs_dir / "orig.mgz")
    brain_image, brain_data = load_nib_data(fs_dir / "mask.mgz")
    aseg_image, aseg_data = load_nib_data(fs_dir / "aparc.DKTatlas+aseg.deep.mgz")
    deep_dir = Path(args.deepceres_native_dir) / subject_id
    _, deep_mask = load_nib_data(deep_dir / "native_mask.nii.gz")
    _, deep_structures = load_nib_data(deep_dir / "native_structures.nii.gz")

    permutation = tuple(int(value) for value in args.fixed_permutation)
    flips = tuple(bool(value) for value in args.fixed_flips)
    deep_mask_raw = orient_array(deep_mask > 0, permutation, flips)
    deep_source_raw = orient_array(deep_structures, permutation, flips)
    if deep_mask_raw.shape != raw_data.shape or deep_source_raw.shape != raw_data.shape:
        raise ValueError(
            f"Bridge shape mismatch for {subject_id}: raw={raw_data.shape}, "
            f"mask={deep_mask_raw.shape}, labels={deep_source_raw.shape}"
        )

    fs_brain_raw = resample_mask_to_reference(brain_image, brain_data, raw_image, raw_data)
    brain_alignment_dice = dice(fs_brain_raw, deep_mask_raw)
    if brain_alignment_dice < args.min_brain_alignment_dice:
        raise ValueError(
            f"Whole-brain alignment Dice {brain_alignment_dice:.5f} is below "
            f"{args.min_brain_alignment_dice:.5f}"
        )

    if aseg_data.shape != orig_data.shape or not np.allclose(aseg_image.affine, orig_image.affine, atol=1e-5):
        aseg_data = resample_label_to_reference(aseg_image, aseg_data, orig_image, orig_data)
    locator_orig = largest_component(np.isin(aseg_data, CEREBELLUM_ASEG_LABELS))
    patch_size = tuple(int(value) for value in args.patch_size)
    offsets = cerebnet_offsets(locator_orig, patch_size)

    label_dc27_raw = remap_source_to_dc27(deep_source_raw)
    label_dc27_orig = resample_label_to_reference(raw_image, label_dc27_raw, orig_image, orig_data)
    label_common22_orig = remap_dc27_to_common22_array(label_dc27_orig)
    label_dc27_crop = crop_array(label_dc27_orig, offsets, patch_size)
    label_common22_crop = crop_array(label_common22_orig, offsets, patch_size)
    image_uint8_crop = crop_array(orig_data, offsets, patch_size).astype(np.uint8)
    image_normalized_crop = zscore_nonzero(image_uint8_crop)

    foreground = label_dc27_orig > 0
    covered_foreground = label_dc27_crop > 0
    coverage = float(covered_foreground.sum()) / float(foreground.sum())
    if coverage < 0.999999:
        raise ValueError(f"ROI coverage {coverage:.8f} is incomplete for {subject_id}")

    subject_dir.mkdir(parents=True, exist_ok=True)
    write_crop_like_orig(subject_dir / "image.nii.gz", orig_image, zscore_nonzero(orig_data), offsets, patch_size, sitk.sitkFloat32)
    write_crop_like_orig(subject_dir / "image_cerebnet_uint8.nii.gz", orig_image, orig_data.astype(np.uint8), offsets, patch_size, sitk.sitkUInt8)
    write_crop_like_orig(subject_dir / "label.nii.gz", orig_image, label_dc27_orig, offsets, patch_size, sitk.sitkUInt8)
    write_crop_like_orig(subject_dir / "label_common22.nii.gz", orig_image, label_common22_orig, offsets, patch_size, sitk.sitkUInt8)

    metadata: dict[str, object] = {
        "subject_id": subject_id,
        "locator_kind": "fastsurfer_aseg_largest_component",
        "orientation_permutation": list(permutation),
        "orientation_flips": list(flips),
        "brain_alignment_dice": brain_alignment_dice,
        "roi_offsets_orig": list(offsets),
        "roi_size": list(patch_size),
        "gt_coverage": coverage,
        "dc27_foreground_voxels_orig": int(foreground.sum()),
        "dc27_foreground_voxels_crop": int(covered_foreground.sum()),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata


def main() -> None:
    args = parse_args()
    splits = read_subjects(Path(args.splits_dir))
    subject_ids = list(dict.fromkeys(subject_id for split in ("train", "val", "test") for subject_id in splits[split]))
    if args.subjects:
        requested = set(args.subjects)
        subject_ids = list(args.subjects)
        splits = {split: [subject_id for subject_id in ids if subject_id in requested] for split, ids in splits.items()}
    rows: list[dict[str, object]] = []
    failed = False
    for index, subject_id in enumerate(subject_ids, start=1):
        try:
            metadata = prepare_subject(subject_id, args)
            row = {"subject_id": subject_id, "status": "ok", "message": "", **metadata}
            print(
                f"[{index}/{len(subject_ids)}] {subject_id}: "
                f"brain_dice={metadata['brain_alignment_dice']:.5f} "
                f"coverage={metadata['gt_coverage']:.5f}"
            )
        except Exception as exc:
            failed = True
            row = {"subject_id": subject_id, "status": "failed", "message": str(exc)}
            print(f"[{index}/{len(subject_ids)}] {subject_id}: FAILED ({exc})")
        rows.append(row)

    manifest_path = Path(args.manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row})
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    if failed:
        raise RuntimeError(f"Dataset preparation failed. Inspect {manifest_path}")

    output_splits = Path(args.output_splits_dir)
    output_splits.mkdir(parents=True, exist_ok=True)
    for split, ids in splits.items():
        (output_splits / f"{split}.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
    print(f"Wrote geometry-correct FastSurfer ROI dataset: {args.output_subjects_dir}")
    print(f"Wrote split files: {args.output_splits_dir}")


if __name__ == "__main__":
    main()
