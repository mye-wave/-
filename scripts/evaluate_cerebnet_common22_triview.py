#!/usr/bin/env python3
"""Evaluate probability-fused CerebNet-derived common22 tri-view models."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common22_common import COMMON22_TO_TOTAL11, NUM_CLASSES_COMMON22, NUM_CLASSES_TOTAL11, TOTAL_11_COMMON22
from train_cerebnet_common22_plane import build_cerebnet_model, minmax_image, read_split, transform_plane


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fastsurfer-root", required=True)
    parser.add_argument("--subjects-dir", required=True)
    parser.add_argument("--splits-dir", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--axial-checkpoint", required=True)
    parser.add_argument("--coronal-checkpoint", required=True)
    parser.add_argument("--sagittal-checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--slice-thickness", type=int, default=3)
    parser.add_argument("--save-predictions", action="store_true")
    return parser.parse_args()


def inverse_transform_plane(volume: np.ndarray, plane: str) -> np.ndarray:
    if plane == "coronal":
        return volume
    if plane == "axial":
        return np.moveaxis(volume, [0, 1, 2], [2, 0, 1])
    if plane == "sagittal":
        return np.moveaxis(volume, [0, 1, 2], [2, 1, 0])
    raise ValueError(plane)


class ThickSliceDataset(Dataset):
    def __init__(self, volume: np.ndarray, plane: str, slice_thickness: int) -> None:
        transformed = transform_plane(volume, plane)
        self.padded = np.pad(
            transformed,
            ((0, 0), (0, 0), (slice_thickness, slice_thickness)),
            mode="edge",
        )
        self.num_slices = transformed.shape[2]
        self.slice_thickness = slice_thickness

    def __len__(self) -> int:
        return self.num_slices

    def __getitem__(self, index: int) -> torch.Tensor:
        thick = np.moveaxis(
            self.padded[:, :, index : index + 2 * self.slice_thickness + 1],
            -1,
            0,
        ).astype(np.float32)
        return torch.from_numpy(minmax_image(thick).copy())


def load_model(fastsurfer_root: Path, checkpoint_path: Path, plane: str, device: torch.device) -> torch.nn.Module:
    num_classes = NUM_CLASSES_TOTAL11 if plane == "sagittal" else NUM_CLASSES_COMMON22
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = build_cerebnet_model(fastsurfer_root, num_classes, 7)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def predict_plane(
    model: torch.nn.Module,
    volume: np.ndarray,
    plane: str,
    device: torch.device,
    batch_size: int,
    slice_thickness: int,
) -> np.ndarray:
    dataset = ThickSliceDataset(volume, plane, slice_thickness)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    outputs: list[np.ndarray] = []
    for image in loader:
        logits = model(image.to(device, non_blocking=True))
        outputs.append(torch.softmax(logits, dim=1).cpu().numpy())
    probabilities = np.concatenate(outputs, axis=0)
    probabilities = np.moveaxis(probabilities, [0, 1, 2, 3], [2, 3, 0, 1])
    return inverse_transform_plane(probabilities, plane)


def dice(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    denominator = int(mask_a.sum()) + int(mask_b.sum())
    return float("nan") if denominator == 0 else 2.0 * int(np.logical_and(mask_a, mask_b).sum()) / denominator


def macro_dice(pred: np.ndarray, gt: np.ndarray, classes: range) -> float:
    values = [dice(pred == class_index, gt == class_index) for class_index in classes]
    valid = [value for value in values if not np.isnan(value)]
    return float(np.mean(valid)) if valid else 0.0


def grouped_total11(label: np.ndarray) -> np.ndarray:
    lut = np.asarray(COMMON22_TO_TOTAL11, dtype=np.uint8)
    return lut[label]


def save_prediction(path: Path, reference: nib.spatialimages.SpatialImage, data: np.ndarray) -> None:
    image = nib.Nifti1Image(data.astype(np.uint8), reference.affine, reference.header)
    image.set_data_dtype(np.uint8)
    nib.save(image, str(path))


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    device = torch.device("cuda")
    fastsurfer_root = Path(args.fastsurfer_root)
    models = {
        "axial": load_model(fastsurfer_root, Path(args.axial_checkpoint), "axial", device),
        "coronal": load_model(fastsurfer_root, Path(args.coronal_checkpoint), "coronal", device),
        "sagittal": load_model(fastsurfer_root, Path(args.sagittal_checkpoint), "sagittal", device),
    }
    subjects_dir = Path(args.subjects_dir)
    subject_ids = read_split(Path(args.splits_dir) / f"{args.split}.txt")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_dir = output_dir / "predictions_common22"
    if args.save_predictions:
        predictions_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    for index, subject_id in enumerate(subject_ids, start=1):
        subject_dir = subjects_dir / subject_id
        image = np.asarray(nib.load(str(subject_dir / "image_cerebnet_uint8.nii.gz")).dataobj, dtype=np.uint8)
        label_image = nib.load(str(subject_dir / "label_common22.nii.gz"))
        gt = np.asarray(label_image.dataobj, dtype=np.uint8)
        axial = predict_plane(models["axial"], image, "axial", device, args.batch_size, args.slice_thickness)
        coronal = predict_plane(models["coronal"], image, "coronal", device, args.batch_size, args.slice_thickness)
        sagittal = predict_plane(models["sagittal"], image, "sagittal", device, args.batch_size, args.slice_thickness)
        sagittal_expanded = sagittal[..., np.asarray(COMMON22_TO_TOTAL11, dtype=np.int64)]
        fused = 0.4 * axial + 0.4 * coronal + 0.2 * sagittal_expanded
        pred = np.argmax(fused, axis=3).astype(np.uint8)
        pred_total11 = grouped_total11(pred)
        gt_total11 = grouped_total11(gt)
        row = {
            "subject_id": subject_id,
            "macro_dice_common22": macro_dice(pred, gt, range(1, NUM_CLASSES_COMMON22)),
            "whole_cerebellum_dice": dice(pred > 0, gt > 0),
            "macro_dice_total11": macro_dice(pred_total11, gt_total11, range(1, NUM_CLASSES_TOTAL11)),
        }
        rows.append(row)
        print(
            f"[{index}/{len(subject_ids)}] {subject_id}: "
            f"common22={row['macro_dice_common22']:.5f} "
            f"whole={row['whole_cerebellum_dice']:.5f}",
            flush=True,
        )
        if args.save_predictions:
            save_prediction(predictions_dir / f"{subject_id}.nii.gz", label_image, pred)

    with (output_dir / "per_subject_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    aggregate = {
        "subjects": len(rows),
        "macro_dice_common22": float(np.mean([float(row["macro_dice_common22"]) for row in rows])),
        "whole_cerebellum_dice": float(np.mean([float(row["whole_cerebellum_dice"]) for row in rows])),
        "macro_dice_total11": float(np.mean([float(row["macro_dice_total11"]) for row in rows])),
        "view_weights": {"axial": 0.4, "coronal": 0.4, "sagittal": 0.2},
    }
    (output_dir / "aggregate_metrics.json").write_text(
        json.dumps(aggregate, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(aggregate, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
