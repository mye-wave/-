#!/usr/bin/env python3
"""Evaluate an enhanced hierarchical tri-planar common22 SwinUNETR checkpoint."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import SimpleITK as sitk
import torch
from monai.data import CacheDataset, DataLoader
from monai.inferers import sliding_window_inference
from monai.metrics import compute_hausdorff_distance
from monai.transforms import Compose, EnsureChannelFirstd, EnsureTyped, LoadImaged

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common22_common import (
    CLASS_NAMES_COMMON22,
    NUM_CLASSES_COMMON22,
    RemapLabelToCommon22d,
    TOTAL_11_COMMON22,
    common22_label_map_payload,
)
from common22_enhanced_model import HierarchicalTriPlanarSwinUNETR
from deepceres27_common import DEFAULT_SPLITS_DIR, DEFAULT_SUBJECTS_DIR, make_image_like, read_split_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a SwinUNETR common22 checkpoint.")
    parser.add_argument("--subjects-dir", default=str(DEFAULT_SUBJECTS_DIR))
    parser.add_argument("--splits-dir", default=str(DEFAULT_SPLITS_DIR))
    parser.add_argument("--split", default="test")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--limit-subjects", type=int, default=None)
    parser.add_argument("--patch-size", nargs=3, type=int, default=None)
    parser.add_argument("--sw-batch-size", type=int, default=1)
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--save-predictions", action="store_true")
    parser.add_argument("--require-roi-size", nargs=3, type=int, default=None)
    parser.add_argument("--require-roi-metadata", action="store_true")
    parser.add_argument(
        "--postprocess-keep-largest-whole",
        action="store_true",
        help="Keep only the largest connected whole-cerebellum component before scoring.",
    )
    return parser.parse_args()


def subject_record(subjects_dir: Path, subject_id: str) -> dict[str, str]:
    subject_dir = subjects_dir / subject_id
    image_path = subject_dir / "image.nii.gz"
    label_path = subject_dir / "label.nii.gz"
    if not image_path.is_file():
        raise FileNotFoundError(f"Missing image for {subject_id}: {image_path}")
    if not label_path.is_file():
        raise FileNotFoundError(f"Missing label for {subject_id}: {label_path}")
    return {
        "subject_id": subject_id,
        "image": str(image_path),
        "label": str(label_path),
        "label_path": str(label_path),
    }


def build_records(subjects_dir: Path, split_file: Path, limit: int | None) -> list[dict[str, str]]:
    subject_ids = read_split_file(split_file)
    if limit is not None:
        subject_ids = subject_ids[:limit]
    return [subject_record(subjects_dir, subject_id) for subject_id in subject_ids]


def validate_prepared_roi_contract(records: list[dict[str, str]], args: argparse.Namespace) -> None:
    expected_size = tuple(args.require_roi_size) if args.require_roi_size else None
    if expected_size is None and not args.require_roi_metadata:
        return
    for record in records:
        image_path = Path(record["image"])
        label_path = Path(record["label"])
        if args.require_roi_metadata and not (image_path.parent / "roi_metadata.json").is_file():
            raise ValueError(f"Missing roi_metadata.json for {record['subject_id']}")
        if expected_size is not None:
            image_shape = tuple(int(value) for value in nib.load(str(image_path)).shape)
            label_shape = tuple(int(value) for value in nib.load(str(label_path)).shape)
            if image_shape != expected_size or label_shape != expected_size:
                raise ValueError(
                    f"ROI contract mismatch for {record['subject_id']}: "
                    f"image={image_shape}, label={label_shape}, expected={expected_size}"
                )


def build_val_transforms() -> Compose:
    return Compose(
        [
            LoadImaged(keys=["image", "label"]),
            EnsureChannelFirstd(keys=["image", "label"]),
            RemapLabelToCommon22d(keys=["label"]),
            EnsureTyped(keys=["image", "label"]),
        ]
    )


def build_model_from_checkpoint(config: dict[str, object]) -> HierarchicalTriPlanarSwinUNETR:
    return HierarchicalTriPlanarSwinUNETR(
        feature_size=int(config.get("feature_size", 24)),
        use_checkpoint=bool(config.get("use_checkpoint", False)),
        use_swin_v2=not bool(config.get("disable_swin_v2", False)),
        drop_rate=float(config.get("drop_rate", 0.1)),
        attn_drop_rate=float(config.get("attn_drop_rate", 0.0)),
        dropout_path_rate=float(config.get("dropout_path_rate", 0.1)),
        refiner_channels=int(config.get("refiner_channels", 48)),
        refiner_dropout=float(config.get("refiner_dropout", 0.1)),
        use_attention=not bool(config.get("disable_cbam_attention", False)),
        use_triplanar=not bool(config.get("disable_triplanar_refiner", False)),
    )


def dice_score(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    vol_a = int(mask_a.sum())
    vol_b = int(mask_b.sum())
    if vol_a == 0 and vol_b == 0:
        return float("nan")
    intersection = int(np.logical_and(mask_a, mask_b).sum())
    return (2.0 * intersection) / (vol_a + vol_b)


def hd95_score(mask_a: np.ndarray, mask_b: np.ndarray, spacing: tuple[float, float, float]) -> float:
    if not np.any(mask_a) or not np.any(mask_b):
        return float("nan")
    pred_t = torch.from_numpy(mask_a[None, None].astype(np.float32))
    gt_t = torch.from_numpy(mask_b[None, None].astype(np.float32))
    value = compute_hausdorff_distance(
        y_pred=pred_t,
        y=gt_t,
        include_background=True,
        percentile=95.0,
        spacing=spacing,
    )
    return float(value.item())


def grouped_scores(pred: np.ndarray, gt: np.ndarray, groups: list[dict[str, object]]) -> tuple[dict[str, float], float]:
    scores: dict[str, float] = {}
    valid: list[float] = []
    for group in groups:
        labels = group["labels"]
        score = dice_score(np.isin(pred, labels), np.isin(gt, labels))
        scores[str(group["region"])] = score
        if not np.isnan(score):
            valid.append(score)
    macro = float(np.mean(valid)) if valid else float("nan")
    return scores, macro


def class_scores(pred: np.ndarray, gt: np.ndarray) -> tuple[dict[int, float], float]:
    scores: dict[int, float] = {}
    valid: list[float] = []
    for class_index in range(1, NUM_CLASSES_COMMON22):
        score = dice_score(pred == class_index, gt == class_index)
        scores[class_index] = score
        if not np.isnan(score):
            valid.append(score)
    macro = float(np.mean(valid)) if valid else float("nan")
    return scores, macro


def keep_largest_whole_component(pred: np.ndarray) -> np.ndarray:
    whole = (pred > 0).astype(np.uint8)
    if not np.any(whole):
        return pred
    cc = sitk.ConnectedComponent(sitk.GetImageFromArray(whole))
    relabeled = sitk.RelabelComponent(cc, sortByObjectSize=True)
    largest = sitk.GetArrayFromImage(relabeled) == 1
    out = pred.copy()
    out[~largest] = 0
    return out


def save_prediction(pred: np.ndarray, label_path: Path, output_path: Path) -> None:
    reference = nib.load(str(label_path))
    pred_u8 = np.asarray(pred, dtype=np.uint8)
    out_img = make_image_like(reference, pred_u8, np.uint8)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(out_img, str(output_path))


def safe_mean(values: list[float]) -> float:
    valid = [value for value in values if not np.isnan(value)]
    return float(np.mean(valid)) if valid else float("nan")


def main() -> None:
    args = parse_args()
    subjects_dir = Path(args.subjects_dir)
    splits_dir = Path(args.splits_dir)
    output_dir = Path(args.output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"Output directory is not empty; use a new evaluation path: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    config = dict(checkpoint.get("config", {}))
    if checkpoint.get("label_space") != "common22":
        raise ValueError("Checkpoint is not a common22 model. Use evaluate_swinunetr_dc27_v2.py for 27-class models.")
    if checkpoint.get("model_variant") != "hierarchical_triplanar_swinunetr_v2":
        raise ValueError("Checkpoint is not the enhanced hierarchical tri-planar model.")
    if args.patch_size is not None:
        config["patch_size"] = list(args.patch_size)
    if any(int(size) <= 0 or int(size) % 32 != 0 for size in config.get("patch_size", (96, 96, 96))):
        raise ValueError(f"Patch size must contain positive multiples of 32: {config.get('patch_size')}")

    records = build_records(subjects_dir, splits_dir / f"{args.split}.txt", args.limit_subjects)
    if not records:
        raise ValueError(f"Split {args.split!r} is empty.")
    validate_prepared_roi_contract(records, args)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model_from_checkpoint(config).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    tri_planar_weights = model.tri_planar_weights()

    dataset = CacheDataset(
        data=records,
        transform=build_val_transforms(),
        cache_rate=1.0,
        num_workers=args.num_workers,
    )
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    per_subject_rows: list[dict[str, object]] = []
    per_class_rows: list[dict[str, object]] = []
    shared_rows: list[dict[str, object]] = []
    aggregate_class_scores: dict[int, list[float]] = {
        class_index: [] for class_index in range(1, NUM_CLASSES_COMMON22)
    }
    aggregate_total11: dict[str, list[float]] = {group["region"]: [] for group in TOTAL_11_COMMON22}

    direct_macro_values: list[float] = []
    whole_dice_values: list[float] = []
    whole_hd95_values: list[float] = []
    total11_macro_values: list[float] = []

    with torch.no_grad():
        for batch in loader:
            image = batch["image"].to(device)
            label = batch["label"].to(device)
            subject_id = batch["subject_id"][0]
            label_path = Path(batch["label_path"][0])

            logits = sliding_window_inference(
                inputs=image,
                roi_size=tuple(int(v) for v in config.get("patch_size", (96, 96, 96))),
                sw_batch_size=args.sw_batch_size,
                predictor=model,
                overlap=args.overlap,
            )
            pred = torch.argmax(logits, dim=1)[0].cpu().numpy().astype(np.uint8)
            gt = label[0, 0].cpu().numpy().astype(np.uint8)
            if args.postprocess_keep_largest_whole:
                pred = keep_largest_whole_component(pred)

            if args.save_predictions:
                save_prediction(pred, label_path, output_dir / "predictions_common22" / f"{subject_id}.nii.gz")

            class_score_map, macro_dice = class_scores(pred, gt)
            whole_dice = dice_score(pred > 0, gt > 0)
            spacing = tuple(float(v) for v in nib.load(str(label_path)).header.get_zooms()[:3])
            whole_hd95 = hd95_score(pred > 0, gt > 0, spacing)
            total11_scores, total11_macro = grouped_scores(pred, gt, TOTAL_11_COMMON22)

            direct_macro_values.append(macro_dice)
            whole_dice_values.append(whole_dice)
            whole_hd95_values.append(whole_hd95)
            total11_macro_values.append(total11_macro)

            per_subject_rows.append(
                {
                    "subject_id": subject_id,
                    "macro_dice_common22": macro_dice,
                    "whole_cerebellum_dice": whole_dice,
                    "whole_hd95_mm": whole_hd95,
                    "total11_macro_dice": total11_macro,
                }
            )

            for class_index, score in class_score_map.items():
                aggregate_class_scores[class_index].append(score)
                per_class_rows.append(
                    {
                        "subject_id": subject_id,
                        "class_index": class_index,
                        "class_name": CLASS_NAMES_COMMON22[class_index],
                        "dice": score,
                    }
                )

            for region, score in total11_scores.items():
                aggregate_total11[region].append(score)
                shared_rows.append({"subject_id": subject_id, "family": "total11", "region": region, "dice": score})

    aggregate_rows: list[dict[str, object]] = [
        {"category": "direct", "metric": "macro_dice_common22", "value": safe_mean(direct_macro_values)},
        {"category": "direct", "metric": "whole_cerebellum_dice", "value": safe_mean(whole_dice_values)},
        {"category": "direct", "metric": "whole_hd95_mm", "value": safe_mean(whole_hd95_values)},
        {"category": "total11", "metric": "macro_dice", "value": safe_mean(total11_macro_values)},
    ]
    for class_index in range(1, NUM_CLASSES_COMMON22):
        aggregate_rows.append(
            {
                "category": "class_common22",
                "metric": CLASS_NAMES_COMMON22[class_index],
                "value": safe_mean(aggregate_class_scores[class_index]),
            }
        )
    for region, values in aggregate_total11.items():
        aggregate_rows.append({"category": "total11", "metric": region, "value": safe_mean(values)})

    with (output_dir / "per_subject_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "subject_id",
                "macro_dice_common22",
                "whole_cerebellum_dice",
                "whole_hd95_mm",
                "total11_macro_dice",
            ],
        )
        writer.writeheader()
        writer.writerows(per_subject_rows)

    with (output_dir / "per_class_dice.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["subject_id", "class_index", "class_name", "dice"])
        writer.writeheader()
        writer.writerows(per_class_rows)

    with (output_dir / "shared_group_dice.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["subject_id", "family", "region", "dice"])
        writer.writeheader()
        writer.writerows(shared_rows)

    with (output_dir / "aggregate_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["category", "metric", "value"])
        writer.writeheader()
        writer.writerows(aggregate_rows)

    (output_dir / "checkpoint_config.json").write_text(json.dumps(config, indent=2, sort_keys=True), encoding="utf-8")
    (output_dir / "common22_label_map.json").write_text(
        json.dumps(common22_label_map_payload(), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (output_dir / "tri_planar_weights.json").write_text(
        json.dumps(tri_planar_weights, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(f"Evaluation finished for split={args.split}. Outputs written to: {output_dir}")


if __name__ == "__main__":
    main()
