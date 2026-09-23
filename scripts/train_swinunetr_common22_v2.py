#!/usr/bin/env python3
"""Train the enhanced hierarchical tri-planar SwinUNETR common22 model."""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import nibabel as nib
import torch
from monai.data import CacheDataset, DataLoader, list_data_collate
from monai.inferers import sliding_window_inference
from monai.losses import DiceCELoss, DiceFocalLoss
from monai.transforms import (
    Compose,
    EnsureChannelFirstd,
    EnsureTyped,
    LoadImaged,
    RandAdjustContrastd,
    RandAffined,
    RandBiasFieldd,
    RandCropByLabelClassesd,
    RandCropByPosNegLabeld,
    RandFlipd,
    RandGaussianNoised,
    RandRotate90d,
    SpatialPadd,
)
from monai.utils import set_determinism
from torch.nn.parallel import DistributedDataParallel
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.tensorboard import SummaryWriter

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common22_common import (
    CLASS_NAMES_COMMON22,
    NUM_CLASSES_COMMON22,
    RemapLabelToCommon22d,
    TOTAL_11_COMMON22,
    common22_label_map_payload,
    remap_common22_to_total11_tensor,
)
from common22_enhanced_model import HierarchicalTriPlanarSwinUNETR
from deepceres27_common import DEFAULT_SPLITS_DIR, DEFAULT_SUBJECTS_DIR, read_split_file
from distributed_training import (
    barrier,
    build_distributed_sampler,
    cleanup_distributed,
    initialize_distributed,
    reduce_mean,
    unwrap_model,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SwinUNETR on DeepCERES common22 data.")
    parser.add_argument("--subjects-dir", default=str(DEFAULT_SUBJECTS_DIR))
    parser.add_argument("--splits-dir", default=str(DEFAULT_SPLITS_DIR))
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--val-split", default="val")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-samples-per-volume", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--cache-rate", type=float, default=1.0)
    parser.add_argument("--feature-size", type=int, default=24)
    parser.add_argument("--drop-rate", type=float, default=0.1)
    parser.add_argument("--attn-drop-rate", type=float, default=0.0)
    parser.add_argument("--dropout-path-rate", type=float, default=0.1)
    parser.add_argument("--refiner-channels", type=int, default=48)
    parser.add_argument("--refiner-dropout", type=float, default=0.1)
    parser.add_argument("--aux-total11-weight", type=float, default=0.2)
    parser.add_argument("--disable-swin-v2", action="store_true")
    parser.add_argument("--disable-cbam-attention", action="store_true")
    parser.add_argument("--disable-triplanar-refiner", action="store_true")
    parser.add_argument("--patch-size", nargs=3, type=int, default=(96, 96, 96))
    parser.add_argument("--crop-mode", choices=["posneg", "label_classes"], default="label_classes")
    parser.add_argument("--label-class-background-ratio", type=float, default=0.1)
    parser.add_argument(
        "--rare-labels",
        nargs="*",
        type=int,
        default=[19, 20],
        help="Small common22 labels to strongly oversample, defaulting to bilateral X.",
    )
    parser.add_argument("--rare-class-boost", type=float, default=8.0)
    parser.add_argument(
        "--mid-labels",
        nargs="*",
        type=int,
        default=[1, 2],
        help="Additional weak common22 labels to moderately oversample, defaulting to bilateral I-IV.",
    )
    parser.add_argument("--mid-class-boost", type=float, default=3.0)
    parser.add_argument("--sw-batch-size", type=int, default=1)
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    parser.add_argument("--loss-type", choices=["dicece", "dicefocal"], default="dicece")
    parser.add_argument(
        "--aug-profile",
        choices=["safe", "safe_strong", "legacy_baseline", "legacy_strong"],
        default="safe",
        help="Use safe profiles for sided labels. Legacy profiles reproduce v3 spatial augmentation.",
    )
    parser.add_argument("--scheduler", choices=["none", "cosine"], default="cosine")
    parser.add_argument("--val-interval", type=int, default=1)
    parser.add_argument("--limit-train-subjects", type=int, default=None)
    parser.add_argument("--limit-val-subjects", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-checkpoint", action="store_true")
    parser.add_argument("--amp", action="store_true", help="Use CUDA automatic mixed precision.")
    parser.add_argument("--init-checkpoint", default=None, help="Load model weights only before training.")
    parser.add_argument("--resume", default=None, help="Resume model, optimizer, scheduler, and epoch state.")
    parser.add_argument("--save-top-k", type=int, default=3, help="Keep top-k validation macro Dice checkpoints.")
    parser.add_argument("--require-roi-size", nargs=3, type=int, default=None)
    parser.add_argument("--require-roi-metadata", action="store_true")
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
    }


def build_records(subjects_dir: Path, split_file: Path, limit: int | None) -> list[dict[str, str]]:
    subject_ids = read_split_file(split_file)
    if limit is not None:
        subject_ids = subject_ids[:limit]
    return [subject_record(subjects_dir, subject_id) for subject_id in subject_ids]


def validate_run_args(args: argparse.Namespace) -> None:
    if any(size <= 0 or size % 32 != 0 for size in args.patch_size):
        raise ValueError(f"--patch-size values must be positive multiples of 32, got {args.patch_size}")
    if args.batch_size <= 0 or args.num_samples_per_volume <= 0:
        raise ValueError("--batch-size and --num-samples-per-volume must be positive")
    if args.aux_total11_weight < 0:
        raise ValueError("--aux-total11-weight must be non-negative")
    if args.grad_clip_norm < 0:
        raise ValueError("--grad-clip-norm must be non-negative")


def validate_split_separation(train_records: list[dict[str, str]], val_records: list[dict[str, str]]) -> None:
    base_subject = lambda subject_id: re.sub(r"_MR\d+$", "", subject_id)
    train_ids = {base_subject(record["subject_id"]) for record in train_records}
    val_ids = {base_subject(record["subject_id"]) for record in val_records}
    overlap = sorted(train_ids & val_ids)
    if overlap:
        raise ValueError(f"Train/val subject identity leakage detected: {overlap}")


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


def build_label_sampling_ratios(args: argparse.Namespace) -> list[float]:
    ratios = [float(args.label_class_background_ratio)] + [1.0] * (NUM_CLASSES_COMMON22 - 1)
    for label_index in args.mid_labels:
        if label_index < 1 or label_index >= NUM_CLASSES_COMMON22:
            raise ValueError(f"--mid-labels entries must be in 1..22, got {label_index}")
        ratios[label_index] = float(args.mid_class_boost)
    for label_index in args.rare_labels:
        if label_index < 1 or label_index >= NUM_CLASSES_COMMON22:
            raise ValueError(f"--rare-labels entries must be in 1..22, got {label_index}")
        ratios[label_index] = float(args.rare_class_boost)
    return ratios


def build_train_transforms(args: argparse.Namespace) -> Compose:
    patch_size = tuple(args.patch_size)
    transforms = [
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        RemapLabelToCommon22d(keys=["label"]),
        SpatialPadd(keys=["image", "label"], spatial_size=patch_size, mode="constant"),
    ]
    if args.crop_mode == "posneg":
        transforms.append(
            RandCropByPosNegLabeld(
                keys=["image", "label"],
                label_key="label",
                spatial_size=patch_size,
                pos=1,
                neg=1,
                num_samples=args.num_samples_per_volume,
                image_key="image",
                image_threshold=0.0,
                allow_smaller=False,
            )
        )
    else:
        ratios = build_label_sampling_ratios(args)
        transforms.append(
            RandCropByLabelClassesd(
                keys=["image", "label"],
                label_key="label",
                spatial_size=patch_size,
                ratios=ratios,
                num_classes=NUM_CLASSES_COMMON22,
                num_samples=args.num_samples_per_volume,
                allow_smaller=False,
            )
        )
    if args.aug_profile in {"legacy_baseline", "legacy_strong"}:
        transforms.extend(
            [
                RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
                RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
                RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=2),
                RandRotate90d(keys=["image", "label"], prob=0.25, max_k=3),
            ]
        )
    if args.aug_profile == "safe":
        transforms.extend(
            [
                RandAffined(
                    keys=["image", "label"],
                    prob=0.25,
                    rotate_range=(0.08, 0.08, 0.08),
                    translate_range=(4.0, 4.0, 4.0),
                    scale_range=(0.05, 0.05, 0.05),
                    padding_mode="zeros",
                    mode=("bilinear", "nearest"),
                ),
                RandGaussianNoised(keys=["image"], prob=0.15, std=0.03),
                RandBiasFieldd(keys=["image"], prob=0.15, coeff_range=(0.0, 0.1)),
                RandAdjustContrastd(keys=["image"], prob=0.1, gamma=(0.85, 1.15)),
            ]
        )
    elif args.aug_profile == "safe_strong":
        transforms.extend(
            [
                RandAffined(
                    keys=["image", "label"],
                    prob=0.35,
                    rotate_range=(0.14, 0.14, 0.14),
                    translate_range=(8.0, 8.0, 8.0),
                    scale_range=(0.08, 0.08, 0.08),
                    padding_mode="zeros",
                    mode=("bilinear", "nearest"),
                ),
                RandGaussianNoised(keys=["image"], prob=0.2, std=0.05),
                RandBiasFieldd(keys=["image"], prob=0.2, coeff_range=(0.0, 0.15)),
                RandAdjustContrastd(keys=["image"], prob=0.15, gamma=(0.75, 1.35)),
            ]
        )
    elif args.aug_profile == "legacy_strong":
        transforms.extend(
            [
                RandAffined(
                    keys=["image", "label"],
                    prob=0.35,
                    rotate_range=(0.17, 0.17, 0.17),
                    scale_range=(0.1, 0.1, 0.1),
                    padding_mode="zeros",
                    mode=("bilinear", "nearest"),
                ),
                RandGaussianNoised(keys=["image"], prob=0.2, std=0.05),
                RandBiasFieldd(keys=["image"], prob=0.2, coeff_range=(0.0, 0.15)),
                RandAdjustContrastd(keys=["image"], prob=0.15, gamma=(0.7, 1.5)),
            ]
        )
    transforms.append(EnsureTyped(keys=["image", "label"]))
    return Compose(transforms)


def build_val_transforms() -> Compose:
    return Compose(
        [
            LoadImaged(keys=["image", "label"]),
            EnsureChannelFirstd(keys=["image", "label"]),
            RemapLabelToCommon22d(keys=["label"]),
            EnsureTyped(keys=["image", "label"]),
        ]
    )


def build_model(args: argparse.Namespace) -> HierarchicalTriPlanarSwinUNETR:
    return HierarchicalTriPlanarSwinUNETR(
        feature_size=args.feature_size,
        use_checkpoint=args.use_checkpoint,
        use_swin_v2=not args.disable_swin_v2,
        drop_rate=args.drop_rate,
        attn_drop_rate=args.attn_drop_rate,
        dropout_path_rate=args.dropout_path_rate,
        refiner_channels=args.refiner_channels,
        refiner_dropout=args.refiner_dropout,
        use_attention=not args.disable_cbam_attention,
        use_triplanar=not args.disable_triplanar_refiner,
    )


def build_loss(args: argparse.Namespace):
    if args.loss_type == "dicece":
        return DiceCELoss(include_background=False, to_onehot_y=True, softmax=True)
    if args.loss_type == "dicefocal":
        return DiceFocalLoss(include_background=False, to_onehot_y=True, softmax=True)
    raise ValueError(f"Unsupported loss type: {args.loss_type}")


def build_aux_loss():
    return DiceCELoss(include_background=False, to_onehot_y=True, softmax=True)


def dice_score(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    vol_a = int(mask_a.sum())
    vol_b = int(mask_b.sum())
    if vol_a == 0 and vol_b == 0:
        return float("nan")
    intersection = int(np.logical_and(mask_a, mask_b).sum())
    return (2.0 * intersection) / (vol_a + vol_b)


def grouped_macro_dice(pred: np.ndarray, gt: np.ndarray, groups: list[dict[str, object]]) -> float:
    scores: list[float] = []
    for group in groups:
        labels = group["labels"]
        score = dice_score(np.isin(pred, labels), np.isin(gt, labels))
        if not np.isnan(score):
            scores.append(score)
    return float(np.mean(scores)) if scores else 0.0


def evaluate_volume(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float, float]:
    class_scores: list[float] = []
    for class_index in range(1, NUM_CLASSES_COMMON22):
        score = dice_score(pred == class_index, gt == class_index)
        if not np.isnan(score):
            class_scores.append(score)
    macro_dice = float(np.mean(class_scores)) if class_scores else 0.0
    whole_dice = dice_score(pred > 0, gt > 0)
    if np.isnan(whole_dice):
        whole_dice = 0.0
    total11_macro = grouped_macro_dice(pred, gt, TOTAL_11_COMMON22)
    return macro_dice, whole_dice, total11_macro


def validate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    roi_size: tuple[int, int, int],
    sw_batch_size: int,
    overlap: float,
) -> tuple[float, float, float]:
    model.eval()
    macro_scores: list[float] = []
    whole_scores: list[float] = []
    total11_scores: list[float] = []
    with torch.no_grad():
        for batch in loader:
            image = batch["image"].to(device)
            label = batch["label"].to(device)
            logits = sliding_window_inference(
                inputs=image,
                roi_size=roi_size,
                sw_batch_size=sw_batch_size,
                predictor=model,
                overlap=overlap,
            )
            pred = torch.argmax(logits, dim=1).cpu().numpy()
            gt = label.squeeze(1).cpu().numpy()
            for pred_np, gt_np in zip(pred, gt):
                macro, whole, total11 = evaluate_volume(
                    pred_np.astype(np.uint8),
                    gt_np.astype(np.uint8),
                )
                macro_scores.append(macro)
                whole_scores.append(whole)
                total11_scores.append(total11)
    return (
        float(np.mean(macro_scores)),
        float(np.mean(whole_scores)),
        float(np.mean(total11_scores)),
    )


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler,
    epoch: int,
    best_val_macro_dice: float,
    args: argparse.Namespace,
) -> None:
    payload = {
        "epoch": epoch,
        "best_val_macro_dice": best_val_macro_dice,
        "model_state": unwrap_model(model).state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state": scaler.state_dict() if scaler is not None else None,
        "config": vars(args),
        "label_space": "common22",
        "model_variant": "hierarchical_triplanar_swinunetr_v2",
        "class_names_common22": CLASS_NAMES_COMMON22,
    }
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary_path)
    temporary_path.replace(path)


def load_compatible_model_weights(
    model: torch.nn.Module,
    checkpoint_path: str,
    device: torch.device,
    *,
    verbose: bool = True,
) -> None:
    """Warm-start shared layers while allowing a DeepCERES-27 output head to be skipped."""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    incoming = checkpoint["model_state"]
    current = model.state_dict()
    compatible: dict[str, torch.Tensor] = {}
    skipped: list[str] = []
    for key, value in incoming.items():
        matching_key = next(
            (
                candidate
                for candidate in (key, f"backbone.{key}")
                if candidate in current and tuple(value.shape) == tuple(current[candidate].shape)
            ),
            None,
        )
        if matching_key is None:
            skipped.append(key)
        else:
            compatible[matching_key] = value
    current.update(compatible)
    model.load_state_dict(current, strict=True)
    if not compatible:
        raise ValueError(f"No compatible model tensors were loaded from: {checkpoint_path}")
    if verbose:
        print(f"Initialized {len(compatible)} compatible tensors from: {checkpoint_path}")
        print(f"Skipped {len(skipped)} incompatible or unknown tensors, including the old output head when needed.")


def prune_top_checkpoints(output_dir: Path, top_records: list[tuple[float, int, Path]], save_top_k: int) -> None:
    if save_top_k <= 0:
        return
    top_records.sort(key=lambda item: (item[0], item[1]), reverse=True)
    for _, _, path in top_records[save_top_k:]:
        if path.exists():
            path.unlink()
    del top_records[save_top_k:]


def write_text_file(path: Path, lines: list[str]) -> None:
    text = "\n".join(lines)
    if text:
        text += "\n"
    path.write_text(text, encoding="utf-8")


def main() -> None:
    args = parse_args()
    validate_run_args(args)
    distributed = initialize_distributed()
    process_seed = args.seed + distributed.rank
    set_determinism(seed=process_seed)
    random.seed(process_seed)
    np.random.seed(process_seed)
    torch.manual_seed(process_seed)

    subjects_dir = Path(args.subjects_dir)
    splits_dir = Path(args.splits_dir)
    output_dir = Path(args.output_dir)
    if output_dir.exists() and any(output_dir.iterdir()) and not args.resume:
        raise ValueError(f"Output directory is not empty; use a new path or --resume: {output_dir}")
    if distributed.is_main:
        output_dir.mkdir(parents=True, exist_ok=True)
    barrier(distributed)

    train_records = build_records(subjects_dir, splits_dir / f"{args.train_split}.txt", args.limit_train_subjects)
    val_records = build_records(subjects_dir, splits_dir / f"{args.val_split}.txt", args.limit_val_subjects)
    if not train_records:
        raise ValueError("Training split is empty.")
    if not val_records:
        raise ValueError("Validation split is empty.")
    validate_split_separation(train_records, val_records)
    validate_prepared_roi_contract(train_records + val_records, args)

    if distributed.is_main:
        write_text_file(output_dir / "train_subjects.txt", [item["subject_id"] for item in train_records])
        write_text_file(output_dir / "val_subjects.txt", [item["subject_id"] for item in val_records])
        config_payload = {**vars(args), "distributed_world_size": distributed.world_size}
        (output_dir / "config.json").write_text(json.dumps(config_payload, indent=2, sort_keys=True), encoding="utf-8")
        (output_dir / "common22_label_map.json").write_text(
            json.dumps(common22_label_map_payload(), indent=2, sort_keys=True),
            encoding="utf-8",
        )
        if args.crop_mode == "label_classes":
            sampling_payload = [
                {
                    "label": label_index,
                    "class_name": CLASS_NAMES_COMMON22[label_index],
                    "ratio": ratio,
                }
                for label_index, ratio in enumerate(build_label_sampling_ratios(args))
            ]
            (output_dir / "sampling_ratios.json").write_text(
                json.dumps(sampling_payload, indent=2, sort_keys=True),
                encoding="utf-8",
            )
    barrier(distributed)

    train_ds = CacheDataset(
        data=train_records,
        transform=build_train_transforms(args),
        cache_rate=args.cache_rate,
        num_workers=args.num_workers,
    )
    val_ds = CacheDataset(
        data=val_records,
        transform=build_val_transforms(),
        cache_rate=args.cache_rate,
        num_workers=args.num_workers,
    )
    train_sampler = build_distributed_sampler(
        train_ds,
        distributed,
        shuffle=True,
        seed=args.seed,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        num_workers=args.num_workers,
        collate_fn=list_data_collate,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=max(1, args.num_workers // 2),
        pin_memory=torch.cuda.is_available(),
    )

    device = distributed.device
    model = build_model(args).to(device)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = None
    if args.scheduler == "cosine":
        scheduler = CosineAnnealingLR(optimizer, T_max=args.max_epochs, eta_min=args.min_lr)
    criterion = build_loss(args)
    auxiliary_criterion = build_aux_loss()
    use_amp = bool(args.amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch = 1
    best_val_macro_dice = -1.0
    if args.init_checkpoint and args.resume:
        raise ValueError("Use either --init-checkpoint or --resume, not both.")
    if args.init_checkpoint:
        load_compatible_model_weights(model, args.init_checkpoint, device, verbose=distributed.is_main)
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model_state"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        if scheduler is not None and checkpoint.get("scheduler_state") is not None:
            scheduler.load_state_dict(checkpoint["scheduler_state"])
        if checkpoint.get("scaler_state") is not None:
            scaler.load_state_dict(checkpoint["scaler_state"])
        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        best_val_macro_dice = float(checkpoint.get("best_val_macro_dice", -1.0))
        if distributed.is_main:
            print(f"Resumed training from: {args.resume} at epoch {start_epoch}")
    if distributed.enabled:
        model = DistributedDataParallel(
            model,
            device_ids=[distributed.local_rank],
            output_device=distributed.local_rank,
            find_unused_parameters=bool(
                args.disable_cbam_attention
                or args.disable_triplanar_refiner
                or args.aux_total11_weight == 0
            ),
        )
        if distributed.is_main:
            print(f"DistributedDataParallel enabled across {distributed.world_size} GPUs.")
    writer = SummaryWriter(log_dir=str(output_dir / "tensorboard")) if distributed.is_main else None

    history_path = output_dir / "history.csv"
    history_fields = [
        "epoch",
        "train_loss",
        "train_common22_loss",
        "train_total11_aux_loss",
        "lr",
        "val_macro_dice_common22",
        "val_whole_dice",
        "val_total11_macro_dice",
        "is_best",
        "tri_axial_weight",
        "tri_coronal_weight",
        "tri_sagittal_weight",
    ]
    top_records: list[tuple[float, int, Path]] = []

    append_history = bool(args.resume and history_path.exists())
    history_context = (
        history_path.open("a" if append_history else "w", newline="", encoding="utf-8")
        if distributed.is_main
        else nullcontext(None)
    )
    with history_context as handle:
        writer_csv = csv.DictWriter(handle, fieldnames=history_fields) if distributed.is_main else None
        if distributed.is_main and not append_history:
            writer_csv.writeheader()

        for epoch in range(start_epoch, args.max_epochs + 1):
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)
            model.train()
            epoch_losses: list[float] = []
            epoch_common22_losses: list[float] = []
            epoch_total11_losses: list[float] = []

            for batch in train_loader:
                image = batch["image"].to(device)
                label = batch["label"].to(device)
                total11_label = remap_common22_to_total11_tensor(label)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                    logits, total11_logits = model(image, return_aux=True)
                    common22_loss = criterion(logits, label)
                    total11_loss = auxiliary_criterion(total11_logits, total11_label)
                    loss = common22_loss + args.aux_total11_weight * total11_loss
                scaler.scale(loss).backward()
                if args.grad_clip_norm > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip_norm)
                scaler.step(optimizer)
                scaler.update()
                epoch_losses.append(float(loss.item()))
                epoch_common22_losses.append(float(common22_loss.item()))
                epoch_total11_losses.append(float(total11_loss.item()))

            train_loss = reduce_mean(float(np.mean(epoch_losses)) if epoch_losses else float("nan"), distributed)
            train_common22_loss = reduce_mean(
                float(np.mean(epoch_common22_losses)) if epoch_common22_losses else float("nan"),
                distributed,
            )
            train_total11_aux_loss = reduce_mean(
                float(np.mean(epoch_total11_losses)) if epoch_total11_losses else float("nan"),
                distributed,
            )
            current_lr = float(optimizer.param_groups[0]["lr"])
            tri_weights = unwrap_model(model).tri_planar_weights()

            if epoch % args.val_interval == 0:
                barrier(distributed)
                if distributed.is_main:
                    val_macro_dice, val_whole_dice, val_total11_macro_dice = validate(
                        model=unwrap_model(model),
                        loader=val_loader,
                        device=device,
                        roi_size=tuple(args.patch_size),
                        sw_batch_size=args.sw_batch_size,
                        overlap=args.overlap,
                    )
                else:
                    val_macro_dice = float("nan")
                    val_whole_dice = float("nan")
                    val_total11_macro_dice = float("nan")
                barrier(distributed)
            else:
                val_macro_dice = float("nan")
                val_whole_dice = float("nan")
                val_total11_macro_dice = float("nan")

            if distributed.is_main:
                is_best = False
                if not np.isnan(val_macro_dice) and val_macro_dice > best_val_macro_dice:
                    best_val_macro_dice = val_macro_dice
                    is_best = True
                    save_checkpoint(output_dir / "best.pt", model, optimizer, scheduler, scaler, epoch, best_val_macro_dice, args)
                    if args.save_top_k > 0:
                        top_path = output_dir / f"top_epoch_{epoch:04d}_macro_{val_macro_dice:.5f}.pt"
                        save_checkpoint(top_path, model, optimizer, scheduler, scaler, epoch, best_val_macro_dice, args)
                        top_records.append((val_macro_dice, epoch, top_path))
                        prune_top_checkpoints(output_dir, top_records, args.save_top_k)

                save_checkpoint(output_dir / "latest.pt", model, optimizer, scheduler, scaler, epoch, best_val_macro_dice, args)

                writer.add_scalar("train/loss", train_loss, epoch)
                writer.add_scalar("train/common22_loss", train_common22_loss, epoch)
                writer.add_scalar("train/total11_aux_loss", train_total11_aux_loss, epoch)
                writer.add_scalar("train/lr", current_lr, epoch)
                writer.add_scalar("model/tri_axial_weight", tri_weights["axial"], epoch)
                writer.add_scalar("model/tri_coronal_weight", tri_weights["coronal"], epoch)
                writer.add_scalar("model/tri_sagittal_weight", tri_weights["sagittal"], epoch)
                if not np.isnan(val_macro_dice):
                    writer.add_scalar("val/macro_dice_common22", val_macro_dice, epoch)
                    writer.add_scalar("val/whole_dice", val_whole_dice, epoch)
                    writer.add_scalar("val/total11_macro_dice", val_total11_macro_dice, epoch)

                row = {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "train_common22_loss": train_common22_loss,
                    "train_total11_aux_loss": train_total11_aux_loss,
                    "lr": current_lr,
                    "val_macro_dice_common22": val_macro_dice,
                    "val_whole_dice": val_whole_dice,
                    "val_total11_macro_dice": val_total11_macro_dice,
                    "is_best": int(is_best),
                    "tri_axial_weight": tri_weights["axial"],
                    "tri_coronal_weight": tri_weights["coronal"],
                    "tri_sagittal_weight": tri_weights["sagittal"],
                }
                writer_csv.writerow(row)
                handle.flush()

                print(
                    f"Epoch {epoch:03d} | "
                    f"train_loss={train_loss:.5f} | "
                    f"tri=({tri_weights['axial']:.3f},{tri_weights['coronal']:.3f},{tri_weights['sagittal']:.3f}) | "
                    f"lr={current_lr:.6g} | "
                    f"val_macro_dice_common22={val_macro_dice:.5f} | "
                    f"val_whole_dice={val_whole_dice:.5f} | "
                    f"val_total11={val_total11_macro_dice:.5f} | "
                    f"best={best_val_macro_dice:.5f}"
                )
            if scheduler is not None:
                scheduler.step()

    if distributed.is_main:
        writer.close()
        print(f"Training finished. Best val macro dice: {best_val_macro_dice:.5f}")
        print(f"Outputs written to: {output_dir}")
    cleanup_distributed(distributed)


if __name__ == "__main__":
    main()
