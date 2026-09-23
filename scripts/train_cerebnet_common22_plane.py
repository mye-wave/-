#!/usr/bin/env python3
"""Train one CerebNet-derived 2.5D view on geometry-correct common22 ROIs."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from functools import lru_cache
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common22_common import COMMON22_TO_TOTAL11, NUM_CLASSES_COMMON22, NUM_CLASSES_TOTAL11


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fastsurfer-root", required=True)
    parser.add_argument("--subjects-dir", required=True)
    parser.add_argument("--splits-dir", required=True)
    parser.add_argument("--plane", choices=("axial", "coronal", "sagittal"), required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--slice-thickness", type=int, default=3)
    parser.add_argument("--foreground-threshold", type=int, default=10)
    parser.add_argument("--ce-weight", type=float, default=1.0)
    parser.add_argument("--dice-weight", type=float, default=1.0)
    parser.add_argument("--aug-prob", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--init-checkpoint", default=None, help="Optional official CerebNet checkpoint for feature warm start.")
    return parser.parse_args()


def read_split(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def transform_plane(volume: np.ndarray, plane: str) -> np.ndarray:
    if plane == "coronal":
        return volume
    if plane == "axial":
        return np.moveaxis(volume, [0, 1, 2], [1, 2, 0])
    if plane == "sagittal":
        return np.moveaxis(volume, [0, 1, 2], [2, 1, 0])
    raise ValueError(plane)


def minmax_image(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image, dtype=np.float32)
    minimum = float(image.min())
    maximum = float(image.max())
    if maximum <= minimum:
        return np.zeros_like(image, dtype=np.float32)
    return (image - minimum) / (maximum - minimum)


class Common22PlaneDataset(Dataset):
    def __init__(
        self,
        subjects_dir: Path,
        subject_ids: list[str],
        plane: str,
        slice_thickness: int,
        foreground_threshold: int,
        augment: bool,
        aug_prob: float,
    ) -> None:
        self.subjects_dir = subjects_dir
        self.subject_ids = subject_ids
        self.plane = plane
        self.slice_thickness = slice_thickness
        self.foreground_threshold = foreground_threshold
        self.augment = augment
        self.aug_prob = aug_prob
        self.samples: list[tuple[str, int]] = []
        self.class_counts = np.zeros(self.num_classes, dtype=np.int64)
        for subject_id in subject_ids:
            _, label = self._load_volume(subject_id)
            self.class_counts += np.bincount(label.ravel(), minlength=self.num_classes)
            foreground_per_slice = np.sum(label > 0, axis=(0, 1))
            for index in np.flatnonzero(foreground_per_slice > foreground_threshold):
                self.samples.append((subject_id, int(index)))
        if not self.samples:
            raise ValueError(f"No foreground slices for plane={plane}")

    @property
    def num_classes(self) -> int:
        return NUM_CLASSES_TOTAL11 if self.plane == "sagittal" else NUM_CLASSES_COMMON22

    @lru_cache(maxsize=192)
    def _load_volume(self, subject_id: str) -> tuple[np.ndarray, np.ndarray]:
        subject_dir = self.subjects_dir / subject_id
        image = np.asarray(nib.load(str(subject_dir / "image_cerebnet_uint8.nii.gz")).dataobj, dtype=np.uint8)
        label = np.asarray(nib.load(str(subject_dir / "label_common22.nii.gz")).dataobj, dtype=np.uint8)
        image = transform_plane(image, self.plane)
        label = transform_plane(label, self.plane)
        if self.plane == "sagittal":
            label = np.asarray(COMMON22_TO_TOTAL11[label], dtype=np.uint8)
        return image, label

    def __len__(self) -> int:
        return len(self.samples)

    def _augment(self, image: np.ndarray, label: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if not self.augment or random.random() >= self.aug_prob:
            return image, label
        angle = random.uniform(-10.0, 10.0)
        shift = (0.0, random.uniform(-5.0, 5.0), random.uniform(-5.0, 5.0))
        image = ndimage.rotate(image, angle, axes=(1, 2), reshape=False, order=1, mode="constant")
        image = ndimage.shift(image, shift=shift, order=1, mode="constant")
        label = ndimage.rotate(label, angle, axes=(0, 1), reshape=False, order=0, mode="constant")
        label = ndimage.shift(label, shift=shift[1:], order=0, mode="constant")
        if random.random() < 0.5:
            gamma = random.uniform(0.8, 1.25)
            image = np.power(np.clip(image / 255.0, 0.0, 1.0), gamma) * 255.0
        if random.random() < 0.25:
            image = image + np.random.normal(0.0, 3.0, size=image.shape)
        return image, label

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        subject_id, slice_index = self.samples[index]
        image, label = self._load_volume(subject_id)
        padded = np.pad(
            image,
            ((0, 0), (0, 0), (self.slice_thickness, self.slice_thickness)),
            mode="edge",
        )
        thick = np.moveaxis(
            padded[:, :, slice_index : slice_index + 2 * self.slice_thickness + 1],
            -1,
            0,
        ).astype(np.float32)
        central = label[:, :, slice_index].astype(np.int64)
        thick, central = self._augment(thick, central)
        return torch.from_numpy(minmax_image(thick).copy()), torch.from_numpy(central.copy())


def build_cerebnet_model(fastsurfer_root: Path, num_classes: int, num_channels: int) -> nn.Module:
    sys.path.insert(0, str(fastsurfer_root))
    from CerebNet.models.networks import build_model

    params = {
        "model_name": "FastSurferCNN",
        "num_classes": num_classes,
        "num_channels": num_channels,
        "num_filters": 64,
        "kernel_h": 5,
        "kernel_w": 5,
        "kernel_c": 1,
        "stride_conv": 1,
        "stride_pool": 2,
        "pool": 2,
        "dilation": 1,
    }
    return build_model(params)


def load_compatible_weights(model: nn.Module, checkpoint_path: Path) -> None:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    source = checkpoint["model_state"]
    current = model.state_dict()
    loaded = {
        key: value
        for key, value in source.items()
        if key in current and tuple(value.shape) == tuple(current[key].shape)
    }
    current.update(loaded)
    model.load_state_dict(current, strict=True)
    skipped = sorted(set(source) - set(loaded))
    print(
        f"Initialized {len(loaded)} compatible tensors from {checkpoint_path}. "
        f"Skipped {len(skipped)} incompatible or unknown tensors.",
        flush=True,
    )


def class_weights(counts: np.ndarray) -> torch.Tensor:
    foreground = counts[1:].astype(np.float64)
    nonzero = foreground[foreground > 0]
    if nonzero.size == 0:
        raise ValueError("No foreground class counts")
    weights = np.ones_like(counts, dtype=np.float32)
    weights[1:] = np.clip(np.median(nonzero) / np.maximum(foreground, 1.0), 0.25, 4.0)
    weights[0] = 0.25
    return torch.from_numpy(weights)


def dice_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    probs = torch.softmax(logits, dim=1)
    target = F.one_hot(labels.long(), num_classes=logits.shape[1]).permute(0, 3, 1, 2).float()
    dims = (0, 2, 3)
    intersection = torch.sum(probs * target, dim=dims)
    denominator = torch.sum(probs + target, dim=dims)
    return 1.0 - torch.mean((2.0 * intersection[1:] + 1e-5) / (denominator[1:] + 1e-5))


@torch.no_grad()
def validate(model: nn.Module, loader: DataLoader, device: torch.device, use_amp: bool) -> float:
    model.eval()
    intersections = np.zeros(loader.dataset.num_classes, dtype=np.float64)
    denominators = np.zeros(loader.dataset.num_classes, dtype=np.float64)
    for image, label in loader:
        image = image.to(device, non_blocking=True)
        label = label.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            pred = torch.argmax(model(image), dim=1)
        for class_index in range(1, loader.dataset.num_classes):
            pred_mask = pred == class_index
            gt_mask = label == class_index
            intersections[class_index] += int(torch.logical_and(pred_mask, gt_mask).sum())
            denominators[class_index] += int(pred_mask.sum()) + int(gt_mask.sum())
    valid = denominators[1:] > 0
    return float(np.mean(2.0 * intersections[1:][valid] / denominators[1:][valid]))


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    device = torch.device("cuda")
    subjects_dir = Path(args.subjects_dir)
    splits_dir = Path(args.splits_dir)
    train_dataset = Common22PlaneDataset(
        subjects_dir,
        read_split(splits_dir / "train.txt"),
        args.plane,
        args.slice_thickness,
        args.foreground_threshold,
        True,
        args.aug_prob,
    )
    val_dataset = Common22PlaneDataset(
        subjects_dir,
        read_split(splits_dir / "val.txt"),
        args.plane,
        args.slice_thickness,
        args.foreground_threshold,
        False,
        0.0,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    model = build_cerebnet_model(Path(args.fastsurfer_root), train_dataset.num_classes, 2 * args.slice_thickness + 1)
    if args.init_checkpoint:
        load_compatible_weights(model, Path(args.init_checkpoint))
    model.to(device)
    weights = class_weights(train_dataset.class_counts).to(device)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.max_epochs, eta_min=args.min_lr)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.json").write_text(json.dumps(vars(args), indent=2, sort_keys=True), encoding="utf-8")
    history_path = output_dir / "history.csv"
    best = -1.0
    with history_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["epoch", "train_loss", "lr", "val_macro_dice", "is_best"])
        writer.writeheader()
        for epoch in range(1, args.max_epochs + 1):
            model.train()
            losses: list[float] = []
            for image, label in train_loader:
                image = image.to(device, non_blocking=True)
                label = label.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=args.amp):
                    logits = model(image)
                    loss = args.ce_weight * F.cross_entropy(logits, label, weight=weights)
                    loss = loss + args.dice_weight * dice_loss(logits, label)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                losses.append(float(loss.item()))
            scheduler.step()
            val_dice = validate(model, val_loader, device, args.amp)
            is_best = val_dice > best
            if is_best:
                best = val_dice
            payload = {
                "epoch": epoch,
                "plane": args.plane,
                "num_classes": train_dataset.num_classes,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "best_val_macro_dice": best,
                "config": vars(args),
            }
            torch.save(payload, output_dir / "latest.pt")
            if is_best:
                torch.save(payload, output_dir / "best.pt")
            writer.writerow(
                {
                    "epoch": epoch,
                    "train_loss": float(np.mean(losses)),
                    "lr": scheduler.get_last_lr()[0],
                    "val_macro_dice": val_dice,
                    "is_best": int(is_best),
                }
            )
            handle.flush()
            print(
                f"Epoch {epoch:03d} | plane={args.plane} | train_loss={np.mean(losses):.5f} | "
                f"val_macro_dice={val_dice:.5f} | best={best:.5f}",
                flush=True,
            )
    print(f"Training finished. Best {args.plane} val macro Dice: {best:.5f}", flush=True)


if __name__ == "__main__":
    main()
