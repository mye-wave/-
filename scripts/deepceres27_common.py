#!/usr/bin/env python3
"""
Shared utilities for DeepCERES-27 preprocessing, training, and evaluation.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Iterable

import nibabel as nib
import numpy as np
import SimpleITK as sitk


PROJECT_ROOT = Path(os.environ.get("CEREBELLAR_PROJECT_ROOT", Path(__file__).resolve().parents[1])).resolve()
DEFAULT_INPUT_DIR = PROJECT_ROOT / "input"
DEFAULT_DEEPCERES_DIR = PROJECT_ROOT / "deepceres_oasis_data"
DEFAULT_SUBJECTS_DIR = PROJECT_ROOT / "dc27_subjects"
DEFAULT_SPLITS_DIR = PROJECT_ROOT / "dc27_splits"
DEFAULT_MANIFEST_PATH = PROJECT_ROOT / "dc27_subjects_manifest.csv"
DEFAULT_LABEL_MAP_PATH = PROJECT_ROOT / "dc27_label_map.json"

SUBJECT_PREFIX = "OAS1_"
INPUT_SUFFIXES = (".nii.gz", ".nii")
NATIVE_STRUCTURES_PREFIX = "native_structures_job"
NATIVE_STRUCTURES_SUFFIX = ".nii.gz"

SOURCE_TO_CONTIGUOUS_27: dict[int, int] = {0: 0}
for label in range(1, 14):
    SOURCE_TO_CONTIGUOUS_27[label] = label
for label in range(101, 114):
    SOURCE_TO_CONTIGUOUS_27[label] = label - 87
CONTIGUOUS_TO_SOURCE_27: dict[int, int] = {
    contiguous: source for source, contiguous in SOURCE_TO_CONTIGUOUS_27.items()
}
ALLOWED_SOURCE_LABELS_27 = set(SOURCE_TO_CONTIGUOUS_27)

CLASS_NAMES_27 = {
    0: "Background",
    1: "Right_I_II",
    2: "Right_III",
    3: "Right_IV",
    4: "Right_V",
    5: "Right_VI",
    6: "Right_CrusI",
    7: "Right_CrusII",
    8: "Right_VIIb",
    9: "Right_VIIIa",
    10: "Right_VIIIb",
    11: "Right_IX",
    12: "Right_X",
    13: "Right_WM",
    14: "Left_I_II",
    15: "Left_III",
    16: "Left_IV",
    17: "Left_V",
    18: "Left_VI",
    19: "Left_CrusI",
    20: "Left_CrusII",
    21: "Left_VIIb",
    22: "Left_VIIIa",
    23: "Left_VIIIb",
    24: "Left_IX",
    25: "Left_X",
    26: "Left_WM",
}

COMMON_22_CONTIGUOUS = [
    {"region": "Left_I_IV", "labels": [14, 15, 16]},
    {"region": "Right_I_IV", "labels": [1, 2, 3]},
    {"region": "Left_V", "labels": [17]},
    {"region": "Right_V", "labels": [4]},
    {"region": "Left_VI", "labels": [18]},
    {"region": "Right_VI", "labels": [5]},
    {"region": "Left_CrusI", "labels": [19]},
    {"region": "Right_CrusI", "labels": [6]},
    {"region": "Left_CrusII", "labels": [20]},
    {"region": "Right_CrusII", "labels": [7]},
    {"region": "Left_VIIb", "labels": [21]},
    {"region": "Right_VIIb", "labels": [8]},
    {"region": "Left_VIIIa", "labels": [22]},
    {"region": "Right_VIIIa", "labels": [9]},
    {"region": "Left_VIIIb", "labels": [23]},
    {"region": "Right_VIIIb", "labels": [10]},
    {"region": "Left_IX", "labels": [24]},
    {"region": "Right_IX", "labels": [11]},
    {"region": "Left_X", "labels": [25]},
    {"region": "Right_X", "labels": [12]},
    {"region": "Left_WM", "labels": [26]},
    {"region": "Right_WM", "labels": [13]},
]

TOTAL_11_CONTIGUOUS = [
    {"region": "I_IV_Total", "labels": [1, 2, 3, 14, 15, 16]},
    {"region": "V_Total", "labels": [4, 17]},
    {"region": "VI_Total", "labels": [5, 18]},
    {"region": "CrusI_Total", "labels": [6, 19]},
    {"region": "CrusII_Total", "labels": [7, 20]},
    {"region": "VIIb_Total", "labels": [8, 21]},
    {"region": "VIIIa_Total", "labels": [9, 22]},
    {"region": "VIIIb_Total", "labels": [10, 23]},
    {"region": "IX_Total", "labels": [11, 24]},
    {"region": "X_Total", "labels": [12, 25]},
    {"region": "WM_Total", "labels": [13, 26]},
]


@dataclass(frozen=True)
class DeepCeresCandidate:
    subject_id: str
    job_id: int
    source_kind: str
    source_path: Path
    native_structures_path: str
    mtime: float

    @property
    def display_path(self) -> str:
        if self.source_kind == "zip":
            return f"{self.source_path}::{self.native_structures_path}"
        return self.native_structures_path


def parse_subject_id(name: str) -> str | None:
    if not name.startswith(SUBJECT_PREFIX):
        return None
    parts = name.split("_")
    if len(parts) < 3:
        return None
    if not parts[1].isdigit():
        return None
    if not parts[2].startswith("MR") or not parts[2][2:].isdigit():
        return None
    return "_".join(parts[:3])


def parse_job_id(text: str) -> int:
    marker = "_job"
    idx = text.find(marker)
    if idx < 0:
        raise ValueError(f"Cannot parse job id from: {text}")
    digits: list[str] = []
    for char in text[idx + len(marker) :]:
        if char.isdigit():
            digits.append(char)
        else:
            break
    if not digits:
        raise ValueError(f"Cannot parse job id from: {text}")
    return int("".join(digits))


def iter_input_t1_files(input_dir: Path) -> dict[str, Path]:
    by_subject: dict[str, Path] = {}
    for path in sorted(input_dir.iterdir()):
        if not path.is_file():
            continue
        if not path.name.endswith(INPUT_SUFFIXES):
            continue
        subject_id = parse_subject_id(path.name)
        if subject_id is None:
            continue
        current = by_subject.get(subject_id)
        if current is None or path.stat().st_mtime > current.stat().st_mtime:
            by_subject[subject_id] = path
    return by_subject


def scan_extracted_candidate(entry: Path) -> list[DeepCeresCandidate]:
    subject_id = parse_subject_id(entry.name)
    if subject_id is None:
        return []

    matches = sorted(entry.rglob(f"{NATIVE_STRUCTURES_PREFIX}*{NATIVE_STRUCTURES_SUFFIX}"))
    candidates: list[DeepCeresCandidate] = []
    for match in matches:
        if not match.is_file():
            continue
        candidates.append(
            DeepCeresCandidate(
                subject_id=subject_id,
                job_id=parse_job_id(match.name),
                source_kind="dir",
                source_path=entry,
                native_structures_path=str(match),
                mtime=max(entry.stat().st_mtime, match.stat().st_mtime),
            )
        )
    return candidates


def scan_zip_candidate(entry: Path) -> list[DeepCeresCandidate]:
    subject_id = parse_subject_id(entry.name)
    if subject_id is None:
        return []

    candidates: list[DeepCeresCandidate] = []
    try:
        with zipfile.ZipFile(entry) as zf:
            for member in zf.namelist():
                member_name = PurePosixPath(member).name
                if not (
                    member_name.startswith(NATIVE_STRUCTURES_PREFIX)
                    and member_name.endswith(NATIVE_STRUCTURES_SUFFIX)
                ):
                    continue
                candidates.append(
                    DeepCeresCandidate(
                        subject_id=subject_id,
                        job_id=parse_job_id(member_name),
                        source_kind="zip",
                        source_path=entry,
                        native_structures_path=member,
                        mtime=entry.stat().st_mtime,
                    )
                )
    except zipfile.BadZipFile as exc:
        print(f"[WARN] Skipping corrupt zip: {entry} ({exc})")
    return candidates


def scan_deepceres_candidates(deepceres_dir: Path) -> dict[str, DeepCeresCandidate]:
    all_candidates: dict[str, list[DeepCeresCandidate]] = {}
    for entry in sorted(deepceres_dir.iterdir()):
        if entry.is_dir():
            candidates = scan_extracted_candidate(entry)
        elif entry.is_file() and entry.suffix.lower() == ".zip":
            candidates = scan_zip_candidate(entry)
        else:
            candidates = []
        for candidate in candidates:
            all_candidates.setdefault(candidate.subject_id, []).append(candidate)

    best_by_subject: dict[str, DeepCeresCandidate] = {}
    for subject_id, candidates in all_candidates.items():
        ordered = sorted(
            candidates,
            key=lambda item: (
                -item.job_id,
                0 if item.source_kind == "dir" else 1,
                -item.mtime,
                str(item.source_path),
                item.native_structures_path,
            ),
        )
        best_by_subject[subject_id] = ordered[0]
    return best_by_subject


def squeeze_3d_image(image: nib.spatialimages.SpatialImage, image_name: str) -> nib.Nifti1Image:
    data = np.asarray(image.dataobj)
    if data.ndim == 4 and data.shape[3] == 1:
        data = data[..., 0]
    if data.ndim != 3:
        raise ValueError(f"{image_name} must be 3D, got shape {data.shape}")
    return nib.Nifti1Image(data, image.affine, image.header.copy())


def load_deepceres_native_structures(candidate: DeepCeresCandidate) -> nib.Nifti1Image:
    if candidate.source_kind == "dir":
        image = nib.load(candidate.native_structures_path)
        return squeeze_3d_image(image, candidate.native_structures_path)

    with tempfile.TemporaryDirectory(prefix="dc27_native_struct_") as temp_dir:
        with zipfile.ZipFile(candidate.source_path) as zf:
            extracted_path = Path(zf.extract(candidate.native_structures_path, path=temp_dir))
        image = nib.load(str(extracted_path))
        squeezed = squeeze_3d_image(image, candidate.display_path)
        data = np.asarray(squeezed.dataobj).copy()
        return nib.Nifti1Image(data, squeezed.affine.copy(), squeezed.header.copy())


def load_deepceres_native_structures_sitk(candidate: DeepCeresCandidate) -> sitk.Image:
    if candidate.source_kind == "dir":
        return sitk.ReadImage(candidate.native_structures_path)

    with tempfile.TemporaryDirectory(prefix="dc27_native_struct_sitk_") as temp_dir:
        with zipfile.ZipFile(candidate.source_path) as zf:
            extracted_path = Path(zf.extract(candidate.native_structures_path, path=temp_dir))
        return sitk.ReadImage(str(extracted_path))


def make_image_like(reference: nib.Nifti1Image, data: np.ndarray, dtype: np.dtype) -> nib.Nifti1Image:
    out = nib.Nifti1Image(np.asarray(data, dtype=dtype), reference.affine.copy())
    out.header.set_data_dtype(dtype)
    return out


def ras_to_lps_affine(aff: np.ndarray) -> np.ndarray:
    out = np.asarray(aff, dtype=np.float64).copy()
    out[0, :] *= -1.0
    out[1, :] *= -1.0
    return out


def nib_to_sitk(image: nib.Nifti1Image, pixel_id: int) -> sitk.Image:
    data = np.asarray(image.dataobj)
    if data.ndim == 4 and data.shape[3] == 1:
        data = data[..., 0]
    if data.ndim != 3:
        raise ValueError(f"Expected 3D NIfTI image, got shape {data.shape}")

    arr_zyx = np.transpose(data, (2, 1, 0))
    sitk_img = sitk.GetImageFromArray(arr_zyx)

    aff = ras_to_lps_affine(image.affine)
    c0 = aff[:3, 0]
    c1 = aff[:3, 1]
    c2 = aff[:3, 2]
    s0 = float(np.sqrt(np.sum(c0 * c0)))
    s1 = float(np.sqrt(np.sum(c1 * c1)))
    s2 = float(np.sqrt(np.sum(c2 * c2)))
    if min(s0, s1, s2) <= 0.0:
        raise ValueError("Invalid affine-derived spacing")

    direction = np.array(
        [
            c0[0] / s0, c1[0] / s1, c2[0] / s2,
            c0[1] / s0, c1[1] / s1, c2[1] / s2,
            c0[2] / s0, c1[2] / s1, c2[2] / s2,
        ],
        dtype=np.float64,
    )
    sitk_img.SetSpacing((s0, s1, s2))
    sitk_img.SetOrigin((float(aff[0, 3]), float(aff[1, 3]), float(aff[2, 3])))
    sitk_img.SetDirection(tuple(float(x) for x in direction))
    sitk_img = sitk.Cast(sitk_img, pixel_id)
    return sitk_img


def resample_t1_to_reference(t1_path: Path, reference: nib.Nifti1Image) -> nib.Nifti1Image:
    t1_img = squeeze_3d_image(nib.load(str(t1_path)), str(t1_path))
    moving_sitk = nib_to_sitk(t1_img, sitk.sitkFloat32)
    reference_sitk = nib_to_sitk(reference, sitk.sitkUInt8)
    resampled_sitk = sitk.Resample(
        moving_sitk,
        reference_sitk,
        sitk.Transform(),
        sitk.sitkLinear,
        0.0,
        sitk.sitkFloat32,
    )
    arr_xyz = np.transpose(sitk.GetArrayFromImage(resampled_sitk), (2, 1, 0)).astype(np.float32)
    return make_image_like(reference, arr_xyz, np.float32)


def resample_t1_to_reference_sitk(t1_path: Path, reference: sitk.Image) -> sitk.Image:
    moving = sitk.Cast(sitk.ReadImage(str(t1_path)), sitk.sitkFloat32)
    return sitk.Resample(
        moving,
        reference,
        sitk.Transform(),
        sitk.sitkLinear,
        0.0,
        sitk.sitkFloat32,
    )


def remap_deepceres_to_contiguous_27(reference: nib.Nifti1Image) -> nib.Nifti1Image:
    source = np.asarray(reference.dataobj, dtype=np.int32)
    unique_labels = {int(label) for label in np.unique(source)}
    unknown_labels = sorted(label for label in unique_labels if label not in ALLOWED_SOURCE_LABELS_27)
    if unknown_labels:
        raise ValueError(f"Unexpected DeepCERES labels: {unknown_labels}")
    max_label = max(int(np.max(source)), max(ALLOWED_SOURCE_LABELS_27))
    lut = np.zeros(max_label + 1, dtype=np.uint8)
    for source_label, mapped_label in SOURCE_TO_CONTIGUOUS_27.items():
        lut[source_label] = np.uint8(mapped_label)
    mapped = lut[source]
    return make_image_like(reference, mapped, np.uint8)


def remap_deepceres_to_contiguous_27_sitk(reference: sitk.Image) -> sitk.Image:
    source = sitk.GetArrayFromImage(reference).astype(np.int32)
    unique_labels = {int(label) for label in np.unique(source)}
    unknown_labels = sorted(label for label in unique_labels if label not in ALLOWED_SOURCE_LABELS_27)
    if unknown_labels:
        raise ValueError(f"Unexpected DeepCERES labels: {unknown_labels}")
    max_label = max(int(np.max(source)), max(ALLOWED_SOURCE_LABELS_27))
    lut = np.zeros(max_label + 1, dtype=np.uint8)
    for source_label, mapped_label in SOURCE_TO_CONTIGUOUS_27.items():
        lut[source_label] = np.uint8(mapped_label)
    mapped = lut[source]
    out = sitk.GetImageFromArray(mapped)
    out.CopyInformation(reference)
    return sitk.Cast(out, sitk.sitkUInt8)


def validate_same_geometry(image_a: nib.Nifti1Image, image_b: nib.Nifti1Image) -> None:
    if tuple(image_a.shape) != tuple(image_b.shape):
        raise ValueError(f"Shape mismatch: {image_a.shape} vs {image_b.shape}")
    if not np.allclose(image_a.affine, image_b.affine, atol=1e-5):
        raise ValueError("Affine mismatch between image and label")
    zooms_a = np.asarray(image_a.header.get_zooms()[:3], dtype=np.float64)
    zooms_b = np.asarray(image_b.header.get_zooms()[:3], dtype=np.float64)
    if not np.allclose(zooms_a, zooms_b, atol=1e-6):
        raise ValueError(f"Voxel size mismatch: {tuple(zooms_a)} vs {tuple(zooms_b)}")


def compute_nonzero_bbox(mask: np.ndarray, margin: int) -> tuple[slice, slice, slice]:
    coords = np.argwhere(mask)
    if coords.size == 0:
        shape = mask.shape
        return (slice(0, shape[0]), slice(0, shape[1]), slice(0, shape[2]))
    starts = np.maximum(coords.min(axis=0) - margin, 0)
    stops = np.minimum(coords.max(axis=0) + margin + 1, np.asarray(mask.shape))
    return tuple(slice(int(starts[i]), int(stops[i])) for i in range(3))


def crop_nifti(image: nib.Nifti1Image, crop_slices: tuple[slice, slice, slice], dtype: np.dtype | None = None) -> nib.Nifti1Image:
    data = np.asarray(image.dataobj)
    cropped = data[crop_slices]
    if dtype is None:
        dtype = cropped.dtype

    affine = image.affine.copy()
    offset = np.array([crop_slices[0].start, crop_slices[1].start, crop_slices[2].start, 1.0], dtype=np.float64)
    affine[:3, 3] = (image.affine @ offset)[:3]
    return make_image_like(nib.Nifti1Image(cropped, affine, image.header.copy()), np.asarray(cropped, dtype=dtype), dtype)


def zscore_normalize_image(image: nib.Nifti1Image) -> nib.Nifti1Image:
    data = np.asarray(image.dataobj, dtype=np.float32)
    mask = np.isfinite(data) & (np.abs(data) > 1e-8)
    if not np.any(mask):
        return make_image_like(image, data, np.float32)

    values = data[mask]
    mean = float(values.mean())
    std = float(values.std())
    if std < 1e-8:
        std = 1.0
    normalized = np.zeros_like(data, dtype=np.float32)
    normalized[mask] = (data[mask] - mean) / std
    return make_image_like(image, normalized, np.float32)


def compute_nonzero_bbox_zyx(mask: np.ndarray, margin: int) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    coords = np.argwhere(mask)
    if coords.size == 0:
        shape_zyx = mask.shape
        return (0, 0, 0), (shape_zyx[2], shape_zyx[1], shape_zyx[0])
    starts_zyx = np.maximum(coords.min(axis=0) - margin, 0)
    stops_zyx = np.minimum(coords.max(axis=0) + margin + 1, np.asarray(mask.shape))
    # Convert z,y,x -> x,y,z
    index_xyz = (int(starts_zyx[2]), int(starts_zyx[1]), int(starts_zyx[0]))
    size_xyz = (
        int(stops_zyx[2] - starts_zyx[2]),
        int(stops_zyx[1] - starts_zyx[1]),
        int(stops_zyx[0] - starts_zyx[0]),
    )
    return index_xyz, size_xyz


def crop_pair_to_label_bbox_sitk(
    image: sitk.Image,
    label: sitk.Image,
    margin: int,
) -> tuple[sitk.Image, sitk.Image]:
    label_arr = sitk.GetArrayFromImage(label)
    index_xyz, size_xyz = compute_nonzero_bbox_zyx(label_arr > 0, margin=margin)
    image_crop = sitk.RegionOfInterest(image, size=size_xyz, index=index_xyz)
    label_crop = sitk.RegionOfInterest(label, size=size_xyz, index=index_xyz)
    return image_crop, label_crop


def zscore_normalize_image_sitk(image: sitk.Image) -> sitk.Image:
    data = sitk.GetArrayFromImage(image).astype(np.float32)
    mask = np.isfinite(data) & (np.abs(data) > 1e-8)
    if np.any(mask):
        values = data[mask]
        mean = float(values.mean())
        std = float(values.std())
        if std < 1e-8:
            std = 1.0
        normalized = np.zeros_like(data, dtype=np.float32)
        normalized[mask] = (data[mask] - mean) / std
    else:
        normalized = np.zeros_like(data, dtype=np.float32)
    out = sitk.GetImageFromArray(normalized)
    out.CopyInformation(image)
    return sitk.Cast(out, sitk.sitkFloat32)


def validate_same_geometry_sitk(image_a: sitk.Image, image_b: sitk.Image) -> None:
    if image_a.GetSize() != image_b.GetSize():
        raise ValueError(f"Size mismatch: {image_a.GetSize()} vs {image_b.GetSize()}")
    if not np.allclose(image_a.GetSpacing(), image_b.GetSpacing(), atol=1e-6):
        raise ValueError(f"Spacing mismatch: {image_a.GetSpacing()} vs {image_b.GetSpacing()}")
    if not np.allclose(image_a.GetOrigin(), image_b.GetOrigin(), atol=1e-5):
        raise ValueError(f"Origin mismatch: {image_a.GetOrigin()} vs {image_b.GetOrigin()}")
    if not np.allclose(image_a.GetDirection(), image_b.GetDirection(), atol=1e-6):
        raise ValueError("Direction mismatch")


def stable_subject_order(subject_ids: Iterable[str]) -> list[str]:
    return sorted(
        subject_ids,
        key=lambda subject_id: (
            hashlib.md5(subject_id.encode("utf-8")).hexdigest(),
            subject_id,
        ),
    )


def compute_split_counts(total_subjects: int, train_ratio: float, val_ratio: float, test_ratio: float) -> dict[str, int]:
    ratios = {"train": train_ratio, "val": val_ratio, "test": test_ratio}
    raw_counts = {name: ratios[name] * total_subjects for name in ratios}
    counts = {name: int(math.floor(raw_counts[name])) for name in ratios}
    remainder = total_subjects - sum(counts.values())
    ranked_remainders = sorted(
        ratios.keys(),
        key=lambda name: (raw_counts[name] - counts[name], ratios[name], name == "train"),
        reverse=True,
    )
    for idx in range(remainder):
        counts[ranked_remainders[idx % len(ranked_remainders)]] += 1

    if total_subjects >= 3:
        for split_name in ("val", "test"):
            if ratios[split_name] <= 0.0 or counts[split_name] > 0:
                continue
            donor = max(("train", "val", "test"), key=lambda name: counts[name])
            if counts[donor] <= 1:
                continue
            counts[donor] -= 1
            counts[split_name] += 1

    if total_subjects > 0 and counts["train"] == 0:
        donor = "val" if counts["val"] > counts["test"] else "test"
        if counts[donor] > 1:
            counts[donor] -= 1
            counts["train"] += 1

    return counts


def write_split_files(
    subject_ids: list[str],
    splits_dir: Path,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
) -> dict[str, list[str]]:
    ordered = stable_subject_order(subject_ids)
    counts = compute_split_counts(len(ordered), train_ratio, val_ratio, test_ratio)
    train_end = counts["train"]
    val_end = train_end + counts["val"]

    split_map = {
        "train": ordered[:train_end],
        "val": ordered[train_end:val_end],
        "test": ordered[val_end:],
    }

    splits_dir.mkdir(parents=True, exist_ok=True)
    for split_name, subjects in split_map.items():
        split_path = splits_dir / f"{split_name}.txt"
        text = "\n".join(subjects)
        if text:
            text += "\n"
        split_path.write_text(text, encoding="utf-8")
    return split_map


def read_split_file(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(f"Split file not found: {path}")
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_manifest(manifest_path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_label_map_json(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "source_to_contiguous_27": SOURCE_TO_CONTIGUOUS_27,
        "contiguous_to_source_27": CONTIGUOUS_TO_SOURCE_27,
        "class_names_27": CLASS_NAMES_27,
        "common_22_contiguous": COMMON_22_CONTIGUOUS,
        "total_11_contiguous": TOTAL_11_CONTIGUOUS,
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def validate_ratios(train_ratio: float, val_ratio: float, test_ratio: float) -> None:
    ratios = (train_ratio, val_ratio, test_ratio)
    if any(ratio < 0.0 for ratio in ratios):
        raise ValueError("Split ratios must be non-negative")
    total = sum(ratios)
    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-8):
        raise ValueError(
            f"Split ratios must sum to 1.0, got {train_ratio} + {val_ratio} + {test_ratio} = {total}"
        )


def build_subject_list(
    t1_by_subject: dict[str, Path],
    deepceres_by_subject: dict[str, DeepCeresCandidate],
    requested_subjects: list[str] | None,
    limit: int | None,
) -> list[str]:
    if requested_subjects:
        subject_ids = sorted(dict.fromkeys(requested_subjects))
    else:
        subject_ids = sorted(set(t1_by_subject) | set(deepceres_by_subject))
    if limit is not None:
        subject_ids = subject_ids[:limit]
    return subject_ids
