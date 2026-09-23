#!/usr/bin/env python3
"""Shared label-space helpers for the DeepCERES common22 project track."""

from __future__ import annotations

from typing import Mapping

import numpy as np
import torch

try:
    from monai.transforms import MapTransform
except ModuleNotFoundError:
    class MapTransform:
        """Minimal fallback so label-space analysis can run without MONAI installed."""

        def __init__(self, keys):
            self.keys = tuple(keys)

from deepceres27_common import COMMON_22_CONTIGUOUS, TOTAL_11_CONTIGUOUS


NUM_CLASSES_COMMON22 = 23
NUM_CLASSES_TOTAL11 = 12
CLASS_NAMES_COMMON22: dict[int, str] = {0: "Background"}
DC27_TO_COMMON22 = np.zeros(27, dtype=np.uint8)

for common22_index, group in enumerate(COMMON_22_CONTIGUOUS, start=1):
    CLASS_NAMES_COMMON22[common22_index] = str(group["region"])
    for dc27_label in group["labels"]:
        dc27_index = int(dc27_label)
        if DC27_TO_COMMON22[dc27_index] != 0:
            raise ValueError(f"DeepCERES-27 label {dc27_index} is mapped more than once")
        DC27_TO_COMMON22[dc27_index] = common22_index

if np.any(DC27_TO_COMMON22[1:] == 0):
    raise ValueError("Every non-background DeepCERES-27 label must map to common22")


def _build_total11_common22() -> list[dict[str, object]]:
    groups: list[dict[str, object]] = []
    for total_group in TOTAL_11_CONTIGUOUS:
        mapped = sorted({int(DC27_TO_COMMON22[int(label)]) for label in total_group["labels"]})
        groups.append({"region": str(total_group["region"]), "labels": mapped})
    return groups


TOTAL_11_COMMON22 = _build_total11_common22()
COMMON22_TO_TOTAL11 = np.zeros(NUM_CLASSES_COMMON22, dtype=np.uint8)
CLASS_NAMES_TOTAL11: dict[int, str] = {0: "Background"}
for total11_index, group in enumerate(TOTAL_11_COMMON22, start=1):
    CLASS_NAMES_TOTAL11[total11_index] = str(group["region"])
    for common22_label in group["labels"]:
        COMMON22_TO_TOTAL11[int(common22_label)] = total11_index

if np.any(COMMON22_TO_TOTAL11[1:] == 0):
    raise ValueError("Every non-background common22 label must map to total11")


def remap_dc27_to_common22_array(label: np.ndarray) -> np.ndarray:
    label_array = np.asarray(label)
    if label_array.size and (label_array.min() < 0 or label_array.max() > 26):
        raise ValueError("DeepCERES-27 labels must be in the range 0..26")
    return DC27_TO_COMMON22[label_array.astype(np.int64)]


def remap_common22_to_total11_tensor(label: torch.Tensor) -> torch.Tensor:
    if label.numel() and (int(label.min()) < 0 or int(label.max()) >= NUM_CLASSES_COMMON22):
        raise ValueError("common22 labels must be in the range 0..22")
    lut = torch.as_tensor(COMMON22_TO_TOTAL11, dtype=torch.long, device=label.device)
    return lut[label.long()]


class RemapLabelToCommon22d(MapTransform):
    """Convert a loaded DeepCERES-27 label tensor to common22 in a MONAI pipeline."""

    def __call__(self, data: Mapping):
        result = dict(data)
        for key in self.keys:
            label = result[key]
            if isinstance(label, torch.Tensor):
                if label.numel() and (int(label.min()) < 0 or int(label.max()) > 26):
                    raise ValueError("DeepCERES-27 labels must be in the range 0..26")
                lut = torch.as_tensor(DC27_TO_COMMON22, dtype=torch.long, device=label.device)
                result[key] = lut[label.long()]
            else:
                result[key] = remap_dc27_to_common22_array(np.asarray(label))
        return result


def common22_label_map_payload() -> dict[str, object]:
    return {
        "label_space": "common22",
        "num_classes_including_background": NUM_CLASSES_COMMON22,
        "num_classes_total11_including_background": NUM_CLASSES_TOTAL11,
        "class_names_common22": CLASS_NAMES_COMMON22,
        "class_names_total11": CLASS_NAMES_TOTAL11,
        "dc27_to_common22": {index: int(value) for index, value in enumerate(DC27_TO_COMMON22)},
        "common22_to_total11": {index: int(value) for index, value in enumerate(COMMON22_TO_TOTAL11)},
        "common22_groups_from_dc27": COMMON_22_CONTIGUOUS,
        "total11_groups_from_common22": TOTAL_11_COMMON22,
    }
