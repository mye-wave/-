#!/usr/bin/env python3
"""Extract compact DeepCERES native masks and structures for spatial bridging."""

from __future__ import annotations

import argparse
import shutil
import sys
import zipfile
from pathlib import Path, PurePosixPath

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from deepceres27_common import scan_deepceres_candidates


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deepceres-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--splits-dir", default=None)
    return parser.parse_args()


def load_requested_subjects(splits_dir: Path | None) -> set[str] | None:
    if splits_dir is None:
        return None
    subjects: set[str] = set()
    for split in ("train", "val", "test"):
        path = splits_dir / f"{split}.txt"
        subjects.update(line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip())
    return subjects


def native_mask_name(native_structures_name: str) -> str:
    if not native_structures_name.startswith("native_structures_"):
        raise ValueError(f"Unexpected structures filename: {native_structures_name}")
    return native_structures_name.replace("native_structures_", "native_mask_", 1)


def extract_subject(candidate, output_dir: Path) -> None:
    subject_dir = output_dir / candidate.subject_id
    subject_dir.mkdir(parents=True, exist_ok=True)
    out_structures = subject_dir / "native_structures.nii.gz"
    out_mask = subject_dir / "native_mask.nii.gz"

    if candidate.source_kind == "dir":
        structures = Path(candidate.native_structures_path)
        mask = structures.with_name(native_mask_name(structures.name))
        if not mask.is_file():
            raise FileNotFoundError(mask)
        shutil.copy2(structures, out_structures)
        shutil.copy2(mask, out_mask)
        return

    with zipfile.ZipFile(candidate.source_path) as archive:
        structures_member = candidate.native_structures_path
        member = PurePosixPath(structures_member)
        mask_member = str(member.with_name(native_mask_name(member.name)))
        with archive.open(structures_member) as source, out_structures.open("wb") as target:
            shutil.copyfileobj(source, target)
        with archive.open(mask_member) as source, out_mask.open("wb") as target:
            shutil.copyfileobj(source, target)


def main() -> None:
    args = parse_args()
    deepceres_dir = Path(args.deepceres_dir)
    output_dir = Path(args.output_dir)
    splits_dir = Path(args.splits_dir) if args.splits_dir else None
    requested = load_requested_subjects(splits_dir)
    candidates = scan_deepceres_candidates(deepceres_dir)

    subject_ids = sorted(candidates)
    if requested is not None:
        missing = sorted(requested - set(candidates))
        if missing:
            raise ValueError(f"Missing DeepCERES candidates: {missing}")
        subject_ids = sorted(requested)

    for index, subject_id in enumerate(subject_ids, start=1):
        extract_subject(candidates[subject_id], output_dir)
        print(f"[{index}/{len(subject_ids)}] {subject_id}")
    print(f"Wrote compact DeepCERES native bridge: {output_dir}")


if __name__ == "__main__":
    main()

