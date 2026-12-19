"""Build a yoyo orientation view."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image

from common.annotations import active_known, valid_bbox, yoyo_known
from common.files import link_or_copy, sha256_file
from common.orientation import (
    PRESENTATION_ORIENTATION_CLASS_ORDER,
    PRESENTATION_TO_TRICK,
    crop_box,
)
from config import BASE_DIR


PRESENTATION_ORIENTATIONS = PRESENTATION_ORIENTATION_CLASS_ORDER


def _training_class(presentation_orientation: str, class_order: tuple[str, ...]) -> str:
    if class_order == PRESENTATION_ORIENTATIONS:
        return presentation_orientation
    return PRESENTATION_TO_TRICK[presentation_orientation]


def _build_orientation_view(
    dataset_dir: Path,
    clear: bool = False,
    include_backup_yoyos_train: bool = False,
    output_name: str = "orientation_roi_four",
    class_order: tuple[str, ...] = PRESENTATION_ORIENTATIONS,
) -> dict[str, Any]:
    coarse_classes = class_order != PRESENTATION_ORIENTATIONS
    dataset_dir = dataset_dir.resolve()
    parent_path = dataset_dir / "manifest.json"
    parent = json.loads(parent_path.read_text(encoding="utf-8"))
    if Path(output_name).name != output_name or output_name in {"", "..", "canonical", "detection", "string_segmentation"}:
        raise ValueError("ROI view needs a dedicated directory within the dataset")
    output = dataset_dir / output_name
    if output.exists():
        if not clear:
            raise FileExistsError(f"Orientation ROI view already exists: {output}")
        shutil.rmtree(output)
    output.mkdir(parents=True)
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    yoyo_visibility_counts: Counter[str] = Counter()
    train_paths: dict[str, list[Path]] = defaultdict(list)
    records: list[dict[str, Any]] = []
    for record in parent["records"]:
        split = record["split"]
        source = Path(record["canonical_image"])
        annotation = json.loads(Path(record["canonical_label"]).read_text(encoding="utf-8"))
        targets = []
        if not record["yoyo_ignored"] and active_known(annotation):
            targets.append((None, annotation["active_yoyo"]))
        if include_backup_yoyos_train and split == "train":
            targets.extend((i, backup) for i, backup in enumerate(annotation["backup_yoyos"])
                           if yoyo_known(backup) and backup["visibility"] in {"visible", "partial"})
        if not targets:
            continue
        with Image.open(source) as original:
            image = original.convert("RGB")
            for index, yoyo in targets:
                presentation = yoyo["presentation_orientation"]
                if PRESENTATION_TO_TRICK.get(presentation) != yoyo["trick_orientation"]:
                    raise ValueError(f"Orientation pair disagrees in {record['canonical_label']}")
                training_class = _training_class(presentation, class_order)
                suffix = "" if index is None else f"__backup_{index + 1:02d}"
                target = output / split / training_class / f"{record['source_group']}__{source.stem}{suffix}.jpg"
                target.parent.mkdir(parents=True, exist_ok=True)
                box = crop_box(image.width, image.height, valid_bbox(yoyo["bbox_pixel"]))
                image.crop(box).save(target, format="JPEG", quality=94, optimize=True)
                counts[split][training_class] += 1
                counts[split]["total"] += 1
                if index is None:
                    yoyo_visibility_counts[yoyo["visibility"]] += 1
                if split == "train":
                    train_paths[training_class].append(target)
                records.append({
                    "source_group": record["source_group"], "split": split,
                    "yoyo_role": "active" if index is None else "backup",
                    **({"backup_index": index} if index is not None else {}),
                    "training_class": training_class,
                    "trick_orientation": yoyo["trick_orientation"],
                    "presentation_orientation": presentation,
                    "source_image_sha256": record["image_sha256"],
                    "crop_box_pixel": list(box),
                    "image": str(target), "image_sha256": sha256_file(target),
                })
    target_per_class = max(len(paths) for paths in train_paths.values())
    repeated = 0
    for orientation, paths in sorted(train_paths.items()):
        for index in range(target_per_class - len(paths)):
            source = paths[index % len(paths)]
            target = source.with_name(f"{source.stem}__repeat_{index + 1:03d}{source.suffix}")
            link_or_copy(source, target)
            repeated += 1
    identity = {
        "schema": "yoyo_orientation_roi_view_v2",
        "parent_dataset_id": parent["dataset_id"],
        "parent_manifest_sha256": sha256_file(parent_path),
        "crop_policy": "yoyo_bbox_square_3p0_min_12pct; no_yoyo_center_square_28pct",
        "include_backup_yoyos_train": bool(include_backup_yoyos_train),
        "coarse_classes": bool(coarse_classes),
    }
    view_id = f"orientation_roi_{hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:12]}"
    manifest = {
        "schema_version": "yoyo_orientation_roi_view_v2",
        "task": "orientation",
        "view_id": view_id,
        "dataset_id": parent["dataset_id"],
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "data": str(output),
        "parent_manifest": str(parent_path),
        "parent_manifest_sha256": sha256_file(parent_path),
        "source_policy": parent["source_policy"],
        "source_groups": parent["split_policy"]["source_groups"],
        "counts": {split: dict(values) for split, values in counts.items()},
        "classes": list(class_order),
        "label_field": "active_yoyo.presentation_orientation",
        "coarse_mapping": dict(PRESENTATION_TO_TRICK),
        "crop_policy": identity["crop_policy"],
        "include_backup_yoyos_train": bool(include_backup_yoyos_train),
        "coarse_classes": bool(coarse_classes),
        "input_dependencies": {
            "active_yoyo_bbox_pixel": True,
            "string_geometry": False,
            "no_yoyo_policy": "deterministic_center_crop",
        },
        "yoyo_visibility_counts": dict(yoyo_visibility_counts),
        "train_balance": {
            "original_counts": {name: len(paths) for name, paths in sorted(train_paths.items())},
            "target_per_class": target_per_class,
            "repeated_image_count": repeated,
            "val_and_test_unchanged": True,
        },
        "records": records,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main() -> int:
    from training_v3 import orientation_three, orientation_four

    parser = argparse.ArgumentParser(description="Build the trick-region orientation classification view.")
    parser.add_argument("--dataset-dir", default=str(BASE_DIR / "datasets" / "1Ayoyo_training"))
    parser.add_argument("--clear", action="store_true")
    parser.add_argument("--include-backup-yoyos-train", action="store_true")
    parser.add_argument("--classes", type=int, choices=(3, 4), default=4)
    args = parser.parse_args()
    variant = orientation_three if args.classes == 3 else orientation_four
    manifest = variant.build_orientation_view(
        Path(args.dataset_dir),
        args.clear,
        args.include_backup_yoyos_train,
    )
    print(json.dumps({"view_id": manifest["view_id"], "counts": manifest["counts"], "train_balance": manifest["train_balance"], "data": manifest["data"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
