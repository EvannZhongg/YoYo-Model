"""Interactive editor for canonical yoyo and string annotations."""

from __future__ import annotations

import hashlib
import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from workbench.annotation_editor import annotation_editor

import gradio as gr

from common.files import atomic_write_text, file_revision
from common.annotations import (
    ANNOTATION_SCHEMA_VERSION, VALID_YOYO_VISIBILITY, VALID_YOYO_NOT_VISIBLE_REASONS,
    image_for_label, set_string_geometry,
)
from common.orientation import PRESENTATION_TO_TRICK, TRICK_ORIENTATION_CLASSES
from config import BASE_DIR


DATASETS_DIR = BASE_DIR / "datasets"
VALID_STRING_VISIBILITY = {"visible", "partial", "not_visible", "uncertain"}
VALID_REVIEW_STATUS = {"approved", "reviewed", "unresolved", "needs_review"}
REVIEW_SCHEMA_VERSION = "yoyo_dataset_review_v3"
REVIEW_MAP_FILENAME = "dataset_review_status.json"
REVIEW_MAP_PATH = BASE_DIR / "workbench_state" / REVIEW_MAP_FILENAME
_STORAGE_LOCK = threading.Lock()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _managed_dataset_path(value: str | Path) -> Path:
    raw = Path(str(value or "").strip())
    if not str(raw):
        raise ValueError("dataset path is required")
    path = (raw if raw.is_absolute() else BASE_DIR / raw).resolve()
    root = DATASETS_DIR.resolve()
    if path != root and not path.is_relative_to(root):
        raise ValueError("dataset path must be inside the repository datasets directory")
    if not path.is_dir():
        raise FileNotFoundError(f"dataset directory not found: {path}")
    return path


def _annotation_roots(dataset_path: Path) -> tuple[Path, Path, Path]:
    candidates = (dataset_path / "canonical", dataset_path)
    for root in candidates:
        labels = root / "labels"
        images = root / "images"
        if labels.is_dir() and images.is_dir():
            return root, labels, images
    raise ValueError("dataset must contain canonical/labels + canonical/images or labels + images")


def _read_document(path: Path) -> dict[str, Any]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid annotation JSON: {path}") from exc
    if not isinstance(document, dict):
        raise ValueError(f"annotation must be a JSON object: {path}")
    if document.get("schema_version") != ANNOTATION_SCHEMA_VERSION:
        raise ValueError(f"unsupported annotation schema: {document.get('schema_version')!r}")
    return document


def _review_dataset_key(dataset_path: Path) -> str:
    return dataset_path.resolve().relative_to(DATASETS_DIR.resolve()).as_posix()


def _read_review_map() -> dict[str, Any]:
    path = REVIEW_MAP_PATH
    if not path.is_file():
        return {"schema_version": REVIEW_SCHEMA_VERSION, "datasets": {}}
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid review status JSON: {path}") from exc
    if not isinstance(document, dict) or document.get("schema_version") != REVIEW_SCHEMA_VERSION:
        raise ValueError(f"unsupported review status schema: {path}")
    if not isinstance(document.get("datasets"), dict):
        raise ValueError(f"review status datasets must be an object: {path}")
    return document


def _dataset_reviews(document: dict[str, Any], dataset_path: Path) -> dict[str, Any]:
    dataset = document["datasets"].get(_review_dataset_key(dataset_path))
    if dataset is None:
        return {}
    if not isinstance(dataset, dict) or not isinstance(dataset.get("samples"), dict):
        raise ValueError(f"review status dataset entry is invalid: {REVIEW_MAP_PATH}")
    return dataset["samples"]


def _review_summary(label_path: Path, review: object) -> dict[str, Any]:
    valid = (
        isinstance(review, dict)
        and bool(review.get("confirmed"))
        and "label_size_bytes" in review
        and "label_mtime_ns" in review
    )
    if valid:
        try:
            size, mtime_ns = file_revision(label_path)
            valid = (
                int(review.get("label_size_bytes")) == size
                and int(review.get("label_mtime_ns")) == mtime_ns
            )
        except (OSError, TypeError, ValueError):
            valid = False
    return {
        "reviewed": valid,
        "reviewed_at_utc": str(review.get("confirmed_at_utc") or "") if valid else "",
        "reviewer": str(review.get("reviewer") or "") if valid else "",
    }


def _sample_summary(
    index: int,
    label_path: Path,
    labels_root: Path,
    images_root: Path,
    review: object = None,
) -> dict[str, Any]:
    document = _read_document(label_path)
    image_path = image_for_label(label_path, labels_root, images_root)
    relative = label_path.relative_to(labels_root).as_posix()
    active = document["active_yoyo"]
    bbox = active.get("bbox_pixel")
    backups = document["backup_yoyos"]
    polylines = document["string_polylines_pixel"]
    return {
        "index": index,
        "key": relative,
        "name": image_path.name,
        "image_path": str(image_path),
        "group": str(document.get("source_group") or label_path.parent.name),
        "frame_index": document.get("frame_index"),
        "yoyo_visibility": str(active.get("visibility") or ("visible" if bbox else "uncertain")),
        "yoyo_not_visible_reason": str(active.get("not_visible_reason") or ""),
        "presentation_orientation": active["presentation_orientation"],
        "has_yoyo": isinstance(bbox, list) and len(bbox) == 4,
        "backup_yoyo_count": len(backups) if isinstance(backups, list) else 0,
        "yoyo_needs_review": str(active.get("visibility") or "uncertain") == "uncertain",
        "string_visibility": str(document.get("string_visibility") or "uncertain"),
        "string_count": len(polylines) if isinstance(polylines, list) else 0,
        "review_status": str(document.get("string_review_status") or "unresolved"),
        **_review_summary(label_path, review),
    }


def list_annotation_datasets(*, include_consecutive: bool = False) -> list[dict[str, str]]:
    """List editable dataset roots, optionally including mapped frame sequences."""
    if not DATASETS_DIR.is_dir():
        return []
    results: list[dict[str, str]] = []
    seen: set[Path] = set()
    # Dataset roots are the direct children of DATASETS_DIR.  Keep the label
    # scan recursive within each root, but do not discover arbitrary nested
    # paths such as datasets/experiments/<run> as separate datasets.
    for candidate in sorted(DATASETS_DIR.iterdir()):
        if not candidate.is_dir():
            continue
        try:
            _, labels, _ = _annotation_roots(candidate)
        except ValueError:
            continue
        # Consecutive-frame datasets are owned by the consecutive annotation
        # page, which validates and consumes their explicit group mapping.
        dataset_root = candidate
        if not include_consecutive and (dataset_root / "consecutive_groups.json").is_file():
            continue
        first_label = next(labels.rglob("*.json"), None)
        if first_label is None:
            continue
        try:
            _read_document(first_label)
        except (OSError, ValueError):
            continue
        root = dataset_root
        root = root.resolve()
        if root in seen:
            continue
        seen.add(root)
        results.append({"name": root.name, "path": str(root)})
    return results


def open_annotation_dataset(dataset_path: str) -> dict[str, Any]:
    """Open a managed dataset and return the complete, lightweight sample index."""
    path = _managed_dataset_path(dataset_path)
    annotation_root, labels_root, images_root = _annotation_roots(path)
    label_paths = sorted(labels_root.rglob("*.json"))
    if not label_paths:
        raise ValueError(f"no JSON labels found in {labels_root}")
    samples: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    review_map = _read_review_map()
    reviews = _dataset_reviews(review_map, path)
    for index, label_path in enumerate(label_paths):
        try:
            key = label_path.relative_to(labels_root).as_posix()
            samples.append(_sample_summary(index, label_path, labels_root, images_root, reviews.get(key)))
        except (OSError, ValueError) as exc:
            errors.append({"label": str(label_path), "error": str(exc)})
    if not samples:
        raise ValueError("no editable image/label pairs were found")
    return {
        "dataset_path": str(path),
        "annotation_root": str(annotation_root),
        "sample_count": len(samples),
        "reviewed_count": sum(1 for sample in samples if sample["reviewed"]),
        "error_count": len(errors),
        "samples": samples,
        "errors": errors[:20],
    }


def _managed_label(dataset_path: str, sample_key: str) -> tuple[Path, Path, Path, Path]:
    path = _managed_dataset_path(dataset_path)
    annotation_root, labels_root, images_root = _annotation_roots(path)
    key = Path(str(sample_key or ""))
    if key.is_absolute() or ".." in key.parts or key.suffix.lower() != ".json":
        raise ValueError("invalid sample key")
    label_path = (labels_root / key).resolve()
    if not label_path.is_relative_to(labels_root.resolve()) or not label_path.is_file():
        raise FileNotFoundError("annotation sample does not exist")
    return annotation_root, labels_root, images_root, label_path


def load_annotation_sample(dataset_path: str, sample_key: str) -> dict[str, Any]:
    """Load one full label document and its managed image URL source."""
    _, labels_root, images_root, label_path = _managed_label(dataset_path, sample_key)
    path = _managed_dataset_path(dataset_path)
    document = _read_document(label_path)
    image_path = image_for_label(label_path, labels_root, images_root)
    gr.set_static_paths(paths=[images_root])
    return {
        "key": label_path.relative_to(labels_root).as_posix(),
        "label_path": str(label_path),
        "image_path": str(image_path),
        "annotation": document,
        **_review_summary(
            label_path,
            _dataset_reviews(_read_review_map(), path).get(label_path.relative_to(labels_root).as_posix()),
        ),
    }


def set_annotation_sample_reviewed(
    dataset_path: str,
    sample_key: str,
    reviewer: str,
    confirmed: bool = True,
) -> dict[str, Any]:
    """Persist manual verification separately from canonical annotation JSON."""
    path = _managed_dataset_path(dataset_path)
    _, labels_root, _, label_path = _managed_label(dataset_path, sample_key)
    key = label_path.relative_to(labels_root).as_posix()
    reviewer_name = str(reviewer or "workbench-reviewer").strip() or "workbench-reviewer"
    with _STORAGE_LOCK:
        document = _read_review_map()
        dataset_key = _review_dataset_key(path)
        dataset = document["datasets"].get(dataset_key)
        if confirmed:
            if dataset is None:
                dataset = {"samples": {}}
                document["datasets"][dataset_key] = dataset
            elif not isinstance(dataset, dict) or not isinstance(dataset.get("samples"), dict):
                raise ValueError(f"review status dataset entry is invalid: {REVIEW_MAP_PATH}")
            label_size_bytes, label_mtime_ns = file_revision(label_path)
            dataset["samples"][key] = {
                "confirmed": True,
                "confirmed_at_utc": _utc_now(),
                "reviewer": reviewer_name,
                "label_size_bytes": label_size_bytes,
                "label_mtime_ns": label_mtime_ns,
            }
        elif dataset is not None:
            if not isinstance(dataset, dict) or not isinstance(dataset.get("samples"), dict):
                raise ValueError(f"review status dataset entry is invalid: {REVIEW_MAP_PATH}")
            dataset["samples"].pop(key, None)
            if not dataset["samples"]:
                document["datasets"].pop(dataset_key)
        document["updated_at_utc"] = _utc_now()
        payload = json.dumps(document, ensure_ascii=False, indent=2) + "\n"
        atomic_write_text(REVIEW_MAP_PATH, payload)
    return {"key": key, **_review_summary(label_path, _dataset_reviews(document, path).get(key))}


def set_all_annotation_samples_reviewed(
    dataset_path: str,
    reviewer: str = "workbench-reviewer",
) -> dict[str, Any]:
    """Bind manual verification to every current label using one atomic map write."""
    path = _managed_dataset_path(dataset_path)
    _, labels_root, _ = _annotation_roots(path)
    label_paths = sorted(labels_root.rglob("*.json"))
    if not label_paths:
        raise ValueError(f"no JSON labels found in {labels_root}")
    reviewer_name = str(reviewer or "workbench-reviewer").strip() or "workbench-reviewer"
    confirmed_at = _utc_now()
    with _STORAGE_LOCK:
        document = _read_review_map()
        dataset_key = _review_dataset_key(path)
        dataset = document["datasets"].get(dataset_key)
        if dataset is None:
            dataset = {"samples": {}}
            document["datasets"][dataset_key] = dataset
        elif not isinstance(dataset, dict) or not isinstance(dataset.get("samples"), dict):
            raise ValueError(f"review status dataset entry is invalid: {REVIEW_MAP_PATH}")
        samples = dataset["samples"]
        current_keys = {label_path.relative_to(labels_root).as_posix() for label_path in label_paths}
        removed_orphan_count = sum(key not in current_keys for key in samples)
        for key in list(samples):
            if key not in current_keys:
                samples.pop(key)
        updated_count = 0
        for label_path in label_paths:
            key = label_path.relative_to(labels_root).as_posix()
            label_size_bytes, label_mtime_ns = file_revision(label_path)
            existing = samples.get(key)
            if (
                isinstance(existing, dict)
                and existing.get("confirmed") is True
                and existing.get("label_size_bytes") == label_size_bytes
                and existing.get("label_mtime_ns") == label_mtime_ns
                and existing.get("reviewer") == reviewer_name
            ):
                continue
            samples[key] = {
                "confirmed": True,
                "confirmed_at_utc": confirmed_at,
                "reviewer": reviewer_name,
                "label_size_bytes": label_size_bytes,
                "label_mtime_ns": label_mtime_ns,
            }
            updated_count += 1
        if updated_count or removed_orphan_count:
            document["updated_at_utc"] = confirmed_at
            payload = json.dumps(document, ensure_ascii=False, indent=2) + "\n"
            atomic_write_text(REVIEW_MAP_PATH, payload)
    return {
        "dataset": dataset_key,
        "label_count": len(label_paths),
        "reviewed_count": len(samples),
        "updated_count": updated_count,
        "removed_orphan_count": removed_orphan_count,
        "reviewer": reviewer_name,
    }


def _point(value: Any, width: int, height: int) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError("every string point must contain x and y")
    x, y = float(value[0]), float(value[1])
    if not 0 <= x <= width or not 0 <= y <= height:
        raise ValueError("string point is outside the image")
    return [round(x, 3), round(y, 3)]


def _bbox(value: Any, width: int, height: int) -> list[float] | None:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError("yoyo bbox must contain x1, y1, x2, y2")
    x1, y1, x2, y2 = (float(item) for item in value)
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError("yoyo bbox is invalid or outside the image")
    return [round(x1, 3), round(y1, 3), round(x2, 3), round(y2, 3)]


def _normalize_yoyo_record(
    value: Any,
    width: int,
    height: int,
) -> dict[str, Any]:
    """Validate one active/backup yoyo record using one shared shape."""
    if not isinstance(value, dict):
        raise ValueError("yoyo record must be an object")
    required = {"visibility", "trick_orientation", "presentation_orientation", "bbox_pixel"}
    if not required.issubset(value):
        raise ValueError(f"missing yoyo fields: {sorted(required.difference(value))}")
    visibility = value["visibility"]
    reason = str(value.get("not_visible_reason") or "")
    orientation = value["trick_orientation"]
    if visibility not in VALID_YOYO_VISIBILITY:
        raise ValueError("invalid yoyo visibility")
    if visibility == "not_visible":
        if reason not in VALID_YOYO_NOT_VISIBLE_REASONS:
            raise ValueError("not-visible yoyo requires a valid reason")
    elif reason:
        raise ValueError("yoyo not-visible reason requires not_visible visibility")
    if orientation not in TRICK_ORIENTATION_CLASSES:
        raise ValueError("invalid trick orientation")
    presentation = value["presentation_orientation"]
    if presentation not in PRESENTATION_TO_TRICK:
        raise ValueError("invalid presentation orientation")
    if PRESENTATION_TO_TRICK[presentation] != orientation:
        raise ValueError("presentation orientation does not match trick orientation")
    bbox = _bbox(value.get("bbox_pixel"), width, height)
    if visibility == "not_visible":
        bbox = None
    elif visibility in {"visible", "partial"} and bbox is None:
        raise ValueError("visible or partial yoyo requires a bounding box")
    return {
        "visibility": visibility,
        "not_visible_reason": reason or None,
        "trick_orientation": orientation,
        "presentation_orientation": str(presentation),
        "bbox_pixel": bbox,
        "bbox_review_status": "needs_review" if visibility == "uncertain" else str(value.get("bbox_review_status") or "reviewed"),
    }


def _content_digest(document: dict[str, Any]) -> str:
    payload = json.dumps(document, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def save_annotation_sample(
    dataset_path: str,
    sample_key: str,
    edit_json: str | dict[str, Any],
) -> dict[str, Any]:
    """Validate and atomically write geometry and label corrections for one sample."""
    dataset_root = _managed_dataset_path(dataset_path)
    _, labels_root, images_root, label_path = _managed_label(dataset_path, sample_key)
    edit = json.loads(edit_json) if isinstance(edit_json, str) else edit_json
    if not isinstance(edit, dict):
        raise ValueError("annotation edit must be an object")
    document = _read_document(label_path)
    required = {"active_yoyo", "backup_yoyos", "string_visibility", "string_review_status", "string_polylines_pixel"}
    if not required.issubset(edit):
        raise ValueError(f"missing annotation fields: {sorted(required.difference(edit))}")
    width, height = document["image_size"]
    if width <= 0 or height <= 0:
        raise ValueError("invalid image_size in annotation")
    active_edit = edit["active_yoyo"]
    backup_edit = edit["backup_yoyos"]
    if not isinstance(backup_edit, list):
        raise ValueError("backup_yoyos must be a list")
    active_yoyo = _normalize_yoyo_record(active_edit, width, height)
    backup_yoyos = [_normalize_yoyo_record(item, width, height) for item in backup_edit]
    string_visibility = edit["string_visibility"]
    review_status = edit["string_review_status"]
    if string_visibility not in VALID_STRING_VISIBILITY:
        raise ValueError("invalid string visibility")
    if review_status not in VALID_REVIEW_STATUS:
        raise ValueError("invalid string review status")

    raw_polylines = edit["string_polylines_pixel"]
    if not isinstance(raw_polylines, list):
        raise ValueError("string polylines must be a list")
    polylines = [[_point(point, width, height) for point in line] for line in raw_polylines]
    if any(len(line) < 2 for line in polylines):
        raise ValueError("every polyline needs at least two points")
    if string_visibility == "not_visible":
        polylines = []
    elif string_visibility in {"visible", "partial"} and not polylines:
        raise ValueError("visible or partial string requires at least one polyline")

    before_digest = _content_digest(document)
    document["active_yoyo"] = active_yoyo
    document["backup_yoyos"] = backup_yoyos
    document["string_visibility"] = string_visibility
    if (polylines != document["string_polylines_pixel"] or string_visibility == "not_visible"
            or document["string_review_status"] == "needs_review"):
        set_string_geometry(document, polylines)
    document["string_review_status"] = review_status
    document["updated_at_utc"] = _utc_now()
    if "quality" in document:
        document["quality"]["reviews"] = []

    edit_event = {
        "created_at_utc": document["updated_at_utc"],
        "actor": str(edit.get("reviewer") or "workbench-reviewer").strip() or "workbench-reviewer",
        "before_sha256": before_digest,
        "fields": [
            "active_yoyo", "backup_yoyos", "string_visibility", "string_polylines_pixel", "string_review_status",
        ],
    }
    document.setdefault("workbench_edits", []).append(edit_event)
    payload = json.dumps(document, ensure_ascii=False, indent=2) + "\n"
    with _STORAGE_LOCK:
        atomic_write_text(label_path, payload)
    if REVIEW_MAP_PATH.is_file():
        set_annotation_sample_reviewed(str(dataset_root), sample_key, "", confirmed=False)
    return {
        "saved": True,
        "path": str(label_path),
        "key": label_path.relative_to(labels_root).as_posix(),
        "annotation": document,
        "summary": _sample_summary(0, label_path, labels_root, images_root),
    }


def ui_list_annotation_datasets(_payload: object = None) -> list[dict[str, str]]:
    """Single-payload adapter for Gradio HTML server functions."""
    return list_annotation_datasets()


def ui_open_annotation_dataset(payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("dataset request must be an object")
    return open_annotation_dataset(str(payload.get("dataset_path") or ""))


def ui_load_annotation_sample(payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("sample request must be an object")
    return load_annotation_sample(
        str(payload.get("dataset_path") or ""),
        str(payload.get("sample_key") or ""),
    )


def ui_save_annotation_sample(payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("save request must be an object")
    return save_annotation_sample(
        str(payload.get("dataset_path") or ""),
        str(payload.get("sample_key") or ""),
        payload.get("edit") or {},
    )


def ui_set_annotation_sample_reviewed(payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("review request must be an object")
    return set_annotation_sample_reviewed(
        str(payload.get("dataset_path") or ""),
        str(payload.get("sample_key") or ""),
        str(payload.get("reviewer") or ""),
        bool(payload.get("confirmed", True)),
    )


def dataset_annotation_component_kwargs() -> dict[str, Any]:
    return annotation_editor(
        "dataset",
        list_datasets=ui_list_annotation_datasets,
        open_dataset=ui_open_annotation_dataset,
        load=ui_load_annotation_sample,
        save=ui_save_annotation_sample,
        review=ui_set_annotation_sample_reviewed,
    )
