"""Consecutive-frame annotation workflow built on the canonical editor."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from workbench.annotation_editor import annotation_editor

from common.files import atomic_write_text
from workbench import dataset_annotation as base


CONSECUTIVE_FILENAME = "consecutive_groups.json"
CONSECUTIVE_SCHEMA_VERSION = "yoyo_consecutive_groups_v1"


TEMPORAL_SAMPLING_METHOD = "evenly_spaced_non_overlapping_consecutive_groups"
TEMPORAL_MARKER = "within_group_repeated_frames_allowed"


def _is_temporal_dataset(dataset: Path) -> bool:
    if dataset.name == "1Ayoyo_temporal":
        return True
    manifest_path = dataset / "manifest.json"
    sampling_path = dataset / "sampling_manifest.json"
    if not manifest_path.is_file() or not sampling_path.is_file():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        sampling = json.loads(sampling_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return bool(
        manifest.get("schema_version") == "yoyo_consecutive_annotation_dataset_v1"
        and manifest.get("deduplication", {}).get(TEMPORAL_MARKER) is True
        and sampling.get("sampling_method") == TEMPORAL_SAMPLING_METHOD
    )


def _read_groups(dataset_path: str | Path, *, temporal: bool = False) -> tuple[Path, dict[str, Any]]:
    dataset = base._managed_dataset_path(dataset_path)
    if _is_temporal_dataset(dataset) != temporal:
        raise ValueError("dataset does not match the requested frame editor")
    path = dataset / CONSECUTIVE_FILENAME
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid consecutive metadata: {path}") from exc
    if not isinstance(document, dict):
        raise ValueError(f"consecutive metadata must be an object: {path}")
    if document.get("schema_version") != CONSECUTIVE_SCHEMA_VERSION:
        raise ValueError(f"unsupported consecutive group schema: {path}")
    if document.get("dataset_id") != dataset.name:
        raise ValueError("consecutive metadata dataset_id does not match its directory")
    groups = document.get("groups")
    if not isinstance(groups, list) or not groups:
        raise ValueError("consecutive metadata must contain at least one group")

    _, labels_root, _, = base._annotation_roots(dataset)
    labels_root = labels_root.resolve()
    seen_groups: set[str] = set()
    seen_samples: set[str] = set()
    for group in groups:
        if not isinstance(group, dict):
            raise ValueError("every consecutive group must be an object")
        group_id = str(group.get("group_id") or "")
        frames = group.get("frames")
        if not group_id or group_id in seen_groups:
            raise ValueError("consecutive group_id values must be non-empty and unique")
        if not isinstance(frames, list) or not frames:
            raise ValueError(f"consecutive group has no frames: {group_id}")
        seen_groups.add(group_id)
        indices: list[int] = []
        keys: list[str] = []
        for frame in frames:
            if not isinstance(frame, dict):
                raise ValueError(f"invalid frame entry in consecutive group: {group_id}")
            key = Path(str(frame.get("sample_key") or ""))
            if key.is_absolute() or ".." in key.parts or key.suffix.lower() != ".json":
                raise ValueError(f"invalid sample key in consecutive group: {key}")
            label_path = (labels_root / key).resolve()
            if not label_path.is_relative_to(labels_root) or not label_path.is_file():
                raise ValueError(f"consecutive group points to a missing label: {key.as_posix()}")
            normalized_key = key.as_posix()
            if normalized_key in seen_samples:
                raise ValueError(f"sample belongs to more than one consecutive group: {normalized_key}")
            seen_samples.add(normalized_key)
            keys.append(normalized_key)
            indices.append(int(frame["frame_index"]))
        if (not temporal and indices != list(range(indices[0], indices[-1] + 1))) or (
            temporal and indices != sorted(set(indices))
        ):
            raise ValueError(f"frame indices are not consecutive in group: {group_id}")
        if int(group.get("selected_start_frame")) != indices[0]:
            raise ValueError(f"selected_start_frame disagrees with group frames: {group_id}")
        if int(group.get("selected_end_frame")) != indices[-1]:
            raise ValueError(f"selected_end_frame disagrees with group frames: {group_id}")
        if str(group.get("start_sample_key") or "") != keys[0]:
            raise ValueError(f"start_sample_key disagrees with group frames: {group_id}")
    return dataset, document


def _write_groups(dataset: Path, document: dict[str, Any]) -> None:
    path = dataset / CONSECUTIVE_FILENAME
    payload = json.dumps(document, ensure_ascii=False, indent=2) + "\n"
    atomic_write_text(path, payload)


def list_consecutive_annotation_datasets() -> list[dict[str, str]]:
    """List only datasets carrying the new consecutive-frame mapping."""
    results = []
    for item in base.list_annotation_datasets(include_consecutive=True):
        path = Path(item["path"])
        if (path / CONSECUTIVE_FILENAME).is_file():
            try:
                _read_groups(path)
            except (OSError, ValueError, json.JSONDecodeError):
                continue
            results.append(item)
    return results


def _group_summary(group: dict[str, Any]) -> dict[str, Any]:
    frames = group["frames"]
    return {
        "group_id": str(group["group_id"]),
        "name": str(group.get("source_group") or group["group_id"]),
        "source_video": str(group.get("source_video") or ""),
        "original_start_frame": int(group.get("original_start_frame", frames[0]["frame_index"])),
        "original_end_frame": int(group.get("original_end_frame", frames[-1]["frame_index"])),
        "selected_start_frame": int(group["selected_start_frame"]),
        "selected_end_frame": int(group["selected_end_frame"]),
        "frame_count": len(frames),
        "start_sample_key": str(group["start_sample_key"]),
        "propagated": bool(group.get("propagated_from_start_at_utc")),
    }


def open_consecutive_annotation_dataset(dataset_path: str) -> dict[str, Any]:
    dataset, metadata = _read_groups(dataset_path)
    return _open_consecutive_annotation_dataset(dataset, metadata)


def _open_consecutive_annotation_dataset(dataset: Path, metadata: dict[str, Any]) -> dict[str, Any]:
    opened = base.open_annotation_dataset(str(dataset))
    summaries = {sample["key"]: sample for sample in opened["samples"]}
    ordered_samples: list[dict[str, Any]] = []
    groups: list[dict[str, Any]] = []
    for group in metadata["groups"]:
        groups.append(_group_summary(group))
        for position, frame in enumerate(group["frames"]):
            key = str(frame["sample_key"])
            if key not in summaries:
                raise ValueError(f"consecutive sample could not be opened: {key}")
            ordered_samples.append({
                **summaries[key],
                "group_id": str(group["group_id"]),
                "group_position": position,
                "is_start_frame": position == 0,
            })
    return {
        **opened,
        "sample_count": len(ordered_samples),
        "reviewed_count": sum(1 for sample in ordered_samples if sample["reviewed"]),
        "samples": ordered_samples,
        "groups": groups,
        "metadata_path": str(dataset / CONSECUTIVE_FILENAME),
    }


def select_consecutive_group_range(
    dataset_path: str,
    group_id: str,
    start_frame: int,
    end_frame: int,
) -> dict[str, Any]:
    """Trim one group mapping to an inclusive range without deleting source files."""
    dataset, document = _read_groups(dataset_path)
    group = next(
        (item for item in document["groups"] if str(item["group_id"]) == str(group_id)),
        None,
    )
    if group is None:
        raise ValueError("consecutive group was not found")
    start_frame, end_frame = int(start_frame), int(end_frame)
    if start_frame > end_frame:
        raise ValueError("start frame must not be after end frame")
    selected = [
        frame for frame in group["frames"]
        if start_frame <= int(frame["frame_index"]) <= end_frame
    ]
    if not selected or int(selected[0]["frame_index"]) != start_frame:
        raise ValueError("start frame is not available in this group")
    if int(selected[-1]["frame_index"]) != end_frame:
        raise ValueError("end frame is not available in this group")
    group["frames"] = selected
    group["selected_start_frame"] = start_frame
    group["selected_end_frame"] = end_frame
    group["start_sample_key"] = str(selected[0]["sample_key"])
    group["propagated_from_start_at_utc"] = None
    group["range_selected_at_utc"] = base._utc_now()
    document["updated_at_utc"] = base._utc_now()
    with base._STORAGE_LOCK:
        _write_groups(dataset, document)
    return open_consecutive_annotation_dataset(str(dataset))


def _copyable_edit(annotation: dict[str, Any], reviewer: str) -> dict[str, Any]:
    return {
        "active_yoyo": annotation.get("active_yoyo"),
        "backup_yoyos": annotation.get("backup_yoyos") or [],
        "string_visibility": annotation.get("string_visibility"),
        "string_polylines_pixel": annotation.get("string_polylines_pixel") or [],
        "string_review_status": annotation.get("string_review_status"),
        "reviewer": reviewer,
    }


def save_consecutive_annotation_sample(
    dataset_path: str,
    sample_key: str,
    edit_json: str | dict[str, Any],
    propagate_remaining: bool = False,
) -> dict[str, Any]:
    """Save one frame and optionally overwrite every later frame in its group."""
    dataset, metadata = _read_groups(dataset_path)
    return _save_group_frame(dataset, metadata, sample_key, edit_json, propagate_remaining)


def _save_group_frame(dataset: Path, metadata: dict, sample_key: str, edit_json: str | dict,
                      propagate_remaining: bool) -> dict[str, Any]:
    edit = json.loads(edit_json) if isinstance(edit_json, str) else edit_json
    if not isinstance(edit, dict):
        raise ValueError("annotation edit must be an object")
    group = next(
        (
            item for item in metadata["groups"]
            if any(str(frame["sample_key"]) == sample_key for frame in item["frames"])
        ),
        None,
    )
    if group is None:
        raise ValueError("sample is outside the active consecutive group mapping")

    result = base.save_annotation_sample(str(dataset), sample_key, edit)
    propagated: list[str] = []
    if propagate_remaining:
        reviewer = str(edit.get("reviewer") or "workbench-reviewer")
        copied_edit = _copyable_edit(result["annotation"], reviewer)
        source_position = next(
            index for index, frame in enumerate(group["frames"])
            if str(frame["sample_key"]) == sample_key
        )
        for frame in group["frames"][source_position + 1:]:
            target_key = str(frame["sample_key"])
            base.save_annotation_sample(str(dataset), target_key, copied_edit)
            propagated.append(target_key)
        group["propagated_from_start_at_utc"] = base._utc_now()
        group["propagated_from_sample_key"] = sample_key
        group["propagated_sample_count"] = len(propagated)
        group.setdefault("propagation_history", []).append({
            "created_at_utc": group["propagated_from_start_at_utc"],
            "source_sample_key": sample_key,
            "propagated_sample_count": len(propagated),
        })
        metadata["updated_at_utc"] = base._utc_now()
        with base._STORAGE_LOCK:
            _write_groups(dataset, metadata)
    return {
        **result,
        "propagated_count": len(propagated),
        "propagated_sample_keys": propagated,
    }


def ui_list_consecutive_annotation_datasets(_payload: object = None) -> list[dict[str, str]]:
    return list_consecutive_annotation_datasets()


def ui_open_consecutive_annotation_dataset(payload: dict[str, Any]) -> dict[str, Any]:
    return open_consecutive_annotation_dataset(str((payload or {}).get("dataset_path") or ""))


def ui_load_consecutive_annotation_sample(payload: dict[str, Any]) -> dict[str, Any]:
    return base.load_annotation_sample(
        str((payload or {}).get("dataset_path") or ""),
        str((payload or {}).get("sample_key") or ""),
    )


def ui_save_consecutive_annotation_sample(payload: dict[str, Any]) -> dict[str, Any]:
    return save_consecutive_annotation_sample(
        str((payload or {}).get("dataset_path") or ""),
        str((payload or {}).get("sample_key") or ""),
        (payload or {}).get("edit") or {},
        bool((payload or {}).get("propagate_remaining", False)),
    )


def ui_set_consecutive_annotation_sample_reviewed(payload: dict[str, Any]) -> dict[str, Any]:
    return base.set_annotation_sample_reviewed(
        str((payload or {}).get("dataset_path") or ""),
        str((payload or {}).get("sample_key") or ""),
        str((payload or {}).get("reviewer") or ""),
        bool((payload or {}).get("confirmed", True)),
    )


def ui_select_consecutive_group_range(payload: dict[str, Any]) -> dict[str, Any]:
    return select_consecutive_group_range(
        str((payload or {}).get("dataset_path") or ""),
        str((payload or {}).get("group_id") or ""),
        int((payload or {}).get("start_frame")),
        int((payload or {}).get("end_frame")),
    )


def consecutive_annotation_component_kwargs() -> dict[str, Any]:
    return annotation_editor(
        "consecutive",
        list_datasets=ui_list_consecutive_annotation_datasets,
        open_dataset=ui_open_consecutive_annotation_dataset,
        load=ui_load_consecutive_annotation_sample,
        save=ui_save_consecutive_annotation_sample,
        review=ui_set_consecutive_annotation_sample_reviewed,
        group_action=ui_select_consecutive_group_range,
    )
