"""Temporal-group annotation workflow for skill-generated datasets.

This module deliberately reuses the canonical and consecutive annotation
components, but exposes only datasets produced by the temporal extraction
skill (or the future aggregate ``1Ayoyo_temporal`` dataset).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from workbench.annotation_editor import annotation_editor

from common.files import atomic_write_text
from workbench import consecutive_annotation as consecutive
from workbench import dataset_annotation as base


TEMPORAL_REVIEW_FILENAME = "temporal_review.json"
TEMPORAL_REVIEW_SCHEMA = "yoyo_temporal_review_v1"
MIN_SELECTED_FRAMES = 3


def _read_temporal_metadata(dataset_path: str | Path) -> tuple[Path, dict[str, Any]]:
    return consecutive._read_groups(dataset_path, temporal=True)


def _review_path(dataset: Path) -> Path:
    return dataset / TEMPORAL_REVIEW_FILENAME


def _read_temporal_review(dataset: Path, metadata: dict[str, Any]) -> dict[str, Any]:
    path = _review_path(dataset)
    if not path.is_file():
        document = {
            "schema_version": TEMPORAL_REVIEW_SCHEMA,
            "dataset_id": dataset.name,
            "created_at_utc": base._utc_now(),
            "updated_at_utc": base._utc_now(),
            "minimum_selected_frames": MIN_SELECTED_FRAMES,
            "groups": {},
        }
    else:
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"invalid temporal review metadata: {path}") from exc
    if not isinstance(document, dict) or document.get("schema_version") != TEMPORAL_REVIEW_SCHEMA:
        raise ValueError(f"unsupported temporal review schema: {path}")
    if document.get("dataset_id") != dataset.name or not isinstance(document.get("groups"), dict):
        raise ValueError(f"temporal review metadata does not match dataset: {path}")
    group_ids = {str(group["group_id"]) for group in metadata["groups"]}
    for group_id, review in document["groups"].items():
        if group_id not in group_ids or not isinstance(review, dict):
            raise ValueError(f"temporal review references an unknown group: {group_id}")
    for group in metadata["groups"]:
        group_id = str(group["group_id"])
        frames = group["frames"]
        keys = [str(frame["sample_key"]) for frame in frames]
        entry = document["groups"].setdefault(group_id, {
            "status": "unresolved",
            "selected_sample_keys": keys,
            "selected_frame_indices": [int(frame["frame_index"]) for frame in frames],
            "reviewer": None,
            "confirmed_at_utc": None,
        })
        selected = entry.get("selected_sample_keys")
        if not isinstance(selected, list) or len(selected) != len(set(selected)) or not set(selected).issubset(keys):
            raise ValueError(f"temporal review selection is invalid: {group_id}")
        if entry.get("status") not in {"unresolved", "confirmed"}:
            raise ValueError(f"temporal review status is invalid: {group_id}")
        expected_indices = [
            int(frame["frame_index"]) for frame in frames
            if str(frame["sample_key"]) in {str(value) for value in selected}
        ]
        if entry.get("selected_frame_indices") != expected_indices:
            raise ValueError(f"temporal review frame indices disagree with selection: {group_id}")
        if entry.get("status") == "confirmed" and len(selected) < MIN_SELECTED_FRAMES:
            raise ValueError(f"confirmed temporal group has fewer than {MIN_SELECTED_FRAMES} frames: {group_id}")
    return document


def list_temporal_annotation_datasets() -> list[dict[str, str]]:
    results: list[dict[str, str]] = []
    for item in base.list_annotation_datasets(include_consecutive=True):
        path = Path(item["path"])
        try:
            _read_temporal_metadata(path)
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        results.append(item)
    return results


def open_temporal_annotation_dataset(dataset_path: str) -> dict[str, Any]:
    dataset, metadata = _read_temporal_metadata(dataset_path)
    review = _read_temporal_review(dataset, metadata)
    opened = consecutive._open_consecutive_annotation_dataset(dataset, metadata)
    groups = opened["groups"]
    samples = {item["key"]: item for item in opened["samples"]}
    for group, summary in zip(metadata["groups"], groups, strict=True):
        entry = review["groups"][group["group_id"]]
        selected = set(entry["selected_sample_keys"])
        reviewed = 0
        for frame in group["frames"]:
            sample = samples[frame["sample_key"]]
            sample["temporal_selected"] = sample["key"] in selected
            reviewed += int(sample["reviewed"])
        total = len(group["frames"])
        summary.update({
            "reviewed_count": reviewed,
            "unreviewed_count": total - reviewed,
            "review_progress": round(reviewed / total, 4),
            "group_review_status": entry["status"],
            "selected_sample_keys": entry["selected_sample_keys"],
            "selected_frame_indices": entry["selected_frame_indices"],
            "selected_frame_count": len(selected),
            "minimum_selected_frames": MIN_SELECTED_FRAMES,
        })
    return {
        **opened,
        "dataset_type": "temporal",
        "groups": groups,
        "temporal_group_count": len(groups),
        "temporal_reviewed_group_count": sum(item["group_review_status"] == "confirmed" for item in groups),
        "temporal_review_path": str(_review_path(dataset)),
        "metadata_path": str(dataset / consecutive.CONSECUTIVE_FILENAME),
    }


def save_temporal_annotation_sample(
    dataset_path: str,
    sample_key: str,
    edit_json: str | dict[str, Any],
    propagate_remaining: bool = False,
) -> dict[str, Any]:
    dataset, metadata = _read_temporal_metadata(dataset_path)
    result = consecutive._save_group_frame(dataset, metadata, sample_key, edit_json, propagate_remaining)
    _invalidate_group_review(dataset, metadata, {sample_key, *result["propagated_sample_keys"]})
    return result


def _invalidate_group_review(dataset: Path, metadata: dict, keys: set[str]) -> None:
    path = _review_path(dataset)
    if not path.is_file():
        return
    review = _read_temporal_review(dataset, metadata)
    for entry in review["groups"].values():
        if entry["status"] == "confirmed" and keys.intersection(entry["selected_sample_keys"]):
            entry.update(status="unresolved", reviewer=None, confirmed_at_utc=None)
            review["updated_at_utc"] = base._utc_now()
            atomic_write_text(path, json.dumps(review, ensure_ascii=False, indent=2) + "\n")
            return


def set_temporal_group_reviewed(
    dataset_path: str,
    group_id: str,
    reviewer: str,
    confirmed: bool = True,
) -> dict[str, Any]:
    dataset, metadata = _read_temporal_metadata(dataset_path)
    review = _read_temporal_review(dataset, metadata)
    group = next(
        (item for item in metadata["groups"] if str(item.get("group_id")) == str(group_id)),
        None,
    )
    if group is None:
        raise ValueError("temporal group was not found")
    reviewer_name = str(reviewer or "workbench-reviewer")
    entry = review["groups"][str(group_id)]
    if confirmed:
        _, labels_root, _ = base._annotation_roots(dataset)
        reviews = base._dataset_reviews(base._read_review_map(), dataset)
        selected_frames = [
            frame for frame in group["frames"]
            if base._review_summary(labels_root / frame["sample_key"], reviews.get(frame["sample_key"]))["reviewed"]
        ]
        selected_keys = [frame["sample_key"] for frame in selected_frames]
        if len(selected_keys) < MIN_SELECTED_FRAMES:
            raise ValueError(f"本组至少需要 {MIN_SELECTED_FRAMES} 张人工核验完成的帧后才能确认")
        entry["selected_sample_keys"] = selected_keys
        entry["selected_frame_indices"] = [int(frame["frame_index"]) for frame in selected_frames]
    entry["status"] = "confirmed" if confirmed else "unresolved"
    entry["reviewer"] = reviewer_name if confirmed else None
    entry["confirmed_at_utc"] = base._utc_now() if confirmed else None
    review["updated_at_utc"] = base._utc_now()
    atomic_write_text(
        _review_path(dataset),
        json.dumps(review, ensure_ascii=False, indent=2) + "\n",
    )
    refreshed = open_temporal_annotation_dataset(str(dataset))
    return {
        **refreshed,
        "group_id": str(group_id),
        "confirmed": confirmed,
    }


def ui_list_temporal_annotation_datasets(_payload: object = None) -> list[dict[str, str]]:
    return list_temporal_annotation_datasets()


def ui_open_temporal_annotation_dataset(payload: dict[str, Any]) -> dict[str, Any]:
    return open_temporal_annotation_dataset(str((payload or {}).get("dataset_path") or ""))


def ui_load_temporal_annotation_sample(payload: dict[str, Any]) -> dict[str, Any]:
    _read_temporal_metadata(str((payload or {}).get("dataset_path") or ""))
    return base.load_annotation_sample(
        str((payload or {}).get("dataset_path") or ""),
        str((payload or {}).get("sample_key") or ""),
    )


def ui_save_temporal_annotation_sample(payload: dict[str, Any]) -> dict[str, Any]:
    return save_temporal_annotation_sample(
        str((payload or {}).get("dataset_path") or ""),
        str((payload or {}).get("sample_key") or ""),
        (payload or {}).get("edit") or {},
        bool((payload or {}).get("propagate_remaining", False)),
    )


def ui_set_temporal_annotation_sample_reviewed(payload: dict[str, Any]) -> dict[str, Any]:
    dataset, metadata = _read_temporal_metadata(payload["dataset_path"])
    key = payload["sample_key"]
    confirmed = bool(payload.get("confirmed", True))
    result = base.set_annotation_sample_reviewed(str(dataset), key, payload.get("reviewer", ""), confirmed)
    if not confirmed:
        _invalidate_group_review(dataset, metadata, {key})
    return result


def ui_set_temporal_group_reviewed(payload: dict[str, Any]) -> dict[str, Any]:
    return set_temporal_group_reviewed(
        str((payload or {}).get("dataset_path") or ""),
        str((payload or {}).get("group_id") or ""),
        str((payload or {}).get("reviewer") or ""),
        bool((payload or {}).get("confirmed", True)),
    )


def temporal_annotation_component_kwargs() -> dict[str, Any]:
    return annotation_editor(
        "temporal",
        list_datasets=ui_list_temporal_annotation_datasets,
        open_dataset=ui_open_temporal_annotation_dataset,
        load=ui_load_temporal_annotation_sample,
        save=ui_save_temporal_annotation_sample,
        review=ui_set_temporal_annotation_sample_reviewed,
        group_action=ui_set_temporal_group_reviewed,
    )
