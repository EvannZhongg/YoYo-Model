"""Shared pixel geometry and task eligibility for reviewed annotations."""

from __future__ import annotations

from math import isfinite
from pathlib import Path
from typing import Any

ANNOTATION_SCHEMA_VERSION = "agent_yoyo_string_annotation_v6"
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
VALID_YOYO_VISIBILITY = {"visible", "partial", "not_visible", "uncertain"}
VALID_YOYO_NOT_VISIBLE_REASONS = {"occluded", "out_of_frame", "absent"}
KNOWN_REVIEW_STATES = {"reviewed", "approved", "confirmed"}


def image_for_label(label: Path, labels: Path, images: Path) -> Path:
    relative = label.relative_to(labels)
    for suffix in IMAGE_SUFFIXES:
        candidate = images / relative.with_suffix(suffix)
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"image not found for label: {label}")


def valid_bbox(value: Any) -> tuple[float, float, float, float] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    try:
        x1, y1, x2, y2 = map(float, value)
    except (ValueError, TypeError):
        return None
    if not all(map(isfinite, (x1, y1, x2, y2))) or x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def approved_scopes(annotation: dict) -> set[str]:
    return {
        scope
        for review in annotation.get("quality", {}).get("reviews", [])
        if review["decision"] == "approve"
        for scope in review["review_scope"]
    }


def yoyo_known(yoyo: dict, *, approved: bool = False) -> bool:
    if not approved and yoyo.get("bbox_review_status") not in KNOWN_REVIEW_STATES:
        return False
    if yoyo["visibility"] == "not_visible":
        return yoyo.get("bbox_pixel") is None and yoyo.get("not_visible_reason") in VALID_YOYO_NOT_VISIBLE_REASONS
    return yoyo["visibility"] in {"visible", "partial"} and valid_bbox(yoyo.get("bbox_pixel")) is not None


def active_known(annotation: dict) -> bool:
    return yoyo_known(annotation["active_yoyo"], approved="yoyo_bbox" in approved_scopes(annotation))


def orientation_target(annotation: dict) -> str | None:
    yoyo = annotation["active_yoyo"]
    if not active_known(annotation):
        return None
    return yoyo.get("trick_orientation")


def string_known(annotation: dict) -> bool:
    if annotation.get("string_review_status") not in KNOWN_REVIEW_STATES:
        return False
    visibility = annotation["string_visibility"]
    return visibility == "not_visible" or (
        visibility in {"visible", "partial"}
        and bool(annotation["string_polylines_pixel"] or annotation.get("string_mask_polygons_pixel"))
    )


def set_string_geometry(document: dict, lines: list, *, inferred: bool = False) -> None:
    """Each editable path references a stroke. Only independent reconstructions need points."""
    document["string_polylines_pixel"] = lines
    document["string_mask_polygons_pixel"] = []
    document["string_path"] = {
        "topology": "uncertain" if not lines else "open",
        "reconstruction_status": "partial" if lines else "not_applicable",
        "paths": [
            {
                "path_id": f"line-{i + 1}",
                "line_index": i,
                "start_anchor": "unknown",
                "end_anchor": "unknown",
                "edges": [
                    {"from": k, "to": k + 1, "evidence": "inferred" if inferred else "observed",
                     "confidence": 0.0 if inferred else 1.0}
                    for k in range(len(line) - 1)
                ],
            }
            for i, line in enumerate(lines)
        ],
    }
