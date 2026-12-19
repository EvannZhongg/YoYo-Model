"""Shared run-manifest helpers for the independent model pipelines."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from common.files import sha256_file
from config import BASE_DIR


def json_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if hasattr(value, "tolist"):
        return json_value(value.tolist())
    if hasattr(value, "item"):
        try:
            return value.item()
        except (TypeError, ValueError):
            pass
    return str(value)


def resolve_weights(path: str | Path, default_name: str, models_dir: str | Path | None = None) -> Path:
    """Resolve an explicit checkpoint or a project-local foundation weight."""
    candidate = Path(path) if str(path).strip() else Path(models_dir or BASE_DIR / "models") / default_name
    if not candidate.is_absolute():
        candidate = BASE_DIR / candidate
    if not candidate.is_file():
        raise FileNotFoundError(f"Initial weights not found: {candidate}")
    return candidate.resolve()


def initialization_lineage(initial_weights: Path | None, source_groups: dict) -> dict[str, Any]:
    """Only default foundation weights and traceable runs can qualify."""
    if initial_weights is None:
        return {"kind": "foundation_or_scratch", "parent_run_manifest": "",
                "evaluation_source_overlap": {"val": [], "test": []}, "promotion_eligible": True}
    path = initial_weights.resolve().parent.parent / "run_manifest.json"
    parent = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    train = set(parent.get("source_groups", {}).get("train", []))
    ancestry = parent.get("initialization_lineage") or parent.get("initialization", {}).get("lineage", {})
    sources = train.union(ancestry.get("training_sources", []))
    overlap = {split: sorted(sources.intersection(source_groups[split])) for split in ("val", "test")}
    artifacts = parent.get("artifacts", {})
    digest = sha256_file(initial_weights)
    verified = digest in (artifacts.get("best_sha256"), artifacts.get("last_sha256"))
    eligible = bool(train) and verified and not any(overlap.values()) and ancestry.get("promotion_eligible", False)
    return {
        "kind": "versioned_run" if train else "unversioned_checkpoint",
        "parent_run_manifest": str(path) if path.is_file() else "",
        "training_sources": sorted(sources),
        "weights_sha256": digest,
        "parent_weights_verified": verified,
        "evaluation_source_overlap": overlap,
        "promotion_eligible": eligible,
    }


def metric_summary(metrics: dict[str, Any]) -> dict[str, Any]:
    values = metrics.get("metrics") if isinstance(metrics.get("metrics"), dict) else metrics
    result: dict[str, Any] = {}
    if "map50" in values:
        result.update({"map50": values.get("map50"), "map50_95": values.get("map50_95")})
    if isinstance(values.get("seg"), dict):
        result.update({"mask_map50": values["seg"].get("map50"), "mask_map50_95": values["seg"].get("map50_95")})
    if isinstance(values.get("centerline"), dict):
        result["centerline_f1_at_8"] = values["centerline"]["f1"]
        result["centerline_metric"] = values["centerline"]["metric"]
    if isinstance(values.get("pixel"), dict):
        result["pixel_dice"] = values["pixel"].get("dice")
    if isinstance(values.get("tolerant"), dict):
        result["tolerant_f1"] = values["tolerant"].get("f1")
    if isinstance(values.get("image_presence"), dict):
        result["image_presence_f1"] = values["image_presence"].get("f1")
    if "negative_mean_false_positive_pixels" in values:
        result["negative_mean_false_positive_pixels"] = values.get("negative_mean_false_positive_pixels")
    ultralytics_keys = {
        "metrics/precision(B)": "box_precision",
        "metrics/recall(B)": "box_recall",
        "metrics/mAP50(B)": "map50",
        "metrics/mAP50-95(B)": "map50_95",
        "metrics/precision(M)": "mask_precision",
        "metrics/recall(M)": "mask_recall",
        "metrics/mAP50(M)": "mask_map50",
        "metrics/mAP50-95(M)": "mask_map50_95",
        "metrics/accuracy_top1": "top1_accuracy",
        "metrics/accuracy_top5": "top5_accuracy",
    }
    for source, target in ultralytics_keys.items():
        if source in values:
            result[target] = values[source]
    if "macro_recall" in values:
        result["macro_recall"] = values["macro_recall"]
    if "per_class_recall" in values:
        result["per_class_recall"] = values["per_class_recall"]
    result["split"] = metrics.get("split")
    return {key: value for key, value in result.items() if value is not None}
