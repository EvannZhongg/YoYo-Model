"""Pixel and annotated-centerline metrics for reviewed strings."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
import torch

from common.files import sha256_file
from config import TRACKING_CONFIG
from string_segmentation.semantic_model import (
    hysteresis_mask,
    letterbox_metadata,
    load_dataset_manifest,
    semantic_mask_observation,
)
from video_tracking.sequence_metrics import annotation_string_polylines, centerline_pair_metrics


CENTERLINE_F1_TOLERANCE = 0.005
CENTERLINE_METRIC = "pooled_annotated_centerline_f1_at_8_source_px"


def remove_small_components(mask: np.ndarray, min_pixels: int) -> np.ndarray:
    binary = (mask > 0).astype(np.uint8)
    if min_pixels <= 1 or not np.any(binary):
        return binary
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    output = np.zeros_like(binary)
    for index in range(1, count):
        if int(stats[index, cv2.CC_STAT_AREA]) >= min_pixels:
            output[labels == index] = 1
    return output


@torch.inference_mode()
def collect_probabilities(model, loader, device: str | torch.device) -> list[dict[str, Any]]:
    dataset = loader.dataset
    manifest = load_dataset_manifest(dataset.dataset_dir)
    canonical_root = dataset.dataset_dir.parent
    if sha256_file(canonical_root / "manifest.json") != manifest["parent_manifest_sha256"]:
        raise RuntimeError("Canonical manifest does not match the reviewed string view")
    image_root = dataset.dataset_dir / "images" / dataset.split
    annotation_root = canonical_root / "canonical" / "labels"
    model.eval()
    samples: list[dict[str, Any]] = []
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        probabilities = torch.sigmoid(model(images)).detach().cpu().numpy()[:, 0]
        targets = batch["mask"].numpy()[:, 0]
        paths = list(batch["image_path"])
        for probability, target, path in zip(probabilities, targets, paths):
            image_path = Path(str(path))
            annotation_path = annotation_root / image_path.relative_to(image_root).with_suffix(".json")
            annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
            visibility = annotation["string_visibility"]
            width, height = annotation["image_size"]
            present = visibility in {"visible", "partial"}
            lines = annotation_string_polylines(annotation) if present else []
            samples.append(
                {
                    "probability": probability.astype(np.float32),
                    "target": (target > 0.5).astype(np.uint8),
                    "image_path": str(path),
                    "meta": letterbox_metadata(int(width), int(height), probability.shape[1], probability.shape[0]),
                    "target_present": present,
                    "target_polylines": lines if lines or not present else None,
                }
            )
    return samples


def metrics_at_threshold(
    samples: Iterable[dict[str, Any]],
    threshold: float,
    tolerance_px: int = 3,
    min_component_pixels: int = 8,
    low_threshold: float | None = None,
    max_components: int = TRACKING_CONFIG.string_max_components,
) -> dict[str, Any]:
    true_positive = false_positive = false_negative = 0
    tolerant_prediction_match = tolerant_target_match = 0
    prediction_pixels = target_pixels = 0
    image_tp = image_fp = image_fn = image_tn = 0
    negative_false_positive_pixels: list[int] = []
    centerline_target_samples = centerline_prediction_samples = 0
    target_hits = dict.fromkeys(("2", "4", "8"), 0)
    prediction_hits = target_hits.copy()
    chamfer = []
    hd95 = []
    centerline_scored_images = 0
    kernel_size = max(1, tolerance_px * 2 + 1)
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    image_rows = []
    for sample in samples:
        target = (sample["target"] > 0).astype(np.uint8)
        prediction_mask = hysteresis_mask(sample["probability"], threshold, low_threshold)
        prediction = remove_small_components(prediction_mask, min_component_pixels)
        tp = int(np.logical_and(prediction, target).sum())
        fp = int(np.logical_and(prediction, np.logical_not(target)).sum())
        fn = int(np.logical_and(np.logical_not(prediction), target).sum())
        true_positive += tp
        false_positive += fp
        false_negative += fn
        pred_count = int(prediction.sum())
        target_count = int(target.sum())
        prediction_pixels += pred_count
        target_pixels += target_count
        if pred_count and target_count:
            target_dilated = cv2.dilate(target, kernel, iterations=1)
            prediction_dilated = cv2.dilate(prediction, kernel, iterations=1)
            tolerant_prediction_match += int(np.logical_and(prediction, target_dilated).sum())
            tolerant_target_match += int(np.logical_and(target, prediction_dilated).sum())
        geometry = semantic_mask_observation(
            sample["probability"],
            sample["meta"],
            threshold,
            min_component_pixels=max(1, int(min_component_pixels)),
            max_components=max(1, int(max_components)),
            max_polyline_points=64,
            low_threshold=low_threshold,
        )
        predicted_lines = (geometry or {}).get("polylines") or []
        target_present = sample["target_present"]
        prediction_present = bool(predicted_lines)
        if target_present and prediction_present:
            image_tp += 1
        elif prediction_present:
            image_fp += 1
        elif target_present:
            image_fn += 1
        else:
            image_tn += 1
        if not target_present:
            negative_false_positive_pixels.append(pred_count)
        target_lines = sample["target_polylines"]
        if target_lines is not None:
            centerline_scored_images += 1
            centerline = centerline_pair_metrics(target_lines, predicted_lines, tolerance_px=(2.0, 4.0, 8.0), spacing_px=2.0)
            centerline_target_samples += centerline["target_samples"]
            centerline_prediction_samples += centerline["prediction_samples"]
            for key, counts in centerline["tolerances"].items():
                target_hits[key] += counts["target_hits"]
                prediction_hits[key] += counts["prediction_hits"]
            if centerline["chamfer_mean_px"] is not None:
                chamfer.append(centerline["chamfer_mean_px"])
                hd95.append(centerline["hd95_px"])
        image_rows.append(
            {
                "image_path": sample["image_path"],
                "target_present": target_present,
                "prediction_present": prediction_present,
                "prediction_pixels": pred_count,
                "target_pixels": target_count,
                "tp": tp,
                "fp": fp,
                "fn": fn,
            }
        )

    def ratio(numerator: float, denominator: float) -> float:
        return float(numerator / denominator) if denominator else 0.0

    precision = ratio(true_positive, true_positive + false_positive)
    recall = ratio(true_positive, true_positive + false_negative)
    dice = ratio(2 * true_positive, 2 * true_positive + false_positive + false_negative)
    iou = ratio(true_positive, true_positive + false_positive + false_negative)
    tolerant_precision = ratio(tolerant_prediction_match, prediction_pixels)
    tolerant_recall = ratio(tolerant_target_match, target_pixels)
    tolerant_f1 = ratio(2 * tolerant_precision * tolerant_recall, tolerant_precision + tolerant_recall)
    image_precision = ratio(image_tp, image_tp + image_fp)
    image_recall = ratio(image_tp, image_tp + image_fn)
    image_f1 = ratio(2 * image_precision * image_recall, image_precision + image_recall)
    tolerances = {}
    for key in target_hits:
        p = ratio(prediction_hits[key], centerline_prediction_samples)
        r = ratio(target_hits[key], centerline_target_samples)
        tolerances[key] = {
            "precision": round(p, 6),
            "recall": round(r, 6),
            "f1": round(ratio(2 * p * r, p + r), 6),
        }
    return {
        "threshold": round(float(threshold), 4),
        "pixel": {
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "iou": round(iou, 6),
            "dice": round(dice, 6),
            "tp": true_positive,
            "fp": false_positive,
            "fn": false_negative,
        },
        "tolerance_px": int(tolerance_px),
        "tolerant": {
            "precision": round(tolerant_precision, 6),
            "recall": round(tolerant_recall, 6),
            "f1": round(tolerant_f1, 6),
        },
        "image_presence": {
            "precision": round(image_precision, 6),
            "recall": round(image_recall, 6),
            "f1": round(image_f1, 6),
            "tp": image_tp,
            "fp": image_fp,
            "fn": image_fn,
            "tn": image_tn,
        },
        "centerline": {
            "metric": CENTERLINE_METRIC,
            "tolerance_px": 8,
            "sample_spacing_px": 2,
            "scored_images": centerline_scored_images,
            "excluded_mask_only_images": len(image_rows) - centerline_scored_images,
            **tolerances["8"],
            "tolerances": tolerances,
            "matched_images": len(chamfer),
            "chamfer_mean_px": round(float(np.mean(chamfer)), 4) if chamfer else None,
            "hd95_mean_px": round(float(np.mean(hd95)), 4) if hd95 else None,
            "target_samples": centerline_target_samples,
            "prediction_samples": centerline_prediction_samples,
        },
        "negative_mean_false_positive_pixels": round(
            float(np.mean(negative_false_positive_pixels)) if negative_false_positive_pixels else 0.0,
            3,
        ),
        "sample_count": len(image_rows),
        "max_components": max(1, int(max_components)),
        "positive_images": image_tp + image_fn,
        "negative_images": image_fp + image_tn,
        "images": image_rows,
    }


def balanced_validation_key(metrics: dict[str, Any]) -> tuple[float, float, float, float, float]:
    """Return the validation ranking key with centerline F1 as the primary metric."""
    tolerant_f1 = float(metrics["tolerant"]["f1"])
    presence_f1 = float(metrics["image_presence"]["f1"])
    negative_false_positives = float(metrics["negative_mean_false_positive_pixels"])
    pixel_dice = float(metrics["pixel"]["dice"])
    primary_f1 = float(metrics.get("centerline", {}).get("f1", tolerant_f1))
    return primary_f1, presence_f1, -negative_false_positives, tolerant_f1, pixel_dice


def validation_is_better(candidate: dict[str, Any], incumbent: dict[str, Any]) -> bool:
    """Compare validation results with a centerline-F1 tie tolerance."""
    candidate_key = balanced_validation_key(candidate)
    incumbent_key = balanced_validation_key(incumbent)
    candidate_centerline = candidate_key[0]
    incumbent_centerline = incumbent_key[0]
    if candidate_centerline - incumbent_centerline > CENTERLINE_F1_TOLERANCE:
        return True
    if incumbent_centerline - candidate_centerline > CENTERLINE_F1_TOLERANCE:
        return False
    return candidate_key[1:] > incumbent_key[1:]


def select_threshold(
    samples: list[dict[str, Any]],
    thresholds: Iterable[float] | None = None,
    tolerance_px: int = 3,
    min_component_pixels: int = 8,
    max_components: int = TRACKING_CONFIG.string_max_components,
) -> tuple[float, dict[str, Any], list[dict[str, Any]]]:
    if not any(sample["target_polylines"] for sample in samples):
        raise RuntimeError("Threshold selection requires reviewed validation centerlines")
    # Thin-string models often need a high operating threshold: the negative
    # class is visually dominated by dark fabric and stage graphics, so a
    # lower threshold can produce large false-positive components.
    values = list(thresholds or np.linspace(0.15, 0.995, 35).tolist())
    results = [
        metrics_at_threshold(
            samples,
            value,
            tolerance_px,
            min_component_pixels,
            max_components=max_components,
        )
        for value in values
    ]
    max_centerline = max(balanced_validation_key(item)[0] for item in results)
    eligible = [
        item
        for item in results
        if max_centerline - balanced_validation_key(item)[0] <= CENTERLINE_F1_TOLERANCE
    ]
    best = eligible[0]
    for item in eligible[1:]:
        if validation_is_better(item, best) or (
            not validation_is_better(best, item)
            and abs(item["threshold"] - 0.5) < abs(best["threshold"] - 0.5)
        ):
            best = item
    return float(best["threshold"]), best, results
