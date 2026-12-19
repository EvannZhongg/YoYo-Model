"""Shared label contracts for the two orientation model variants."""

from __future__ import annotations

TRICK_ORIENTATION_CLASSES = frozenset({"horizontal", "normal", "not_applicable"})
TRICK_ORIENTATION_CLASS_ORDER = ("horizontal", "normal", "not_applicable")
PRESENTATION_ORIENTATION_CLASSES = frozenset({"frontal", "edge_horizontal", "edge_vertical", "unknown"})
PRESENTATION_ORIENTATION_CLASS_ORDER = ("frontal", "edge_horizontal", "edge_vertical", "unknown")
PRESENTATION_TO_TRICK = {
    "frontal": "normal",
    "edge_vertical": "normal",
    "edge_horizontal": "horizontal",
    "unknown": "not_applicable",
}


def orientation_variant(classes: set[str] | frozenset[str]) -> str:
    """Return the explicit model variant for a complete class set."""
    if classes == TRICK_ORIENTATION_CLASSES:
        return "three"
    if classes == PRESENTATION_ORIENTATION_CLASSES:
        return "four"
    raise ValueError(f"incompatible orientation classes: {sorted(classes)}")


def to_trick_probabilities(
    probabilities: dict[str, float],
) -> dict[str, float]:
    """Project either model's probabilities to the supported trick labels."""
    variant = orientation_variant(frozenset(probabilities))
    if variant == "three":
        return {name: float(probabilities[name]) for name in TRICK_ORIENTATION_CLASS_ORDER}
    projected = {name: 0.0 for name in TRICK_ORIENTATION_CLASS_ORDER}
    for presentation, value in probabilities.items():
        projected[PRESENTATION_TO_TRICK[presentation]] += float(value)
    return projected


def validate_orientation_names(names: dict[int, str]) -> str:
    """Validate model names and return ``three`` or ``four`` variant."""
    return orientation_variant(frozenset(names.values()))


def crop_box(width: int, height: int, bbox: tuple[float, float, float, float] | None) -> tuple[int, int, int, int]:
    if bbox is None:
        # Reviewed not-applicable frames may not contain a visible yoyo.
        side = float(min(width, height)) * 0.28
        center_x, center_y = width / 2.0, height / 2.0
    else:
        x1, y1, x2, y2 = bbox
        center_x, center_y = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        span = max(x2 - x1, y2 - y1)
        side = min(float(min(width, height)), max(span * 3.0, min(width, height) * 0.12))
    left = max(0.0, min(center_x - side / 2.0, width - side))
    top = max(0.0, min(center_y - side / 2.0, height - side))
    return int(round(left)), int(round(top)), int(round(left + side)), int(round(top + side))


def transition_metrics(frames: list[int], targets: list[str], predictions: list[str]) -> tuple[int, int, int, list[int]]:
    """Count switches, isolated flips and recovery delays within contiguous reviewed frames."""
    target_changes = predicted_changes = flips = 0
    latencies = []
    pending = None
    for i in range(1, len(frames)):
        if frames[i] != frames[i - 1] + 1:
            pending = None
            continue
        if targets[i] != targets[i - 1]:
            target_changes += 1
            pending = frames[i]
        predicted_changes += int(predictions[i] != predictions[i - 1])
        if pending is not None and predictions[i] == targets[i]:
            latencies.append(frames[i] - pending)
            pending = None
        if (i >= 2 and frames[i - 2] == frames[i] - 2
                and targets[i - 2] == targets[i - 1] == targets[i]
                and predictions[i - 2] == predictions[i] != predictions[i - 1]):
            flips += 1
    return target_changes, predicted_changes, flips, latencies
