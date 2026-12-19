"""Build a reproducible index of trained yoyo and string model versions."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from common.files import sha256_file
from training_v3.run_manifest import metric_summary
from config import BASE_DIR, DETECTION_CONFIG, ORIENTATION_CONFIG, STRING_TRACKING_CONFIG


def _resolve(value: str | Path | None, base_dir: Path) -> Path | None:
    if not value:
        return None
    path = Path(str(value))
    return path if path.is_absolute() else base_dir / path


def build_registry(
    base_dir: Path = BASE_DIR,
    runs_dir: Path | None = None,
    *,
    include_hashes: bool = False,
) -> dict[str, Any]:
    """Build a lightweight model index.

    Checkpoint hashing is useful for release audits but is unnecessarily slow
    for normal registry refreshes, so it is explicit opt-in.
    """
    runs_dir = (runs_dir or base_dir / "runs").resolve()
    default_yoyo = DETECTION_CONFIG.weights_path.resolve()
    default_string = STRING_TRACKING_CONFIG.weights_path.resolve()
    default_orientation = ORIENTATION_CONFIG.weights_path.resolve()
    entries: list[dict[str, Any]] = []
    represented_weights: set[Path] = set()
    for manifest_path in sorted(runs_dir.rglob("run_manifest.json")):
        run_dir = manifest_path.parent
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        artifact = (manifest.get("artifacts") or {}).get("best")
        weights = _resolve(artifact, base_dir) or run_dir / "weights" / "best.pt"
        weights = weights.resolve()
        represented_weights.add(weights)
        dataset_manifest = _resolve(manifest.get("dataset_manifest"), base_dir)
        recorded_dataset_sha = str(manifest.get("dataset_manifest_sha256", ""))
        current_dataset_sha = (
            sha256_file(dataset_manifest)
            if include_hashes and dataset_manifest and dataset_manifest.exists()
            else ""
        )
        filename = "test_semantic_metrics_v2.json" if manifest.get("task") == "binary_semantic_segmentation" else "test_metrics.json"
        metrics_path = run_dir / filename if (run_dir / filename).is_file() else None
        metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path else {}
        warnings = []
        if not weights.exists():
            warnings.append("best_weights_missing")
        if dataset_manifest is None or not dataset_manifest.exists():
            warnings.append("dataset_manifest_missing")
        elif include_hashes and recorded_dataset_sha and current_dataset_sha != recorded_dataset_sha:
            warnings.append("dataset_manifest_sha256_drift")
        if not metrics_path:
            warnings.append("independent_test_metrics_missing")
        roles = []
        if weights == default_yoyo:
            roles.append("default_yoyo_detector")
        if weights == default_string:
            roles.append("default_string_model")
        if weights == default_orientation:
            roles.append("default_orientation_model")
        entries.append(
            {
                "model_id": run_dir.relative_to(runs_dir).as_posix(),
                "task": manifest.get("task", "unknown"),
                "created_at_utc": manifest.get("created_at_utc"),
                "run_manifest": str(manifest_path.resolve()),
                "run_manifest_sha256": sha256_file(manifest_path) if include_hashes else "",
                "weights": str(weights),
                "weights_sha256": sha256_file(weights) if include_hashes and weights.exists() else "",
                "dataset_manifest": str(dataset_manifest.resolve()) if dataset_manifest and dataset_manifest.exists() else str(dataset_manifest or ""),
                "dataset_manifest_sha256_recorded": recorded_dataset_sha,
                "dataset_manifest_sha256_current": current_dataset_sha,
                "metrics_file": str(metrics_path.resolve()) if metrics_path else "",
                "metrics": metric_summary(metrics),
                "initialization_lineage": manifest.get("initialization_lineage", manifest.get("initialization", {}).get("lineage", {})),
                "promotion": manifest.get("promotion", {}),
                "roles": roles,
                "warnings": warnings,
                "complete": not warnings,
            }
        )

    for weights in sorted(path.resolve() for path in runs_dir.rglob("weights/best.pt")):
        if weights in represented_weights:
            continue
        run_dir = weights.parent.parent
        roles = []
        if weights == default_yoyo:
            roles.append("default_yoyo_detector")
        if weights == default_string:
            roles.append("default_string_model")
        if weights == default_orientation:
            roles.append("default_orientation_model")
        entries.append(
            {
                "model_id": run_dir.relative_to(runs_dir).as_posix(),
                "task": "unknown",
                "run_manifest": "",
                "weights": str(weights),
                "weights_sha256": sha256_file(weights) if include_hashes else "",
                "roles": roles,
                "warnings": ["run_manifest_missing"],
                "complete": False,
            }
        )
    entries.sort(key=lambda item: item["model_id"])
    return {
        "schema_version": "yoyo_model_registry_v1",
        "hashes_included": bool(include_hashes),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "runs_dir": str(runs_dir.resolve()),
        "default_yoyo_weights": str(default_yoyo),
        "default_string_weights": str(default_string),
        "default_orientation_weights": str(default_orientation),
        "model_count": len(entries),
        "complete_model_count": sum(bool(item["complete"]) for item in entries),
        "models": entries,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a model version registry.")
    parser.add_argument("--runs-dir", default=str(BASE_DIR / "runs"))
    parser.add_argument("--output", default=str(BASE_DIR / "runs" / "model_registry.json"))
    parser.add_argument(
        "--include-hashes",
        action="store_true",
        help="Compute SHA-256 digests for release/audit output (slower).",
    )
    args = parser.parse_args()
    registry = build_registry(BASE_DIR, Path(args.runs_dir), include_hashes=args.include_hashes)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"models": registry["model_count"], "complete": registry["complete_model_count"], "output": str(output.resolve())}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
