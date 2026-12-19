"""Shared Ultralytics training implementation for the detector path."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from common.files import sha256_file
from config import BASE_DIR
from training_v3.prepare_dataset import SOURCE_POLICY
from training_v3.run_manifest import initialization_lineage, json_value, resolve_weights
from yolo_training.download_model import download_model


def train_detection(
    dataset_dir: Path,
    project_dir: Path,
    models_dir: Path,
    epochs: int = 100,
    imgsz: int = 1280,
    batch: str = "2",
    workers: int = 0,
    device: str = "0",
    seed: int = 20260726,
    initial_weights: str | Path | None = None,
    run_tag: str = "",
    patience: int = 20,
    optimizer: str = "auto",
    learning_rate: float | None = None,
) -> dict[str, Any]:
    dataset_dir, project_dir, models_dir = Path(dataset_dir), Path(project_dir), Path(models_dir)
    task = "detection"
    dataset_manifest_path = dataset_dir / "manifest.json"
    manifest = json.loads(dataset_manifest_path.read_text(encoding="utf-8"))
    if manifest.get("source_policy") != SOURCE_POLICY:
        raise RuntimeError("Refusing to train from a dataset that does not prove the unified annotation source policy")
    if initial_weights:
        weights = resolve_weights(initial_weights, "yolo11n.pt", models_dir)
    else:
        weights = models_dir / "yolo11n.pt"
        if not weights.is_file():
            weights = download_model(weights.name, models_dir)
    weights = weights.resolve()
    lineage = initialization_lineage(weights if initial_weights else None, manifest["split_policy"]["source_groups"])
    from ultralytics import YOLO
    import torch
    import ultralytics

    model = YOLO(str(weights))
    model_token = weights.stem.replace("_", "-")
    suffix = f"_{run_tag.strip()}" if run_tag.strip() else ""
    run_name = f"{manifest['dataset_id']}_{task}_{model_token}{suffix}"
    train_kwargs: dict[str, Any] = {
        "data": manifest["tasks"][task]["data"],
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": "auto" if str(batch) == "auto" else int(batch),
        "workers": workers,
        "project": str(project_dir.resolve()),
        "name": run_name,
        "exist_ok": False,
        "seed": seed,
        "patience": max(0, int(patience)),
        "cos_lr": True,
        "optimizer": optimizer,
    }
    if learning_rate is not None:
        train_kwargs["lr0"] = float(learning_rate)
    train_kwargs.update({"mosaic": 0.0, "scale": 0.15, "translate": 0.05})
    if device:
        train_kwargs["device"] = device
    results = model.train(**train_kwargs)
    save_dir = Path(model.trainer.save_dir).resolve()
    best_path = save_dir / "weights" / "best.pt"
    last_path = save_dir / "weights" / "last.pt"
    results_dict = json_value(getattr(results, "results_dict", {}))
    run_manifest = {
        "schema_version": "yoyo_training_run_v2",
        "task": task,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_name": run_name,
        "run_dir": str(save_dir),
        "dataset_id": manifest["dataset_id"],
        "dataset_manifest": str(dataset_manifest_path.resolve()),
        "dataset_manifest_sha256": sha256_file(dataset_manifest_path),
        "source_policy": manifest["source_policy"],
        "source_annotation_sha256": manifest["source_annotation_sha256"],
        "source_groups": manifest["split_policy"]["source_groups"],
        "dataset_counts": manifest["counts"],
        "initial_weights": str(weights),
        "initial_weights_sha256": lineage.get("weights_sha256") or sha256_file(weights),
        "initialization_lineage": lineage,
        "parameters": train_kwargs,
        "metrics": results_dict,
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "ultralytics": ultralytics.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
        },
        "artifacts": {
            "best": str(best_path),
            "best_sha256": sha256_file(best_path) if best_path.exists() else "",
            "last": str(last_path),
            "last_sha256": sha256_file(last_path) if last_path.exists() else "",
        },
        "promotion": {
            "status": "candidate" if lineage["promotion_eligible"] else "ineligible_lineage",
            "rule": (
                "Promote only after task-specific evaluation on the untouched test split."
                if lineage["promotion_eligible"]
                else "Do not promote: initialization lineage is unverified or overlaps evaluation sources."
            ),
        },
    }
    (save_dir / "run_manifest.json").write_text(
        json.dumps(run_manifest, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return run_manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the yoyo detector.")
    parser.add_argument("--dataset-dir", default=str(BASE_DIR / "datasets" / "1Ayoyo_training"))
    parser.add_argument("--project-dir", default=str(BASE_DIR / "runs" / "detection"))
    parser.add_argument("--models-dir", default=str(BASE_DIR / "models"))
    parser.add_argument("--initial-weights", default="")
    parser.add_argument("--run-tag", default="")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--batch", default="2")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="0")
    parser.add_argument("--seed", type=int, default=20260726)
    args = parser.parse_args()
    values = vars(args).copy()
    values["initial_weights"] = values.get("initial_weights") or None
    result = train_detection(**values)
    print({"run_dir": result["run_dir"], "task": result["task"]})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
