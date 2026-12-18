"""Train and version a review-gated semantic string segmentation model."""

from __future__ import annotations

import argparse
import json
import platform
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from common.files import sha256_file
from config import SEMANTIC_STRING_CONFIG, TRACKING_CONFIG
from string_segmentation.device import resolve_device
from string_segmentation.semantic_metrics import (
    CENTERLINE_METRIC,
    balanced_validation_key,
    collect_probabilities,
    select_threshold,
    validation_is_better,
)
from string_segmentation.semantic_model import (
    ReviewedStringDataset,
    build_string_model,
    focal_dice_loss,
    load_dataset_manifest,
    load_checkpoint,
    save_checkpoint,
)


def _reviewed_sample_weights(dataset: ReviewedStringDataset, negative_sample_weight: float) -> list[float]:
    return [
        float(negative_sample_weight) if not label_path.read_text(encoding="utf-8").strip() else 1.0
        for _, label_path in dataset.pairs
    ]


def _loader(
    dataset,
    batch: int,
    workers: int,
    shuffle: bool,
    negative_sample_weight: float = 1.0,
) -> DataLoader:
    sampler = None
    if shuffle and float(negative_sample_weight) != 1.0:
        sampler = WeightedRandomSampler(
            _reviewed_sample_weights(dataset, negative_sample_weight),
            num_samples=len(dataset),
            replacement=True,
        )
    return DataLoader(
        dataset,
        batch_size=max(1, int(batch)),
        shuffle=shuffle and sampler is None,
        sampler=sampler,
        num_workers=max(0, int(workers)),
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
    )


def _initialization_lineage(
    initial_weights: Path | None,
    current_groups: dict[str, set[str]],
) -> dict[str, Any]:
    if initial_weights is None:
        return {
            "kind": "foundation_or_scratch",
            "parent_run_manifest": "",
            "evaluation_source_overlap": {"val": [], "test": []},
            "promotion_eligible": True,
        }

    parent_manifest_path = initial_weights.resolve().parent.parent / "run_manifest.json"
    parent = (
        json.loads(parent_manifest_path.read_text(encoding="utf-8"))
        if parent_manifest_path.exists() else {}
    )
    parent_train = set((parent.get("source_groups") or {}).get("train") or [])
    if not parent_train:
        return {
            "kind": "unversioned_checkpoint",
            "parent_run_manifest": str(parent_manifest_path) if parent_manifest_path.exists() else "",
            "evaluation_source_overlap": {"val": [], "test": []},
            "promotion_eligible": False,
        }

    overlap = {
        split: sorted(parent_train & current_groups.get(split, set()))
        for split in ("val", "test")
    }
    return {
        "kind": "versioned_run",
        "parent_run_manifest": str(parent_manifest_path),
        "evaluation_source_overlap": overlap,
        "promotion_eligible": not any(overlap.values()),
    }


def _scheduled_hard_negative_weight(base_weight: float, epoch: int, warmup_epochs: int) -> float:
    base = max(0.0, float(base_weight))
    warmup = max(0, int(warmup_epochs))
    if warmup <= 0:
        return base
    return base * min(1.0, max(0.0, float(epoch)) / float(warmup))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the reviewed semantic yoyo-string model.")
    parser.add_argument("--dataset-dir", default=str(SEMANTIC_STRING_CONFIG.dataset_dir))
    parser.add_argument("--project", default=str(SEMANTIC_STRING_CONFIG.project))
    parser.add_argument("--name", default=SEMANTIC_STRING_CONFIG.run_name)
    parser.add_argument("--epochs", type=int, default=SEMANTIC_STRING_CONFIG.epochs)
    parser.add_argument("--input-width", type=int, default=SEMANTIC_STRING_CONFIG.input_width)
    parser.add_argument("--input-height", type=int, default=SEMANTIC_STRING_CONFIG.input_height)
    parser.add_argument(
        "--validation-inference-scale", type=float, default=TRACKING_CONFIG.string_inference_scale,
        help="Scale the validation canvas relative to the training input.",
    )
    parser.add_argument("--batch", type=int, default=SEMANTIC_STRING_CONFIG.batch)
    parser.add_argument("--workers", type=int, default=SEMANTIC_STRING_CONFIG.workers)
    parser.add_argument("--lr", type=float, default=SEMANTIC_STRING_CONFIG.learning_rate)
    parser.add_argument("--base-channels", type=int, default=SEMANTIC_STRING_CONFIG.base_channels)
    parser.add_argument(
        "--architecture",
        choices=["tiny_unet", "lraspp_mobilenet_v3", "mobilenet_v3_fpn"],
        default=SEMANTIC_STRING_CONFIG.architecture,
        help="Semantic model architecture.",
    )
    parser.add_argument(
        "--pretrained-backbone",
        action=argparse.BooleanOptionalAction,
        default=SEMANTIC_STRING_CONFIG.pretrained_backbone,
        help="Initialize a MobileNetV3 backbone from ImageNet weights.",
    )
    parser.add_argument(
        "--freeze-backbone-epochs",
        type=int,
        default=SEMANTIC_STRING_CONFIG.freeze_backbone_epochs,
        help="Train only the new decoder for this many initial epochs.",
    )
    parser.add_argument(
        "--backbone-lr-multiplier",
        type=float,
        default=SEMANTIC_STRING_CONFIG.backbone_lr_multiplier,
        help="Learning-rate multiplier for the pretrained encoder after unfreezing.",
    )
    parser.add_argument("--min-mask-width-px", type=int, default=SEMANTIC_STRING_CONFIG.min_mask_width_px)
    parser.add_argument(
        "--motion-blur-probability",
        type=float,
        default=SEMANTIC_STRING_CONFIG.motion_blur_probability,
        help="Apply light directional blur only to sharp reviewed string samples; 0 disables it.",
    )
    parser.add_argument(
        "--motion-blur-min-sharpness",
        type=float,
        default=SEMANTIC_STRING_CONFIG.motion_blur_min_sharpness,
        help="Minimum local Laplacian P75 around the string annotation for blur eligibility.",
    )
    parser.add_argument("--hard-negative-weight", type=float, default=SEMANTIC_STRING_CONFIG.hard_negative_weight)
    parser.add_argument(
        "--hard-negative-warmup-epochs",
        type=int,
        default=0,
        help="Linearly ramp hard-negative weight from zero; 0 preserves a constant weight.",
    )
    parser.add_argument(
        "--negative-sample-weight",
        type=float,
        default=SEMANTIC_STRING_CONFIG.negative_sample_weight,
        help="Relative sampling weight for reviewed empty-mask train images; 1 disables rebalancing.",
    )
    parser.add_argument("--seed", type=int, default=SEMANTIC_STRING_CONFIG.seed)
    parser.add_argument("--device", default=SEMANTIC_STRING_CONFIG.device)
    parser.add_argument("--initial-weights", default="")
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=SEMANTIC_STRING_CONFIG.early_stopping_patience,
    )
    parser.add_argument(
        "--early-stopping-min-epochs",
        type=int,
        default=SEMANTIC_STRING_CONFIG.early_stopping_min_epochs,
    )
    parser.add_argument(
        "--threshold-sweep-count",
        type=int,
        default=35,
        help="Number of validation thresholds scanned per epoch; 35 preserves the production protocol.",
    )
    parser.add_argument(
        "--threshold-values",
        default="",
        help="Optional comma-separated validation thresholds; overrides --threshold-sweep-count.",
    )
    parser.add_argument(
        "--validation-every",
        type=int,
        default=1,
        help="Run validation every N epochs and always on the final epoch; 1 preserves the production protocol.",
    )
    parser.add_argument("--exist-ok", action="store_true")
    return parser.parse_args()


def train(args: argparse.Namespace) -> dict[str, Any]:
    if args.epochs < 1 or args.input_width < 32 or args.input_height < 32:
        raise ValueError("epochs, input dimensions, and base channels must be positive")
    if args.architecture == "tiny_unet" and args.base_channels < 4:
        raise ValueError("tiny_unet base channels must be at least 4")
    if args.pretrained_backbone and args.architecture not in {
        "lraspp_mobilenet_v3",
        "mobilenet_v3_fpn",
    }:
        raise ValueError("--pretrained-backbone requires a MobileNetV3 architecture")
    if args.freeze_backbone_epochs < 0:
        raise ValueError("freeze-backbone epochs must be non-negative")
    if not 0.0 < args.backbone_lr_multiplier <= 1.0:
        raise ValueError("backbone learning-rate multiplier must be in (0, 1]")
    if (
        args.freeze_backbone_epochs > 0 or args.backbone_lr_multiplier != 1.0
    ) and args.architecture != "mobilenet_v3_fpn":
        raise ValueError("staged backbone optimization is only supported by mobilenet_v3_fpn")
    if args.hard_negative_weight < 0:
        raise ValueError("hard-negative weight must be non-negative")
    if args.hard_negative_warmup_epochs < 0:
        raise ValueError("hard-negative warmup epochs must be non-negative")
    if args.negative_sample_weight <= 0:
        raise ValueError("negative sample weight must be positive")
    if not 0.0 <= args.motion_blur_probability <= 1.0:
        raise ValueError("motion-blur probability must be in [0, 1]")
    if args.motion_blur_min_sharpness < 0:
        raise ValueError("motion-blur minimum sharpness must be non-negative")
    if args.early_stopping_patience < 0 or args.early_stopping_min_epochs < 1:
        raise ValueError("early-stopping patience must be non-negative and minimum epochs must be positive")
    if args.threshold_sweep_count < 1:
        raise ValueError("threshold-sweep-count must be positive")
    if args.validation_every < 1:
        raise ValueError("validation-every must be positive")
    threshold_values_arg = str(args.threshold_values).strip()
    if threshold_values_arg:
        try:
            threshold_values = [float(value.strip()) for value in threshold_values_arg.split(",") if value.strip()]
        except ValueError as error:
            raise ValueError("threshold-values must be comma-separated numbers") from error
        if not threshold_values or any(value < 0.0 or value > 1.0 for value in threshold_values):
            raise ValueError("threshold-values must contain numbers in [0, 1]")
    else:
        threshold_values = np.linspace(0.15, 0.995, int(args.threshold_sweep_count)).tolist()
    if args.input_width % 16 or args.input_height % 16:
        raise ValueError("Semantic input width and height must be divisible by 16")
    validation_scale = float(args.validation_inference_scale)
    if not 0.5 <= validation_scale <= 2.0:
        raise ValueError("validation-inference-scale must be between 0.5 and 2.0")
    validation_width = max(32, int(round(args.input_width * validation_scale / 16)) * 16)
    validation_height = max(32, int(round(args.input_height * validation_scale / 16)) * 16)
    dataset_dir = Path(args.dataset_dir)
    dataset_manifest_path = dataset_dir / "manifest.json"
    manifest = load_dataset_manifest(dataset_dir)
    counts = manifest.get("counts") or {}
    for split in ("train", "val", "test"):
        if int((counts.get(split) or {}).get("total", 0)) < 1:
            raise RuntimeError(f"Semantic training requires a non-empty reviewed {split} split")
    groups = {name: set(values) for name, values in (manifest.get("source_groups") or {}).items()}
    if groups.get("train", set()) & (groups.get("val", set()) | groups.get("test", set())):
        raise RuntimeError("source_group leakage detected in semantic dataset manifest")
    if groups.get("val", set()) & groups.get("test", set()):
        raise RuntimeError("source_group leakage detected between val and test")

    run_dir = Path(args.project) / str(args.name)
    if run_dir.exists() and not args.exist_ok:
        raise FileExistsError(f"Semantic run already exists: {run_dir}. Choose a new --name or pass --exist-ok.")
    run_dir.mkdir(parents=True, exist_ok=True)
    weights_dir = run_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    history_path = run_dir / "train_history.jsonl"
    if history_path.exists():
        history_path.unlink()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = resolve_device(args.device)
    train_dataset = ReviewedStringDataset(
        dataset_dir,
        "train",
        args.input_width,
        args.input_height,
        args.min_mask_width_px,
        augment=True,
        motion_blur_probability=args.motion_blur_probability,
        motion_blur_min_sharpness=args.motion_blur_min_sharpness,
    )
    val_dataset = ReviewedStringDataset(
        dataset_dir,
        "val",
        validation_width,
        validation_height,
        args.min_mask_width_px,
        augment=False,
    )
    train_loader = _loader(
        train_dataset,
        args.batch,
        args.workers,
        True,
        args.negative_sample_weight,
    )
    val_loader = _loader(val_dataset, args.batch, args.workers, False)
    model_config = {
        "architecture": str(args.architecture),
        "base_channels": int(args.base_channels),
        "input_width": int(args.input_width),
        "input_height": int(args.input_height),
        "min_mask_width_px": int(args.min_mask_width_px),
    }
    initialization: dict[str, Any] = {
        "mode": "imagenet_backbone" if args.pretrained_backbone else "random",
    }
    initial_weights_path: Path | None = None
    if str(args.initial_weights).strip():
        initial_weights_path = Path(args.initial_weights)
        model, initial_checkpoint = load_checkpoint(initial_weights_path, device)
        initial_config = initial_checkpoint["model_config"]
        expected = {
            "architecture": str(args.architecture),
            "base_channels": int(args.base_channels),
            "input_width": int(args.input_width),
            "input_height": int(args.input_height),
        }
        mismatches = {
            key: {"checkpoint": initial_config.get(key), "requested": value}
            for key, value in expected.items()
            if (
                str(initial_config.get(key, "tiny_unet")) != value
                if key == "architecture"
                else int(initial_config.get(key, -1)) != value
            )
        }
        if mismatches:
            raise RuntimeError(f"Initial semantic checkpoint is incompatible: {mismatches}")
        initialization = {
            "mode": "warm_start",
            "weights": str(initial_weights_path.resolve()),
            "weights_sha256": sha256_file(initial_weights_path),
            "checkpoint_epoch": int(initial_checkpoint.get("epoch", 0)),
            "dataset_manifest_sha256": str(initial_checkpoint.get("dataset_manifest_sha256", "")),
        }
    else:
        model = build_string_model(
            architecture=args.architecture,
            base_channels=args.base_channels,
            pretrained_backbone=args.pretrained_backbone,
        ).to(device)
    initialization["lineage"] = _initialization_lineage(initial_weights_path, groups)
    if args.architecture == "mobilenet_v3_fpn":
        backbone_parameters = list(model.encoder.parameters())
        backbone_parameter_ids = {id(parameter) for parameter in backbone_parameters}
        decoder_parameters = [
            parameter for parameter in model.parameters() if id(parameter) not in backbone_parameter_ids
        ]
        optimizer = torch.optim.AdamW(
            [
                {
                    "params": backbone_parameters,
                    "lr": float(args.lr) * float(args.backbone_lr_multiplier),
                    "name": "backbone",
                },
                {"params": decoder_parameters, "lr": float(args.lr), "name": "decoder"},
            ],
            weight_decay=1e-4,
        )
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=float(args.lr) * 0.05)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    manifest_hash = sha256_file(dataset_manifest_path)
    best_epoch = 0
    best_threshold = 0.5
    best_metrics: dict[str, Any] = {}
    epochs_without_improvement = 0
    completed_epochs = 0
    stopped_early = False
    motion_blur_eligible_total = 0
    motion_blur_applied_total = 0

    for epoch in range(1, args.epochs + 1):
        backbone_frozen = args.architecture == "mobilenet_v3_fpn" and epoch <= args.freeze_backbone_epochs
        if args.architecture == "mobilenet_v3_fpn":
            model.encoder.requires_grad_(not backbone_frozen)
        model.train()
        loss_total = focal_total = dice_total = hard_negative_total = 0.0
        batch_count = 0
        epoch_motion_blur_eligible = 0
        epoch_motion_blur_applied = 0
        effective_hard_negative_weight = _scheduled_hard_negative_weight(
            args.hard_negative_weight,
            epoch,
            args.hard_negative_warmup_epochs,
        )
        for batch_data in train_loader:
            epoch_motion_blur_eligible += int(batch_data["motion_blur_eligible"].sum().item())
            epoch_motion_blur_applied += int(batch_data["motion_blur_applied"].sum().item())
            images = batch_data["image"].to(device, non_blocking=True)
            masks = batch_data["mask"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
                loss, parts = focal_dice_loss(logits, masks, effective_hard_negative_weight)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()
            loss_total += float(loss.detach().cpu())
            focal_total += parts["focal"]
            dice_total += parts["dice_loss"]
            hard_negative_total += parts["hard_negative"]
            batch_count += 1
        scheduler.step()
        validation_performed = epoch % int(args.validation_every) == 0 or epoch == args.epochs
        if validation_performed:
            validation_samples = collect_probabilities(model, val_loader, device)
            threshold, validation_metrics, threshold_sweep = select_threshold(
                validation_samples,
                thresholds=threshold_values,
                max_components=TRACKING_CONFIG.string_max_components,
            )
            key = balanced_validation_key(validation_metrics)
            improved = not best_metrics or validation_is_better(validation_metrics, best_metrics)
        else:
            threshold = best_threshold
            validation_metrics = best_metrics
            threshold_sweep = []
            key = balanced_validation_key(best_metrics) if best_metrics else (0.0, 0.0, 0.0, 0.0, 0.0)
            improved = False
        row = {
            "epoch": epoch,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "learning_rates": {
                str(group.get("name", index)): float(group["lr"])
                for index, group in enumerate(optimizer.param_groups)
            },
            "backbone_frozen": backbone_frozen,
            "train_loss": loss_total / max(1, batch_count),
            "train_focal": focal_total / max(1, batch_count),
            "train_dice_loss": dice_total / max(1, batch_count),
            "train_hard_negative": hard_negative_total / max(1, batch_count),
            "hard_negative_weight_effective": effective_hard_negative_weight,
            "motion_blur_eligible_samples": epoch_motion_blur_eligible,
            "motion_blur_applied_samples": epoch_motion_blur_applied,
            "is_best": improved,
            "validation_performed": validation_performed,
            "validation": validation_metrics if validation_performed else None,
            "threshold_sweep": threshold_sweep,
        }
        with history_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
        if validation_performed:
            print(
                f"epoch={epoch}/{args.epochs} loss={row['train_loss']:.4f} "
                f"threshold={threshold:.2f} val_primary_centerline_f1={key[0]:.4f} "
                f"val_centerline_f1_at_8={validation_metrics['centerline']['f1']:.4f} "
                f"val_tol_f1_at_3={validation_metrics['tolerant']['f1']:.4f} "
                f"val_presence_f1={validation_metrics['image_presence']['f1']:.4f} "
                f"val_dice={validation_metrics['pixel']['dice']:.4f}",
                flush=True,
            )
        else:
            print(
                f"epoch={epoch}/{args.epochs} loss={row['train_loss']:.4f} validation=skipped",
                flush=True,
            )
        save_checkpoint(
            weights_dir / "last.pt",
            model,
            model_config,
            best_threshold if not validation_performed else threshold,
            epoch,
            best_metrics if not validation_performed else validation_metrics,
            manifest_hash,
        )
        completed_epochs = epoch
        motion_blur_eligible_total += epoch_motion_blur_eligible
        motion_blur_applied_total += epoch_motion_blur_applied
        if improved:
            best_epoch = epoch
            best_threshold = threshold
            best_metrics = validation_metrics
            epochs_without_improvement = 0
            save_checkpoint(
                weights_dir / "best.pt",
                model,
                model_config,
                threshold,
                epoch,
                validation_metrics,
                manifest_hash,
            )
        elif validation_performed:
            epochs_without_improvement += 1
        if (
            validation_performed
            and args.early_stopping_patience > 0
            and epoch >= args.early_stopping_min_epochs
            and epochs_without_improvement >= args.early_stopping_patience
        ):
            stopped_early = True
            print(
                f"early_stop epoch={epoch} best_epoch={best_epoch} "
                f"patience={args.early_stopping_patience}",
                flush=True,
            )
            break

    run_manifest = {
        "schema_version": "1.0",
        "task": "binary_semantic_segmentation",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_dir": str(run_dir.resolve()),
        "dataset_manifest": str(dataset_manifest_path.resolve()),
        "dataset_manifest_sha256": manifest_hash,
        "dataset_counts": counts,
        "source_groups": {name: sorted(values) for name, values in groups.items()},
        "initialization": initialization,
        "parameters": {
            "epochs": int(args.epochs),
            "batch": int(args.batch),
            "workers": int(args.workers),
            "learning_rate": float(args.lr),
            "device": str(device),
            "seed": int(args.seed),
            "hard_negative_weight": float(args.hard_negative_weight),
            "hard_negative_warmup_epochs": int(args.hard_negative_warmup_epochs),
            "negative_sample_weight": float(args.negative_sample_weight),
            "motion_blur_probability": float(args.motion_blur_probability),
            "motion_blur_min_sharpness": float(args.motion_blur_min_sharpness),
            "freeze_backbone_epochs": int(args.freeze_backbone_epochs),
            "backbone_lr_multiplier": float(args.backbone_lr_multiplier),
            "early_stopping_patience": int(args.early_stopping_patience),
            "early_stopping_min_epochs": int(args.early_stopping_min_epochs),
            "threshold_sweep_count": int(args.threshold_sweep_count),
            "threshold_values": [float(value) for value in threshold_values],
            "max_components": int(TRACKING_CONFIG.string_max_components),
            "validation_every": int(args.validation_every),
            "validation_inference_scale": validation_scale,
            "validation_input_size": [validation_width, validation_height],
            **model_config,
        },
        "training": {
            "completed_epochs": completed_epochs,
            "stopped_early": stopped_early,
            "stop_reason": "validation_patience_exhausted" if stopped_early else "requested_epochs_completed",
            "motion_blur_eligible_samples": motion_blur_eligible_total,
            "motion_blur_applied_samples": motion_blur_applied_total,
        },
        "selection": {
            "split": "val",
            "metric": f"{CENTERLINE_METRIC}_tolerance_0p005_then_presence_then_negative_fp_then_tolerant_f1_then_pixel_dice",
            "best_epoch": best_epoch,
            "threshold": best_threshold,
            "metrics": best_metrics,
        },
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_device": torch.cuda.get_device_name(device) if device.type == "cuda" else "",
        },
        "artifacts": {
            "best": str((weights_dir / "best.pt").resolve()),
            "best_sha256": sha256_file(weights_dir / "best.pt"),
            "last": str((weights_dir / "last.pt").resolve()),
            "last_sha256": sha256_file(weights_dir / "last.pt"),
            "history": str(history_path.resolve()),
            "history_sha256": sha256_file(history_path),
        },
        "promotion": {
            "status": (
                "candidate"
                if initialization["lineage"]["promotion_eligible"]
                else "ineligible_source_overlap_or_unversioned_parent"
            ),
            "rule": (
                "Promote best.pt only after untouched-test evaluation and a same-protocol comparison against the current production model."
                if initialization["lineage"]["promotion_eligible"]
                else "Do not promote: warm-start lineage does not preserve independent evaluation sources."
            ),
        },
        "limitations": [
            "The reviewed dataset is very small; validation threshold selection is high variance.",
            "Tolerant metrics allow small localization offsets and must be reported with exact pixel metrics.",
            "Only the independent test split may be used for promotion decisions.",
        ],
    }
    (run_dir / "run_manifest.json").write_text(json.dumps(run_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return run_manifest


def main() -> int:
    result = train(parse_args())
    document = json.dumps(result, ensure_ascii=False, indent=2)
    encoding = sys.stdout.encoding or "utf-8"
    print(document.encode(encoding, errors="backslashreplace").decode(encoding))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
