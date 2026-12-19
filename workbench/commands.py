"""Command orchestration for Workbench training and evaluation."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from config import BASE_DIR


def _run_workbench_command(args: list[str]) -> str:
    try:
        completed = subprocess.run(
            [sys.executable, *args],
            cwd=str(BASE_DIR),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except OSError as exc:
        return f"Command failed to start: {exc}"
    output = "\n".join(part for part in (completed.stdout, completed.stderr) if part).strip()
    return f"Exit code: {completed.returncode}\n{output}" if output else f"Exit code: {completed.returncode}"


def _append_value(args: list[str], option: str, value: object) -> None:
    normalized = str(value).strip()
    if normalized:
        args.extend([option, normalized])


def workbench_train(
    dataset_dir: str,
    project_dir: str,
    task: str,
    epochs: int,
    device: str,
) -> str:
    supported = {"detection", "string_tracking", "orientation_three", "orientation_four"}
    if task not in supported:
        return f"Unsupported training path: {task}"

    dataset_root = Path(dataset_dir)
    manifest_path = dataset_root / "manifest.json"
    if not manifest_path.is_file():
        return f"Refused: dataset manifest is missing: {manifest_path}"

    if task == "string_tracking":
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        args = [
            "-m", "cli.training.train_string",
            "--dataset-dir", str(dataset_root / "string_segmentation"),
            "--project", project_dir,
            "--name", f"{manifest['dataset_id']}_semantic_string",
            "--epochs", str(int(epochs)),
        ]
    elif task.startswith("orientation_"):
        args = [
            "-m", "cli.training.train_orientation",
            "--view-manifest", str(dataset_root / f"orientation_roi_{task.split('_')[1]}" / "manifest.json"),
            "--project-dir", project_dir,
            "--epochs", str(int(epochs)),
        ]
    else:
        args = [
            "-m", "cli.training.train_detection",
            "--dataset-dir", dataset_dir,
            "--project-dir", project_dir,
            "--epochs", str(int(epochs)),
        ]
    _append_value(args, "--device", device)
    return _run_workbench_command(args)


def workbench_evaluate(run_dir: str, device: str) -> str:
    manifest_path = Path(run_dir) / "run_manifest.json"
    if not manifest_path.is_file():
        return f"Refused: model run manifest is missing: {manifest_path}"
    args = ["-m", "cli.training.evaluate", run_dir]
    _append_value(args, "--device", device)
    return _run_workbench_command(args)
