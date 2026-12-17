"""Named Workbench operations shared with the annotation UI."""

from __future__ import annotations

import inspect
from typing import Any, Callable

from workbench import consecutive_annotation as consecutive
from workbench import dataset_annotation as dataset
from workbench import score_annotation as score
from workbench import temporal_annotation as temporal


def load_temporal_sample(dataset_path: str, sample_key: str) -> dict[str, Any]:
    return temporal.ui_load_temporal_annotation_sample({"dataset_path": dataset_path, "sample_key": sample_key})


def review_temporal_sample(
    dataset_path: str, sample_key: str, reviewer: str, confirmed: bool = True
) -> dict[str, Any]:
    return temporal.ui_set_temporal_annotation_sample_reviewed(
        {"dataset_path": dataset_path, "sample_key": sample_key, "reviewer": reviewer, "confirmed": confirmed}
    )


OPERATIONS: dict[str, Callable] = {
    "dataset.list": dataset.list_annotation_datasets,
    "dataset.open": dataset.open_annotation_dataset,
    "dataset.load": dataset.load_annotation_sample,
    "dataset.save": dataset.save_annotation_sample,
    "dataset.review": dataset.set_annotation_sample_reviewed,
    "consecutive.list": consecutive.list_consecutive_annotation_datasets,
    "consecutive.open": consecutive.open_consecutive_annotation_dataset,
    "consecutive.load": dataset.load_annotation_sample,
    "consecutive.save": consecutive.save_consecutive_annotation_sample,
    "consecutive.review": dataset.set_annotation_sample_reviewed,
    "consecutive.range": consecutive.select_consecutive_group_range,
    "temporal.list": temporal.list_temporal_annotation_datasets,
    "temporal.open": temporal.open_temporal_annotation_dataset,
    "temporal.load": load_temporal_sample,
    "temporal.save": temporal.save_temporal_annotation_sample,
    "temporal.review": review_temporal_sample,
    "temporal.group-review": temporal.set_temporal_group_reviewed,
    "score.list": score.list_score_annotations,
    "score.load": score.load_score_annotation_session,
    "score.save": score.save_score_annotation,
    "score.delete": score.delete_score_annotation,
}


def describe_operations() -> dict[str, Any]:
    return {
        name: {
            "parameters": str(inspect.signature(function)),
            "description": inspect.getdoc(function) or "",
        }
        for name, function in OPERATIONS.items()
    }


def call_operation(name: str, arguments: dict[str, Any]) -> Any:
    if name not in OPERATIONS:
        raise ValueError(f"unknown workbench operation: {name}")
    if not isinstance(arguments, dict):
        raise ValueError("operation arguments must be a JSON object")
    function = OPERATIONS[name]
    inspect.signature(function).bind(**arguments)
    return function(**arguments)
