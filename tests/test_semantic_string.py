import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import torch

from common.files import sha256_file
from training_v3.run_manifest import initialization_lineage
from string_segmentation.evaluate_semantic import _artifact_suffix, _check_dataset_manifest, _read_image
from string_segmentation.evaluate_consecutive import _group_artifact_stem
from string_segmentation.semantic_metrics import (
    CENTERLINE_METRIC,
    balanced_validation_key,
    metrics_at_threshold,
    validation_is_better,
)
from config import TRACKING_CONFIG
from string_segmentation.semantic_model import (
    PIXEL_CENTER_TARGET,
    LetterboxMeta,
    _skeleton_cover_paths,
    ReviewedStringDataset,
    apply_directional_motion_blur,
    labeled_string_sharpness,
    TinyUNet,
    build_string_model,
    focal_dice_loss,
    letterbox,
    letterbox_metadata,
    load_checkpoint,
    normalize_image,
    normalize_image_for_inference,
    predict_prepared_probability,
    prepare_letterboxed_input,
    polyline_probability_support,
    render_string_target,
    restore_coordinates,
    save_checkpoint,
    semantic_mask_observation,
)
from string_segmentation.train_semantic import (
    _reviewed_sample_weights,
    _scheduled_hard_negative_weight,
    parse_args,
)


class SemanticStringTests(unittest.TestCase):
    def test_cli_defaults_match_current_semantic_training_config(self):
        with patch("sys.argv", ["train_semantic.py"]):
            args = parse_args()

        self.assertEqual(args.architecture, "mobilenet_v3_fpn")
        self.assertTrue(args.pretrained_backbone)
        self.assertEqual(args.freeze_backbone_epochs, 3)
        self.assertEqual(args.backbone_lr_multiplier, 0.05)
        self.assertEqual(args.hard_negative_weight, 0.2)
        self.assertEqual(args.negative_sample_weight, 4.0)
        self.assertEqual(args.threshold_sweep_count, 35)
        self.assertEqual(args.validation_inference_scale, TRACKING_CONFIG.string_inference_scale)
        self.assertEqual(args.threshold_values, "")
        self.assertEqual(args.epochs, 12)
        self.assertEqual(args.seed, 20260830)
        self.assertEqual(args.hard_negative_warmup_epochs, 0)

    def test_cli_accepts_threshold_value_override(self):
        with patch("sys.argv", ["train_semantic.py", "--threshold-values", "0.85, 0.92,0.97"]):
            args = parse_args()

        self.assertEqual(args.threshold_values, "0.85, 0.92,0.97")

    def test_hard_negative_weight_schedule(self):
        self.assertEqual(_scheduled_hard_negative_weight(0.2, 1, 0), 0.2)
        self.assertAlmostEqual(_scheduled_hard_negative_weight(0.2, 2, 4), 0.1)
        self.assertEqual(_scheduled_hard_negative_weight(0.2, 4, 4), 0.2)

    def test_evaluation_image_reader_supports_unicode_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "悠悠球-绳线.jpg"
            image = np.full((8, 9, 3), 127, dtype=np.uint8)
            encoded = cv2.imencode(".jpg", image)[1]
            encoded.tofile(str(path))
            loaded = _read_image(path)
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded.shape[:2], (8, 9))

    def test_consecutive_artifact_names_are_unique_per_group(self):
        first = _group_artifact_stem("performer--run:10-20")
        second = _group_artifact_stem("performer--run/10-20")

        self.assertNotEqual(first, second)
        self.assertTrue(first.startswith("performer--run-10-20-"))

    def test_polyline_support_includes_stroke_caps_and_clipped_edges(self):
        meta = letterbox_metadata(80, 60, 40, 30)
        probability = np.arange(1200, dtype=np.float32).reshape(30, 40) / 1200
        points = [[-4, 12], [24, 24], [50, 2]]
        mask = np.zeros_like(probability, dtype=np.uint8)
        cv2.line(mask, (0, 6), (12, 12), 1, thickness=3)
        cv2.line(mask, (12, 12), (25, 1), 1, thickness=3)
        samples = probability[mask > 0]
        support = polyline_probability_support(probability, meta, points, 0.4)
        self.assertEqual(support["mean"], round(float(np.mean(samples)), 6))
        self.assertEqual(support["fraction_at_threshold"], round(float(np.mean(samples >= 0.4)), 6))

    def test_skeleton_cover_ranks_split_branches_before_export_sampling(self):
        skeleton = np.zeros((10, 13), np.uint8)
        skeleton[0, :] = 1
        skeleton[:5, 6] = 1
        skeleton[7, :4] = 1
        skeleton[7, -2:] = 1
        paths = _skeleton_cover_paths(skeleton, max_paths=3, max_points=2)
        self.assertEqual([path.tolist() for path in paths], [
            [[12, 0], [0, 0]],
            [[6, 4], [6, 1]],
            [[3, 7], [0, 7]],
        ])

    def test_skeleton_cover_separates_opposite_image_edges(self):
        skeleton = np.array([[0, 0, 0, 1, 1], [1, 1, 0, 0, 0]], dtype=np.uint8)
        paths = _skeleton_cover_paths(skeleton, max_paths=2, max_points=4)
        self.assertEqual([path.tolist() for path in paths], [
            [[4, 0], [3, 0]], [[1, 1], [0, 1]],
        ])

    def test_polyline_probability_support_samples_source_space_geometry(self):
        probability = np.zeros((10, 10), dtype=np.float32)
        probability[3:8, :] = 0.8
        meta = LetterboxMeta(10, 10, 10, 10, 10, 10, 0, 0)

        support = polyline_probability_support(
            probability,
            meta,
            [[2.0, 5.0], [7.0, 5.0]],
            threshold=0.5,
        )

        self.assertGreater(support["mean"], 0.79)
        self.assertEqual(support["fraction_at_0_10"], 1.0)
        self.assertEqual(support["fraction_at_threshold"], 1.0)

    def test_semantic_warm_start_lineage_rejects_evaluation_source_overlap(self):
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory) / "parent"
            weights = run_dir / "weights" / "best.pt"
            weights.parent.mkdir(parents=True)
            weights.touch()
            (run_dir / "run_manifest.json").write_text(
                '{"source_groups":{"train":["train-a","leaked-val"]}}',
                encoding="utf-8",
            )

            lineage = initialization_lineage(
                weights,
                {"train": {"train-b"}, "val": {"leaked-val"}, "test": {"test-a"}},
            )

        self.assertEqual(lineage["kind"], "versioned_run")
        self.assertEqual(lineage["evaluation_source_overlap"]["val"], ["leaked-val"])
        self.assertFalse(lineage["promotion_eligible"])

    def test_semantic_warm_start_lineage_accepts_disjoint_evaluation_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory) / "parent"
            weights = run_dir / "weights" / "best.pt"
            weights.parent.mkdir(parents=True)
            weights.touch()
            (run_dir / "run_manifest.json").write_text(
                json.dumps({
                    "source_groups": {"train": ["train-a"]},
                    "initialization_lineage": {"promotion_eligible": True},
                    "artifacts": {"best_sha256": sha256_file(weights)},
                }),
                encoding="utf-8",
            )

            lineage = initialization_lineage(
                weights,
                {"train": {"train-a", "train-b"}, "val": {"val-a"}, "test": {"test-a"}},
            )

        self.assertEqual(lineage["evaluation_source_overlap"], {"val": [], "test": []})
        self.assertTrue(lineage["promotion_eligible"])

    def test_lineage_requires_parent_hash_and_propagates_ancestral_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            weights = run / "weights/best.pt"
            weights.parent.mkdir()
            weights.write_bytes(b"run")
            groups = {"val": [], "test": ["held-out"]}
            self.assertFalse(initialization_lineage(weights, groups)["promotion_eligible"])
            document = {
                "source_groups": {"train": ["train"]},
                "initialization_lineage": {"promotion_eligible": True, "training_sources": ["held-out"]},
                "artifacts": {"best_sha256": sha256_file(weights)},
            }
            (run / "run_manifest.json").write_text(json.dumps(document))
            self.assertFalse(initialization_lineage(weights, groups)["promotion_eligible"])
            weights.write_bytes(b"changed")
            lineage = initialization_lineage(weights, {"val": [], "test": ["other"]})
            self.assertFalse(lineage["parent_weights_verified"])
            self.assertFalse(lineage["promotion_eligible"])

    def test_semantic_warm_start_without_source_inventory_is_ineligible(self):
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory)
            weights = run_dir / "weights" / "best.pt"
            weights.parent.mkdir()
            weights.touch()
            (run_dir / "run_manifest.json").write_text('{"source_groups": {}}', encoding="utf-8")
            lineage = initialization_lineage(weights, {"val": {"val-a"}, "test": {"test-a"}})

        self.assertFalse(lineage["promotion_eligible"])

    def test_reviewed_negative_sampling_uses_visibility(self):
        with tempfile.TemporaryDirectory() as directory:
            positive = Path(directory) / "positive.json"
            negative = Path(directory) / "negative.json"
            positive.write_text(json.dumps({"string_visibility": "partial"}), encoding="utf-8")
            negative.write_text(json.dumps({"string_visibility": "not_visible"}), encoding="utf-8")
            dataset = SimpleNamespace(pairs=[(None, positive), (None, negative)])

            weights = _reviewed_sample_weights(dataset, 4.0)

        self.assertEqual(weights, [1.0, 4.0])

    def test_inference_normalization_matches_training_normalization(self):
        image = np.random.default_rng(42).integers(0, 256, size=(37, 53, 3), dtype=np.uint8)

        expected = normalize_image(image).unsqueeze(0)
        actual = normalize_image_for_inference(image, "cpu")

        self.assertTrue(torch.allclose(actual, expected, atol=1e-6, rtol=0.0))

    def test_prepared_input_matches_independent_prediction(self):
        image = np.random.default_rng(7).integers(0, 256, size=(37, 53, 3), dtype=np.uint8)
        model = TinyUNet(base_channels=4).eval()

        prepared_image, independent_meta = letterbox(image, 96, 64)
        independent_tensor = normalize_image_for_inference(prepared_image, "cpu")
        independent = predict_prepared_probability(model, independent_tensor)
        tensor, prepared_meta = prepare_letterboxed_input(image, 96, 64, "cpu")
        prepared = predict_prepared_probability(model, tensor)

        self.assertEqual(independent_meta, prepared_meta)
        np.testing.assert_array_equal(prepared, independent)

    def test_reviewed_dataset_reads_unicode_source_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "字符串"
            image_root = root / "images" / "train" / "中文组"
            label_root = root.parent / "canonical" / "labels" / "中文组"
            image_root.mkdir(parents=True)
            label_root.mkdir(parents=True)
            (root / "manifest.json").write_text(json.dumps({"line_width_px": 2}), encoding="utf-8")
            image_path = image_root / "frame.jpg"
            label_path = label_root / "frame.json"
            image = np.zeros((32, 48, 3), dtype=np.uint8)
            image[10:14, 8:40] = (0, 255, 0)
            encoded, buffer = cv2.imencode(".jpg", image)
            self.assertTrue(encoded)
            buffer.tofile(image_path)
            label_path.write_text(
                json.dumps({"image_size": [48, 32], "string_visibility": "visible",
                            "string_polylines_pixel": [[[8, 12], [39, 12]]]}),
                encoding="utf-8",
            )
            dataset = ReviewedStringDataset(root, "train", 48, 32, 1, False)
            sample = dataset[0]
            self.assertEqual(tuple(sample["image"].shape), (3, 32, 48))
            self.assertEqual(int(sample["mask"][0, :, 20].sum()), 3)

            guarded = ReviewedStringDataset(
                root,
                "train",
                48,
                32,
                1,
                True,
                motion_blur_probability=1.0,
                motion_blur_min_sharpness=10_000.0,
            )[0]
            self.assertFalse(guarded["motion_blur_eligible"])
            self.assertFalse(guarded["motion_blur_applied"])

    def test_labeled_string_sharpness_distinguishes_local_blur(self):
        image = np.zeros((48, 64, 3), dtype=np.uint8)
        mask = np.zeros((48, 64), dtype=np.uint8)
        cv2.line(mask, (8, 24), (56, 24), 1, 3)
        image[mask > 0] = 255
        blurred = cv2.GaussianBlur(image, (11, 11), 3.0)

        self.assertGreater(
            labeled_string_sharpness(image, mask),
            labeled_string_sharpness(blurred, mask),
        )

    def test_directional_motion_blur_preserves_image_shape(self):
        image = np.zeros((32, 48, 3), dtype=np.uint8)
        image[:, 24] = 255
        blurred = apply_directional_motion_blur(image, 5, 0.0)

        self.assertEqual(blurred.shape, image.shape)
        self.assertEqual(blurred.dtype, image.dtype)
        self.assertFalse(np.array_equal(blurred, image))

    def test_validation_selection_balances_string_quality_and_presence(self):
        reliable = {
            "tolerant": {"f1": 0.55},
            "centerline": {"f1": 0.70},
            "image_presence": {"f1": 1.0},
            "negative_mean_false_positive_pixels": 0.0,
            "pixel": {"dice": 0.20},
        }
        false_positive_prone = {
            "tolerant": {"f1": 0.65},
            "centerline": {"f1": 0.60},
            "image_presence": {"f1": 0.50},
            "negative_mean_false_positive_pixels": 1000.0,
            "pixel": {"dice": 0.25},
        }
        self.assertGreater(
            balanced_validation_key(reliable),
            balanced_validation_key(false_positive_prone),
        )

    def test_centerline_f1_at_8_is_canonical_validation_metric(self):
        target = np.zeros((32, 48), dtype=np.uint8)
        cv2.line(target, (4, 8), (42, 24), 1, 3)
        metrics = metrics_at_threshold(
            [{
                "probability": target.astype(np.float32),
                "target": target,
                "image_path": "synthetic.jpg",
                "meta": letterbox_metadata(48, 32, 48, 32),
                "target_present": True,
                "target_polylines": [[[4, 8], [42, 24]]],
            }],
            threshold=0.5,
            tolerance_px=3,
            min_component_pixels=1,
        )
        self.assertEqual(metrics["centerline"]["metric"], CENTERLINE_METRIC)
        self.assertEqual(metrics["centerline"]["f1"], 1.0)
        self.assertEqual(metrics["max_components"], TRACKING_CONFIG.string_max_components)

    def test_strict_centerline_tolerances_and_matched_frame_distances(self):
        mask = np.zeros((32, 48), dtype=np.uint8)
        mask[10:13, 8:40] = 1
        sample = {
            "probability": mask.astype(np.float32), "target": mask,
            "image_path": "offset.jpg", "meta": letterbox_metadata(48, 32, 48, 32),
            "target_present": True, "target_polylines": [[[9, 14], [38, 14]]],
        }
        missed = {**sample, "probability": np.zeros_like(sample["probability"])}
        center = metrics_at_threshold([sample, missed], 0.5)["centerline"]
        self.assertEqual(center["matched_images"], 1)
        self.assertEqual(center["tolerances"]["2"]["f1"], 0.0)
        self.assertEqual(center["tolerances"]["4"]["recall"], 0.5)
        self.assertEqual(center["f1"], center["tolerances"]["8"]["f1"])
        self.assertGreaterEqual(center["chamfer_mean_px"], 3.0)
        self.assertLess(center["hd95_mean_px"], 4.0)

    def test_geometry_retains_annotated_segments_and_counts_negative_predictions(self):
        mask = np.zeros((40, 48), dtype=np.uint8)
        mask[10:13, 8:40] = 1
        sample = {
            "probability": mask.astype(np.float32),
            "target": mask,
            "image_path": "positive.jpg",
            "meta": letterbox_metadata(48, 40, 48, 40),
            "target_present": True,
            "target_polylines": [[[8, 11], [39, 11]], [[8, 30], [10, 30]]],
        }
        metrics = metrics_at_threshold([sample], threshold=0.5)
        self.assertEqual(metrics["pixel"]["dice"], 1.0)
        self.assertLess(metrics["centerline"]["recall"], 1.0)
        negative = {
            **sample,
            "target": np.zeros_like(mask),
            "image_path": "negative.jpg",
            "target_present": False,
            "target_polylines": [],
        }
        mask_only = {**sample, "image_path": "mask_only.jpg", "target_polylines": None}
        combined = metrics_at_threshold([sample, negative, mask_only], threshold=0.5)
        self.assertEqual(combined["centerline"]["target_samples"], metrics["centerline"]["target_samples"])
        self.assertEqual(combined["centerline"]["precision"], 0.5)
        self.assertEqual(combined["centerline"]["excluded_mask_only_images"], 1)
        self.assertEqual(combined["image_presence"]["fp"], 1)
        self.assertEqual(combined["image_presence"]["tp"], 2)

    def test_validation_selection_prefers_centerline_over_mask_f1(self):
        lower_mask_f1 = {
            "tolerant": {"f1": 0.99},
            "centerline": {"f1": 0.50},
            "image_presence": {"f1": 1.0},
            "negative_mean_false_positive_pixels": 0.0,
            "pixel": {"dice": 0.9},
        }
        higher_centerline_f1 = {
            "tolerant": {"f1": 0.80},
            "centerline": {"f1": 0.70},
            "image_presence": {"f1": 1.0},
            "negative_mean_false_positive_pixels": 0.0,
            "pixel": {"dice": 0.7},
        }
        self.assertGreater(balanced_validation_key(higher_centerline_f1), balanced_validation_key(lower_mask_f1))

    def test_validation_selection_uses_presence_for_near_tied_centerline(self):
        higher_centerline = {
            "tolerant": {"f1": 0.80},
            "centerline": {"f1": 0.801},
            "image_presence": {"f1": 0.90},
            "negative_mean_false_positive_pixels": 0.0,
            "pixel": {"dice": 0.7},
        }
        higher_presence = {
            **higher_centerline,
            "centerline": {"f1": 0.800},
            "image_presence": {"f1": 0.97},
        }
        self.assertTrue(validation_is_better(higher_presence, higher_centerline))

    def test_validation_selection_breaks_balanced_ties_with_negative_pixels(self):
        clean = {
            "tolerant": {"f1": 0.60},
            "image_presence": {"f1": 0.80},
            "negative_mean_false_positive_pixels": 0.0,
            "pixel": {"dice": 0.20},
        }
        noisy = {
            "tolerant": {"f1": 0.60},
            "image_presence": {"f1": 0.80},
            "negative_mean_false_positive_pixels": 50.0,
            "pixel": {"dice": 0.20},
        }
        self.assertGreater(balanced_validation_key(clean), balanced_validation_key(noisy))

    def test_dataset_mismatch_requires_explicit_opt_in(self):
        with self.assertRaisesRegex(RuntimeError, "allow-dataset-mismatch"):
            _check_dataset_manifest("training-hash", "evaluation-hash", False)

    def test_allowed_dataset_mismatch_is_recorded(self):
        matches, warning = _check_dataset_manifest("training-hash", "evaluation-hash", True)
        self.assertFalse(matches)
        self.assertIn("explicit cross-model comparison", warning)

    def test_evaluation_artifacts_are_versioned_for_noncanonical_runs(self):
        self.assertEqual(_artifact_suffix(True, "abcdef", None), "")
        self.assertEqual(_artifact_suffix(True, "abcdef", 0.8956), "_threshold_0p8956")
        self.assertEqual(
            _artifact_suffix(False, "abcdef0123456789", 0.5),
            "_external_abcdef012345_threshold_0p5",
        )

    def test_unet_preserves_spatial_shape(self):
        model = TinyUNet(base_channels=4)
        output = model(torch.zeros((1, 3, 64, 96), dtype=torch.float32))
        self.assertEqual(tuple(output.shape), (1, 1, 64, 96))

    def test_lraspp_preserves_spatial_shape_without_downloading_weights(self):
        model = build_string_model("lraspp_mobilenet_v3", pretrained_backbone=False)
        model.eval()
        with torch.inference_mode():
            output = model(torch.zeros((1, 3, 64, 96), dtype=torch.float32))
        self.assertEqual(tuple(output.shape), (1, 1, 64, 96))

    def test_mobilenet_fpn_preserves_spatial_shape_without_downloading_weights(self):
        model = build_string_model("mobilenet_v3_fpn", base_channels=8, pretrained_backbone=False)
        model.eval()
        with torch.inference_mode():
            output = model(torch.zeros((1, 3, 64, 96), dtype=torch.float32))
        self.assertEqual(tuple(output.shape), (1, 1, 64, 96))

    def test_mobilenet_fpn_keeps_small_batch_encoder_norms_frozen(self):
        model = build_string_model("mobilenet_v3_fpn", base_channels=8, pretrained_backbone=False)
        model.train()
        encoder_norms = [module for module in model.encoder.modules() if isinstance(module, torch.nn.BatchNorm2d)]
        self.assertTrue(encoder_norms)
        self.assertTrue(all(not module.training for module in encoder_norms))
        self.assertTrue(model.classifier.training)

    def test_checkpoint_geometry_controls_projection_both_ways(self):
        meta = letterbox_metadata(3840, 2160, 1088, 608)
        old = meta.for_model({"architecture": "mobilenet_v3_fpn"})
        current = meta.for_model({"target_geometry": PIXEL_CENTER_TARGET})
        first = np.array([[meta.pad_x, meta.pad_y]], np.float32)
        np.testing.assert_array_equal(old.to_source(first), [[0, 0]])
        self.assertEqual(restore_coordinates(first, current), [[1.28, 1.28]])
        for mapping in (old, current):
            np.testing.assert_allclose(mapping.to_target(mapping.to_source(first)), first, atol=1e-5)

    def test_pixel_center_round_trip_uses_actual_size_on_each_axis(self):
        meta = letterbox_metadata(20, 13, 10, 10)
        self.assertEqual((meta.resized_width, meta.resized_height, meta.pad_y), (10, 6, 2))
        points = np.array([[0, 2], [9, 7], [4, 0], [4, 9]])
        self.assertEqual(restore_coordinates(points, meta), [
            [0.5, 0.58], [18.5, 11.42], [8.5, 0.0], [8.5, 12.0],
        ])
        for w, h in [(3840, 2160), (1920, 1080), (721, 1281)]:
            meta = letterbox_metadata(w, h, 1088, 608)
            source = np.array([[0, 0], [w - 1, h - 1], [35.7, 77.2]], np.float32)
            np.testing.assert_allclose(meta.to_source(meta.to_target(source)), source, atol=0.0005)

    def test_target_stroke_is_symmetric_and_never_spills_into_padding(self):
        meta = letterbox_metadata(64, 32, 32, 32)
        annotation = {"image_size": [64, 32], "string_visibility": "partial",
                      "string_polylines_pixel": [[[4, 15.5], [59, 15.5]]]}
        mask = render_string_target(annotation, meta)
        np.testing.assert_array_equal(mask, mask[::-1])
        self.assertEqual(np.flatnonzero(mask[:, 16]).tolist(), [14, 15, 16, 17])
        annotation["string_polylines_pixel"] = [[[0, 0], [0, 0], [63, 0]]]
        mask = render_string_target(annotation, meta)
        self.assertFalse(mask[:8].any())
        self.assertTrue(mask[8].all())
        annotation["string_visibility"] = "not_visible"
        self.assertFalse(render_string_target(annotation, meta).any())

    def test_mask_only_annotation_uses_scaled_content_coordinates(self):
        meta = letterbox_metadata(100, 80, 50, 50)
        mask = render_string_target({
            "image_size": [100, 80], "string_visibility": "visible",
            "string_polylines_pixel": [],
            "string_mask_polygons_pixel": [[[25, 20], [75, 20], [75, 60], [25, 60]]],
        }, meta)
        self.assertEqual(mask.dtype, np.uint8)
        self.assertEqual(mask[25, 25], 1)
        self.assertEqual(mask[10, 25], 0)

    def test_restored_points_resample_the_same_probability_pixels(self):
        meta = letterbox_metadata(20, 13, 10, 10)
        probability = np.zeros((10, 10), np.float32)
        probability[7] = 1
        line = restore_coordinates(np.array([[0, 7], [9, 7]]), meta)
        support = polyline_probability_support(probability, meta, line, 0.5, thickness=1)
        self.assertEqual(support["mean"], 1.0)

    def test_perfect_prediction_has_perfect_metrics(self):
        target = np.zeros((32, 48), dtype=np.uint8)
        target[10:14, 8:40] = 1
        metrics = metrics_at_threshold(
            [{
                "probability": target.astype(np.float32),
                "target": target,
                "image_path": "sample.jpg",
                "meta": letterbox_metadata(48, 32, 48, 32),
                "target_present": True,
                "target_polylines": [[[8, 11], [39, 11]]],
            }],
            threshold=0.5,
            min_component_pixels=1,
        )
        self.assertEqual(metrics["pixel"]["dice"], 1.0)
        self.assertEqual(metrics["tolerant"]["f1"], 1.0)
        self.assertEqual(metrics["image_presence"]["f1"], 1.0)

    def test_loss_penalizes_hard_background_responses(self):
        target = torch.zeros((1, 1, 32, 32), dtype=torch.float32)
        clean_logits = torch.full_like(target, -8.0)
        false_string_logits = clean_logits.clone()
        false_string_logits[:, :, 15:17, 6:26] = 8.0
        clean_loss, clean_parts = focal_dice_loss(clean_logits, target)
        false_loss, false_parts = focal_dice_loss(false_string_logits, target)
        self.assertGreater(float(false_loss), float(clean_loss))
        self.assertGreater(false_parts["hard_negative"], clean_parts["hard_negative"])

    def test_hard_negative_term_does_not_suppress_positive_images(self):
        target = torch.zeros((1, 1, 32, 32), dtype=torch.float32)
        target[:, :, 15:17, 6:26] = 1.0
        _, parts = focal_dice_loss(torch.zeros_like(target), target)
        self.assertEqual(parts["hard_negative"], 0.0)

    def test_checkpoint_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            model = TinyUNet(base_channels=4)
            config = {"base_channels": 4, "input_width": 96, "input_height": 64}
            save_checkpoint(path, model, config, 0.4, 2, {"pixel": {"dice": 0.2}}, "abc")
            restored, checkpoint = load_checkpoint(path)
            self.assertIsInstance(restored, TinyUNet)
            self.assertEqual(checkpoint["format"], "yoyo_string_semantic_unet_v1")
            self.assertEqual(checkpoint["threshold"], 0.4)

    def test_semantic_mask_exports_reviewable_geometry(self):
        probability = np.zeros((64, 96), dtype=np.float32)
        probability[30:33, 20:76] = 0.9
        meta = LetterboxMeta(192, 128, 96, 64, 96, 64, 0, 0)
        result = semantic_mask_observation(probability, meta, threshold=0.8)
        self.assertIsNotNone(result)
        self.assertEqual(result["method"], "semantic_segmentation")
        self.assertTrue(result["needs_review"])
        self.assertGreaterEqual(len(result["points"]), 2)
        self.assertGreaterEqual(len(result["polygon"]), 3)

    def test_semantic_mask_hysteresis_grows_only_from_high_seed(self):
        probability = np.zeros((32, 64), dtype=np.float32)
        probability[15:18, 8:24] = 0.95  # seed-connected string
        probability[15:18, 24:40] = 0.45  # weak continuation
        probability[4:7, 44:58] = 0.45  # weak component without a seed
        meta = LetterboxMeta(64, 32, 64, 32, 64, 32, 0, 0)
        result = semantic_mask_observation(
            probability, meta, threshold=0.9, low_threshold=0.4,
            min_component_pixels=1,
        )
        self.assertIsNotNone(result)
        self.assertEqual(result["low_probability_threshold"], 0.4)
        # The selected geometry includes the weak continuation but excludes
        # the disconnected weak-only component.
        self.assertGreater(result["mask_area_target_px"], 16 * 3)
        self.assertLess(result["mask_area_target_px"], 40 * 3)

    def test_semantic_mask_hysteresis_rejects_invalid_threshold_order(self):
        probability = np.zeros((8, 8), dtype=np.float32)
        meta = LetterboxMeta(8, 8, 8, 8, 8, 8, 0, 0)
        with self.assertRaises(ValueError):
            semantic_mask_observation(probability, meta, threshold=0.5, low_threshold=0.6)

    def test_semantic_mask_polyline_point_limit_is_configurable(self):
        probability = np.zeros((64, 256), dtype=np.float32)
        probability[30:33, 8:248] = 0.9
        meta = LetterboxMeta(256, 64, 256, 64, 256, 64, 0, 0)
        result = semantic_mask_observation(
            probability,
            meta,
            threshold=0.8,
            min_component_pixels=1,
            max_polyline_points=8,
        )
        self.assertIsNotNone(result)
        self.assertLessEqual(len(result["points"]), 8)

    def test_semantic_mask_preserves_branched_skeleton_paths_within_limit(self):
        probability = np.zeros((80, 96), dtype=np.float32)
        cv2.line(probability, (48, 70), (48, 38), 0.95, 3)
        cv2.line(probability, (48, 38), (20, 12), 0.95, 3)
        cv2.line(probability, (48, 38), (76, 12), 0.95, 3)
        meta = LetterboxMeta(96, 80, 96, 80, 96, 80, 0, 0)

        result = semantic_mask_observation(
            probability,
            meta,
            threshold=0.8,
            min_component_pixels=1,
            max_components=2,
        )

        self.assertIsNotNone(result)
        self.assertEqual(result["component_count"], 1)
        self.assertEqual(result["polyline_count"], 2)
        self.assertEqual(len(result["polylines"]), 2)
        self.assertLessEqual(len(result["polylines"]), 2)

    def test_division_does_not_reject_component_inside_yoyo_body(self):
        probability = np.zeros((64, 96), dtype=np.float32)
        probability[43:53, 72:84] = 0.95
        meta = LetterboxMeta(96, 64, 96, 64, 96, 64, 0, 0)
        yoyo = {"center": [78, 48], "bbox": [70, 40, 86, 56]}
        result = semantic_mask_observation(
            probability,
            meta,
            threshold=0.8,
            yoyo=yoyo,
            yoyo_division="1A",
            min_component_pixels=1,
        )
        self.assertIsNotNone(result)

    def test_division_keeps_string_extending_outside_yoyo_body(self):
        probability = np.zeros((64, 96), dtype=np.float32)
        probability[47:50, 20:81] = 0.95
        meta = LetterboxMeta(96, 64, 96, 64, 96, 64, 0, 0)
        yoyo = {"center": [78, 48], "bbox": [70, 40, 86, 56]}
        result = semantic_mask_observation(
            probability,
            meta,
            threshold=0.8,
            yoyo=yoyo,
            yoyo_division="1A",
            min_component_pixels=1,
        )
        self.assertIsNotNone(result)
        self.assertLess(result["yoyo_body_overlap_fraction"], 0.60)

    def test_division_does_not_change_component_selection(self):
        probability = np.zeros((600, 1000), dtype=np.float32)
        probability[296:305, 820:901] = 0.95  # yoyo-side primary
        probability[296:305, 100:181] = 0.95  # direct wrist support
        probability[296:305, 210:401] = 0.95  # one-hop continuation
        probability[100:109, 100:181] = 0.95  # unrelated background
        meta = LetterboxMeta(1000, 600, 1000, 600, 1000, 600, 0, 0)
        yoyo = {"center": [900, 300], "bbox": [880, 280, 920, 320]}

        without_hands = semantic_mask_observation(
            probability,
            meta,
            threshold=0.8,
            yoyo=yoyo,
            yoyo_division="1A",
            min_component_pixels=1,
        )
        with_hands = semantic_mask_observation(
            probability,
            meta,
            threshold=0.8,
            yoyo=yoyo,
            yoyo_division="1A",
            min_component_pixels=1,
            hand_points=[[100.0, 300.0]],
        )
        capped = semantic_mask_observation(
            probability,
            meta,
            threshold=0.8,
            yoyo=yoyo,
            yoyo_division="1A",
            min_component_pixels=1,
            max_components=1,
            hand_points=[[100.0, 300.0]],
        )

        self.assertIsNotNone(without_hands)
        self.assertIsNotNone(with_hands)
        self.assertEqual(without_hands["component_count"], 4)
        self.assertEqual(with_hands["component_selection"], "confidence")
        self.assertEqual(with_hands["component_count"], 4)
        self.assertEqual(with_hands["hand_supported_component_count"], 0)
        self.assertIsNotNone(capped)
        self.assertEqual(capped["component_selection"], "confidence")
        self.assertEqual(capped["hand_supported_component_count"], 0)

    def test_far_component_is_kept_as_ambiguous(self):
        probability = np.zeros((64, 96), dtype=np.float32)
        probability[5:8, 5:35] = 0.95
        meta = LetterboxMeta(96, 64, 96, 64, 96, 64, 0, 0)
        yoyo = {"center": [80, 52], "bbox": [76, 48, 84, 56]}
        result = semantic_mask_observation(
            probability,
            meta,
            threshold=0.8,
            yoyo=yoyo,
            yoyo_division="1A",
            min_component_pixels=1,
        )
        self.assertIsNotNone(result)
        self.assertTrue(result["spatially_ambiguous"])
        self.assertFalse(result["anchored_to_yoyo"])


if __name__ == "__main__":
    unittest.main()
