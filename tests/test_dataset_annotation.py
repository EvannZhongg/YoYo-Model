import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image

from workbench.annotation_editor import DATASET_ANNOTATION_JS
from helpers import make_annotation_dataset, make_consecutive_dataset
from workbench.dataset_annotation import (
    REVIEW_MAP_FILENAME,
    list_annotation_datasets,
    load_annotation_sample,
    open_annotation_dataset,
    save_annotation_sample,
    set_all_annotation_samples_reviewed,
    set_annotation_sample_reviewed,
)


class DatasetAnnotationWorkbenchTests(unittest.TestCase):
    def test_presentation_options_are_rebuilt_for_trick_orientation(self):
        self.assertIn("presentation.replaceChildren", DATASET_ANNOTATION_JS)
        self.assertIn('normal:["frontal","edge_vertical"]', DATASET_ANNOTATION_JS)
        self.assertIn('horizontal:["edge_horizontal"]', DATASET_ANNOTATION_JS)
        self.assertIn('not_applicable:["unknown"]', DATASET_ANNOTATION_JS)

    def test_lists_only_current_json_annotation_datasets(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            dataset, _ = make_annotation_dataset(root)
            derived = root / "derived"
            (derived / "labels").mkdir(parents=True)
            (derived / "images").mkdir()
            (derived / "labels" / "frame.txt").write_text("0 0.5 0.5 0.1 0.1", encoding="utf-8")
            with patch("workbench.dataset_annotation.DATASETS_DIR", root):
                self.assertEqual(list_annotation_datasets(), [{"name": "review_set", "path": str(dataset.resolve())}])

    def test_lists_every_annotation_dataset_under_datasets_root(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            first, _ = make_annotation_dataset(root, "alpha")
            second, _ = make_annotation_dataset(root, "second")
            make_annotation_dataset(root / "experiments", "nested")
            with patch("workbench.dataset_annotation.DATASETS_DIR", root):
                self.assertEqual(
                    list_annotation_datasets(),
                    [
                        {"name": "alpha", "path": str(first.resolve())},
                        {"name": "second", "path": str(second.resolve())},
                    ],
                )

    def test_excludes_datasets_with_consecutive_group_mapping(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            regular, _ = make_annotation_dataset(root, "regular")
            consecutive, _ = make_consecutive_dataset(root)
            with patch("workbench.dataset_annotation.DATASETS_DIR", root):
                self.assertEqual(
                    list_annotation_datasets(),
                    [{"name": regular.name, "path": str(regular.resolve())}],
                )
            self.assertTrue((consecutive / "consecutive_groups.json").is_file())

    def test_open_and_load_expose_every_image_label_pair(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            dataset, key = make_annotation_dataset(root)
            with (
                patch("workbench.dataset_annotation.DATASETS_DIR", root),
                patch("workbench.dataset_annotation.gr.set_static_paths"),
            ):
                opened = open_annotation_dataset(str(dataset))
                loaded = load_annotation_sample(str(dataset), key)

            self.assertEqual(opened["sample_count"], 1)
            self.assertEqual(opened["samples"][0]["key"], key)
            self.assertEqual(Path(loaded["image_path"]).name, "frame-001.jpg")

    def test_load_prefers_dataset_owned_image_over_external_source(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            dataset, key = make_annotation_dataset(root)
            label_path = dataset / "canonical" / "labels" / key
            canonical_image = dataset / "canonical" / "images" / "performer-01" / "frame-001.jpg"
            external_image = root / "annotation_archive" / "frame-001.jpg"
            external_image.parent.mkdir()
            Image.new("RGB", (400, 200), "black").save(external_image)
            document = json.loads(label_path.read_text(encoding="utf-8"))
            document["source_image"] = str(external_image)
            label_path.write_text(json.dumps(document), encoding="utf-8")

            with (
                patch("workbench.dataset_annotation.DATASETS_DIR", root),
                patch("workbench.dataset_annotation.gr.set_static_paths") as set_static_paths,
            ):
                loaded = load_annotation_sample(str(dataset), key)

            self.assertEqual(Path(loaded["image_path"]), canonical_image.resolve())
            set_static_paths.assert_called_once_with(paths=[dataset / "canonical" / "images"])

    def test_review_status_uses_separate_mapping_without_changing_label(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            dataset, key = make_annotation_dataset(root)
            review_path = root / REVIEW_MAP_FILENAME
            label_path = dataset / "canonical" / "labels" / key
            label_before = label_path.read_bytes()
            with (
                patch("workbench.dataset_annotation.DATASETS_DIR", root),
                patch("workbench.dataset_annotation.REVIEW_MAP_PATH", review_path),
            ):
                result = set_annotation_sample_reviewed(str(dataset), key, "reviewer-1")
                opened = open_annotation_dataset(str(dataset))

            self.assertTrue(result["reviewed"])
            self.assertTrue(opened["samples"][0]["reviewed"])
            self.assertEqual(opened["reviewed_count"], 1)
            self.assertEqual(label_path.read_bytes(), label_before)
            self.assertFalse((dataset / REVIEW_MAP_FILENAME).exists())
            review_map = json.loads(review_path.read_text(encoding="utf-8"))
            self.assertEqual(review_map["datasets"]["review_set"]["samples"][key]["reviewer"], "reviewer-1")

    def test_label_change_invalidates_separate_review_status(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            dataset, key = make_annotation_dataset(root)
            review_path = root / REVIEW_MAP_FILENAME
            label_path = dataset / "canonical" / "labels" / key
            with (
                patch("workbench.dataset_annotation.DATASETS_DIR", root),
                patch("workbench.dataset_annotation.REVIEW_MAP_PATH", review_path),
            ):
                set_annotation_sample_reviewed(str(dataset), key, "reviewer-1")
                document = json.loads(label_path.read_text(encoding="utf-8"))
                label_path.write_text(json.dumps(document), encoding="utf-8")
                opened = open_annotation_dataset(str(dataset))

            self.assertFalse(opened["samples"][0]["reviewed"])

    def test_bulk_review_rebinds_current_label_revision_without_changing_label(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            dataset, key = make_annotation_dataset(root)
            review_path = root / REVIEW_MAP_FILENAME
            label_path = dataset / "canonical" / "labels" / key
            label_before = label_path.read_bytes()
            with (
                patch("workbench.dataset_annotation.DATASETS_DIR", root),
                patch("workbench.dataset_annotation.REVIEW_MAP_PATH", review_path),
            ):
                first = set_all_annotation_samples_reviewed(str(dataset), "bulk-reviewer")
                second = set_all_annotation_samples_reviewed(str(dataset), "bulk-reviewer")
                opened = open_annotation_dataset(str(dataset))

            self.assertEqual(first["updated_count"], 1)
            self.assertEqual(second["updated_count"], 0)
            self.assertEqual(first["reviewed_count"], 1)
            self.assertEqual(opened["reviewed_count"], 1)
            self.assertEqual(label_path.read_bytes(), label_before)

    def test_saving_annotation_removes_prior_review_mapping(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            dataset, key = make_annotation_dataset(root)
            review_path = root / REVIEW_MAP_FILENAME
            edit = {
                "active_yoyo": {
                    "visibility": "visible",
                    "trick_orientation": "normal",
                    "bbox_pixel": [100, 50, 140, 90],
                    "presentation_orientation": "frontal",
                    "bbox_review_status": "reviewed",
                },
                "backup_yoyos": [],
                "string_visibility": "partial",
                "string_polylines_pixel": [[[10, 20], [30, 40]]],
                "string_review_status": "approved",
            }
            with (
                patch("workbench.dataset_annotation.DATASETS_DIR", root),
                patch("workbench.dataset_annotation.REVIEW_MAP_PATH", review_path),
            ):
                set_annotation_sample_reviewed(str(dataset), key, "reviewer-1")
                save_annotation_sample(str(dataset), key, edit)

            review_map = json.loads(review_path.read_text(encoding="utf-8"))
            self.assertNotIn("review_set", review_map["datasets"])

    def test_save_preserves_pixel_geometry_and_references_strokes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            dataset, key = make_annotation_dataset(root)
            edit = {
                "active_yoyo": {
                    "visibility": "visible",
                    "trick_orientation": "horizontal",
                    "presentation_orientation": "edge_horizontal",
                    "bbox_pixel": [200, 25, 300, 75],
                    "bbox_review_status": "reviewed",
                },
                "backup_yoyos": [],
                "string_visibility": "visible",
                "string_polylines_pixel": [[[40, 20], [200, 100], [360, 180]]],
                "string_review_status": "approved",
                "reviewer": "tester",
            }
            with patch("workbench.dataset_annotation.DATASETS_DIR", root):
                result = save_annotation_sample(str(dataset), key, edit)

            annotation = result["annotation"]
            self.assertEqual(annotation["active_yoyo"]["bbox_pixel"], [200.0, 25.0, 300.0, 75.0])
            self.assertEqual(annotation["active_yoyo"]["trick_orientation"], "horizontal")
            self.assertEqual(annotation["active_yoyo"]["presentation_orientation"], "edge_horizontal")
            self.assertEqual(annotation["string_polylines_pixel"], edit["string_polylines_pixel"])
            self.assertEqual(annotation["string_path"]["paths"][0]["line_index"], 0)
            self.assertEqual(annotation["string_path"]["reconstruction_status"], "partial")
            self.assertEqual(annotation["string_mask_polygons_pixel"], [])
            self.assertEqual(annotation["string_path"]["paths"][0]["edges"][0]["evidence"], "observed")
            self.assertEqual(annotation["workbench_edits"][-1]["actor"], "tester")
            self.assertIn("active_yoyo", annotation["workbench_edits"][-1]["fields"])

    def test_incomplete_edit_preserves_label(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            dataset, key = make_annotation_dataset(root)
            path = dataset / "canonical" / "labels" / key
            original = path.read_bytes()
            with patch("workbench.dataset_annotation.DATASETS_DIR", root):
                for edit in ({}, {"active_yoyo": {}}, {"string_visibility": "not_visible"}):
                    with self.assertRaises(ValueError):
                        save_annotation_sample(str(dataset), key, edit)
                    self.assertEqual(original, path.read_bytes())

    def test_save_rejects_invalid_trick_orientation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            dataset, key = make_annotation_dataset(root)
            edit = {
                "active_yoyo": {
                    "visibility": "visible",
                    "trick_orientation": "unknown",
                    "bbox_pixel": [100, 50, 140, 90],
                    "presentation_orientation": "frontal",
                    "bbox_review_status": "reviewed",
                },
                "backup_yoyos": [],
                "string_visibility": "partial",
                "string_polylines_pixel": [[[10, 20], [30, 40]]],
                "string_review_status": "approved",
            }
            with patch("workbench.dataset_annotation.DATASETS_DIR", root):
                with self.assertRaisesRegex(ValueError, "invalid trick orientation"):
                    save_annotation_sample(str(dataset), key, edit)

    def test_save_rejects_invalid_presentation_orientation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            dataset, key = make_annotation_dataset(root)
            edit = {
                "active_yoyo": {
                    "visibility": "visible",
                    "trick_orientation": "normal",
                    "presentation_orientation": "diagonal",
                    "bbox_pixel": [100, 50, 140, 90],
                    "bbox_review_status": "reviewed",
                },
                "backup_yoyos": [],
                "string_visibility": "partial",
                "string_polylines_pixel": [[[10, 20], [30, 40]]],
                "string_review_status": "approved",
            }
            with patch("workbench.dataset_annotation.DATASETS_DIR", root):
                with self.assertRaisesRegex(ValueError, "invalid presentation orientation"):
                    save_annotation_sample(str(dataset), key, edit)

    def test_save_rejects_presentation_orientation_mismatch(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            dataset, key = make_annotation_dataset(root)
            edit = {
                "active_yoyo": {
                    "visibility": "visible",
                    "trick_orientation": "horizontal",
                    "presentation_orientation": "edge_vertical",
                    "bbox_pixel": [100, 50, 140, 90],
                    "bbox_review_status": "reviewed",
                },
                "backup_yoyos": [],
                "string_visibility": "partial",
                "string_polylines_pixel": [[[10, 20], [30, 40]]],
                "string_review_status": "approved",
            }
            with patch("workbench.dataset_annotation.DATASETS_DIR", root):
                with self.assertRaisesRegex(ValueError, "does not match"):
                    save_annotation_sample(str(dataset), key, edit)

    def test_save_rejects_geometry_outside_original_image(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            dataset, key = make_annotation_dataset(root)
            edit = {
                "active_yoyo": {
                    "visibility": "visible",
                    "trick_orientation": "normal",
                    "bbox_pixel": [10, 10, 401, 100],
                    "presentation_orientation": "frontal",
                    "bbox_review_status": "reviewed",
                },
                "backup_yoyos": [],
                "string_visibility": "not_visible",
                "string_polylines_pixel": [],
                "string_review_status": "reviewed",
            }
            with patch("workbench.dataset_annotation.DATASETS_DIR", root):
                with self.assertRaisesRegex(ValueError, "outside the image"):
                    save_annotation_sample(str(dataset), key, edit)

    def test_not_visible_yoyo_requires_reason_and_clears_bbox(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            dataset, key = make_annotation_dataset(root)
            edit = {
                "active_yoyo": {
                    "visibility": "not_visible",
                    "not_visible_reason": "occluded",
                    "trick_orientation": "normal",
                    "bbox_pixel": [100, 50, 140, 90],
                    "presentation_orientation": "frontal",
                    "bbox_review_status": "reviewed",
                },
                "backup_yoyos": [],
                "string_visibility": "not_visible",
                "string_polylines_pixel": [],
                "string_review_status": "reviewed",
            }
            with patch("workbench.dataset_annotation.DATASETS_DIR", root):
                result = save_annotation_sample(str(dataset), key, edit)
            self.assertEqual(result["annotation"]["active_yoyo"]["visibility"], "not_visible")
            self.assertEqual(result["annotation"]["active_yoyo"]["not_visible_reason"], "occluded")
            self.assertIsNone(result["annotation"]["active_yoyo"]["bbox_pixel"])

    def test_uncertain_yoyo_can_be_manually_verified_without_changing_label(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            dataset, key = make_annotation_dataset(root)
            label = dataset / "canonical" / "labels" / key
            document = json.loads(label.read_text(encoding="utf-8"))
            document["active_yoyo"]["visibility"] = "uncertain"
            document["active_yoyo"]["not_visible_reason"] = None
            document["active_yoyo"]["bbox_review_status"] = "needs_review"
            label.write_text(json.dumps(document), encoding="utf-8")
            with (
                patch("workbench.dataset_annotation.DATASETS_DIR", root),
                patch("workbench.dataset_annotation.REVIEW_MAP_PATH", root / REVIEW_MAP_FILENAME),
            ):
                result = set_annotation_sample_reviewed(str(dataset), key, "reviewer")
                loaded = load_annotation_sample(str(dataset), key)

            self.assertTrue(result["reviewed"])
            self.assertTrue(loaded["reviewed"])
            self.assertEqual(loaded["annotation"]["active_yoyo"]["visibility"], "uncertain")
            self.assertEqual(loaded["annotation"]["active_yoyo"]["bbox_review_status"], "needs_review")


if __name__ == "__main__":
    unittest.main()
