import importlib.util
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np

from workbench import dataset_annotation as base
from workbench.temporal_annotation import set_temporal_group_reviewed


def skill_script(skill, name):
    path = Path(__file__).parents[1] / "skills" / skill / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


extractor = skill_script("extract-yoyo-temporal-dataset", "extract_temporal_groups")
merger = skill_script("merge-yoyo-temporal-dataset", "merge_temporal_dataset")


class MergeTemporalDatasetTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        datasets = root / "datasets"
        self.source = datasets / "batch"
        self.target = datasets / "1Ayoyo_temporal"
        self.review_map = root / "workbench_state" / "dataset_review_status.json"
        paths = patch.multiple(base, DATASETS_DIR=datasets, REVIEW_MAP_PATH=self.review_map)
        paths.start()
        self.addCleanup(paths.stop)
        video = root / "source.avi"
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 25, (64, 48))
        try:
            for index in range(10):
                writer.write(np.full((48, 64, 3), 20 * index, dtype=np.uint8))
        finally:
            writer.release()
        self.args = ["--videos", str(video), "--output", str(self.source), "--groups", "2", "--reference-dataset", ""]
        extractor.extract(extractor.parse_args(self.args))
        group = json.loads((self.source / "consecutive_groups.json").read_text())["groups"][0]
        self.keys = [frame["sample_key"] for frame in group["frames"][::2]]
        for key in self.keys:
            base.set_annotation_sample_reviewed(str(self.source), key, "reviewer", confirmed=True)
        set_temporal_group_reviewed(str(self.source), group["group_id"], "reviewer")

    def test_merge_into_empty_target_preserves_reviewed_subset(self):
        self.target.mkdir()
        result = merger.merge(self.source, self.target)
        self.assertEqual((result["group_count"], result["sample_count"]), (1, 3))
        self.assertFalse((self.target / "temporal_review.json").exists())
        groups = json.loads((self.target / "consecutive_groups.json").read_text())["groups"]
        self.assertEqual([f["frame_index"] for f in groups[0]["frames"]], [0, 2, 4])
        samples = base._dataset_reviews(base._read_review_map(), self.target)
        self.assertEqual(set(samples), set(self.keys))
        for key in self.keys:
            label = self.target / "canonical" / "labels" / key
            self.assertTrue(base._review_summary(label, samples[key])["reviewed"])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            merger.merge(self.source, self.target)

    def test_stale_frame_stops_merge(self):
        label = self.source / "canonical" / "labels" / self.keys[0]
        label.write_bytes(label.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "stale"):
            merger.merge(self.source, self.target)
        self.assertFalse(self.target.exists())

    def test_map_write_failure_restores_target(self):
        original = self.review_map.read_bytes()
        replace = os.replace

        def fail_review(src, dst):
            if dst == self.review_map:
                raise OSError("review write failed")
            replace(src, dst)

        with patch.object(merger.os, "replace", side_effect=fail_review):
            for exists in (False, True):
                if exists:
                    self.target.mkdir()
                with self.assertRaisesRegex(OSError, "review write failed"):
                    merger.merge(self.source, self.target)
                self.assertEqual(self.target.exists(), exists)
                self.assertEqual(list(self.target.glob("*")), [])
                self.assertEqual(self.review_map.read_bytes(), original)

    def test_unresolved_reference_blocks_extraction(self):
        manifest = {"records": [{"canonical_label": "missing.json"}]}
        (self.source / "manifest.json").write_text(json.dumps(manifest))
        with self.assertRaises(FileNotFoundError):
            extractor.load_reference_provenance([self.source])

    def test_sampling_constraints(self):
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            extractor.parse_args([*self.args, "--frames-per-group", "2"])
        self.assertEqual(extractor.choose_starts(1000000, 5, 2, "hash", {("hash", 0)}), [1, 999995])


if __name__ == "__main__":
    unittest.main()
