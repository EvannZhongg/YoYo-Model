import fnmatch
import json
import unittest
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import av

from app import create_demo, run_video_tracking
from config import STRING_TRACKING_CONFIG, TRACKING_CONFIG
from workbench.commands import workbench_evaluate, workbench_train
from workbench.score_annotation import (
    ANCHOR_SOURCES,
    EXCLUSION_REASONS,
    MAJOR_PENALTIES,
    SCENE_TYPES,
    SCHEMA_VERSION,
    delete_score_annotation,
    list_score_annotations,
    load_score_annotation,
    load_score_annotation_session,
    resolve_score_video_source,
    save_score_annotation,
    source_timeline,
    validate_score_annotation,
)
from workbench.tracking import tracking_review_gallery


def write_score_video(path, pts, rate):
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=rate)
        stream.codec_context.width = stream.codec_context.height = 32
        stream.codec_context.time_base = 1 / rate
        for timestamp in pts:
            frame = av.VideoFrame(32, 32, "yuv420p")
            frame.pts = timestamp
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


SCORE_TIMELINE = {"first_pts": 0, "step_pts": 1, "time_base": [1, 50], "frame_count": 300}


class UnifiedWorkbenchTests(unittest.TestCase):
    def test_ui_exposes_unified_training_and_frame_tracking(self):
        config = create_demo().get_config_file()
        props = [component.get("props", {}) for component in config.get("components", [])]
        labels = {str(item.get("label", "")) for item in props}
        values = {str(item.get("value", "")) for item in props}

        self.assertIn("Unified Dataset", labels)
        self.assertIn("Temporal 组标注", labels)
        self.assertIn("Run Full Video Tracking", values)
        self.assertTrue(any("悠悠球计分标注" in value for value in values))

    def test_video_tracking_input_accepts_mp4_and_mov(self):
        config = create_demo().get_config_file()
        input_video = next(
            component["props"]
            for component in config.get("components", [])
            if component.get("props", {}).get("label") == "Input Video"
        )
        pattern = input_video["glob"]
        self.assertTrue(fnmatch.fnmatch("match.mp4", pattern))
        self.assertTrue(fnmatch.fnmatch("match.mov", pattern))
        self.assertTrue(fnmatch.fnmatch("match.MOV", pattern))
        self.assertFalse(fnmatch.fnmatch("match.avi", pattern))

    def test_score_timeline_uses_decoded_presentation_timestamps(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "contest.mp4"
            rate = Fraction(60000, 1001)
            write_score_video(path, range(8), rate)
            basis = source_timeline(path)
            self.assertEqual(basis["frame_count"], 8)
            self.assertEqual(basis["step_pts"] * Fraction(*basis["time_base"]), 1 / rate)

            pts = [0, 1, 3, 4, 8]
            write_score_video(path, pts, Fraction(50))
            basis = source_timeline(path)
            self.assertEqual(basis["frame_count"], len(pts))
            times = [p * Fraction(*basis["time_base"]) for p in basis["pts"]]
            self.assertEqual(times[:-1], [Fraction(p, 50) for p in pts])
            self.assertGreater(times[-1], times[-2])

    def test_score_frame_bounds_and_variable_timeline(self):
        document = {
            "schema_version": SCHEMA_VERSION,
            "video": {"source_path": "videos/contest.mp4", "timeline": {
                "time_base": [1, 1000], "frame_count": 3, "pts": [50, 70, 110, 130],
            }},
            "competition": {"division": "1A"},
            "annotator": {"judge": "judge1"},
            "events": [],
            "scene_intervals": [{"start_frame_index": 2, "end_frame_index": 3, "scene_type": "irrelevant_scene"}],
            "excluded_intervals": [],
            "serve_receive_events": [{
                "marker": {"track": "serve_receive", "type": "begin"},
                "timing": {"evidence_start_frame_index": 0, "anchor_frame_index": 1,
                           "evidence_end_frame_index": 2, "anchor_source": "manual"},
            }],
        }
        validate_score_annotation(document)
        timing = document["serve_receive_events"][0]["timing"]
        for invalid in (3, 2.0, True, -1):
            timing["evidence_end_frame_index"] = invalid
            with self.assertRaisesRegex(ValueError, "evidence_end"):
                validate_score_annotation(document)
        timing["evidence_end_frame_index"] = 2
        for pts in ([50, 70, 110], [50, 70, 70, 130], [50, 70, 110, 90]):
            document["video"]["timeline"]["pts"] = pts
            with self.assertRaisesRegex(ValueError, "timeline.pts"):
                validate_score_annotation(document)

    def test_score_annotation_disk_storage_round_trip_and_delete(self):
        document = {
            "schema_version": SCHEMA_VERSION,
            "serve_receive_events": [],
            "annotation_id": "annotation-1",
            "revision": 1,
            "video": {
                "timeline": SCORE_TIMELINE,
                "file_name": "contest.mp4",
                "browser_identity": "contest.mp4:12345:1700000000000",
                "source_path": "videos/contest.mp4",
            },
            "competition": {"division": "2A"},
            "annotator": {"judge": "judge2"},
            "scene_intervals": [{
                "scene_interval_id": "scene-1",
                "start_frame_index": 0,
                "end_frame_index": 125,
                "scene_type": "irrelevant_scene",
            }],
            "events": [],
            "excluded_intervals": [{
                "exclusion_id": "excluded-1",
                "start_frame_index": 200,
                "end_frame_index": 275,
                "reason": "defocus",
                "training_eligible": False,
            }],
            "created_at": "2026-07-26T00:00:00Z",
            "updated_at": "2026-07-26T00:00:01Z",
        }
        with TemporaryDirectory() as directory, patch(
            "workbench.score_annotation.SCORE_ANNOTATION_DIR", Path(directory) / "scores"
        ):
            saved = save_score_annotation(document)
            document["revision"] = 2
            document["updated_at"] = "2026-07-26T00:00:02Z"
            updated = save_score_annotation(json.dumps(document))
            loaded = load_score_annotation(document["video"]["browser_identity"])
            listed = list_score_annotations()

            self.assertEqual(saved["storage_key"], updated["storage_key"])
            self.assertEqual(loaded["document"]["revision"], 2)
            self.assertEqual(loaded["document"]["scene_intervals"][0]["scene_type"], "irrelevant_scene")
            self.assertFalse(loaded["document"]["excluded_intervals"][0]["training_eligible"])
            self.assertEqual(len(listed), 1)
            self.assertTrue(Path(updated["path"]).is_file())
            self.assertTrue(delete_score_annotation(updated["storage_key"]))
            self.assertEqual(list_score_annotations(), [])
            with self.assertRaisesRegex(ValueError, "invalid"):
                delete_score_annotation("../outside.json")

    def test_score_annotation_session_resolves_video_from_required_source_path(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            video_dir = root / "videos"
            video_dir.mkdir()
            video_path = video_dir / "contest.mp4"
            write_score_video(video_path, range(6), Fraction(50))
            modified_ms = int(video_path.stat().st_mtime * 1000)
            document = {
                "schema_version": SCHEMA_VERSION,
                "serve_receive_events": [],
                "annotation_id": "annotation-source",
                "revision": 1,
                "video": {
                    "timeline": source_timeline(video_path),
                    "file_name": video_path.name,
                    "file_size_bytes": video_path.stat().st_size,
                    "last_modified_ms": modified_ms,
                    "browser_identity": f"{video_path.name}:{video_path.stat().st_size}:{modified_ms}",
                    "source_path": "videos/contest.mp4",
                },
                "competition": {"division": "1A"},
                "annotator": {"judge": "judge1"},
                "scene_intervals": [],
                "events": [],
                "excluded_intervals": [],
            }
            with (
                patch("workbench.score_annotation.BASE_DIR", root),
                patch("workbench.score_annotation.SCORE_VIDEO_DIRS", (video_dir,)),
                patch("workbench.score_annotation.SCORE_ANNOTATION_DIR", root / "scores"),
                patch("workbench.score_annotation.gr.set_static_paths") as set_static_paths,
            ):
                saved = save_score_annotation(document)
                self.assertEqual(
                    resolve_score_video_source(document["video"]),
                    {"source_path": "videos/contest.mp4", "timeline": document["video"]["timeline"]},
                )
                session = load_score_annotation_session(saved["storage_key"])
                video_path.write_bytes(b"changed video")
                with self.assertRaisesRegex(ValueError, "源视频已变更"):
                    load_score_annotation_session(saved["storage_key"])

            self.assertEqual(Path(session["video_path"]), video_path.resolve())
            set_static_paths.assert_called_once_with(paths=[video_path.resolve()])

    def test_score_annotation_requires_managed_video_source_path(self):
        document = {
            "schema_version": SCHEMA_VERSION,
            "serve_receive_events": [],
            "video": {},
            "competition": {"division": "1A"},
            "annotator": {"judge": "judge1"},
            "scene_intervals": [],
            "events": [],
        }
        with self.assertRaisesRegex(ValueError, "video.source_path is required"):
            validate_score_annotation(document)
        document["video"]["source_path"] = "../outside.mp4"
        with self.assertRaisesRegex(ValueError, "invalid video.source_path"):
            validate_score_annotation(document)

    def test_score_annotation_schema_accepts_complete_overlapping_intervals(self):
        document = {
            "schema_version": SCHEMA_VERSION,
            "serve_receive_events": [],
            "excluded_intervals": [],
            "video": {"timeline": SCORE_TIMELINE, "source_path": "videos/contest.mp4"},
            "competition": {"division": "1A"},
            "annotator": {"judge": "judge1"},
            "scene_intervals": [{
                "scene_interval_id": "scene-1",
                "start_frame_index": 0,
                "end_frame_index": 50,
                "scene_type": "player_entry_exit",
            }],
            "events": [
                {
                    "label": {"family": "positive", "score_delta": 7},
                    "timing": {"evidence_start_frame_index": 50, "anchor_frame_index": 125, "evidence_end_frame_index": 150, "anchor_source": "manual"},
                },
                {
                    "label": {"family": "major_penalty", "penalty_type": "disassembly", "score_delta": -5},
                    "timing": {"evidence_start_frame_index": 140, "anchor_frame_index": 160, "evidence_end_frame_index": 200, "anchor_source": "evidence_end_default"},
                },
            ],
        }

        validate_score_annotation(document)
        self.assertEqual(MAJOR_PENALTIES["restart"]["score_delta"], -1)
        self.assertEqual(MAJOR_PENALTIES["discard"]["score_delta"], -3)
        self.assertEqual(ANCHOR_SOURCES, ("evidence_end_default", "manual"))
        self.assertEqual(SCENE_TYPES, ("irrelevant_scene", "player_entry_exit"))
        self.assertEqual(EXCLUSION_REASONS, ("defocus", "occlusion", "corrupted_frames", "other"))

    def test_score_annotation_schema_validates_training_exclusions(self):
        document = {
            "schema_version": SCHEMA_VERSION,
            "serve_receive_events": [],
            "video": {"timeline": SCORE_TIMELINE, "source_path": "videos/contest.mp4"},
            "competition": {"division": "1A"},
            "annotator": {"judge": "judge1"},
            "scene_intervals": [],
            "events": [],
            "excluded_intervals": [{
                "exclusion_id": "excluded-1",
                "start_frame_index": 50,
                "end_frame_index": 100,
                "reason": "defocus",
                "training_eligible": False,
            }],
        }

        validate_score_annotation(document)
        document["excluded_intervals"][0]["training_eligible"] = True
        with self.assertRaisesRegex(ValueError, "training_eligible"):
            validate_score_annotation(document)
        document["excluded_intervals"][0]["training_eligible"] = False
        document["excluded_intervals"][0]["end_frame_index"] = 50
        with self.assertRaisesRegex(ValueError, "start_frame_index < end_frame_index"):
            validate_score_annotation(document)

    def test_score_annotation_schema_validates_scene_intervals(self):
        document = {
            "schema_version": SCHEMA_VERSION,
            "serve_receive_events": [],
            "video": {"timeline": SCORE_TIMELINE, "source_path": "videos/contest.mp4"},
            "competition": {"division": "1A"},
            "annotator": {"judge": "judge1"},
            "events": [],
            "scene_intervals": [{
                "scene_interval_id": "scene-1",
                "start_frame_index": 50,
                "end_frame_index": 100,
                "scene_type": "player_entry_exit",
            }],
            "excluded_intervals": [],
        }

        validate_score_annotation(document)
        document["scene_intervals"][0]["scene_type"] = "sponsor_page"
        with self.assertRaisesRegex(ValueError, "scene_type"):
            validate_score_annotation(document)
        document["scene_intervals"][0]["scene_type"] = "irrelevant_scene"
        document["scene_intervals"][0]["end_frame_index"] = 50
        with self.assertRaisesRegex(ValueError, "start_frame_index < end_frame_index"):
            validate_score_annotation(document)

    def test_score_annotation_schema_rejects_anchor_outside_evidence(self):
        document = {
            "schema_version": SCHEMA_VERSION,
            "serve_receive_events": [],
            "video": {"timeline": SCORE_TIMELINE, "source_path": "videos/contest.mp4"},
            "competition": {"division": "5A"},
            "annotator": {"judge": "judge1"},
            "scene_intervals": [],
            "events": [{
                "label": {"family": "negative", "score_delta": -2},
                "timing": {"evidence_start_frame_index": 150, "anchor_frame_index": 100, "evidence_end_frame_index": 200},
            }],
        }

        with self.assertRaisesRegex(ValueError, "evidence_start"):
            validate_score_annotation(document)

    def test_score_annotation_schema_rejects_invalid_anchor_source(self):
        document = {
            "schema_version": SCHEMA_VERSION,
            "serve_receive_events": [],
            "video": {"timeline": SCORE_TIMELINE, "source_path": "videos/contest.mp4"},
            "competition": {"division": "1A"},
            "annotator": {"judge": "judge1"},
            "scene_intervals": [],
            "events": [{
                "label": {"family": "positive", "score_delta": 2},
                "timing": {
                    "evidence_start_frame_index": 50,
                    "anchor_frame_index": 100,
                    "evidence_end_frame_index": 100,
                    "anchor_source": "automatic",
                },
            }],
        }

        with self.assertRaisesRegex(ValueError, "anchor_source"):
            validate_score_annotation(document)

        del document["events"][0]["timing"]["anchor_source"]
        with self.assertRaisesRegex(ValueError, "anchor_source"):
            validate_score_annotation(document)

    @patch("app._tracking_review_gallery", return_value=[])
    @patch("app.track_video")
    def test_tracking_forwards_configured_frame_models(self, track_video, _gallery):
        track_video.return_value = {
            "frame_count": 12,
            "output_video": "tracked.mp4",
            "metadata_jsonl": "frames.jsonl",
            "run_manifest": "run.json",
            "review_sheet": "review.jpg",
            "run_dir": "run",
            "bad_case_counts": {},
            "string_geometry_counts": {"hand_supported_observation_frames": 4},
            "string_model": "semantic:model.pt",
            "string_inference_frame_count": 3,
            "orientation_model": "orientation.pt",
            "orientation_inference_frame_count": 2,
            "orientation_summary": {"label": "horizontal"},
            "tracking_loop_fps": 4.5,
            "output_width": 1920,
            "output_height": 1080,
            "weights": "detector.pt",
        }

        outputs = run_video_tracking(
            "input.mov", "detector.pt", "runs/tracking", 0.25, 0.7, 1280, "cuda",
            False, "rtmpose.onnx", True, "string.pt", 0.2, 2.0, 10.0,
            "1A", True, "orientation.pt", 5.0, 1920,
        )

        self.assertEqual(len(outputs), 11)
        self.assertEqual(outputs[0], "tracked.mp4")
        self.assertEqual(outputs[1], "frames.jsonl")
        self.assertEqual(outputs[2], "run.json")
        self.assertIn("Semantic inference frames: 3", outputs[-1])
        kwargs = track_video.call_args.kwargs
        self.assertEqual(kwargs["source_video_path"], "input.mov")
        self.assertEqual(kwargs["string_inference_fps"], 10.0)
        self.assertEqual(kwargs["orientation_inference_fps"], 5.0)
        self.assertTrue(kwargs["enable_orientation_model"])
        self.assertEqual(kwargs["visualization_max_width"], 1920)

        track_video.reset_mock()
        run_video_tracking(
            "input.mp4", "detector.pt", "runs/tracking", 0.25, 0.7, 1280, "cuda",
            False, "rtmpose.onnx", True, str(STRING_TRACKING_CONFIG.weights_path), 0.2, 2.0, 10.0,
            "1A", True, "orientation.pt", 5.0, 1920,
        )
        default_kwargs = track_video.call_args.kwargs
        self.assertEqual(
            default_kwargs["string_color_semantic_prefilter"],
            TRACKING_CONFIG.string_color_semantic_prefilter,
        )
        self.assertEqual(TRACKING_CONFIG.string_color_probability_min_mean, 0.70)

    def test_tracking_without_video_returns_empty_output(self):
        outputs = run_video_tracking(
            None, "detector.pt", "runs/tracking", 0.25, 0.7, 1280, "cpu",
            False, "", False, "", 0.2, 1.0, 10.0,
            "unknown", False, "", 5.0, 1920,
        )

        self.assertEqual(len(outputs), 11)
        self.assertEqual(outputs[4], [])
        self.assertIn("No video provided", outputs[-1])

    @patch("workbench.commands._run_workbench_command", return_value="ok")
    def test_orientation_training_uses_independent_entry_point(self, run_command):
        with TemporaryDirectory() as directory:
            dataset = Path(directory) / "dataset"
            dataset.mkdir()
            (dataset / "manifest.json").write_text('{"dataset_id":"dataset-123"}', encoding="utf-8")
            for variant in ("three", "four"):
                result = workbench_train(str(dataset), str(Path(directory) / "runs"), f"orientation_{variant}", 3, "cpu")
                self.assertEqual(result, "ok")
                args = run_command.call_args.args[0]
                self.assertIn("cli.training.train_orientation", args)
                self.assertEqual(Path(args[args.index("--view-manifest") + 1]).parent.name, f"orientation_roi_{variant}")

    @patch("workbench.commands._run_workbench_command", return_value="ok")
    def test_string_training_uses_canonical_string_view(self, run_command):
        with TemporaryDirectory() as directory:
            dataset = Path(directory) / "dataset"
            dataset.mkdir()
            (dataset / "manifest.json").write_text('{"dataset_id":"dataset-123"}', encoding="utf-8")
            result = workbench_train(str(dataset), str(Path(directory) / "runs"), "string_tracking", 5, "cpu")

        self.assertEqual(result, "ok")
        args = run_command.call_args.args[0]
        self.assertIn("cli.training.train_string", args)
        self.assertEqual(args[args.index("--name") + 1], "dataset-123_semantic_string")
        self.assertEqual(Path(args[args.index("--dataset-dir") + 1]).name, "string_segmentation")
        self.assertEqual(args[args.index("--epochs") + 1], "5")
        self.assertEqual(args[args.index("--device") + 1], "cpu")

    @patch("workbench.commands._run_workbench_command", return_value="ok")
    def test_evaluation_uses_manifest_task_evaluator(self, run_command):
        with TemporaryDirectory() as directory:
            run = Path(directory) / "run"
            run.mkdir()
            for task, evaluator in (
                ("orientation", "cli.training.evaluate"),
                ("detection", "cli.training.evaluate"),
                ("binary_semantic_segmentation", "cli.training.evaluate"),
            ):
                with self.subTest(task=task):
                    (run / "run_manifest.json").write_text(json.dumps({"task": task}), encoding="utf-8")
                    self.assertEqual(workbench_evaluate(str(run), "cpu"), "ok")
                    self.assertEqual(run_command.call_args.args[0][:3], ["-m", evaluator, str(run)])

    def test_tracking_gallery_uses_frame_index(self):
        with TemporaryDirectory() as directory:
            run = Path(directory)
            review = run / "review_frames"
            review.mkdir()
            image = review / "frame_10.jpg"
            image.write_bytes(b"image")
            (run / "tracking_review_index.json").write_text(
                json.dumps([{"frame": {"frame_index": 10, "timestamp_s": 0.2}, "image": str(image)}]),
                encoding="utf-8",
            )

            gallery = tracking_review_gallery(run)

        self.assertEqual(len(gallery), 1)
        self.assertIn("f10", gallery[0][1])


if __name__ == "__main__":
    unittest.main()
