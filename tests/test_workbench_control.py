import asyncio
import contextlib
import inspect
import io
import json
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from cli.workbench import main
from helpers import make_annotation_dataset
from workbench.control import call_operation
from workbench.server import threaded_server_functions


class ServerCallbackTests(unittest.IsolatedAsyncioTestCase):
    async def test_dataset_html_callback_preserves_payload_and_result(self):
        import gradio as gr
        import httpx
        from workbench.dataset_annotation import dataset_annotation_component_kwargs

        with TemporaryDirectory() as directory:
            root = Path(directory)
            dataset, key = make_annotation_dataset(root)
            with gr.Blocks() as demo:
                component = gr.HTML(**dataset_annotation_component_kwargs())
            transport = httpx.ASGITransport(app=gr.routes.App.create_app(demo))
            with patch("workbench.dataset_annotation.DATASETS_DIR", root):
                async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                    response = await client.post("/gradio_api/component_server", json={
                        "session_hash": "dataset", "component_id": component._id,
                        "fn_name": "ui_open_annotation_dataset", "data": {"dataset_path": str(dataset)},
                    })
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["samples"][0]["key"], key)

    async def test_component_request_does_not_block_other_http_requests(self):
        import gradio as gr
        import httpx

        started = threading.Event()
        release = threading.Event()

        def scan(payload):
            started.set()
            release.wait(2)
            return payload

        with gr.Blocks() as demo:
            component = gr.HTML(server_functions=threaded_server_functions([scan]))
        transport = httpx.ASGITransport(app=gr.routes.App.create_app(demo))
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            task = asyncio.create_task(client.post("/gradio_api/component_server", json={
                "session_hash": "responsive", "component_id": component._id,
                "fn_name": "scan", "data": {"value": 7},
            }))
            try:
                self.assertTrue(await asyncio.to_thread(started.wait, 1))
                config = await asyncio.wait_for(client.get("/config"), 1)
                self.assertEqual(config.status_code, 200)
                self.assertFalse(task.done())
            finally:
                release.set()
            response = await asyncio.wait_for(task, 1)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json(), {"value": 7})

    async def test_blocking_callback_leaves_event_loop_responsive(self):
        started = threading.Event()
        release = threading.Event()
        loop_thread = threading.get_ident()

        def blocking(payload: dict) -> dict:
            started.set()
            release.wait(2)
            return {"value": payload["value"], "thread": threading.get_ident()}

        callback = threaded_server_functions([blocking])[0]
        self.assertTrue(inspect.iscoroutinefunction(callback))
        self.assertEqual(inspect.signature(callback), inspect.signature(blocking))
        task = asyncio.create_task(callback({"value": 7}))
        try:
            self.assertTrue(await asyncio.to_thread(started.wait, 1))
            # This coroutine must execute before the blocking callback is released.
            self.assertFalse(task.done())
        finally:
            release.set()
        result = await asyncio.wait_for(task, 1)
        self.assertEqual(result["value"], 7)
        self.assertNotEqual(result["thread"], loop_thread)

    async def test_callback_preserves_errors(self):
        def fail(_payload):
            raise ValueError("invalid annotation")

        with self.assertRaisesRegex(ValueError, "invalid annotation"):
            await threaded_server_functions([fail])[0]({})


class WorkbenchControlTests(unittest.TestCase):
    def test_cli_and_ui_share_validated_annotation_storage(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            dataset, key = make_annotation_dataset(root)
            with (
                patch("workbench.dataset_annotation.DATASETS_DIR", root),
                patch("workbench.dataset_annotation.REVIEW_MAP_PATH", root / "review.json"),
            ):
                loaded = call_operation("dataset.load", {"dataset_path": str(dataset), "sample_key": key})
                self.assertEqual(loaded["key"], key)
                edit = {
                    "active_yoyo": {
                        "visibility": "visible", "trick_orientation": "normal",
                        "presentation_orientation": "frontal", "bbox_pixel": [100, 50, 140, 90],
                    },
                    "backup_yoyos": [],
                    "string_visibility": "not_visible",
                    "string_polylines_pixel": [],
                    "string_review_status": "reviewed",
                    "reviewer": "agent",
                }
                saved = call_operation("dataset.save", {
                    "dataset_path": str(dataset), "sample_key": key, "edit_json": edit,
                })
                self.assertEqual(saved["annotation"]["string_visibility"], "not_visible")
                call_operation("dataset.review", {
                    "dataset_path": str(dataset), "sample_key": key, "reviewer": "agent",
                })
                self.assertTrue(call_operation("dataset.load", {
                    "dataset_path": str(dataset), "sample_key": key,
                })["reviewed"])
                with self.assertRaises(ValueError):
                    call_operation("dataset.load", {"dataset_path": str(dataset), "sample_key": "../outside.json"})

    def test_cli_actions_and_stdin_json_contract(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(main(["actions"]), 0)
        self.assertIn("dataset.save", json.loads(output.getvalue())["result"])
        output = io.StringIO()
        with patch("sys.stdin", io.StringIO("{}")), patch("workbench.control.dataset.DATASETS_DIR", Path("missing")), contextlib.redirect_stdout(output):
            self.assertEqual(main(["call", "dataset.list", "--input", "-"]), 0)
        self.assertEqual(json.loads(output.getvalue()), {"ok": True, "result": []})

    def test_cli_reports_invalid_arguments_with_failure_status(self):
        for operation, source in [("unknown", "{}"), ("dataset.open", "{}"), ("dataset.list", "[]")]:
            error = io.StringIO()
            with patch("sys.stdin", io.StringIO(source)), contextlib.redirect_stderr(error):
                self.assertEqual(main(["call", operation, "--input", "-"]), 1)
            self.assertFalse(json.loads(error.getvalue())["ok"])
