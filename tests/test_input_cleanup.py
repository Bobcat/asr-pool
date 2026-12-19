from __future__ import annotations

import asyncio
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from app.pool.service import AsrPoolService
from app.pool.workspaces import PoolWorkspaces


class WorkspaceTests(unittest.TestCase):
    def test_restart_touches_only_managed_directories_and_requires_exclusive_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            legacy = root / "_uploads" / "old.wav"
            legacy.parent.mkdir()
            legacy.write_bytes(b"old")
            first = PoolWorkspaces(root)
            first.start()
            self.addCleanup(first.close)
            src = first.create(filename="input.wav", data=b"new")
            (first.root / ("b" * 32)).symlink_to(legacy.parent)
            second = PoolWorkspaces(root)
            with self.assertRaises(BlockingIOError):
                second.start()
            self.assertTrue(src.exists())
            first.close()
            second.start()
            self.addCleanup(second.close)
            self.assertFalse(src.exists())
            self.assertEqual(legacy.read_bytes(), b"old")

    def test_write_failure_and_retry_after_failed_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            files = PoolWorkspaces(Path(tmp))
            files.start()
            self.addCleanup(files.close)
            with patch.object(Path, "write_bytes", side_effect=OSError):
                with self.assertRaises(OSError):
                    files.create(filename="input.wav", data=b"partial")
            self.assertEqual(list(files.root.iterdir()), [])
            src = files.create(filename="input.wav", data=b"ok")
            with self.assertLogs(level="WARNING"), patch("shutil.rmtree", side_effect=PermissionError):
                files.remove(src.parent)
            files.retry()
            self.assertFalse(src.exists())


class InputCleanupTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        with patch("app.pool.service.get_str", return_value=tmp.name), \
                patch("app.pool.service._AsrPoolWarmRunnerClient", None):
            self.pool = AsrPoolService()
        self.pool._emit_event = lambda *args, **kwargs: None
        self.pool._runner_slots = 0
        self.pool._watchdog_enabled = False
        await self.pool.start()
        self.addAsyncCleanup(self.pool.stop)
        self.req = {
            "request_id": "../legacy", "consumer_id": "test", "schema_version": "asr_v2",
            "audio": {"local_path": "input.wav"},
        }

    def run_slot(self, execute):
        self.pool._execute_request = execute
        self.pool._tasks.append(asyncio.create_task(self.pool._runner_loop(0)))

    async def submit(self):
        code, _ = await self.pool.submit(self.req, audio_bytes=b"one")
        self.assertEqual(code, 202)
        return self.pool._record_store.get(self.req["request_id"])

    async def wait_for(self, condition):
        async with asyncio.timeout(4):
            while not condition():
                await asyncio.sleep(0.01)

    async def test_invalid_full_duplicate_and_queued_cancel(self):
        code, _ = await self.pool.submit({}, audio_bytes=b"x")
        self.assertEqual(code, 400)
        self.assertEqual(list(self.pool._files.root.iterdir()), [])
        rec = await self.submit()
        self.pool._queue_limits["normal"] = 1
        for req, data, expected in [
            (self.req, b"one", 200), (self.req, b"two", 409),
            ({**self.req, "request_id": "other"}, b"x", 429),
        ]:
            code, _ = await self.pool.submit(req, audio_bytes=data)
            self.assertEqual(code, expected)
        self.assertEqual(list(self.pool._files.root.iterdir()), [rec.workspace])
        self.assertEqual(Path(rec.request["audio"]["local_path"]).read_bytes(), b"one")
        await self.pool.cancel(rec.request_id)
        self.assertFalse(rec.workspace.exists())

    async def test_success_only_removes_input_and_retains_srt(self):
        def execute(*, request, progress_path, **_):
            self.assertEqual(Path(request["audio"]["local_path"]).read_bytes(), b"one")
            (progress_path.parent / "result.srt").write_text("test")
            return {"ok": True, "result": {"srt_text": "test"}}

        rec = await self.submit()
        self.run_slot(execute)
        await self.wait_for(lambda: rec.state == "completed")
        self.assertFalse((rec.workspace / "audio").exists())
        self.assertEqual((rec.workspace / "slot_0/result.srt").read_text(), "test")
        self.assertEqual(rec.response["result"]["srt_text"], "test")

    async def test_runtime_failure_discards_workspace(self):
        rec = await self.submit()
        self.run_slot(lambda **_: 1 / 0)
        await self.wait_for(lambda: rec.state == "failed")
        self.assertFalse(rec.workspace.exists())

    async def check_late_reader(self, *, cancel):
        release = threading.Event()
        started = threading.Event()

        def execute(**_):
            started.set()
            release.wait(5)
            return {"ok": True}

        rec = await self.submit()
        self.pool._timeouts_s["normal"] = 2 if cancel else 1
        self.run_slot(execute)
        try:
            await self.wait_for(started.is_set)
            if cancel:
                await self.pool.cancel(rec.request_id)
                self.assertEqual(rec.state, "cancel_requested")
            else:
                await self.wait_for(lambda: rec.state == "failed")
                self.assertEqual(rec.error["code"], "ASR_REQUEST_TIMEOUT")
            self.assertTrue(Path(rec.request["audio"]["local_path"]).exists())
        finally:
            release.set()
        await self.wait_for(lambda: not rec.workspace.exists())
        self.assertEqual(rec.state, "cancelled" if cancel else "failed")

    async def test_timeout_does_not_unlink_under_reader(self):
        await self.check_late_reader(cancel=False)

    async def test_running_cancellation_waits_for_reader(self):
        await self.check_late_reader(cancel=True)
