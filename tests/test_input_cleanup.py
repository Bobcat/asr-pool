from __future__ import annotations

import asyncio
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from app.pool.service import AsrPoolService
from app.pool.workspaces import PoolWorkspaces
from app.whisperx.client import _AsrPoolWarmRunnerClient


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
                # A timed-out record can expire before its reader lets go of the slot.
                self.pool._record_store.evict(rec.request_id)
                status = await self.pool.pool_status()
                self.assertEqual(status["slots_busy"], 1)
                self.assertEqual(status["slots_by_priority"]["normal"], 1)
                self.assertEqual((await self.pool.ops_metrics_v1())["summary"]["slots_busy"], 1)
                self.pool._scheduler._runner_slots = 2
                self.pool._scheduler._interactive_reserved_slots = 1
                queued = await self.submit()
                with self.assertRaises(asyncio.TimeoutError):
                    await asyncio.wait_for(self.pool._dequeue_next_request_id(1), timeout=0.05)
                self.assertEqual(queued.state, "queued")
                await self.pool.cancel(queued.request_id)
            self.assertTrue(Path(rec.request["audio"]["local_path"]).exists())
        finally:
            release.set()
        await self.wait_for(lambda: not rec.workspace.exists())
        self.assertEqual(rec.state, "cancelled" if cancel else "failed")
        self.assertEqual((await self.pool.pool_status())["slots_busy"], 0)

    async def test_timeout_does_not_unlink_under_reader(self):
        await self.check_late_reader(cancel=False)

    async def test_running_cancellation_waits_for_reader(self):
        await self.check_late_reader(cancel=True)

    async def test_shutdown_evicts_queued_and_finished_jobs_before_reader_returns(self):
        release = threading.Event()
        started = threading.Event()

        def execute(**_):
            started.set()
            release.wait(5)
            return {"ok": True}

        active = await self.submit()
        self.run_slot(execute)
        await self.wait_for(started.is_set)
        self.req["request_id"] = "queued"
        queued = await self.submit()
        self.req["request_id"] = "finished"
        finished = await self.submit()
        self.pool._scheduler.remove(finished.request_id, finished.queue_key)
        async with self.pool._lock:
            self.pool._mark_record_terminal_unlocked(finished, state="completed", response={"ok": True})
        stop = asyncio.create_task(self.pool.stop())
        try:
            await self.wait_for(lambda: not queued.workspace.exists() and not finished.workspace.exists())
            self.assertTrue(Path(active.request["audio"]["local_path"]).exists())
            self.assertFalse(stop.done())
            self.assertEqual((await self.pool.submit(self.req, audio_bytes=b"one"))[0], 503)
        finally:
            release.set()
            await stop
        self.assertFalse(list(self.pool._files.root.iterdir()))

    async def test_stop_wakes_the_thread_holding_the_runner_lock(self):
        client = _AsrPoolWarmRunnerClient()
        self.pool._warm_clients = [client]
        child = Mock(pid=123)
        child.poll.return_value = None
        client._proc = child
        started = threading.Event()

        def execute(*, progress_path, **_):
            with client._lock:
                started.set()
                return client._wait_for_response_locked(
                    proc=child, response_path=progress_path.parent / "response.json",
                    timeout_s=10, poll_s=5, timeout_reason="test",
                )

        await self.submit()
        self.run_slot(execute)
        await self.wait_for(started.is_set)
        with patch("app.whisperx.client._log"):
            await asyncio.wait_for(self.pool.stop(), timeout=2)
        child.kill.assert_called_once()
        child.wait.assert_called_once()
        self.assertFalse(list(self.pool._files.root.iterdir()))
