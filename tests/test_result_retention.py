from __future__ import annotations

import asyncio
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from app.pool.service import AsrPoolService


class ResultRetentionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        with patch("app.pool.service.get_str", return_value=tmp.name), \
                patch("app.pool.service._AsrPoolWarmRunnerClient", None):
            self.pool = AsrPoolService()
        self.pool._emit_event = lambda *args, **kwargs: None
        self.pool._runner_slots = 0
        self.pool._watchdog_enabled = False
        self.store = self.pool._record_store
        self.store._records_prune_interval_s = 1
        await self.pool.start()
        self.addAsyncCleanup(self.pool.stop)

    async def submit(self, rid, *, inline=False):
        code, _ = await self.pool.submit({
            "request_id": rid, "consumer_id": "worker", "schema_version": "asr_v2",
            "audio": {"local_path": "input.wav"},
            "outputs": {"srt": True, "srt_inline": inline, "text": False, "segments": False},
        }, audio_bytes=b"test")
        self.assertEqual(code, 202)
        return self.store.get(rid)

    async def complete(self, rid, *, inline=False):
        rec = await self.submit(rid, inline=inline)
        self.pool._scheduler.remove(rid, rec.queue_key)
        path = rec.workspace / "input.srt"
        path.write_text("test subtitles")
        result = {"artifacts": {"srt_path": str(path)}}
        if inline:
            result["srt_text"] = "test subtitles"
        async with self.pool._lock:
            self.pool._mark_record_terminal_unlocked(rec, state="completed", response={
                "ok": True, "result": result, "effective_options": {"initial_prompt": "private prompt"},
                "runtime": {"device": "cpu", "other": "sensitive"}, "timings": {"total_s": 1.0},
            })
        return rec

    async def events(self, since=0):
        _, data = await self.pool.completions(consumer_id="worker", since_seq=since, limit=10)
        return data["events"]

    async def test_idle_sweep_expires_result_event_and_files(self):
        rec = await self.complete("one", inline=True)
        self.assertEqual((await self.events())[0]["response"]["result"]["srt_text"], "test subtitles")
        rec.finished_mono = time.monotonic() - 901
        async with asyncio.timeout(3):
            while self.store.get("one") is not None:
                await asyncio.sleep(0.02)
        self.assertFalse(rec.workspace.exists())
        self.assertEqual(await self.events(), [])
        self.assertEqual((await self.pool.get_request("one"))[0], 404)

    async def test_overflow_preserves_active_jobs_and_sequence_gaps(self):
        self.store._records_max = 2
        active = await self.submit("active")
        old = await self.complete("old")
        await self.complete("new")
        self.assertFalse(old.workspace.exists())
        self.assertTrue(active.workspace.exists())
        self.assertEqual([e["seq"] for e in await self.events()], [2])
        await self.complete("old")
        self.assertEqual([e["seq"] for e in await self.events(2)], [3])

    async def test_pending_status_recovers_srt_metadata_only_for_its_consumer(self):
        self.pool._completion_feed._max_events = 1
        await self.complete("file")
        await self.complete("inline", inline=True)
        self.assertEqual([e["request_id"] for e in await self.events()], ["inline"])
        for cid in ("worker", "other"):
            _, data = await self.pool.pending_status(consumer_id=cid, request_ids=["file", "inline"], limit=2)
            if cid == "other":
                self.assertEqual(data["rows"], [])
                continue
            file, inline = data["rows"]
            self.assertEqual(file["response"]["runtime"], {"device": "cpu"})
            self.assertEqual(file["response"]["effective_options"]["initial_prompt_words"], 2)
            self.assertNotIn("response", inline)
            for value in ("private prompt", "test subtitles", "sensitive", "input.srt"):
                self.assertNotIn(value, json.dumps(data))

    async def test_expiry_during_concurrent_downloads(self):
        from app import api
        rec = await self.complete("one")
        with patch.object(api, "POOL", self.pool):
            response = await api.get_asr_request_srt("one")
            first_started = asyncio.Event()
            second_started = asyncio.Event()
            finish = asyncio.Event()
            chunks = []

            async def send(message):
                if message["type"] == "http.response.start":
                    (second_started if first_started.is_set() else first_started).set()
                    await finish.wait()
                else:
                    chunks.append(message["body"])

            tasks = [asyncio.create_task(response({"type": "http", "method": "GET", "headers": []}, None, send))
                     for _ in range(2)]
            try:
                await asyncio.wait_for(second_started.wait(), timeout=2)
                self.store.evict("one")
                self.assertEqual((await api.get_asr_request_srt("one")).status_code, 404)
                self.assertTrue(rec.workspace.exists())
            finally:
                finish.set()
                await asyncio.gather(*tasks)
            self.assertEqual(chunks, [b"test subtitles"] * 2)
            self.assertFalse(rec.workspace.exists())

    async def test_failure_and_cancellation_have_independent_expiry(self):
        first = await self.submit("cancel")
        await self.pool.cancel(first.request_id)
        second = await self.submit("fail")
        async with self.pool._lock:
            self.pool._mark_record_terminal_unlocked(second, state="failed", error={"code": "TEST"})
        first.finished_mono = second.finished_mono = time.monotonic() - 601
        self.store.prune(reason="test")
        self.assertEqual([e["state"] for e in await self.events()], ["failed"])
        second.finished_mono -= 1200
        self.store.prune(reason="test")
        self.assertEqual(await self.events(), [])
