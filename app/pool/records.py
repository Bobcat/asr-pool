from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from app.pool.workspaces import PoolWorkspaces
from app.util import _iso_utc, _parse_utc_unix


def _clean_timings(raw: Any) -> dict[str, float]:
    out: dict[str, float] = {}
    for raw_key, raw_value in dict(raw or {}).items():
        key = str(raw_key or "").strip()
        if not key:
            continue
        try:
            sec = max(0.0, float(raw_value))
        except Exception:
            continue
        out[key] = round(sec, 6)
    return out


@dataclass
class PoolRecord:
    request_id: str
    payload_hash: str
    request: dict[str, Any]
    priority: str
    queue_key: str
    state: str
    submitted_at_utc: str
    ingest_started_at_utc: str | None = None
    ingest_started_mono: float | None = None
    submitted_mono: float | None = None
    started_at_utc: str | None = None
    started_mono: float | None = None
    finished_at_utc: str | None = None
    finished_mono: float | None = None
    stage: str | None = None
    stage_started_at_utc: str | None = None
    timings: dict[str, float] | None = None
    ingest_timings: dict[str, float] | None = None
    retryable: bool | None = None
    response: dict[str, Any] | None = None
    error: dict[str, Any] | None = None
    consumer_id: str = ""
    fairness_key: str = ""
    workspace: Path | None = None


class PoolRecordStore:
    def __init__(
        self,
        *,
        work_root: Path,
        records_max: int,
        records_ttl_s: dict[str, int],
        records_prune_interval_s: int,
        on_evict: Callable[[str], None] | None = None,
    ) -> None:
        self.files = PoolWorkspaces(work_root)
        self._on_evict = on_evict
        self.records: dict[str, PoolRecord] = {}
        self._records_max = int(records_max)
        self._records_ttl_s = dict(records_ttl_s)
        self._records_prune_interval_s = int(records_prune_interval_s)
        self._records_pruned_total = 0
        self._records_pruned_ttl_total = 0
        self._records_pruned_overflow_total = 0
        self._records_last_prune_utc = ""
        self._records_last_prune_reason = ""
        self._records_last_prune_count = 0
        self._last_records_prune_mono = 0.0

    def get(self, request_id: str) -> PoolRecord | None:
        return self.records.get(str(request_id))

    def set(self, rec: PoolRecord) -> None:
        self.records[str(rec.request_id)] = rec

    def values(self):
        return self.records.values()

    def mark_terminal(
        self,
        rec: PoolRecord,
        *,
        state: str,
        error: dict[str, Any] | None = None,
        response: dict[str, Any] | None = None,
        stage: str | None = None,
        retryable: bool | None = None,
    ) -> None:
        rec.state = str(state)
        rec.finished_at_utc = _iso_utc(None)
        rec.finished_mono = time.monotonic()
        rec.stage = str(stage or state)
        rec.stage_started_at_utc = rec.finished_at_utc
        rec.response = dict(response or {}) if response is not None else None
        rec.error = dict(error or {}) if error is not None else None
        rec.retryable = retryable
        response_timings = _clean_timings((rec.response or {}).get("timings"))
        if response_timings:
            rec.timings = response_timings

    def to_lifecycle(self, rec: PoolRecord, *, queue_position: int | None) -> dict[str, Any]:
        return {
            "request_id": rec.request_id,
            "state": rec.state,
            "schema_version": str((rec.request or {}).get("schema_version") or ""),
            "priority": rec.priority,
            "consumer_id": str(rec.consumer_id or "unknown"),
            "fairness_key": str(rec.fairness_key or ""),
            "queue_position": queue_position,
            "ingest_started_at_utc": rec.ingest_started_at_utc,
            "submitted_at_utc": rec.submitted_at_utc,
            "started_at_utc": rec.started_at_utc,
            "finished_at_utc": rec.finished_at_utc,
            "stage": rec.stage,
            "stage_started_at_utc": rec.stage_started_at_utc,
            "timings": dict(rec.timings or {}),
            "retryable": rec.retryable,
            "response": rec.response,
            "error": rec.error,
        }

    def evict(self, rid: str) -> None:
        rec = self.records.pop(rid)
        if self._on_evict is not None:
            self._on_evict(rid)
        if rec.workspace is not None:
            self.files.remove(rec.workspace)

    def prune(self, *, reason: str) -> dict[str, Any] | None:
        now_unix = time.time()
        now_mono = time.monotonic()
        pruned_ttl = 0
        pruned_overflow = 0

        removable_by_ttl: list[str] = []
        for rid, rec in self.records.items():
            state = str(rec.state or "").strip().lower()
            if state not in {"completed", "failed", "cancelled"}:
                continue
            ttl_s = int(self._records_ttl_s.get(state, 0))
            if ttl_s <= 0:
                continue
            if rec.finished_mono is not None:
                age = now_mono - rec.finished_mono
            else:
                ref_unix = _parse_utc_unix(rec.finished_at_utc) or _parse_utc_unix(rec.submitted_at_utc)
                if ref_unix is None:
                    continue
                age = now_unix - ref_unix
            if age >= ttl_s:
                removable_by_ttl.append(str(rid))
        for rid in removable_by_ttl:
            self.evict(rid)
            pruned_ttl += 1

        overflow = int(len(self.records) - int(self._records_max))
        if overflow > 0:
            terminal_rows: list[tuple[float, str]] = []
            for rid, rec in self.records.items():
                state = str(rec.state or "").strip().lower()
                if state not in {"completed", "failed", "cancelled"}:
                    continue
                finished = rec.finished_mono
                if finished is None:
                    finished = now_mono + (_parse_utc_unix(rec.finished_at_utc) or now_unix) - now_unix
                terminal_rows.append((finished, str(rid)))
            terminal_rows.sort(key=lambda row: row[0])
            for _ref, rid in terminal_rows[:overflow]:
                self.evict(rid)
                pruned_overflow += 1

        pruned_total = int(pruned_ttl + pruned_overflow)
        if pruned_total <= 0:
            return None
        self._records_pruned_total = int(self._records_pruned_total + pruned_total)
        self._records_pruned_ttl_total = int(self._records_pruned_ttl_total + pruned_ttl)
        self._records_pruned_overflow_total = int(self._records_pruned_overflow_total + pruned_overflow)
        self._records_last_prune_utc = _iso_utc(now_unix)
        self._records_last_prune_reason = str(reason or "")
        self._records_last_prune_count = int(pruned_total)
        return {
            "reason": str(reason or ""),
            "pruned_total": int(pruned_total),
            "pruned_ttl": int(pruned_ttl),
            "pruned_overflow": int(pruned_overflow),
            "records_remaining": int(len(self.records)),
        }

    def maybe_prune(self, *, reason: str, force: bool = False) -> dict[str, Any] | None:
        now_mono = time.monotonic()
        elapsed = now_mono - self._last_records_prune_mono
        if not force and len(self.records) <= self._records_max and elapsed < self._records_prune_interval_s:
            return None
        self._last_records_prune_mono = float(now_mono)
        return self.prune(reason=str(reason or "periodic"))

    def stats(self) -> dict[str, Any]:
        return {
            "count": int(len(self.records)),
            "max": int(self._records_max),
            "ttl_s": {
                "completed": int(self._records_ttl_s["completed"]),
                "failed": int(self._records_ttl_s["failed"]),
                "cancelled": int(self._records_ttl_s["cancelled"]),
            },
            "prune_interval_s": int(self._records_prune_interval_s),
            "pruned_total": int(self._records_pruned_total),
            "pruned_ttl_total": int(self._records_pruned_ttl_total),
            "pruned_overflow_total": int(self._records_pruned_overflow_total),
            "last_prune_utc": str(self._records_last_prune_utc or ""),
            "last_prune_reason": str(self._records_last_prune_reason or ""),
            "last_prune_count": int(self._records_last_prune_count),
        }
