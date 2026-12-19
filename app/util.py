from __future__ import annotations

import time
from datetime import datetime, timezone


def _iso_utc(ts: float | None = None) -> str:
    if ts is None:
        ts = time.time()
    return datetime.fromtimestamp(float(ts), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_utc_unix(value: str | None) -> float | None:
    try:
        if not value:
            return None
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return float(dt.timestamp())
    except Exception:
        return None
