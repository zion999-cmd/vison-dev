"""Structured event logger.

Two consumers, two paths:

* :meth:`EventLog.event` appends one structured record to an in-memory queue.
  It is called from the main thread only, and the queue is bounded — an
  overflowing queue increments ``dropped`` instead of growing without bound.
* :meth:`EventLog.flush` writes the queue to JSONL from the main loop. The audio
  callback never touches this class, so logging can never block audio.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

MAX_PENDING = 4096


class EventLog:
    def __init__(self, path: Path | None = None, enabled: bool = True, verbose: bool = False):
        self.path = path
        self.enabled = enabled
        self.verbose = verbose
        self.pending: list[dict[str, Any]] = []
        self.dropped = 0
        self.t0 = time.monotonic()
        self.count = 0
        if path is not None and enabled:
            path.parent.mkdir(parents=True, exist_ok=True)

    def event(self, kind: str, **fields: Any) -> None:
        if not self.enabled:
            return
        if len(self.pending) >= MAX_PENDING:
            self.dropped += 1
            return
        record = {
            "t": round(time.monotonic() - self.t0, 4),
            "wall": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "kind": kind,
        }
        for key, value in fields.items():
            if isinstance(value, (int, float, str, bool)) or value is None:
                record[key] = value
            elif hasattr(value, "tolist"):
                record[key] = value.tolist()
            else:
                record[key] = str(value)
        self.pending.append(record)
        self.count += 1
        if self.verbose:
            print(f"[{record['t']:8.3f}] {kind}: {fields}")

    def flush(self) -> None:
        if not self.enabled or self.path is None or not self.pending:
            return
        batch, self.pending = self.pending, []
        with self.path.open("a", encoding="utf-8") as fh:
            for record in batch:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def close(self) -> None:
        self.flush()
