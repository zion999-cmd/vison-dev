#!/usr/bin/env python3
"""Fetch the official MediaPipe hand landmarker model and print its SHA-256.

URL and version are the ones recorded in README.md / LAB-001-REPORT.md.
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
EXPECTED_SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"

DEST = Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task"


def main() -> int:
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if not DEST.exists():
        print(f"downloading {URL}")
        urllib.request.urlretrieve(URL, DEST)
    digest = hashlib.sha256(DEST.read_bytes()).hexdigest()
    size = DEST.stat().st_size
    print(f"{DEST}  {size} bytes  sha256={digest}")
    if EXPECTED_SHA256 and digest != EXPECTED_SHA256:
        print("SHA-256 MISMATCH vs the value recorded in the report", file=sys.stderr)
        return 1
    print("SHA-256 OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
