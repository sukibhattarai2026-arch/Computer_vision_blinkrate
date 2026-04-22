#!/usr/bin/env python3
"""
Download the official MediaPipe models needed by analyze_study_chunks.py.

This downloads:
  - face_landmarker.task
  - blaze_face_short_range.tflite
"""

from __future__ import annotations

import argparse
import shutil
import urllib.request
from pathlib import Path

FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
)

BLAZEFACE_SHORT_RANGE_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite"
)


def download(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url}")
    with urllib.request.urlopen(url) as resp, dst.open("wb") as f:
        shutil.copyfileobj(resp, f)
    print(f"Saved to {dst}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=Path, default=Path("models"))
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    download(FACE_LANDMARKER_URL, out_dir / "face_landmarker.task")
    download(BLAZEFACE_SHORT_RANGE_URL, out_dir / "blaze_face_short_range.tflite")


if __name__ == "__main__":
    main()
