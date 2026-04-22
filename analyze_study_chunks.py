#!/usr/bin/env python3
"""
Analyze multiple video chunks from a long study session and estimate:

(A) Blink rate
(B) Approximate eye, nose, mouth, and face dimensions

This script is designed for chunked video, not one giant 4-hour file.
It processes clips in order, keeps a continuous blink state across chunk
boundaries, and outputs a single aggregated summary.

Dependencies:
    pip install mediapipe opencv-python numpy

Models:
    - Face Landmarker model (.task)
    - Face Detector model (.tflite) for tragion-based face-width estimate

Typical use:
    python analyze_study_chunks.py \
        --input_dir ./chunks \
        --output_dir ./output \
        --face_landmarker_model ./models/face_landmarker.task \
        --face_detector_model ./models/blaze_face_short_range.tflite \
        --frame_stride 2 \
        --detector_stride 10
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import mediapipe as mp
import numpy as np

Point = Tuple[float, float]

# -----------------------------
# Landmark indices
# -----------------------------
# These are practical landmark selections commonly used for facial geometry
# measurements with MediaPipe's face mesh / face landmarker output.

LEFT_EYE_OUTER = 33
LEFT_EYE_INNER = 133
LEFT_EYE_UPPER_1 = 159
LEFT_EYE_LOWER_1 = 145
LEFT_EYE_UPPER_2 = 158
LEFT_EYE_LOWER_2 = 153

RIGHT_EYE_OUTER = 263
RIGHT_EYE_INNER = 362
RIGHT_EYE_UPPER_1 = 386
RIGHT_EYE_LOWER_1 = 374
RIGHT_EYE_UPPER_2 = 387
RIGHT_EYE_LOWER_2 = 373

MOUTH_LEFT = 61
MOUTH_RIGHT = 291
MOUTH_UPPER = 13
MOUTH_LOWER = 14

NOSE_LEFT = 129
NOSE_RIGHT = 358
NOSE_BRIDGE = 168
NOSE_TIP = 1

FOREHEAD_APPROX = 10
CHIN = 152

LEFT_CHEEK = 234
RIGHT_CHEEK = 454


VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".wmv"}


def natural_key(s: str) -> List[object]:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", s)]


def list_video_files(input_dir: Optional[Path], videos: Optional[Sequence[str]]) -> List[Path]:
    files: List[Path] = []
    if videos:
        files = [Path(v) for v in videos]
    elif input_dir:
        files = [p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS]
        files.sort(key=lambda p: natural_key(p.name))
    else:
        raise ValueError("Provide either --input_dir or --videos.")

    files = [p.resolve() for p in files]
    missing = [str(p) for p in files if not p.exists()]
    if missing:
        raise FileNotFoundError(f"These video files do not exist: {missing}")
    if not files:
        raise FileNotFoundError("No video files found.")
    return files


def px_dist(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def norm_landmark_to_px(lm, width: int, height: int) -> Point:
    return float(lm.x) * width, float(lm.y) * height


def safe_median(values: List[float]) -> Optional[float]:
    return float(median(values)) if values else None


def summarize(values: Dict[str, List[float]]) -> Dict[str, Optional[float]]:
    return {k: safe_median(v) for k, v in values.items()}


def maybe_scale(value_px: Optional[float], scale_cm_per_px: Optional[float]) -> Optional[float]:
    if value_px is None or scale_cm_per_px is None:
        return None
    return float(value_px * scale_cm_per_px)


def choose_best_detection(detections) -> Optional[object]:
    if not detections:
        return None

    def score_of(det) -> float:
        categories = getattr(det, "categories", None) or []
        if not categories:
            return 0.0
        return float(getattr(categories[0], "score", 0.0))

    return max(detections, key=score_of)


def get_detection_keypoints(det) -> List[object]:
    return list(getattr(det, "keypoints", None) or getattr(det, "normalized_keypoints", None) or [])


def blendshape_dict(face_blendshapes) -> Dict[str, float]:
    out: Dict[str, float] = {}
    if not face_blendshapes:
        return out

    first = face_blendshapes[0]
    for item in first:
        name = (
            getattr(item, "category_name", None)
            or getattr(item, "display_name", None)
            or getattr(item, "label", None)
        )
        score = getattr(item, "score", None)
        if name is not None and score is not None:
            out[str(name)] = float(score)
    return out


class BlinkCounter:
    """
    Hysteresis-based blink counter using MediaPipe eye blink blendshape scores.

    eyeBlink scores are near 0 when eyes are open and increase toward 1 as eyes close.
    We use two thresholds:
        - closed_threshold: enter CLOSED state
        - open_threshold: leave CLOSED state and count one blink

    This avoids multiple counts during noisy transitions.
    """

    def __init__(
        self,
        closed_threshold: float = 0.55,
        open_threshold: float = 0.35,
        min_closed_frames: int = 1,
    ) -> None:
        if open_threshold >= closed_threshold:
            raise ValueError("open_threshold must be smaller than closed_threshold.")

        self.closed_threshold = float(closed_threshold)
        self.open_threshold = float(open_threshold)
        self.min_closed_frames = int(min_closed_frames)

        self.state = "OPEN"
        self.closed_run = 0
        self.total_blinks = 0

    def update(self, blink_score: Optional[float]) -> bool:
        """
        Returns True exactly on frames where a blink event is counted.
        """
        if blink_score is None:
            return False

        blink_event = False

        if self.state == "OPEN":
            if blink_score >= self.closed_threshold:
                self.closed_run += 1
                if self.closed_run >= self.min_closed_frames:
                    self.state = "CLOSED"
            else:
                self.closed_run = 0

        elif self.state == "CLOSED":
            if blink_score <= self.open_threshold:
                self.total_blinks += 1
                blink_event = True
                self.state = "OPEN"
                self.closed_run = 0

        return blink_event


@dataclass
class ChunkStats:
    video_file: str
    duration_seconds: float
    fps: float
    total_frames: int
    processed_frames: int
    landmark_frames: int
    detector_frames: int
    blink_count_end_of_chunk: int


def extract_measurements_from_landmarks(landmarks, width: int, height: int) -> Dict[str, float]:
    pts = [norm_landmark_to_px(lm, width, height) for lm in landmarks]

    left_eye_width = px_dist(pts[LEFT_EYE_OUTER], pts[LEFT_EYE_INNER])
    right_eye_width = px_dist(pts[RIGHT_EYE_OUTER], pts[RIGHT_EYE_INNER])

    left_eye_height = 0.5 * (
        px_dist(pts[LEFT_EYE_UPPER_1], pts[LEFT_EYE_LOWER_1]) +
        px_dist(pts[LEFT_EYE_UPPER_2], pts[LEFT_EYE_LOWER_2])
    )
    right_eye_height = 0.5 * (
        px_dist(pts[RIGHT_EYE_UPPER_1], pts[RIGHT_EYE_LOWER_1]) +
        px_dist(pts[RIGHT_EYE_UPPER_2], pts[RIGHT_EYE_LOWER_2])
    )

    mouth_width = px_dist(pts[MOUTH_LEFT], pts[MOUTH_RIGHT])
    mouth_height = px_dist(pts[MOUTH_UPPER], pts[MOUTH_LOWER])

    nose_width = px_dist(pts[NOSE_LEFT], pts[NOSE_RIGHT])
    nose_height = px_dist(pts[NOSE_BRIDGE], pts[NOSE_TIP])

    face_height_forehead_to_chin = px_dist(pts[FOREHEAD_APPROX], pts[CHIN])
    face_width_cheek_to_cheek = px_dist(pts[LEFT_CHEEK], pts[RIGHT_CHEEK])

    return {
        "left_eye_width_px": left_eye_width,
        "right_eye_width_px": right_eye_width,
        "left_eye_height_px": left_eye_height,
        "right_eye_height_px": right_eye_height,
        "eye_width_avg_px": 0.5 * (left_eye_width + right_eye_width),
        "eye_height_avg_px": 0.5 * (left_eye_height + right_eye_height),
        "mouth_width_px": mouth_width,
        "mouth_height_px": mouth_height,
        "nose_width_px": nose_width,
        "nose_height_px": nose_height,
        "face_height_forehead_to_chin_px": face_height_forehead_to_chin,
        "face_width_cheek_to_cheek_px": face_width_cheek_to_cheek,
    }


def create_landmarker(model_path: Path):
    BaseOptions = mp.tasks.BaseOptions
    FaceLandmarker = mp.tasks.vision.FaceLandmarker
    FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode

    options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=False,
    )
    return FaceLandmarker.create_from_options(options)


def create_detector(model_path: Optional[Path]):
    if model_path is None:
        return None

    BaseOptions = mp.tasks.BaseOptions
    FaceDetector = mp.tasks.vision.FaceDetector
    FaceDetectorOptions = mp.tasks.vision.FaceDetectorOptions
    RunningMode = mp.tasks.vision.RunningMode

    options = FaceDetectorOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=RunningMode.VIDEO,
        min_detection_confidence=0.5,
        min_suppression_threshold=0.3,
    )
    return FaceDetector.create_from_options(options)


def analyze_videos(
    video_files: Sequence[Path],
    output_dir: Path,
    face_landmarker_model: Path,
    face_detector_model: Optional[Path],
    frame_stride: int,
    detector_stride: int,
    closed_threshold: float,
    open_threshold: float,
    min_closed_frames: int,
    fps_fallback: float,
    reference_face_width_cm: Optional[float],
    scale_cm_per_px: Optional[float],
) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)

    blink_counter = BlinkCounter(
        closed_threshold=closed_threshold,
        open_threshold=open_threshold,
        min_closed_frames=min_closed_frames,
    )

    measurements: Dict[str, List[float]] = {
        "left_eye_width_px": [],
        "right_eye_width_px": [],
        "left_eye_height_px": [],
        "right_eye_height_px": [],
        "eye_width_avg_px": [],
        "eye_height_avg_px": [],
        "mouth_width_px": [],
        "mouth_height_px": [],
        "nose_width_px": [],
        "nose_height_px": [],
        "face_height_forehead_to_chin_px": [],
        "face_width_cheek_to_cheek_px": [],
        "face_width_tragion_to_tragion_px": [],
    }

    chunk_rows: List[ChunkStats] = []
    global_time_offset_ms = 0.0
    total_duration_s = 0.0
    total_frames_all = 0
    processed_frames_all = 0
    landmark_frames_all = 0
    detector_frames_all = 0

    landmarker = create_landmarker(face_landmarker_model)
    detector = create_detector(face_detector_model)

    try:
        for video_path in video_files:
            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                raise RuntimeError(f"Could not open video: {video_path}")

            fps = float(cap.get(cv2.CAP_PROP_FPS))
            if not math.isfinite(fps) or fps <= 0:
                fps = float(fps_fallback)

            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total_frames > 0:
                duration_s = total_frames / fps
            else:
                duration_s = 0.0

            total_duration_s += duration_s
            total_frames_all += max(total_frames, 0)

            frame_idx = 0
            processed_frames = 0
            landmark_frames = 0
            detector_frames = 0

            while True:
                ok, frame_bgr = cap.read()
                if not ok:
                    break

                if frame_stride > 1 and (frame_idx % frame_stride != 0):
                    frame_idx += 1
                    continue

                processed_frames += 1
                processed_frames_all += 1

                height, width = frame_bgr.shape[:2]
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

                local_timestamp_ms = (frame_idx / fps) * 1000.0
                global_timestamp_ms = int(global_time_offset_ms + local_timestamp_ms)

                # Face Landmarker
                lm_result = landmarker.detect_for_video(mp_image, global_timestamp_ms)

                if lm_result.face_landmarks:
                    landmark_frames += 1
                    landmark_frames_all += 1

                    face_landmarks = lm_result.face_landmarks[0]
                    frame_measures = extract_measurements_from_landmarks(face_landmarks, width, height)
                    for k, v in frame_measures.items():
                        measurements[k].append(v)

                    bs = blendshape_dict(lm_result.face_blendshapes)
                    blink_left = bs.get("eyeBlinkLeft")
                    blink_right = bs.get("eyeBlinkRight")

                    blink_score = None
                    if blink_left is not None and blink_right is not None:
                        blink_score = 0.5 * (blink_left + blink_right)
                    elif blink_left is not None:
                        blink_score = blink_left
                    elif blink_right is not None:
                        blink_score = blink_right

                    blink_counter.update(blink_score)

                # Face Detector every N processed frames for tragion estimate.
                if detector is not None and detector_stride > 0 and (processed_frames % detector_stride == 0):
                    det_result = detector.detect_for_video(mp_image, global_timestamp_ms)
                    best_det = choose_best_detection(getattr(det_result, "detections", []) or [])
                    if best_det is not None:
                        keypoints = get_detection_keypoints(best_det)
                        # Official output includes 6 facial keypoints:
                        # left eye, right eye, nose tip, mouth, left tragion, right tragion
                        if len(keypoints) >= 6:
                            lt = norm_landmark_to_px(keypoints[4], width, height)
                            rt = norm_landmark_to_px(keypoints[5], width, height)
                            measurements["face_width_tragion_to_tragion_px"].append(px_dist(lt, rt))
                            detector_frames += 1
                            detector_frames_all += 1

                frame_idx += 1

            cap.release()

            chunk_rows.append(
                ChunkStats(
                    video_file=video_path.name,
                    duration_seconds=duration_s,
                    fps=fps,
                    total_frames=total_frames,
                    processed_frames=processed_frames,
                    landmark_frames=landmark_frames,
                    detector_frames=detector_frames,
                    blink_count_end_of_chunk=blink_counter.total_blinks,
                )
            )

            global_time_offset_ms += duration_s * 1000.0

    finally:
        landmarker.close()
        if detector is not None:
            detector.close()

    measurements_px = summarize(measurements)

    derived_scale_cm_per_px = scale_cm_per_px
    if derived_scale_cm_per_px is None and reference_face_width_cm is not None:
        fw = measurements_px.get("face_width_tragion_to_tragion_px") or measurements_px.get("face_width_cheek_to_cheek_px")
        if fw is not None and fw > 0:
            derived_scale_cm_per_px = float(reference_face_width_cm) / float(fw)

    measurements_cm = {
        key.replace("_px", "_cm"): maybe_scale(value, derived_scale_cm_per_px)
        for key, value in measurements_px.items()
    }

    summary = {
        "n_video_chunks": len(video_files),
        "video_files": [str(p) for p in video_files],
        "total_duration_seconds": total_duration_s,
        "total_duration_hours": (total_duration_s / 3600.0) if total_duration_s > 0 else 0.0,
        "total_frames_reported_by_videos": total_frames_all,
        "processed_frames": processed_frames_all,
        "landmark_frames": landmark_frames_all,
        "detector_frames": detector_frames_all,
        "blink_count": blink_counter.total_blinks,
        "blink_rate_per_second": (blink_counter.total_blinks / total_duration_s) if total_duration_s > 0 else None,
        "blink_rate_per_minute": (blink_counter.total_blinks / total_duration_s * 60.0) if total_duration_s > 0 else None,
        "measurements_px_median": measurements_px,
        "measurements_cm_median": measurements_cm if derived_scale_cm_per_px is not None else None,
        "scale_cm_per_px_used": derived_scale_cm_per_px,
        "notes": [
            "Blink counting uses MediaPipe Face Landmarker blendshapes eyeBlinkLeft and eyeBlinkRight.",
            "Face width tragion-to-tragion is closest to the requested ear-to-ear estimate and requires the optional Face Detector model.",
            "If the Face Detector model is not supplied, cheek-to-cheek width remains available as a fallback approximation.",
            "Face height is reported as an approximate forehead-to-chin distance using face landmarks.",
            "Absolute cm values require either --scale_cm_per_px or --reference_face_width_cm; otherwise results remain in pixels.",
            "Chunk boundaries are handled continuously so blink state is preserved across clips.",
        ],
    }

    # Save summary JSON
    summary_json_path = output_dir / "summary.json"
    with summary_json_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Save one-row summary CSV
    summary_csv_path = output_dir / "summary.csv"
    flat_summary = {
        "n_video_chunks": summary["n_video_chunks"],
        "total_duration_seconds": summary["total_duration_seconds"],
        "total_duration_hours": summary["total_duration_hours"],
        "processed_frames": summary["processed_frames"],
        "landmark_frames": summary["landmark_frames"],
        "detector_frames": summary["detector_frames"],
        "blink_count": summary["blink_count"],
        "blink_rate_per_second": summary["blink_rate_per_second"],
        "blink_rate_per_minute": summary["blink_rate_per_minute"],
        "scale_cm_per_px_used": summary["scale_cm_per_px_used"],
    }
    for k, v in measurements_px.items():
        flat_summary[k] = v
    if summary["measurements_cm_median"] is not None:
        for k, v in summary["measurements_cm_median"].items():
            flat_summary[k] = v

    with summary_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(flat_summary.keys()))
        writer.writeheader()
        writer.writerow(flat_summary)

    # Save chunk stats
    chunk_stats_csv = output_dir / "chunk_stats.csv"
    with chunk_stats_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "video_file",
                "duration_seconds",
                "fps",
                "total_frames",
                "processed_frames",
                "landmark_frames",
                "detector_frames",
                "blink_count_end_of_chunk",
            ],
        )
        writer.writeheader()
        for row in chunk_rows:
            writer.writerow(row.__dict__)

    return summary


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Analyze chunked study-session videos for blink rate and face measurements.")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--input_dir", type=Path, help="Folder containing video chunks in chronological filename order.")
    group.add_argument("--videos", nargs="+", help="Explicit ordered list of video chunk paths.")

    p.add_argument("--output_dir", type=Path, required=True, help="Where to save summary outputs.")
    p.add_argument("--face_landmarker_model", type=Path, required=True, help="Path to face_landmarker.task")
    p.add_argument(
        "--face_detector_model",
        type=Path,
        default=None,
        help="Optional path to BlazeFace short-range model (.tflite). Enables tragion-based face-width estimate.",
    )

    p.add_argument("--frame_stride", type=int, default=2, help="Analyze every Nth frame. 1 = every frame.")
    p.add_argument("--detector_stride", type=int, default=10, help="Run face detector every N processed frames.")
    p.add_argument("--fps_fallback", type=float, default=30.0, help="Used if a video reports invalid FPS.")

    p.add_argument("--closed_threshold", type=float, default=0.55, help="Enter CLOSED state at or above this blink score.")
    p.add_argument("--open_threshold", type=float, default=0.35, help="Return to OPEN state at or below this blink score.")
    p.add_argument("--min_closed_frames", type=int, default=1, help="Require this many analyzed frames in CLOSED state before counting a blink.")

    p.add_argument(
        "--reference_face_width_cm",
        type=float,
        default=None,
        help="Optional known face width in cm. Used to derive cm-per-pixel scale from measured face width.",
    )
    p.add_argument(
        "--scale_cm_per_px",
        type=float,
        default=None,
        help="Optional direct scale. If supplied, all measurements are also reported in cm.",
    )
    return p


def main() -> None:
    args = build_argparser().parse_args()

    video_files = list_video_files(args.input_dir, args.videos)

    summary = analyze_videos(
        video_files=video_files,
        output_dir=args.output_dir,
        face_landmarker_model=args.face_landmarker_model,
        face_detector_model=args.face_detector_model,
        frame_stride=max(1, args.frame_stride),
        detector_stride=max(1, args.detector_stride),
        closed_threshold=args.closed_threshold,
        open_threshold=args.open_threshold,
        min_closed_frames=max(1, args.min_closed_frames),
        fps_fallback=args.fps_fallback,
        reference_face_width_cm=args.reference_face_width_cm,
        scale_cm_per_px=args.scale_cm_per_px,
    )

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
