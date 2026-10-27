#!/usr/bin/env python3
"""
shoulder_detector.py
--------------------
Detect shoulder bounding boxes from a video using MediaPipe Pose.
Returns boxes in "w:h:x:y" format in 480p space, ready for respsync.
"""

import logging
from typing import Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Target height for landmark computation
TARGET_H = 480
# Typical box dimensions around a shoulder landmark (480p space)
BOX_W = 100
BOX_H = 80
# Number of frames to sample for averaging
MAX_FRAMES = 30


# ---------------------------------------------------------------------------
# Default fallback boxes — centred horizontally, upper-body region
# ---------------------------------------------------------------------------
_DEFAULT_BOX_L = f"{BOX_W}:{BOX_H}:{TARGET_H // 2 - BOX_W}:{TARGET_H // 5}"
_DEFAULT_BOX_R = f"{BOX_W}:{BOX_H}:{TARGET_H // 2}:{TARGET_H // 5}"


def _box_str(cx: float, cy: float) -> str:
    """Return 'w:h:x:y' string where (x, y) is the top-left corner."""
    x = max(0, int(cx - BOX_W / 2))
    y = max(0, int(cy - BOX_H / 2))
    return f"{BOX_W}:{BOX_H}:{x}:{y}"


def detect_shoulder_boxes(
    video_path: str,
    target_h: int = TARGET_H,
) -> Tuple[str, str]:
    """
    Detect shoulder bounding boxes from a video.

    Samples up to MAX_FRAMES frames, averages landmark positions, then
    converts to "w:h:x:y" strings in 480p space.

    Parameters
    ----------
    video_path : str
        Absolute path to the input video file.
    target_h : int
        Height of the normalised frame space (default 480).

    Returns
    -------
    (box_l, box_r) : Tuple[str, str]
        box_l — person's left shoulder box string
        box_r — person's right shoulder box string
        Falls back to default centre boxes on any failure.
    """
    try:
        return _run_mediapipe(video_path, target_h)
    except ImportError:
        logger.warning(
            "MediaPipe is not installed. Using default shoulder boxes."
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Shoulder detection failed (%s). Using default boxes.", exc
        )
    return _DEFAULT_BOX_L, _DEFAULT_BOX_R


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _run_mediapipe(video_path: str, target_h: int) -> Tuple[str, str]:
    """Run MediaPipe Pose landmark detection."""
    import mediapipe as mp  # lazy import — may not be installed

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Compute scale factor to bring frame to target_h
    scale = target_h / orig_h if orig_h > 0 else 1.0
    scaled_w = int(orig_w * scale)

    # Choose frame indices to sample
    if total_frames > 0:
        indices = np.linspace(0, min(total_frames - 1, int(fps * 10)), MAX_FRAMES, dtype=int)
    else:
        indices = list(range(MAX_FRAMES))

    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(
        static_image_mode=True,
        model_complexity=1,
        enable_segmentation=False,
    )

    left_pts: list = []   # person's LEFT shoulder  (landmark 11)
    right_pts: list = []  # person's RIGHT shoulder (landmark 12)

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if not ret:
            continue

        # Resize to 480p space
        frame_resized = cv2.resize(frame, (scaled_w, target_h))
        rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb)

        if results.pose_landmarks is None:
            continue

        lms = results.pose_landmarks.landmark
        # Landmark 11 = LEFT_SHOULDER, 12 = RIGHT_SHOULDER (person's view)
        lm_l = lms[mp_pose.PoseLandmark.LEFT_SHOULDER]
        lm_r = lms[mp_pose.PoseLandmark.RIGHT_SHOULDER]

        if lm_l.visibility > 0.4:
            left_pts.append((lm_l.x * scaled_w, lm_l.y * target_h))
        if lm_r.visibility > 0.4:
            right_pts.append((lm_r.x * scaled_w, lm_r.y * target_h))

    cap.release()
    pose.close()

    if not left_pts and not right_pts:
        logger.warning("No shoulder landmarks detected — using default boxes.")
        return _DEFAULT_BOX_L, _DEFAULT_BOX_R

    if left_pts:
        arr_l = np.array(left_pts)
        cx_l, cy_l = arr_l[:, 0].mean(), arr_l[:, 1].mean()
        box_l = _box_str(cx_l, cy_l)
    else:
        box_l = _DEFAULT_BOX_L

    if right_pts:
        arr_r = np.array(right_pts)
        cx_r, cy_r = arr_r[:, 0].mean(), arr_r[:, 1].mean()
        box_r = _box_str(cx_r, cy_r)
    else:
        box_r = _DEFAULT_BOX_R

    logger.info("Shoulder boxes detected — box_l=%s  box_r=%s", box_l, box_r)
    return box_l, box_r
