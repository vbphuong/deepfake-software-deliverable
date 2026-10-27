"""Extract Barack Obama frame with MediaPipe Pose shoulder bounding boxes.

This script extracts a single representative frame of Barack Obama from the dataset,
runs Google MediaPipe Pose landmark detection to identify the anatomical left and right
shoulder joints (landmarks 11 & 12), computes the shoulder ROI bounding boxes using
the project's H1 / Bundle 4a pose-box formulation (`respsync.posebox`), and draws
ONLY the 2 shoulder bounding boxes (no forehead box, no text annotations).

Usage
-----
    uv run python scripts/extract_obama_pose_shoulder.py
    uv run python scripts/extract_obama_pose_shoulder.py \
        --time-sec 3.0 --output outputs/obama_shoulder_mediapipe.png
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

import cv2

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("extract_obama_pose")

# MediaPipe import check
try:
    import mediapipe as mp

    if not hasattr(mp, "solutions") or not hasattr(mp.solutions, "pose"):
        raise ImportError("mediapipe does not have solutions.pose available.")
except ImportError as err:
    log.error("Failed to import mediapipe: %s", err)
    log.error("Please run: pip install mediapipe==0.10.14 or uv pip install mediapipe==0.10.14")
    sys.exit(1)


# Project geometry formulation (mirrored from src/respsync/posebox.py)
def compute_box_from_landmark(
    lm_x: float,
    lm_y: float,
    D: float,
    frame_w: int,
    frame_h: int,
    width_frac: float = 0.35,
    y_top_frac: float = -0.25,
    y_bot_frac: float = 0.10,
) -> tuple[int, int, int, int] | None:
    """Compute (w, h, x, y) bounding box from a single shoulder landmark."""
    half_w = width_frac * D / 2.0
    y_top = lm_y + y_top_frac * D
    y_bot = lm_y + y_bot_frac * D

    x_left = max(0.0, lm_x - half_w)
    x_right = min(float(frame_w), lm_x + half_w)
    y_top = max(0.0, y_top)
    y_bot = min(float(frame_h), y_bot)

    box_w = x_right - x_left
    box_h = y_bot - y_top

    if box_w < 2 or box_h < 2:
        return None

    final_w = int(box_w) - (int(box_w) % 2)
    final_h = int(box_h) - (int(box_h) % 2)
    final_x = int(round(x_left))
    final_y = int(round(y_top))

    if final_w < 2 or final_h < 2:
        return None

    return (final_w, final_h, final_x, final_y)


def compute_shoulder_boxes(
    pt1_x: float,
    pt1_y: float,
    pt2_x: float,
    pt2_y: float,
    frame_w: int,
    frame_h: int,
    width_frac: float = 0.35,
    y_top_frac: float = -0.25,
    y_bot_frac: float = 0.10,
) -> tuple[tuple[int, int, int, int] | None, tuple[int, int, int, int] | None, float]:
    """Compute (box_left, box_right, D) where box_left is image-left
    and box_right is image-right.
    """
    D = abs(pt1_x - pt2_x)
    if pt1_x <= pt2_x:
        lx, ly = pt1_x, pt1_y
        rx, ry = pt2_x, pt2_y
    else:
        lx, ly = pt2_x, pt2_y
        rx, ry = pt1_x, pt1_y

    box_l = compute_box_from_landmark(
        lx,
        ly,
        D,
        frame_w,
        frame_h,
        width_frac=width_frac,
        y_top_frac=y_top_frac,
        y_bot_frac=y_bot_frac,
    )
    box_r = compute_box_from_landmark(
        rx,
        ry,
        D,
        frame_w,
        frame_h,
        width_frac=width_frac,
        y_top_frac=y_top_frac,
        y_bot_frac=y_bot_frac,
    )
    return box_l, box_r, D


def find_default_obama_video(repo_root: Path) -> Path:
    """Find the most appropriate Barack Obama video in the repository."""
    candidates = [
        repo_root / "outputs" / "h0" / "labelling" / "hdtf__BarackObama_0.mp4",
        repo_root / "outputs" / "h1" / "real" / "hdtf__BarackObama_0__s0__w0.mp4",
        repo_root / "data" / "raw" / "hdtf" / "master" / "BarackObama.video.mp4",
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    raise FileNotFoundError(
        "Could not find any Barack Obama video in expected directories: "
        f"{[str(c) for c in candidates]}"
    )


def extract_obama_image_with_mediapipe_shoulders(
    video_path: Path,
    output_path: Path,
    time_sec: float | None = 3.0,
    frame_idx: int | None = None,
    color_bgr: tuple[int, int, int] = (0, 140, 255),
    thickness: int = 2,
    model_complexity: int = 1,
    min_confidence: float = 0.5,
) -> dict[str, Any]:
    """Extract a single frame and render MediaPipe Pose shoulder bounding boxes.

    Parameters
    ----------
    video_path : Path
        Path to the Obama video file.
    output_path : Path
        Destination path for the annotated PNG/JPG image.
    time_sec : float | None
        Timestamp in seconds to extract (ignored if frame_idx is given).
    frame_idx : int | None
        Specific frame index to extract.
    color_bgr : tuple[int, int, int]
        Bounding box color in BGR format (default is orange: (0, 140, 255)).
    thickness : int
        Line thickness for the rectangles (default 2).
    model_complexity : int
        MediaPipe model complexity (0, 1, or 2).
    min_confidence : float
        Minimum detection confidence.

    Returns
    -------
    dict[str, Any]
        Metadata including landmark coordinates, bounding boxes, and output path.
    """
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video file: {video_path}")

    native_fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    native_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    native_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Determine frame index
    if frame_idx is not None:
        target_frame = max(0, min(total_frames - 1, frame_idx))
    elif time_sec is not None:
        target_frame = max(0, min(total_frames - 1, int(round(time_sec * native_fps))))
    else:
        target_frame = 0

    log.info(
        "Reading video %s (%dx%d, %.2f fps, %d frames) at frame %d (t=%.2fs)...",
        video_path.name,
        native_w,
        native_h,
        native_fps,
        total_frames,
        target_frame,
        target_frame / native_fps,
    )

    cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
    ret, frame_bgr = cap.read()
    cap.release()

    if not ret or frame_bgr is None:
        raise RuntimeError(f"Could not read frame {target_frame} from {video_path}")

    # Run MediaPipe Pose landmark detection
    pose = mp.solutions.pose.Pose(
        static_image_mode=True,
        model_complexity=model_complexity,
        enable_segmentation=False,
        min_detection_confidence=min_confidence,
    )

    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb)
    pose.close()

    if not results.pose_landmarks:
        raise RuntimeError("MediaPipe Pose did not detect any pose landmarks in this frame.")

    lms = results.pose_landmarks.landmark
    # Landmark 11 = Left shoulder, Landmark 12 = Right shoulder
    lm_left = lms[11]
    lm_right = lms[12]

    pt1_x = lm_left.x * native_w
    pt1_y = lm_left.y * native_h
    pt2_x = lm_right.x * native_w
    pt2_y = lm_right.y * native_h

    log.info(
        "MediaPipe Landmarks detected:\n"
        "  - Landmark 11 (Left Shoulder):  x=%.2f, y=%.2f, visibility=%.4f\n"
        "  - Landmark 12 (Right Shoulder): x=%.2f, y=%.2f, visibility=%.4f",
        pt1_x,
        pt1_y,
        lm_left.visibility,
        pt2_x,
        pt2_y,
        lm_right.visibility,
    )

    box_l, box_r, D = compute_shoulder_boxes(
        pt1_x=pt1_x,
        pt1_y=pt1_y,
        pt2_x=pt2_x,
        pt2_y=pt2_y,
        frame_w=native_w,
        frame_h=native_h,
    )

    log.info("Calculated Shoulder Distance D = %.2f px", D)
    log.info(
        "Image-Left Shoulder Box:  %s",
        f"{box_l[0]}:{box_l[1]}:{box_l[2]}:{box_l[3]}" if box_l else "None",
    )
    log.info(
        "Image-Right Shoulder Box: %s",
        f"{box_r[0]}:{box_r[1]}:{box_r[2]}:{box_r[3]}" if box_r else "None",
    )

    # Render boxes onto image
    annotated = frame_bgr.copy()
    for box in [box_l, box_r]:
        if box is not None:
            w, h, x, y = box
            # Draw ONLY the shoulder rectangle. No text, no forehead box.
            cv2.rectangle(annotated, (x, y), (x + w, y + h), color_bgr, thickness)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), annotated)
    log.info("Successfully saved annotated image to: %s", output_path.resolve())

    return {
        "video_path": str(video_path),
        "output_path": str(output_path.resolve()),
        "target_frame": target_frame,
        "target_time_s": target_frame / native_fps,
        "resolution": (native_w, native_h),
        "D_px": D,
        "box_left": f"{box_l[0]}:{box_l[1]}:{box_l[2]}:{box_l[3]}" if box_l else None,
        "box_right": f"{box_r[0]}:{box_r[1]}:{box_r[2]}:{box_r[3]}" if box_r else None,
        "landmark_11": {"x": pt1_x, "y": pt1_y, "visibility": lm_left.visibility},
        "landmark_12": {"x": pt2_x, "y": pt2_y, "visibility": lm_right.visibility},
    }


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Extract 1 Barack Obama frame with MediaPipe Pose shoulder boxes."
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=None,
        help="Path to Barack Obama video. Defaults to standard project HDTF video.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=repo_root / "outputs" / "obama_shoulder_mediapipe.png",
        help="Path to save output image (default: outputs/obama_shoulder_mediapipe.png)",
    )
    parser.add_argument(
        "--time-sec",
        type=float,
        default=3.0,
        help="Timestamp in seconds to extract (default: 3.0)",
    )
    parser.add_argument(
        "--frame-idx",
        type=int,
        default=None,
        help="Specific frame index to extract (overrides --time-sec if provided).",
    )
    parser.add_argument(
        "--color",
        type=str,
        default="0,140,255",
        help="BGR color for shoulder boxes as 'B,G,R' (default: 0,140,255 for orange).",
    )
    parser.add_argument(
        "--thickness",
        type=int,
        default=2,
        help="Line thickness of shoulder boxes (default: 2).",
    )

    args = parser.parse_args()

    v_path = args.video if args.video is not None else find_default_obama_video(repo_root)
    color_parts = [int(c.strip()) for c in args.color.split(",")]
    color_bgr = (color_parts[0], color_parts[1], color_parts[2])

    extract_obama_image_with_mediapipe_shoulders(
        video_path=v_path,
        output_path=args.output,
        time_sec=args.time_sec,
        frame_idx=args.frame_idx,
        color_bgr=color_bgr,
        thickness=args.thickness,
    )


if __name__ == "__main__":
    main()
