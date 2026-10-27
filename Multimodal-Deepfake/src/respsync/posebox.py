"""Pose-landmark shoulder box detection for H1 preprocessing (Bundle 4a).

Uses MediaPipe Pose landmarks 11 (left shoulder) and 12 (right shoulder)
to compute static shoulder boxes per window.  MediaPipe is optional; when
absent every public function degrades gracefully to a fallback path.

Box format: 'w:h:x:y'  (all values in 480 p video space, even integers).
"""

from __future__ import annotations

import concurrent.futures
import logging
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

try:
    import mediapipe as mp  # type: ignore[import-untyped]

    HAS_MEDIAPIPE = True
except ImportError:
    mp = None  # type: ignore[assignment]
    HAS_MEDIAPIPE = False

if mp is not None and not hasattr(mp, "solutions"):
    raise ImportError(
        "mediapipe is installed but has no 'solutions' attribute. "
        "Ensure mediapipe==0.10.14 is installed (install via 'pip install .[pose]' "
        "or 'pip install mediapipe==0.10.14')."
    )

log = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Default config values (override via cfg dict under key 'pose_box')
# ──────────────────────────────────────────────────────────────────────────────
_DEFAULTS: dict[str, Any] = {
    "width_frac": 0.35,
    "y_top_frac": -0.25,
    "y_bot_frac": 0.10,
    "subtitle_gap_px": 20,
    "min_valid_frac": 0.5,
    "min_D_px": 40.0,
    "sample_fps": 5.0,
    "visibility_thr": 0.5,
}

_LEFT_SHOULDER_IDX = 11
_RIGHT_SHOULDER_IDX = 12


def _get_cfg(cfg: dict[str, Any] | None) -> dict[str, Any]:
    """Merge user config with defaults."""
    base = dict(_DEFAULTS)
    if cfg is None:
        try:
            from respsync.config import load_config

            repo_cfg = load_config()
            if "pose_box" in repo_cfg and isinstance(repo_cfg["pose_box"], dict):
                base.update(repo_cfg["pose_box"])
        except Exception:
            pass
    else:
        if "pose_box" in cfg and isinstance(cfg["pose_box"], dict):
            base.update(cfg["pose_box"])
        else:
            for k in _DEFAULTS:
                if k in cfg:
                    base[k] = cfg[k]
    return base


# ──────────────────────────────────────────────────────────────────────────────
# Internal geometry helper (also used directly in tests)
# ──────────────────────────────────────────────────────────────────────────────


def _compute_box_from_landmarks(
    lm_x: float,
    lm_y: float,
    D: float,
    frame_w: int,
    frame_h: int,
    width_frac: float = 0.35,
    y_top_frac: float = -0.25,
    y_bot_frac: float = 0.10,
) -> str | None:
    """Compute one shoulder box string from a single landmark point.

    Parameters
    ----------
    lm_x, lm_y : float
        Landmark position in pixel space (not normalised).
    D : float
        Shoulder distance |x_left − x_right| in pixels.
    frame_w, frame_h : int
        Frame dimensions in pixels.
    width_frac : float
        Box half-width = width_frac * D.
    y_top_frac : float
        Box top offset from shoulder_y (negative = above shoulder).
    y_bot_frac : float
        Box bottom offset from shoulder_y (positive = below shoulder).

    Returns
    -------
    str | None
        Box string 'w:h:x:y' with even width and height, or None if degenerate.
    """
    half_w = width_frac * D / 2.0
    y_top = lm_y + y_top_frac * D
    y_bot = lm_y + y_bot_frac * D

    x_left = lm_x - half_w
    x_right = lm_x + half_w

    # Clip to frame
    x_left = max(0.0, x_left)
    x_right = min(float(frame_w), x_right)
    y_top = max(0.0, y_top)
    y_bot = min(float(frame_h), y_bot)

    box_w = x_right - x_left
    box_h = y_bot - y_top

    if box_w < 2 or box_h < 2:
        return None

    # Round to even
    final_w = int(box_w) - (int(box_w) % 2)
    final_h = int(box_h) - (int(box_h) % 2)
    final_x = int(round(x_left))
    final_y = int(round(y_top))

    if final_w < 2 or final_h < 2:
        return None

    return f"{final_w}:{final_h}:{final_x}:{final_y}"


def compute_shoulder_boxes_from_points(
    pt1_x: float,
    pt1_y: float,
    pt2_x: float,
    pt2_y: float,
    frame_w: int = 854,
    frame_h: int = 480,
    width_frac: float = 0.35,
    y_top_frac: float = -0.25,
    y_bot_frac: float = 0.10,
) -> tuple[str | None, str | None, float]:
    """Compute (box_L, box_R, D) from two shoulder landmark points.

    Guarantees box_L is the IMAGE-LEFT shoulder (smaller x) and box_R is
    the IMAGE-RIGHT shoulder (larger x), matching the convention of
    shoulder_boxes_480.csv, regardless of MediaPipe landmark order or IDs.

    Parameters
    ----------
    pt1_x, pt1_y : float
        Coordinates of first shoulder landmark in pixels.
    pt2_x, pt2_y : float
        Coordinates of second shoulder landmark in pixels.
    frame_w, frame_h : int
        Frame dimensions in pixels.
    width_frac : float
        Box half-width fraction of D.
    y_top_frac : float
        Box top offset fraction of D (negative = above shoulder).
    y_bot_frac : float
        Box bottom offset fraction of D (positive = below shoulder).

    Returns
    -------
    tuple[str | None, str | None, float]
        (box_L, box_R, D) where box_L is image-left and box_R is image-right.
    """
    D = abs(pt1_x - pt2_x)

    # box_L is ALWAYS image-left (smaller x), box_R is ALWAYS image-right (larger x)
    if pt1_x <= pt2_x:
        lx, ly = pt1_x, pt1_y
        rx, ry = pt2_x, pt2_y
    else:
        lx, ly = pt2_x, pt2_y
        rx, ry = pt1_x, pt1_y

    box_L = _compute_box_from_landmarks(
        lm_x=lx,
        lm_y=ly,
        D=D,
        frame_w=frame_w,
        frame_h=frame_h,
        width_frac=width_frac,
        y_top_frac=y_top_frac,
        y_bot_frac=y_bot_frac,
    )
    box_R = _compute_box_from_landmarks(
        lm_x=rx,
        lm_y=ry,
        D=D,
        frame_w=frame_w,
        frame_h=frame_h,
        width_frac=width_frac,
        y_top_frac=y_top_frac,
        y_bot_frac=y_bot_frac,
    )
    return box_L, box_R, D


# ──────────────────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────────────────


def detect_pose_boxes(
    video_path: str | Path,
    dur_s: float = 30.0,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Detect static pose-landmark shoulder boxes for one video window.

    Samples frames at ``sample_fps`` Hz, runs MediaPipe Pose on each frame,
    takes the median of valid landmarks, and returns static box strings in the
    480 p video coordinate space.

    Parameters
    ----------
    video_path : str | Path
        Path to the video file (should already be 480 p, 854×480 or similar).
    dur_s : float
        Duration of the window in seconds (used only for sampling rate).
    cfg : dict | None
        Config dict; reads ``pose_box`` sub-key.

    Returns
    -------
    dict
        Keys: box_L, box_R, n_frames, n_valid, D_px, box_source.
        box_source is 'pose', 'fallback' (caller decides fallback), or
        'no_video' if the file does not exist.
    """
    p = Path(video_path)
    if not p.exists():
        return {
            "box_L": None,
            "box_R": None,
            "n_frames": 0,
            "n_valid": 0,
            "D_px": None,
            "box_source": "no_video",
        }

    c = _get_cfg(cfg)
    sample_fps: float = float(c["sample_fps"])
    vis_thr: float = float(c["visibility_thr"])
    width_frac: float = float(c["width_frac"])
    y_top_frac: float = float(c["y_top_frac"])
    y_bot_frac: float = float(c["y_bot_frac"])

    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        cap.release()
        return {
            "box_L": None,
            "box_R": None,
            "n_frames": 0,
            "n_valid": 0,
            "D_px": None,
            "box_source": "no_video",
        }

    native_fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Build list of frame indices to sample
    step = native_fps / sample_fps
    n_samples = max(1, int(math.floor(dur_s * sample_fps)))
    frame_indices = [min(total_frames - 1, int(round(i * step))) for i in range(n_samples)]
    frame_indices = sorted(set(frame_indices))

    lx_list: list[float] = []
    ly_list: list[float] = []
    rx_list: list[float] = []
    ry_list: list[float] = []

    n_frames = len(frame_indices)

    if not HAS_MEDIAPIPE:
        cap.release()
        return {
            "box_L": None,
            "box_R": None,
            "n_frames": n_frames,
            "n_valid": 0,
            "D_px": None,
            "box_source": "fallback",
        }

    pose = mp.solutions.pose.Pose(  # type: ignore[attr-defined]
        static_image_mode=True,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=0.5,
    )

    try:
        for fi in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(fi))
            ret, frame = cap.read()
            if not ret or frame is None:
                continue

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = pose.process(rgb)

            if result.pose_landmarks is None:
                continue

            lms = result.pose_landmarks.landmark
            lm_l = lms[_LEFT_SHOULDER_IDX]
            lm_r = lms[_RIGHT_SHOULDER_IDX]

            if lm_l.visibility < vis_thr or lm_r.visibility < vis_thr:
                continue

            # MediaPipe returns normalised [0, 1] coords
            lx_list.append(lm_l.x * frame_w)
            ly_list.append(lm_l.y * frame_h)
            rx_list.append(lm_r.x * frame_w)
            ry_list.append(lm_r.y * frame_h)
    finally:
        pose.close()
        cap.release()

    n_valid = len(lx_list)

    if n_valid == 0:
        return {
            "box_L": None,
            "box_R": None,
            "n_frames": n_frames,
            "n_valid": 0,
            "D_px": None,
            "box_source": "fallback",
        }

    lx_med = float(np.median(lx_list))
    ly_med = float(np.median(ly_list))
    rx_med = float(np.median(rx_list))
    ry_med = float(np.median(ry_list))

    box_L, box_R, D_px = compute_shoulder_boxes_from_points(
        pt1_x=lx_med,
        pt1_y=ly_med,
        pt2_x=rx_med,
        pt2_y=ry_med,
        frame_w=frame_w,
        frame_h=frame_h,
        width_frac=width_frac,
        y_top_frac=y_top_frac,
        y_bot_frac=y_bot_frac,
    )

    return {
        "box_L": box_L,
        "box_R": box_R,
        "n_frames": n_frames,
        "n_valid": n_valid,
        "D_px": D_px,
        "box_source": "pose",
    }


def apply_subtitle_gap(
    box_str: str | None,
    subtitle_top_480: float,
    gap_px: int = 20,
) -> str | None:
    """Clip box bottom to ``floor(subtitle_top_480) - gap_px``.

    Parameters
    ----------
    box_str : str | None
        Box string 'w:h:x:y' in 480 p space.
    subtitle_top_480 : float
        Y coordinate of the subtitle top in 480 p space.
    gap_px : int
        Minimum gap in pixels between box bottom and subtitle top.

    Returns
    -------
    str | None
        New box string, or None if resulting height < 2 px.
    """
    if box_str is None:
        return None

    parts = box_str.split(":")
    if len(parts) != 4:
        return None

    w, h, x, y = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
    limit = math.floor(subtitle_top_480) - gap_px
    old_bot = y + h
    new_bot = min(old_bot, limit)

    if new_bot <= y:
        return None

    new_h = new_bot - y
    new_h = new_h - (new_h % 2)
    if new_h < 2:
        return None

    if new_h == h:
        return box_str  # no change

    return f"{w}:{new_h}:{x}:{y}"


def _is_fallback(result: dict[str, Any], cfg_c: dict[str, Any]) -> bool:
    """Return True when pose result should be replaced with a fallback box."""
    n_valid = result.get("n_valid", 0)
    n_frames = result.get("n_frames", 0)
    D_px = result.get("D_px")
    min_frac: float = float(cfg_c["min_valid_frac"])
    min_D: float = float(cfg_c["min_D_px"])

    if n_frames > 0 and n_valid < min_frac * n_frames:
        return True
    if D_px is None or D_px < min_D:
        return True
    return False


def _process_real_window(
    row: dict[str, Any],
    boxes_480_df: pd.DataFrame,
    subtitle_marks_df: pd.DataFrame,
    real_dir: Path,
    cfg_c: dict[str, Any],
) -> dict[str, Any]:
    """Process one real window: detect boxes, apply subtitle gap, apply fallback."""
    wid = str(row["window_id"])
    clip_id = str(row.get("clip_id", ""))
    video_path = real_dir / f"{wid}.mp4"

    result = detect_pose_boxes(video_path, dur_s=float(row.get("len_s", 30.0)), cfg=cfg_c)
    # Pass cfg_c values explicitly
    result_cfg = dict(cfg_c)

    use_fallback = _is_fallback(result, result_cfg) or result["box_source"] in ("no_video",)

    sub_top_480: float | None = None
    sub_row = (
        subtitle_marks_df[subtitle_marks_df["clip_id"] == clip_id]
        if len(subtitle_marks_df) > 0
        else pd.DataFrame()
    )
    if len(sub_row) > 0:
        verdict = str(sub_row.iloc[0].get("verdict", "")).strip().lower()
        if verdict == "overlap":
            raw = sub_row.iloc[0].get("subtitle_top_y")
            if raw is not None and not (isinstance(raw, float) and math.isnan(raw)):
                native_h_raw = sub_row.iloc[0].get("native_h", 480)
                try:
                    native_h = int(float(native_h_raw)) if native_h_raw else 480
                    sub_top_native = float(raw)
                    sub_top_480 = (
                        sub_top_native * 480.0 / native_h if native_h > 0 else sub_top_native
                    )
                except (ValueError, TypeError):
                    sub_top_480 = None

    gap_px = int(cfg_c["subtitle_gap_px"])

    if use_fallback:
        # Use old box from boxes_480_df + subtitle gap
        old_row = boxes_480_df[boxes_480_df["window_id"] == wid]
        box_L_raw: str | None = None
        box_R_raw: str | None = None
        if len(old_row) > 0:
            box_L_raw = old_row.iloc[0].get("box_L_480")
            box_R_raw = old_row.iloc[0].get("box_R_480")
            if isinstance(box_L_raw, float) and math.isnan(box_L_raw):
                box_L_raw = None
            if isinstance(box_R_raw, float) and math.isnan(box_R_raw):
                box_R_raw = None

        box_L_final: str | None = box_L_raw
        box_R_final: str | None = box_R_raw
        sub_cut = 0

        if sub_top_480 is not None:
            new_L = apply_subtitle_gap(box_L_final, sub_top_480, gap_px)
            new_R = apply_subtitle_gap(box_R_final, sub_top_480, gap_px)
            if new_L is not None or box_L_final is None:
                if new_L is not None and box_L_final is not None:
                    old_bot = int(box_L_final.split(":")[3]) + int(box_L_final.split(":")[1])
                    new_bot = int(new_L.split(":")[3]) + int(new_L.split(":")[1])
                    sub_cut = max(0, old_bot - new_bot)
                box_L_final = new_L
            if new_R is not None or box_R_final is None:
                box_R_final = new_R

        return {
            "window_id": wid,
            "box_L": box_L_final,
            "box_R": box_R_final,
            "box_source": "fallback",
            "n_frames": result["n_frames"],
            "n_valid": result["n_valid"],
            "D_px": result["D_px"],
            "sub_cut_px": sub_cut,
        }

    # Pose succeeded — apply subtitle gap
    box_L = result["box_L"]
    box_R = result["box_R"]
    sub_cut = 0

    if sub_top_480 is not None:
        new_L = apply_subtitle_gap(box_L, sub_top_480, gap_px)
        new_R = apply_subtitle_gap(box_R, sub_top_480, gap_px)
        # If gap makes L None but there was a box, fall through (sub_cut > 0, keep None)
        if box_L is not None and new_L is not None:
            old_bot = int(box_L.split(":")[3]) + int(box_L.split(":")[1])
            new_bot = int(new_L.split(":")[3]) + int(new_L.split(":")[1])
            sub_cut = max(0, old_bot - new_bot)
        box_L = new_L
        box_R = new_R

    return {
        "window_id": wid,
        "box_L": box_L,
        "box_R": box_R,
        "box_source": "pose",
        "n_frames": result["n_frames"],
        "n_valid": result["n_valid"],
        "D_px": result["D_px"],
        "sub_cut_px": sub_cut,
    }


def compute_pose_boxes_for_windows(
    windows_df: pd.DataFrame,
    boxes_480_df: pd.DataFrame,
    subtitle_marks_df: pd.DataFrame,
    real_dir: str | Path,
    cfg: dict[str, Any] | None = None,
    workers: int = 1,
    limit: int | None = None,
    splits: tuple[str, ...] = ("train", "val"),
) -> pd.DataFrame:
    """Compute pose-landmark shoulder boxes for real windows.

    Only processes splits in ``splits`` (default ("train", "val")).

    Parameters
    ----------
    windows_df : pd.DataFrame
        Windows manifest; must have columns window_id, clip_id, split, len_s.
    boxes_480_df : pd.DataFrame
        Old shoulder boxes (fallback); columns window_id, box_L_480, box_R_480.
    subtitle_marks_df : pd.DataFrame
        Subtitle marks; columns clip_id, subtitle_top_y, native_h.
    real_dir : str | Path
        Directory containing real window mp4 files.
    cfg : dict | None
        Config dict; pose_box sub-key used.
    workers : int
        Number of threads.
    limit : int | None
        Limit number of windows processed (for smoke tests).
    splits : tuple[str, ...]
        Tuple of split names to process (default ("train", "val")).

    Returns
    -------
    pd.DataFrame
        Columns: window_id, box_L, box_R, box_source, n_frames, n_valid, D_px, sub_cut_px.
    """
    if not HAS_MEDIAPIPE:
        raise RuntimeError(
            "MediaPipe Pose is not available. compute_pose_boxes_for_windows requires "
            "mediapipe==0.10.14. Fallback is only allowed per window on detection failure, "
            "never for the entire stage."
        )

    real_dir = Path(real_dir)
    cfg_c = _get_cfg(cfg)

    df = windows_df[windows_df["split"].isin(splits)].copy()
    if limit is not None and limit > 0:
        df = df.head(limit)

    rows_input = df.to_dict("records")
    log.info("compute_pose_boxes_for_windows: processing %d windows", len(rows_input))

    results: list[dict[str, Any]] = []

    def _task(row: dict[str, Any]) -> dict[str, Any]:
        try:
            return _process_real_window(row, boxes_480_df, subtitle_marks_df, real_dir, cfg_c)
        except Exception as exc:  # noqa: BLE001
            log.warning("Error processing window %s: %s", row.get("window_id"), exc)
            return {
                "window_id": str(row.get("window_id", "")),
                "box_L": None,
                "box_R": None,
                "box_source": "error",
                "n_frames": 0,
                "n_valid": 0,
                "D_px": None,
                "sub_cut_px": 0,
            }

    if workers <= 1:
        for row in rows_input:
            results.append(_task(row))
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(_task, row) for row in rows_input]
            for fut in concurrent.futures.as_completed(futures):
                results.append(fut.result())

    out_df = pd.DataFrame(
        results,
        columns=[
            "window_id",
            "box_L",
            "box_R",
            "box_source",
            "n_frames",
            "n_valid",
            "D_px",
            "sub_cut_px",
        ],
    )
    n_pose = (out_df["box_source"] == "pose").sum()
    n_fallback = (out_df["box_source"] == "fallback").sum()
    log.info(
        "compute_pose_boxes_for_windows: pose=%d, fallback=%d, total=%d",
        n_pose, n_fallback, len(out_df),
    )
    return out_df


def _map_subtitle_top_to_fake(
    subtitle_top_480: float,
    encode_geom: dict[str, Any] | None,
    fake_type: str,
    backend: str | None = None,
    bucket_w: int = 896,
    bucket_h: int = 448,
    real_w: int = 854,
    real_h: int = 480,
) -> float:
    """Map subtitle_top_480 (real 480p y-coord) into fake video y-coord space."""
    if encode_geom is None:
        return subtitle_top_480

    is_f3 = fake_type == "F3" or (backend is not None and "infinitetalk" in backend.lower())

    if is_f3:
        # Step 1: InfiniteTalk bucket transform
        scale_cover = max(float(bucket_w) / real_w, float(bucket_h) / real_h)
        offset_y = (real_h * scale_cover - bucket_h) / 2.0
        y1 = subtitle_top_480 * scale_cover - offset_y
        # Step 2: encode_geom crop/scale
        crop_y = float(encode_geom.get("crop_y", 0))
        crop_h = float(encode_geom.get("crop_h", bucket_h))
        out_h = float(encode_geom.get("out_h", real_h))
        scale_y = out_h / crop_h if crop_h > 0 else 1.0
        return (y1 - crop_y) * scale_y
    else:
        # F1/F2: only encode_geom crop/scale (no bucket)
        crop_y = float(encode_geom.get("crop_y", 0))
        crop_h = float(encode_geom.get("crop_h", real_h))
        out_h = float(encode_geom.get("out_h", real_h))
        scale_y = out_h / crop_h if crop_h > 0 else 1.0
        return (subtitle_top_480 - crop_y) * scale_y


def _process_fake_receipt(
    receipt: dict[str, Any],
    job_row: dict[str, Any],
    boxes_pose_real_df: pd.DataFrame,
    boxes_480_df: pd.DataFrame,
    subtitle_marks_df: pd.DataFrame,
    fakes_dir: Path,
    cfg_c: dict[str, Any],
    fakes_root: Path | None = None,
) -> dict[str, Any]:
    """Process one fake receipt: detect boxes, apply subtitle gap, apply fallback."""
    from respsync.prep import (  # avoid circular at module level
        map_shoulder_box_for_fake,
        resolve_fake_video_path,
    )

    fake_type = str(receipt.get("type", job_row.get("type", "F1"))).strip()
    job_wid = str(job_row.get("window_id", receipt.get("window_id", ""))).strip()
    encode_geom: dict[str, Any] | None = receipt.get("encode_geom")
    backend: str | None = receipt.get("backend")

    split = str(job_row.get("split", "")).strip()
    speaker = str(job_row.get("speaker", "")).strip()
    job_len_s = float(job_row.get("len_s", 30.0))

    # F3 source window stripping and clip duration
    if fake_type == "F3" or job_wid.endswith("__w15"):
        source_window_id = job_wid[:-len("__w15")] if job_wid.endswith("__w15") else job_wid
        len_s = 15.0
        dur_s = float(receipt.get("duration_s", 15.0))
    else:
        source_window_id = job_wid
        len_s = float(receipt.get("duration_s") or job_len_s)
        dur_s = len_s

    out_key = f"{fake_type}__{job_wid}"

    # 1. Resolve fake video path (raises FileNotFoundError if missing)
    video_path = resolve_fake_video_path(receipt, fakes_root=fakes_root, fakes_dir=fakes_dir)

    # 2. Detect pose boxes using actual clip duration
    result = detect_pose_boxes(video_path, dur_s=dur_s, cfg=cfg_c)
    use_fallback = _is_fallback(result, cfg_c) or result["box_source"] in ("no_video",)

    # 3. Subtitle lookup for the source real clip (using source_window_id)
    clip_id = str(receipt.get("clip_id", "")).strip()
    if not clip_id:
        parts_wid = source_window_id.split("__s")
        if len(parts_wid) > 0:
            clip_id = parts_wid[0].replace("hdtf__", "hdtf:")

    sub_top_480_real: float | None = None
    sub_row = (
        subtitle_marks_df[subtitle_marks_df["clip_id"] == clip_id]
        if len(subtitle_marks_df) > 0
        else pd.DataFrame()
    )
    if len(sub_row) > 0:
        verdict = str(sub_row.iloc[0].get("verdict", "")).strip().lower()
        if verdict == "overlap":
            raw = sub_row.iloc[0].get("subtitle_top_y")
            if raw is not None and not (isinstance(raw, float) and math.isnan(raw)):
                native_h_raw = sub_row.iloc[0].get("native_h", 480)
                try:
                    native_h = int(float(native_h_raw)) if native_h_raw else 480
                    sub_top_native = float(raw)
                    sub_top_480_real = (
                        sub_top_native * 480.0 / native_h if native_h > 0 else sub_top_native
                    )
                except (ValueError, TypeError):
                    sub_top_480_real = None

    # Map subtitle to fake space
    sub_top_fake: float | None = None
    if sub_top_480_real is not None:
        sub_top_fake = _map_subtitle_top_to_fake(
            sub_top_480_real, encode_geom, fake_type, backend
        )

    gap_px = int(cfg_c["subtitle_gap_px"])

    if use_fallback:
        # Use old real box (looked up by source_window_id) mapped for this fake type + subtitle gap
        old_real_row = boxes_480_df[boxes_480_df["window_id"] == source_window_id]
        box_L_raw: str | None = None
        box_R_raw: str | None = None
        if len(old_real_row) > 0:
            box_L_raw = old_real_row.iloc[0].get("box_L_480")
            box_R_raw = old_real_row.iloc[0].get("box_R_480")
            if isinstance(box_L_raw, float) and math.isnan(box_L_raw):
                box_L_raw = None
            if isinstance(box_R_raw, float) and math.isnan(box_R_raw):
                box_R_raw = None

        # Map to fake space
        box_L_mapped = map_shoulder_box_for_fake(
            box_L_raw, encode_geom, backend=backend, fake_type=fake_type
        )
        box_R_mapped = map_shoulder_box_for_fake(
            box_R_raw, encode_geom, backend=backend, fake_type=fake_type
        )

        sub_cut = 0
        if sub_top_fake is not None:
            new_L = apply_subtitle_gap(box_L_mapped, sub_top_fake, gap_px)
            new_R = apply_subtitle_gap(box_R_mapped, sub_top_fake, gap_px)
            if box_L_mapped is not None and new_L is not None:
                old_bot = int(box_L_mapped.split(":")[3]) + int(box_L_mapped.split(":")[1])
                new_bot = int(new_L.split(":")[3]) + int(new_L.split(":")[1])
                sub_cut = max(0, old_bot - new_bot)
            box_L_mapped = new_L
            box_R_mapped = new_R

        return {
            "out_key": out_key,
            "source_window_id": source_window_id,
            "box_L": box_L_mapped,
            "box_R": box_R_mapped,
            "box_source": "fallback",
            "n_frames": result["n_frames"],
            "n_valid": result["n_valid"],
            "D_px": result["D_px"],
            "sub_cut_px": sub_cut,
            "type": fake_type,
            "backend": backend,
            "split": split,
            "speaker": speaker,
            "len_s": len_s,
        }

    # Pose succeeded — apply subtitle gap
    box_L = result["box_L"]
    box_R = result["box_R"]
    sub_cut = 0

    if sub_top_fake is not None:
        new_L = apply_subtitle_gap(box_L, sub_top_fake, gap_px)
        new_R = apply_subtitle_gap(box_R, sub_top_fake, gap_px)
        if box_L is not None and new_L is not None:
            old_bot = int(box_L.split(":")[3]) + int(box_L.split(":")[1])
            new_bot = int(new_L.split(":")[3]) + int(new_L.split(":")[1])
            sub_cut = max(0, old_bot - new_bot)
        box_L = new_L
        box_R = new_R

    return {
        "out_key": out_key,
        "source_window_id": source_window_id,
        "box_L": box_L,
        "box_R": box_R,
        "box_source": "pose",
        "n_frames": result["n_frames"],
        "n_valid": result["n_valid"],
        "D_px": result["D_px"],
        "sub_cut_px": sub_cut,
        "type": fake_type,
        "backend": backend,
        "split": split,
        "speaker": speaker,
        "len_s": len_s,
    }


def compute_pose_boxes_for_fakes(
    receipts: list[dict[str, Any]],
    boxes_pose_real_df: pd.DataFrame,
    boxes_480_df: pd.DataFrame,
    subtitle_marks_df: pd.DataFrame,
    fakes_dir: str | Path,
    cfg: dict[str, Any] | None = None,
    workers: int = 1,
    limit: int | None = None,
    jobs_csv: str | Path | None = None,
    fakes_root: str | Path | None = None,
) -> pd.DataFrame:
    """Compute pose-landmark shoulder boxes for all fake windows.

    Parameters
    ----------
    receipts : list[dict]
        Pilot done receipts.  Each has job_id, type, window_id, out_name,
        encode_geom, backend, etc.
    boxes_pose_real_df : pd.DataFrame
        Pose boxes already computed for real windows (for potential use).
    boxes_480_df : pd.DataFrame
        Old shoulder boxes (fallback); columns window_id, box_L_480, box_R_480.
    subtitle_marks_df : pd.DataFrame
        Subtitle marks; columns clip_id, subtitle_top_y, native_h.
    fakes_dir : str | Path
        Root directory for fake videos.
    cfg : dict | None
        Config dict; pose_box sub-key used.
    workers : int
        Number of threads.
    limit : int | None
        Limit number of receipts processed.
    jobs_csv : str | Path | None
        Path to jobs.csv.
    fakes_root : str | Path | None
        Root directory for remote_path resolution.

    Returns
    -------
    pd.DataFrame
        Columns: out_key, source_window_id, box_L, box_R, box_source,
                 n_frames, n_valid, D_px, sub_cut_px, type, backend,
                 split, speaker, len_s.
    """
    if not HAS_MEDIAPIPE:
        raise RuntimeError(
            "MediaPipe Pose is not available. compute_pose_boxes_for_fakes requires "
            "mediapipe==0.10.14. Fallback is only allowed per window on detection failure, "
            "never for the entire stage."
        )

    repo_root = Path(__file__).resolve().parent.parent.parent
    if jobs_csv is None:
        jobs_csv = repo_root / "outputs/h1/jobs.csv"

    jobs_p = Path(jobs_csv)
    if not jobs_p.exists():
        raise FileNotFoundError(f"jobs.csv not found at {jobs_p}")

    jobs_df = pd.read_csv(jobs_p)
    jobs_map: dict[int, dict[str, Any]] = {
        int(r["job_id"]): r.to_dict() for _, r in jobs_df.iterrows()
    }

    fakes_dir = Path(fakes_dir)
    cfg_c = _get_cfg(cfg)

    recs = receipts
    if limit is not None and limit > 0:
        recs = recs[:limit]

    log.info("compute_pose_boxes_for_fakes: processing %d receipts", len(recs))

    results: list[dict[str, Any]] = []

    def _task(r: dict[str, Any]) -> dict[str, Any]:
        jid = r.get("job_id")
        if jid is None or int(jid) not in jobs_map:
            raise ValueError(
                f"Receipt missing or job_id {jid} not found in jobs.csv "
                f"(out_name={r.get('out_name')})"
            )
        job_row = jobs_map[int(jid)]
        return _process_fake_receipt(
            receipt=r,
            job_row=job_row,
            boxes_pose_real_df=boxes_pose_real_df,
            boxes_480_df=boxes_480_df,
            subtitle_marks_df=subtitle_marks_df,
            fakes_dir=fakes_dir,
            cfg_c=cfg_c,
            fakes_root=Path(fakes_root) if fakes_root else None,
        )

    if workers <= 1:
        for r in recs:
            results.append(_task(r))
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(_task, r) for r in recs]
            for fut in concurrent.futures.as_completed(futures):
                results.append(fut.result())

    out_df = pd.DataFrame(
        results,
        columns=[
            "out_key", "source_window_id", "box_L", "box_R", "box_source",
            "n_frames", "n_valid", "D_px", "sub_cut_px", "type", "backend",
            "split", "speaker", "len_s",
        ],
    )
    n_pose = (out_df["box_source"] == "pose").sum()
    n_fallback = (out_df["box_source"] == "fallback").sum()
    log.info(
        "compute_pose_boxes_for_fakes: pose=%d, fallback=%d, total=%d",
        n_pose, n_fallback, len(out_df),
    )
    return out_df


def compute_old20_boxes_for_windows(
    windows_df: pd.DataFrame,
    boxes_480_df: pd.DataFrame,
    subtitle_marks_df: pd.DataFrame,
    gap_px: int = 20,
    limit: int | None = None,
    splits: tuple[str, ...] = ("train", "val"),
) -> pd.DataFrame:
    """Compute old shoulder boxes with 20 px subtitle gap for real windows.

    Applies the 20 px subtitle-gap rule to shoulder_boxes_480.csv:
    - Real clips with subtitle verdict "overlap": box bottom <= floor(sub_top_480 - 20)
    - Output: outputs/h1/shoulder_boxes_old20.csv

    Parameters
    ----------
    windows_df : pd.DataFrame
        outputs/h1/windows.csv.
    boxes_480_df : pd.DataFrame
        outputs/h1/shoulder_boxes_480.csv.
    subtitle_marks_df : pd.DataFrame
        outputs/hdtf_subtitle_check/subtitle_marks.csv.
    gap_px : int
        Subtitle gap in pixels (default 20).
    limit : int, optional
        Limit number of windows.
    splits : tuple[str, ...]
        Tuple of split names to process (default ("train", "val")).

    Returns
    -------
    pd.DataFrame
        Columns: window_id, box_L, box_R, box_source, sub_cut_px.
    """
    df_to_proc = windows_df.copy()
    if "split" in df_to_proc.columns:
        df_to_proc = df_to_proc[df_to_proc["split"].isin(splits)].copy()

    if limit is not None and limit > 0:
        df_to_proc = df_to_proc.iloc[:limit].copy()

    # Index old boxes by window_id
    boxes_map: dict[str, tuple[str | None, str | None]] = {}
    if not boxes_480_df.empty:
        for _, r in boxes_480_df.iterrows():
            wid = str(r["window_id"]).strip()
            bl = r.get("box_L_480")
            br = r.get("box_R_480")
            bl_str = (
                str(bl).strip()
                if pd.notna(bl) and str(bl).strip() not in ("nan", "None", "")
                else None
            )
            br_str = (
                str(br).strip()
                if pd.notna(br) and str(br).strip() not in ("nan", "None", "")
                else None
            )
            boxes_map[wid] = (bl_str, br_str)

    # Index subtitle marks by clip_id
    sub_map: dict[str, dict[str, Any]] = {}
    if not subtitle_marks_df.empty and "clip_id" in subtitle_marks_df.columns:
        for _, sr in subtitle_marks_df.iterrows():
            cid = str(sr["clip_id"]).strip()
            sub_map[cid] = sr.to_dict()

    rows: list[dict[str, Any]] = []
    for _, w_row in df_to_proc.iterrows():
        wid = str(w_row["window_id"]).strip()
        cid = str(w_row.get("clip_id", "")).strip()
        box_L, box_R = boxes_map.get(wid, (None, None))

        sub_cut = 0
        if cid in sub_map:
            s_info = sub_map[cid]
            verdict = str(s_info.get("verdict", "")).strip().lower()
            if verdict == "overlap":
                raw_top = s_info.get("subtitle_top_y")
                if pd.notna(raw_top):
                    native_h_raw = s_info.get("native_h", 480)
                    try:
                        native_h = int(float(native_h_raw)) if native_h_raw else 480
                        sub_top_native = float(raw_top)
                        sub_top_480 = (
                            sub_top_native * 480.0 / native_h
                            if native_h > 0
                            else sub_top_native
                        )
                        newL = apply_subtitle_gap(box_L, sub_top_480, gap_px)
                        newR = apply_subtitle_gap(box_R, sub_top_480, gap_px)
                        if box_L is not None and newL is not None:
                            old_bot = int(box_L.split(":")[3]) + int(box_L.split(":")[1])
                            new_bot = int(newL.split(":")[3]) + int(newL.split(":")[1])
                            sub_cut = max(0, old_bot - new_bot)
                        box_L = newL
                        box_R = newR
                    except (ValueError, TypeError):
                        pass

        rows.append({
            "window_id": wid,
            "box_L": box_L,
            "box_R": box_R,
            "box_source": "old20",
            "sub_cut_px": sub_cut,
        })

    out_df = pd.DataFrame(
        rows,
        columns=["window_id", "box_L", "box_R", "box_source", "sub_cut_px"],
    )
    log.info("compute_old20_boxes_for_windows: processed %d windows", len(out_df))
    return out_df


def compute_old20_boxes_for_fakes(
    receipts: list[dict[str, Any]],
    boxes_480_df: pd.DataFrame,
    subtitle_marks_df: pd.DataFrame,
    jobs_csv: str | Path | None = None,
    gap_px: int = 20,
    limit: int | None = None,
) -> pd.DataFrame:
    """Compute old boxes with 20 px subtitle gap mapped for fake windows.

    Applies the same 20 px subtitle-gap rule to shoulder_boxes_480.csv mapped
    with map_shoulder_box_for_fake, keyed by out_key (e.g. F1__<window_id>).

    Parameters
    ----------
    receipts : list[dict]
        Pilot done receipts.
    boxes_480_df : pd.DataFrame
        outputs/h1/shoulder_boxes_480.csv.
    subtitle_marks_df : pd.DataFrame
        outputs/hdtf_subtitle_check/subtitle_marks.csv.
    jobs_csv : Path or str, optional
        outputs/h1/jobs.csv.
    gap_px : int
        Subtitle gap in pixels (default 20).
    limit : int, optional
        Limit number of receipts.

    Returns
    -------
    pd.DataFrame
        Columns: out_key, source_window_id, box_L, box_R, box_source, sub_cut_px,
                 type, backend, split, speaker, len_s.
    """
    from respsync.prep import map_shoulder_box_for_fake

    repo_root = Path(__file__).resolve().parent.parent.parent
    if jobs_csv is None:
        jobs_csv = repo_root / "outputs/h1/jobs.csv"

    jobs_map: dict[int, dict[str, Any]] = {}
    if Path(jobs_csv).exists():
        jdf = pd.read_csv(jobs_csv)
        for _, jr in jdf.iterrows():
            jobs_map[int(jr["job_id"])] = jr.to_dict()

    # Index old boxes by window_id
    boxes_map: dict[str, tuple[str | None, str | None]] = {}
    if not boxes_480_df.empty:
        for _, r in boxes_480_df.iterrows():
            wid = str(r["window_id"]).strip()
            bl = r.get("box_L_480")
            br = r.get("box_R_480")
            bl_str = (
                str(bl).strip()
                if pd.notna(bl) and str(bl).strip() not in ("nan", "None", "")
                else None
            )
            br_str = (
                str(br).strip()
                if pd.notna(br) and str(br).strip() not in ("nan", "None", "")
                else None
            )
            boxes_map[wid] = (bl_str, br_str)

    # Index subtitle marks by clip_id
    sub_map: dict[str, dict[str, Any]] = {}
    if not subtitle_marks_df.empty and "clip_id" in subtitle_marks_df.columns:
        for _, sr in subtitle_marks_df.iterrows():
            cid = str(sr["clip_id"]).strip()
            sub_map[cid] = sr.to_dict()

    recs = receipts[:limit] if (limit is not None and limit > 0) else receipts

    rows: list[dict[str, Any]] = []
    for r in recs:
        jid = r.get("job_id")
        if jid is None or int(jid) not in jobs_map:
            raise ValueError(
                f"Receipt missing or job_id {jid} not found in jobs.csv "
                f"(out_name={r.get('out_name')})"
            )
        job_row = jobs_map[int(jid)]
        fake_type = str(r.get("type", job_row.get("type", "F1"))).strip()
        job_wid = str(job_row.get("window_id", r.get("window_id", ""))).strip()
        backend = r.get("backend")
        encode_geom = r.get("encode_geom")

        split = str(job_row.get("split", "")).strip()
        speaker = str(job_row.get("speaker", "")).strip()
        job_len_s = float(job_row.get("len_s", 30.0))

        if fake_type == "F3" or job_wid.endswith("__w15"):
            source_window_id = job_wid[:-len("__w15")] if job_wid.endswith("__w15") else job_wid
            len_s = 15.0
        else:
            source_window_id = job_wid
            len_s = float(r.get("duration_s") or job_len_s)

        out_key = f"{fake_type}__{job_wid}"

        box_L_raw, box_R_raw = boxes_map.get(source_window_id, (None, None))
        box_L_mapped = map_shoulder_box_for_fake(
            box_L_raw, encode_geom, backend=backend, fake_type=fake_type
        )
        box_R_mapped = map_shoulder_box_for_fake(
            box_R_raw, encode_geom, backend=backend, fake_type=fake_type
        )

        # Subtitle rule in fake space
        cid = ""
        parts_wid = source_window_id.split("__s")
        if len(parts_wid) > 0:
            cid = parts_wid[0].replace("hdtf__", "hdtf:")

        sub_cut = 0
        if cid in sub_map:
            s_info = sub_map[cid]
            verdict = str(s_info.get("verdict", "")).strip().lower()
            if verdict == "overlap":
                raw_top = s_info.get("subtitle_top_y")
                if pd.notna(raw_top):
                    native_h_raw = s_info.get("native_h", 480)
                    try:
                        native_h = int(float(native_h_raw)) if native_h_raw else 480
                        sub_top_native = float(raw_top)
                        sub_top_480_real = (
                            sub_top_native * 480.0 / native_h
                            if native_h > 0
                            else sub_top_native
                        )
                        sub_top_fake = _map_subtitle_top_to_fake(
                            sub_top_480_real, encode_geom, fake_type, backend
                        )
                        newL = apply_subtitle_gap(box_L_mapped, sub_top_fake, gap_px)
                        newR = apply_subtitle_gap(box_R_mapped, sub_top_fake, gap_px)
                        if box_L_mapped is not None and newL is not None:
                            old_bot = (
                                int(box_L_mapped.split(":")[3])
                                + int(box_L_mapped.split(":")[1])
                            )
                            new_bot = int(newL.split(":")[3]) + int(newL.split(":")[1])
                            sub_cut = max(0, old_bot - new_bot)
                        box_L_mapped = newL
                        box_R_mapped = newR
                    except (ValueError, TypeError):
                        pass

        rows.append({
            "out_key": out_key,
            "source_window_id": source_window_id,
            "box_L": box_L_mapped,
            "box_R": box_R_mapped,
            "box_source": "old20",
            "sub_cut_px": sub_cut,
            "type": fake_type,
            "backend": backend,
            "split": split,
            "speaker": speaker,
            "len_s": len_s,
        })

    out_df = pd.DataFrame(
        rows,
        columns=[
            "out_key",
            "source_window_id",
            "box_L",
            "box_R",
            "box_source",
            "sub_cut_px",
            "type",
            "backend",
            "split",
            "speaker",
            "len_s",
        ],
    )
    log.info("compute_old20_boxes_for_fakes: processed %d fake receipts", len(out_df))
    return out_df


