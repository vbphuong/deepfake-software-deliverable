"""Video motion extraction: scene-cut guard, optical flow, and respiration signals.

Implements PLAN_02b §5.
"""

from __future__ import annotations

import logging
from fractions import Fraction
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import scipy.signal

from respsync.media import read_gray

log = logging.getLogger(__name__)

PathLike = str | Path
EXTRACT_VERSION: str = "h0-v3"


def detect_scene_cuts(
    master_video: PathLike,
    start_s: float,
    dur_s: float,
    cut_diff_thr: float = 25.0,
    cut_pad_s: float = 1.0,
    min_segment_s: float = 20.0,
) -> tuple[list[tuple[float, float]], list[float]]:
    """Detect scene cuts and split a segment into clean sub-segments (§5.1).

    Decodes full-frame gray at width 64. A cut is a frame with consecutive-frame
    mean absolute difference > cut_diff_thr (0-255 scale).
    At every cut, drops cut_pad_s on each side; sub-segments < min_segment_s are dropped.

    Parameters
    ----------
    master_video : str | Path
        Path to master video file.
    start_s : float
        Segment start in seconds.
    dur_s : float
        Segment duration in seconds.
    cut_diff_thr : float
        Threshold for frame difference (default 25.0).
    cut_pad_s : float
        Padding dropped on each side of a cut (default 1.0 s).
    min_segment_s : float
        Minimum sub-segment duration in seconds (default 20.0 s).

    Returns
    -------
    tuple[list[tuple[float, float]], list[float]]
        - sub_segments: list of (sub_start, sub_end)
        - cuts: list of cut timestamps in seconds
    """
    try:
        frames, fps = read_gray(master_video, start_s, dur_s, width=64)
    except Exception as exc:
        log.warning("detect_scene_cuts: read_gray failed for %s: %s", master_video, exc)
        return [(start_s, start_s + dur_s)], []

    if len(frames) < 2 or fps <= 0:
        return [(start_s, start_s + dur_s)], []

    # Frame-to-frame diffs
    diffs = np.abs(np.diff(frames.astype(np.float32), axis=0)).mean(axis=(1, 2))
    cut_frame_indices = np.where(diffs > cut_diff_thr)[0]

    cuts: list[float] = []
    for idx in cut_frame_indices:
        t_cut = start_s + float(idx + 1) / fps
        cuts.append(round(t_cut, 4))

    if not cuts:
        if dur_s >= min_segment_s:
            return [(start_s, start_s + dur_s)], []
        return [], []

    # Split segment at cuts
    sub_segments: list[tuple[float, float]] = []
    current_start = start_s

    for t_cut in cuts:
        sub_end = t_cut - cut_pad_s
        if sub_end - current_start >= min_segment_s:
            sub_segments.append((round(current_start, 4), round(sub_end, 4)))
        current_start = t_cut + cut_pad_s

    final_end = start_s + dur_s
    if final_end - current_start >= min_segment_s:
        sub_segments.append((round(current_start, 4), round(final_end, 4)))

    return sub_segments, cuts


def compute_rois(
    face_box: dict[str, Any],
    native_w: int,
    native_h: int,
    shoulder_band_h: list[float] | tuple[float, float] = (1.1, 1.9),
    head_roi_h: list[float] | tuple[float, float] = (0.0, 0.5),
    shoulder_lateral_x_w: list[list[float]] | tuple[tuple[float, float], tuple[float, float]] = (
        (-0.9, -0.1),
        (1.1, 1.9),
    ),
    shoulder_min_side_w: float = 0.4,
) -> tuple[str | None, str | None, str]:
    """Compute crop strings for Lateral Shoulder ROIs and Head ROI (Amendment 07 §1).

    Parameters
    ----------
    face_box : dict
        Dict containing 'face_x', 'face_y', 'face_w', 'face_h'.
    native_w, native_h : int
        Native video dimensions.
    shoulder_band_h : list[float] | tuple[float, float]
        Vertical shoulder band fractions [top, bottom] from face_y.
    head_roi_h : list[float] | tuple[float, float]
        Vertical head ROI band fractions relative to face_y [top, bottom].
        Default (0.0, 0.5) selects upper half of face box (forehead + eyes).
    shoulder_lateral_x_w : tuple or list
        Horizontal fractions for left and right boxes relative to face_w from face_x.
        Default ((-0.9, -0.1), (1.1, 1.9)).
    shoulder_min_side_w : float
        Minimum usable width for a shoulder box in face widths (default 0.4).

    Returns
    -------
    tuple[str | None, str | None, str]
        (shoulder_left_crop, shoulder_right_crop, head_crop) as 'w:h:x:y'.
        Left/right shoulder crop is None if its clipped width < shoulder_min_side_w * face_w.
    """
    fx = float(face_box["face_x"])
    fy = float(face_box["face_y"])
    fw = float(face_box["face_w"])
    fh = float(face_box["face_h"])

    frac_top = float(shoulder_band_h[0])
    frac_bot = float(shoulder_band_h[1])

    # Shoulder vertical range
    sy0 = max(0, int(round(fy + frac_top * fh)))
    sy1 = min(native_h, int(round(fy + frac_bot * fh)))
    sh = max(2, sy1 - sy0)
    sh = sh - (sh % 2)

    min_w_px = float(shoulder_min_side_w) * fw

    # 1. Left lateral box: [fx + a0*fw, fx + a1*fw]
    lat_left = shoulder_lateral_x_w[0]
    lx0 = max(0, int(round(fx + float(lat_left[0]) * fw)))
    lx1 = min(native_w, int(round(fx + float(lat_left[1]) * fw)))
    lw = max(0, lx1 - lx0)
    if lw >= min_w_px:
        lw = lw - (lw % 2)
        shoulder_l_crop = f"{lw}:{sh}:{lx0}:{sy0}"
    else:
        shoulder_l_crop = None

    # 2. Right lateral box: [fx + b0*fw, fx + b1*fw]
    lat_right = shoulder_lateral_x_w[1]
    rx0 = max(0, int(round(fx + float(lat_right[0]) * fw)))
    rx1 = min(native_w, int(round(fx + float(lat_right[1]) * fw)))
    rw = max(0, rx1 - rx0)
    if rw >= min_w_px:
        rw = rw - (rw % 2)
        shoulder_r_crop = f"{rw}:{sh}:{rx0}:{sy0}"
    else:
        shoulder_r_crop = None

    # 3. Head ROI: upper half of face box (y in [y, y + 0.5h], x in [x, x + w])
    h_top = float(head_roi_h[0])
    h_bot = float(head_roi_h[1])
    hy0 = max(0, int(round(fy + h_top * fh)))
    hy1 = min(native_h, int(fy + h_bot * fh))
    hx0 = max(0, int(round(fx)))
    hx1 = min(native_w, int(round(fx + fw)))

    hw = max(2, hx1 - hx0)
    hh = max(2, hy1 - hy0)
    hw = hw - (hw % 2)
    hh = hh - (hh % 2)
    head_crop = f"{hw}:{hh}:{hx0}:{hy0}"

    return shoulder_l_crop, shoulder_r_crop, head_crop


def compute_roi_velocity(
    frames: np.ndarray,
    flow_stride: int = 1,
    flow_texture_q: float = 0.75,
) -> np.ndarray:
    """Compute per-frame median upward vertical velocity over top textured pixels (§1.3).

    Parameters
    ----------
    frames : np.ndarray
        Grayscale video frames of shape (N, H, W).
    flow_stride : int
        Frame stride (default 1). Flow computed between frames i and i + stride.
    flow_texture_q : float
        Quantile threshold for Sobel gradient magnitude (default 0.75).

    Returns
    -------
    np.ndarray
        1D float32 array of upward velocities (-flow_y) in decode pixels.
    """
    n_frames = len(frames)
    if n_frames <= flow_stride:
        return np.zeros(0, dtype=np.float32)

    indices = list(range(0, n_frames - flow_stride, flow_stride))
    v_up = np.zeros(len(indices), dtype=np.float32)

    for k, i in enumerate(indices):
        prev = frames[i]
        curr = frames[i + flow_stride]

        flow = cv2.calcOpticalFlowFarneback(
            prev,
            curr,
            None,
            pyr_scale=0.5,
            levels=3,
            winsize=15,
            iterations=3,
            poly_n=5,
            poly_sigma=1.2,
            flags=0,
        )

        gx = cv2.Sobel(prev, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(prev, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = np.hypot(gx, gy)

        thr = float(np.quantile(grad_mag, flow_texture_q))
        mask = grad_mag >= thr
        flow_y = flow[..., 1]
        v_cand = -flow_y[mask]

        if len(v_cand) > 0:
            v_up[k] = float(np.median(v_cand))
        else:
            v_up[k] = float(np.median(-flow_y))

    return v_up


def process_velocity_to_motion(
    v: np.ndarray,
    effective_fps: float,
    dur_s: float,
    resp_band_hz: list[float] | tuple[float, float] = (0.1, 0.7),
    resp_rate_hz: int = 10,
    zscore: bool = True,
) -> np.ndarray:
    """Process 1D velocity to band-passed displacement signal (§1.4, §5.3, §3.5).

    cumsum -> linear detrend -> Butterworth band-pass (order 2, 0.1-0.7 Hz) ->
    resample to resp_rate_hz -> optional z-score.

    Parameters
    ----------
    v : np.ndarray
        1D velocity time-series in native pixels.
    effective_fps : float
        Effective sampling rate of velocity series (native_fps / flow_stride).
    dur_s : float
        Segment duration in seconds.
    resp_band_hz : tuple[float, float]
        Passband in Hz (default 0.1-0.7 Hz).
    resp_rate_hz : int
        Target output sample rate in Hz (default 10 Hz).
    zscore : bool
        Whether to z-score the final signal (default True).

    Returns
    -------
    np.ndarray
        Processed motion signal at resp_rate_hz.
    """
    target_samples = int(round(dur_s * resp_rate_hz))
    if len(v) < 4:
        raise ValueError("Velocity series too short for filtering")

    disp = np.cumsum(v)
    disp_detrend = scipy.signal.detrend(disp, type="linear")

    low, high = float(resp_band_hz[0]), float(resp_band_hz[1])
    nyquist = 0.5 * effective_fps
    low_norm = max(1e-4, low / nyquist)
    high_norm = min(0.99, high / nyquist)

    if low_norm >= high_norm:
        raise ValueError(
            f"Invalid filter frequencies: low_norm={low_norm:.4f} >= high_norm={high_norm:.4f}"
        )

    sos = scipy.signal.butter(2, [low_norm, high_norm], btype="bandpass", output="sos")
    try:
        filtered = scipy.signal.sosfiltfilt(sos, disp_detrend)
    except Exception as exc:
        log.warning("sosfiltfilt failed in process_velocity_to_motion: %s", exc)
        raise ValueError(f"Filter failed: {exc}") from exc

    frac = Fraction(resp_rate_hz / effective_fps).limit_denominator(1000)
    resampled = scipy.signal.resample_poly(filtered, frac.numerator, frac.denominator)

    if len(resampled) < target_samples:
        resampled = np.pad(resampled, (0, target_samples - len(resampled)), mode="edge")
    elif len(resampled) > target_samples:
        resampled = resampled[:target_samples]

    if not zscore:
        return resampled.astype(np.float32)

    std_val = float(np.std(resampled))
    if std_val > 1e-6:
        r_sig = (resampled - float(np.mean(resampled))) / std_val
    else:
        r_sig = resampled - float(np.mean(resampled))

    return r_sig.astype(np.float32)


def extract_roi_motion(
    master_video: PathLike,
    start_s: float,
    dur_s: float,
    native_fps: float,
    crop: str,
    decode_w_max: int = 160,
    flow_stride: int = 1,
    flow_texture_q: float = 0.75,
    resp_band_hz: list[float] | tuple[float, float] = (0.1, 0.7),
    resp_rate_hz: int = 10,
) -> np.ndarray:
    """Extract motion signal from a single crop (§1.3, §1.4).

    Parameters
    ----------
    master_video : PathLike
        Path to master video file.
    start_s, dur_s : float
        Segment time boundaries.
    native_fps : float
        Native video fps.
    crop : str
        ffmpeg crop string 'w:h:x:y'.
    decode_w_max : int
        Maximum decode width in px (default 160, never upscaled).
    flow_stride : int
        Frame stride (default 1).
    flow_texture_q : float
        Texture quantile threshold (default 0.75).
    resp_band_hz : tuple[float, float]
        Passband in Hz (default 0.1-0.7 Hz).
    resp_rate_hz : int
        Target sample rate in Hz (default 10 Hz).

    Returns
    -------
    np.ndarray
        z-scored 1D float32 signal at resp_rate_hz.
    """
    crop_w = int(crop.split(":")[0])
    decode_w = min(decode_w_max, crop_w)

    frames, fps = read_gray(master_video, start_s, dur_s, width=decode_w, crop=crop)
    effective_native = fps if fps > 0 else (native_fps if native_fps > 0 else 25.0)
    effective_fps = effective_native / float(flow_stride)

    if len(frames) < 4:
        raise ValueError("Too few frames decoded")

    v_decode = compute_roi_velocity(frames, flow_stride=flow_stride, flow_texture_q=flow_texture_q)
    scale = float(crop_w) / float(decode_w)
    v_native = v_decode * scale

    return process_velocity_to_motion(
        v_native,
        effective_fps=effective_fps,
        dur_s=dur_s,
        resp_band_hz=resp_band_hz,
        resp_rate_hz=resp_rate_hz,
        zscore=True,
    )


def extract_shoulder_motion(
    master_video: PathLike,
    start_s: float,
    dur_s: float,
    native_fps: float,
    crop_left: str | None,
    crop_right: str | None,
    decode_w_max: int = 320,
    flow_stride: int = 1,
    flow_texture_q: float = 0.75,
    resp_band_hz: list[float] | tuple[float, float] = (0.1, 0.7),
    resp_rate_hz: int = 10,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Extract lateral shoulder common mode motion and compute QC metrics (§1.1-1.4, §1.7).

    Returns
    -------
    tuple[np.ndarray, dict[str, Any]]
        (shoulder_motion, qc_dict)
        where qc_dict contains: shoulder_sides, corr_lr, cm_dm_ratio.
    """
    if crop_left is None and crop_right is None:
        raise ValueError("No usable shoulder ROI sides")

    effective_native = native_fps if native_fps > 0 else 25.0
    effective_fps = effective_native / float(flow_stride)

    v_L_native = None
    v_R_native = None

    if crop_left is not None:
        cw_l = int(crop_left.split(":")[0])
        dw_l = min(decode_w_max, cw_l)
        frames_l, fps_l = read_gray(master_video, start_s, dur_s, width=dw_l, crop=crop_left)
        if len(frames_l) >= 4:
            if fps_l > 0:
                effective_fps = fps_l / float(flow_stride)
            v_l = compute_roi_velocity(
                frames_l, flow_stride=flow_stride, flow_texture_q=flow_texture_q
            )
            v_L_native = v_l * (float(cw_l) / float(dw_l))

    if crop_right is not None:
        cw_r = int(crop_right.split(":")[0])
        dw_r = min(decode_w_max, cw_r)
        frames_r, fps_r = read_gray(master_video, start_s, dur_s, width=dw_r, crop=crop_right)
        if len(frames_r) >= 4:
            if fps_r > 0:
                effective_fps = fps_r / float(flow_stride)
            v_r = compute_roi_velocity(
                frames_r, flow_stride=flow_stride, flow_texture_q=flow_texture_q
            )
            v_R_native = v_r * (float(cw_r) / float(dw_r))

    if v_L_native is not None and v_R_native is not None:
        min_len = min(len(v_L_native), len(v_R_native))
        v_L = v_L_native[:min_len]
        v_R = v_R_native[:min_len]

        v_common = 0.5 * (v_L + v_R)
        v_diff = 0.5 * (v_L - v_R)

        r_shoulder = process_velocity_to_motion(
            v_common,
            effective_fps=effective_fps,
            dur_s=dur_s,
            resp_band_hz=resp_band_hz,
            resp_rate_hz=resp_rate_hz,
            zscore=True,
        )

        r_L = process_velocity_to_motion(
            v_L,
            effective_fps=effective_fps,
            dur_s=dur_s,
            resp_band_hz=resp_band_hz,
            resp_rate_hz=resp_rate_hz,
            zscore=True,
        )
        r_R = process_velocity_to_motion(
            v_R,
            effective_fps=effective_fps,
            dur_s=dur_s,
            resp_band_hz=resp_band_hz,
            resp_rate_hz=resp_rate_hz,
            zscore=True,
        )
        corr_lr = float(np.corrcoef(r_L, r_R)[0, 1])

        sig_cm = process_velocity_to_motion(
            v_common,
            effective_fps=effective_fps,
            dur_s=dur_s,
            resp_band_hz=resp_band_hz,
            resp_rate_hz=resp_rate_hz,
            zscore=False,
        )
        sig_dm = process_velocity_to_motion(
            v_diff,
            effective_fps=effective_fps,
            dur_s=dur_s,
            resp_band_hz=resp_band_hz,
            resp_rate_hz=resp_rate_hz,
            zscore=False,
        )
        cm_dm_ratio = float(np.std(sig_cm) / (np.std(sig_dm) + 1e-8))

        qc = {
            "shoulder_sides": 2,
            "corr_lr": round(corr_lr, 4),
            "cm_dm_ratio": round(cm_dm_ratio, 4),
        }
        return r_shoulder, qc

    elif v_L_native is not None:
        r_shoulder = process_velocity_to_motion(
            v_L_native,
            effective_fps=effective_fps,
            dur_s=dur_s,
            resp_band_hz=resp_band_hz,
            resp_rate_hz=resp_rate_hz,
            zscore=True,
        )
        qc = {
            "shoulder_sides": 1,
            "corr_lr": np.nan,
            "cm_dm_ratio": np.nan,
        }
        return r_shoulder, qc

    elif v_R_native is not None:
        r_shoulder = process_velocity_to_motion(
            v_R_native,
            effective_fps=effective_fps,
            dur_s=dur_s,
            resp_band_hz=resp_band_hz,
            resp_rate_hz=resp_rate_hz,
            zscore=True,
        )
        qc = {
            "shoulder_sides": 1,
            "corr_lr": np.nan,
            "cm_dm_ratio": np.nan,
        }
        return r_shoulder, qc

    else:
        raise ValueError("Failed to extract velocity from both shoulder sides")


def compute_roi_velocity_and_energy(
    frames: np.ndarray,
    flow_stride: int = 1,
    flow_texture_q: float = 0.75,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-frame median upward vertical velocity and mean motion energy.

    Parameters
    ----------
    frames : np.ndarray
        Grayscale video frames of shape (N, H, W).
    flow_stride : int
        Frame stride (default 1).
    flow_texture_q : float
        Quantile threshold for Sobel gradient magnitude (default 0.75).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        - v_up: 1D float32 array of upward velocities (-flow_y) in decode pixels.
        - energy: 1D float32 array of mean flow magnitude in decode pixels.
    """
    n_frames = len(frames)
    if n_frames <= flow_stride:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

    indices = list(range(0, n_frames - flow_stride, flow_stride))
    v_up = np.zeros(len(indices), dtype=np.float32)
    energy = np.zeros(len(indices), dtype=np.float32)

    for k, i in enumerate(indices):
        prev = frames[i]
        curr = frames[i + flow_stride]

        flow = cv2.calcOpticalFlowFarneback(
            prev,
            curr,
            None,
            pyr_scale=0.5,
            levels=3,
            winsize=15,
            iterations=3,
            poly_n=5,
            poly_sigma=1.2,
            flags=0,
        )

        gx = cv2.Sobel(prev, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(prev, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = np.hypot(gx, gy)

        thr = float(np.quantile(grad_mag, flow_texture_q))
        mask = grad_mag >= thr
        flow_y = flow[..., 1]
        v_cand = -flow_y[mask]

        if len(v_cand) > 0:
            v_up[k] = float(np.median(v_cand))
        else:
            v_up[k] = float(np.median(-flow_y))

        flow_mag = np.hypot(flow[..., 0], flow[..., 1])
        energy[k] = float(np.mean(flow_mag))

    return v_up, energy


def extract_shoulder_motion_sides(
    master_video: PathLike,
    start_s: float,
    dur_s: float,
    native_fps: float,
    crop_left: str | None,
    crop_right: str | None,
    decode_w_max: int = 320,
    flow_stride: int = 1,
    flow_texture_q: float = 0.75,
    resp_band_hz: list[float] | tuple[float, float] = (0.1, 0.7),
    broad_band_hz: list[float] | tuple[float, float] = (0.1, 3.0),
    resp_rate_hz: int = 10,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, Any]]:
    """Extract lateral shoulder motion per side in two frequency bands, plus quality channels.

    Implements PLAN_04 §3.

    Returns
    -------
    tuple[np.ndarray, dict[str, np.ndarray], dict[str, Any]]
        - r_shoulder: z-scored 10 Hz common-mode shoulder signal
          (identical to extract_shoulder_motion).
        - side_signals: dict containing:
            'resp_l', 'resp_r' (respiratory band 0.1-0.7 Hz, un-zscored),
            'broad_l', 'broad_r' (broad band <= 3 Hz, un-zscored),
            'common_mode' (equals r_shoulder),
            'motion_energy' (10 Hz per-step motion energy),
            'corr_lr' (10 Hz rolling 4 s L/R correlation),
            'side_valid_l', 'side_valid_r' (10 Hz binary flags).
        - qc_dict: shoulder_sides, corr_lr, cm_dm_ratio.
    """
    if crop_left is None and crop_right is None:
        raise ValueError("No usable shoulder ROI sides")

    effective_native = native_fps if native_fps > 0 else 25.0
    effective_fps = effective_native / float(flow_stride)
    target_samples = int(round(dur_s * resp_rate_hz))

    v_L_native = None
    v_R_native = None
    e_L_native = None
    e_R_native = None

    if crop_left is not None:
        cw_l = int(crop_left.split(":")[0])
        dw_l = min(decode_w_max, cw_l)
        frames_l, fps_l = read_gray(master_video, start_s, dur_s, width=dw_l, crop=crop_left)
        if len(frames_l) >= 4:
            if fps_l > 0:
                effective_fps = fps_l / float(flow_stride)
            v_l, e_l = compute_roi_velocity_and_energy(
                frames_l, flow_stride=flow_stride, flow_texture_q=flow_texture_q
            )
            scale_l = float(cw_l) / float(dw_l)
            v_L_native = v_l * scale_l
            e_L_native = e_l * scale_l

    if crop_right is not None:
        cw_r = int(crop_right.split(":")[0])
        dw_r = min(decode_w_max, cw_r)
        frames_r, fps_r = read_gray(master_video, start_s, dur_s, width=dw_r, crop=crop_right)
        if len(frames_r) >= 4:
            if fps_r > 0:
                effective_fps = fps_r / float(flow_stride)
            v_r, e_r = compute_roi_velocity_and_energy(
                frames_r, flow_stride=flow_stride, flow_texture_q=flow_texture_q
            )
            scale_r = float(cw_r) / float(dw_r)
            v_R_native = v_r * scale_r
            e_R_native = e_r * scale_r

    # Helper to resample 1D velocity/energy to target_samples at resp_rate_hz
    def _resample(x: np.ndarray) -> np.ndarray:
        if len(x) == 0:
            return np.zeros(target_samples, dtype=np.float32)
        frac = Fraction(resp_rate_hz / effective_fps).limit_denominator(1000)
        res = scipy.signal.resample_poly(x, frac.numerator, frac.denominator)
        if len(res) < target_samples:
            res = np.pad(res, (0, target_samples - len(res)), mode="edge")
        elif len(res) > target_samples:
            res = res[:target_samples]
        return res.astype(np.float32)

    # Per-side signals
    if v_L_native is not None:
        r_resp_l = process_velocity_to_motion(
            v_L_native,
            effective_fps=effective_fps,
            dur_s=dur_s,
            resp_band_hz=resp_band_hz,
            resp_rate_hz=resp_rate_hz,
            zscore=False,
        )
        r_broad_l = process_velocity_to_motion(
            v_L_native,
            effective_fps=effective_fps,
            dur_s=dur_s,
            resp_band_hz=broad_band_hz,
            resp_rate_hz=resp_rate_hz,
            zscore=False,
        )
        side_valid_l = np.ones(target_samples, dtype=np.float32)
        energy_l = _resample(e_L_native)
    else:
        r_resp_l = np.zeros(target_samples, dtype=np.float32)
        r_broad_l = np.zeros(target_samples, dtype=np.float32)
        side_valid_l = np.zeros(target_samples, dtype=np.float32)
        energy_l = np.zeros(target_samples, dtype=np.float32)

    if v_R_native is not None:
        r_resp_r = process_velocity_to_motion(
            v_R_native,
            effective_fps=effective_fps,
            dur_s=dur_s,
            resp_band_hz=resp_band_hz,
            resp_rate_hz=resp_rate_hz,
            zscore=False,
        )
        r_broad_r = process_velocity_to_motion(
            v_R_native,
            effective_fps=effective_fps,
            dur_s=dur_s,
            resp_band_hz=broad_band_hz,
            resp_rate_hz=resp_rate_hz,
            zscore=False,
        )
        side_valid_r = np.ones(target_samples, dtype=np.float32)
        energy_r = _resample(e_R_native)
    else:
        r_resp_r = np.zeros(target_samples, dtype=np.float32)
        r_broad_r = np.zeros(target_samples, dtype=np.float32)
        side_valid_r = np.zeros(target_samples, dtype=np.float32)
        energy_r = np.zeros(target_samples, dtype=np.float32)

    # Combined motion energy
    if v_L_native is not None and v_R_native is not None:
        motion_energy = 0.5 * (energy_l + energy_r)
    elif v_L_native is not None:
        motion_energy = energy_l
    elif v_R_native is not None:
        motion_energy = energy_r
    else:
        raise ValueError("Failed to extract velocity from both shoulder sides")

    # Common mode r_shoulder & QC
    if v_L_native is not None and v_R_native is not None:
        min_len = min(len(v_L_native), len(v_R_native))
        v_L = v_L_native[:min_len]
        v_R = v_R_native[:min_len]

        v_common = 0.5 * (v_L + v_R)
        v_diff = 0.5 * (v_L - v_R)

        r_shoulder = process_velocity_to_motion(
            v_common,
            effective_fps=effective_fps,
            dur_s=dur_s,
            resp_band_hz=resp_band_hz,
            resp_rate_hz=resp_rate_hz,
            zscore=True,
        )

        r_L = process_velocity_to_motion(
            v_L,
            effective_fps=effective_fps,
            dur_s=dur_s,
            resp_band_hz=resp_band_hz,
            resp_rate_hz=resp_rate_hz,
            zscore=True,
        )
        r_R = process_velocity_to_motion(
            v_R,
            effective_fps=effective_fps,
            dur_s=dur_s,
            resp_band_hz=resp_band_hz,
            resp_rate_hz=resp_rate_hz,
            zscore=True,
        )
        corr_lr_scalar = float(np.corrcoef(r_L, r_R)[0, 1])

        sig_cm = process_velocity_to_motion(
            v_common,
            effective_fps=effective_fps,
            dur_s=dur_s,
            resp_band_hz=resp_band_hz,
            resp_rate_hz=resp_rate_hz,
            zscore=False,
        )
        sig_dm = process_velocity_to_motion(
            v_diff,
            effective_fps=effective_fps,
            dur_s=dur_s,
            resp_band_hz=resp_band_hz,
            resp_rate_hz=resp_rate_hz,
            zscore=False,
        )
        cm_dm_ratio = float(np.std(sig_cm) / (np.std(sig_dm) + 1e-8))

        qc = {
            "shoulder_sides": 2,
            "corr_lr": round(corr_lr_scalar, 4),
            "cm_dm_ratio": round(cm_dm_ratio, 4),
        }

        # Rolling 4 s correlation (40 steps at 10 Hz)
        win_size = int(4.0 * resp_rate_hz)
        corr_lr_series = np.zeros(target_samples, dtype=np.float32)
        half_win = win_size // 2
        for t in range(target_samples):
            t0 = max(0, t - half_win)
            t1 = min(target_samples, t + half_win)
            if t1 - t0 >= 5:
                sl_l = r_resp_l[t0:t1]
                sl_r = r_resp_r[t0:t1]
                std_l = float(np.std(sl_l))
                std_r = float(np.std(sl_r))
                if std_l > 1e-6 and std_r > 1e-6:
                    c = float(np.corrcoef(sl_l, sl_r)[0, 1])
                    corr_lr_series[t] = float(np.clip(c, -1.0, 1.0))
                else:
                    corr_lr_series[t] = 0.0
            else:
                corr_lr_series[t] = 0.0

    elif v_L_native is not None:
        r_shoulder = process_velocity_to_motion(
            v_L_native,
            effective_fps=effective_fps,
            dur_s=dur_s,
            resp_band_hz=resp_band_hz,
            resp_rate_hz=resp_rate_hz,
            zscore=True,
        )
        qc = {
            "shoulder_sides": 1,
            "corr_lr": np.nan,
            "cm_dm_ratio": np.nan,
        }
        corr_lr_series = np.full(target_samples, np.nan, dtype=np.float32)

    else:
        r_shoulder = process_velocity_to_motion(
            v_R_native,
            effective_fps=effective_fps,
            dur_s=dur_s,
            resp_band_hz=resp_band_hz,
            resp_rate_hz=resp_rate_hz,
            zscore=True,
        )
        qc = {
            "shoulder_sides": 1,
            "corr_lr": np.nan,
            "cm_dm_ratio": np.nan,
        }
        corr_lr_series = np.full(target_samples, np.nan, dtype=np.float32)

    side_signals = {
        "resp_l": r_resp_l.astype(np.float32),
        "resp_r": r_resp_r.astype(np.float32),
        "broad_l": r_broad_l.astype(np.float32),
        "broad_r": r_broad_r.astype(np.float32),
        "common_mode": r_shoulder.astype(np.float32),
        "motion_energy": motion_energy.astype(np.float32),
        "corr_lr": corr_lr_series.astype(np.float32),
        "side_valid_l": side_valid_l.astype(np.float32),
        "side_valid_r": side_valid_r.astype(np.float32),
    }

    return r_shoulder, side_signals, qc
