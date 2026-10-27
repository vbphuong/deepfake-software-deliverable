"""HDTF data pipeline: annotations, download, segment table, ROI detection, QC.

This module implements PLAN_02a for the HDTF dataset.  It is driven by
``scripts/hdtf.py`` and is intentionally free of argument-parsing logic.

Nothing here re-encodes a master file, uploads data, or makes state-changing
git calls.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

PathLike = str | Path

# ---------------------------------------------------------------------------
# Sidecar schema
# ---------------------------------------------------------------------------

SIDECAR_COLUMNS: tuple[str, ...] = (
    "clip_id",
    "video",
    "speaker",
    "group",
    "url",
    "seg_idx",
    "start_s",
    "end_s",
    "master_video",
    "master_audio",
    "download_status",
    "download_error",
    "native_fps",
    "cfr",
    "width",
    "height",
    "audio_sr",
    "audio_ch",
    "av_gap_s",
    "roi_x",
    "roi_y",
    "roi_w",
    "roi_h",
    "face_found_frac",
    "shoulders_in_frame",
    "n_frames",
    "static_frac_roi",
    "longest_static_s",
    "dup_frac",
    "mean_motion_roi",
    "qc_pass",
    "qc_reason",
    "max_motion_roi",
    "face_x",
    "face_y",
    "face_w",
    "face_h",
    "caption_spike_rate",
    "has_captions",
)

# ---------------------------------------------------------------------------
# §6.1 Annotations
# ---------------------------------------------------------------------------


@dataclass
class Segment:
    """One annotated segment of a HDTF video."""

    clip_id: str
    video: str
    speaker: str
    group: str
    url: str
    seg_idx: int
    start_s: int
    end_s: int


def _mmss(token: str) -> int:
    """Parse ``mm:ss`` → integer seconds."""
    parts = token.strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"Cannot parse time token: {token!r}")
    return int(parts[0]) * 60 + int(parts[1])


def _strip_speaker_digits(video: str) -> str:
    """Remove trailing digits to get the speaker name.

    ``KathyCastor1`` → ``KathyCastor``
    ``Radio10`` → ``Radio``
    Videos that are entirely digits are returned as-is.
    """
    return re.sub(r"\d+$", "", video) or video


def parse_annotations(ann_dir: PathLike, min_segment_s: int = 10) -> list[Segment]:
    """Parse HDTF annotation files for all groups (RD, WDA, WRA).

    Parameters
    ----------
    ann_dir : str | Path
        Directory containing the cloned HDTF_dataset files.
    min_segment_s : int
        Drop segments shorter than this (default 10 s).

    Returns
    -------
    list[Segment]
        All valid segments in annotation order.
    """
    ann_dir = Path(ann_dir)
    segments: list[Segment] = []
    groups = ["RD", "WDA", "WRA"]

    total_dropped_short = 0
    total_dropped_malformed = 0
    total_dropped_no_url = 0

    for group in groups:
        url_file = ann_dir / f"{group}_video_url.txt"
        time_file = ann_dir / f"{group}_annotion_time.txt"

        if not url_file.exists():
            log.warning("URL file not found, skipping group %s: %s", group, url_file)
            continue
        if not time_file.exists():
            log.warning("Time file not found, skipping group %s: %s", group, time_file)
            continue

        # Parse URLs: "video_name  url"
        # First line may have a UTF-8 BOM; video names have NO .mp4 suffix.
        url_map: dict[str, str] = {}
        for raw_line in url_file.read_text(encoding="utf-8-sig").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 2:
                log.warning("[%s] URL line has < 2 parts, skipping: %r", group, line)
                continue
            vname = parts[0].removesuffix(".mp4")
            url_map[vname] = parts[1]

        # Parse time annotations: "video.mp4 mm:ss-mm:ss [mm:ss-mm:ss ...]"
        for raw_line in time_file.read_text(encoding="utf-8-sig").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 2:
                log.warning("[%s] Time line has < 2 parts, skipping: %r", group, line)
                continue
            video = parts[0].removesuffix(".mp4")

            if video not in url_map:
                log.warning(
                    "[%s] Video %r in time file has no URL; skipping.", group, video
                )
                total_dropped_no_url += 1
                continue

            url = url_map[video]

            # Speaker assignment differs by group:
            #   WDA/WRA: strip trailing digits (e.g. KathyCastor1 → KathyCastor).
            #   RD:      speaker = video (e.g. Radio34), EXCEPT Radio34 where
            #            every segment is a different person → speaker is set
            #            per-segment below using clip_id.
            if group == "RD":
                # For Radio34, speaker is assigned per-segment; use a sentinel
                # here and overwrite below.
                speaker = video if video != "Radio34" else None
            else:
                speaker = _strip_speaker_digits(video)

            for seg_idx, time_token in enumerate(parts[1:]):
                try:
                    bounds = time_token.split("-")
                    if len(bounds) != 2:
                        raise ValueError(f"Expected mm:ss-mm:ss, got {time_token!r}")
                    start_s = _mmss(bounds[0])
                    end_s = _mmss(bounds[1])
                except ValueError as exc:
                    log.warning(
                        "[%s] %s seg %d: malformed range %r (%s); skipping.",
                        group, video, seg_idx, time_token, exc,
                    )
                    total_dropped_malformed += 1
                    continue

                if end_s <= start_s:
                    log.warning(
                        "[%s] %s seg %d: end_s=%d <= start_s=%d; skipping.",
                        group, video, seg_idx, end_s, start_s,
                    )
                    total_dropped_malformed += 1
                    continue

                duration = end_s - start_s
                if duration < min_segment_s:
                    log.debug(
                        "[%s] %s seg %d: duration %ds < %ds; dropping.",
                        group, video, seg_idx, duration, min_segment_s,
                    )
                    total_dropped_short += 1
                    continue

                clip_id = f"hdtf:{video}_{seg_idx}"
                # Radio34: each segment is a different speaker → use clip_id as speaker.
                seg_speaker = speaker if speaker is not None else f"{video}_{seg_idx}"
                segments.append(
                    Segment(
                        clip_id=clip_id,
                        video=video,
                        speaker=seg_speaker,
                        group=group,
                        url=url,
                        seg_idx=seg_idx,
                        start_s=start_s,
                        end_s=end_s,
                    )
                )

    log.info(
        "parse_annotations: %d segments loaded "
        "(dropped %d short, %d malformed, %d no-url).",
        len(segments), total_dropped_short, total_dropped_malformed, total_dropped_no_url,
    )
    return segments


# ---------------------------------------------------------------------------
# §6.2 Download
# ---------------------------------------------------------------------------

# yt-dlp error strings that signal a permanently unavailable video.
_UNAVAILABLE_PATTERNS = (
    "video unavailable",
    "this video is unavailable",
    "private video",
    "has been removed",
    "account has been terminated",
    "not available in your country",
    "this video has been removed",
    "no video formats found",
    "not available",          # added 2026-10-06
)


def _is_unavailable_error(error_text: str) -> bool:
    text = error_text.lower()
    return any(p in text for p in _UNAVAILABLE_PATTERNS)


def download_master(
    video: str,
    url: str,
    master_dir: PathLike,
    cfg: dict[str, Any],
) -> tuple[Path | None, Path | None, str, str]:
    """Download video-only and audio-only master streams for a HDTF video.

    No merge, no re-encoding, no postprocessors.  Each stream is downloaded
    to a temporary path and renamed on success.

    Parameters
    ----------
    video : str
        HDTF video identifier (used as filename stem).
    url : str
        YouTube URL.
    master_dir : str | Path
        Directory to save master files into.
    cfg : dict
        The ``hdtf.download`` config sub-dict (retries, backoff_s, etc.).

    Returns
    -------
    tuple[Path | None, Path | None, str, str]
        ``(video_path, audio_path, status, error)``
        Status ∈ {``pending``, ``ok``, ``unavailable``, ``failed``}.
        Paths are ``None`` on failure.
    """
    import yt_dlp  # lazy import so the module loads even without yt-dlp

    master_dir = Path(master_dir)
    master_dir.mkdir(parents=True, exist_ok=True)

    retries: int = int(cfg.get("retries", 4))
    backoff_s: float = float(cfg.get("backoff_s", 30))
    cookies_browser: str | None = cfg.get("cookies_from_browser")

    streams = [
        ("video", "bv*[height<=720][ext=mp4]/bv*[height<=720]"),
        ("audio", "ba[ext=m4a]/ba"),
    ]

    result_paths: dict[str, Path | None] = {"video": None, "audio": None}
    final_status = "ok"
    final_error = ""

    for kind, fmt in streams:
        # Check for an existing complete file (any extension).
        existing = sorted(master_dir.glob(f"{video}.{kind}.*"))
        existing = [p for p in existing if p.stat().st_size > 0 and ".tmp" not in p.suffixes]
        if existing:
            log.info("  %s %s: already exists (%s), skipping.", kind, video, existing[0])
            result_paths[kind] = existing[0]
            continue

        tmp_pattern = str(master_dir / f"{video}.{kind}.%(ext)s.tmp")

        ydl_opts: dict[str, Any] = {
            "quiet": True,
            "no_warnings": True,
            "format": fmt,
            "fixup": "never",
            "outtmpl": tmp_pattern,
            "noprogress": True,
        }
        if cookies_browser:
            ydl_opts["cookiesfrombrowser"] = (cookies_browser,)

        last_error = ""
        success = False

        for attempt in range(1, retries + 1):
            try:
                with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                    info = ydl.extract_info(url, download=True)
                    tmp_path = Path(ydl.prepare_filename(info))

                # Determine final path (strip .tmp suffix).
                final_stem = tmp_path.name
                if final_stem.endswith(".tmp"):
                    final_stem = final_stem[:-4]
                final_path = master_dir / final_stem

                if tmp_path.exists():
                    tmp_path.replace(final_path)
                else:
                    # yt-dlp may have already used the final name.
                    # Check for existing with any ext.
                    found = sorted(master_dir.glob(f"{video}.{kind}.*"))
                    found = [p for p in found if ".tmp" not in p.suffixes and p.stat().st_size > 0]
                    if found:
                        final_path = found[0]
                    else:
                        raise RuntimeError("yt-dlp reported success but output file not found.")

                result_paths[kind] = final_path
                log.info("  %s %s: downloaded -> %s", kind, video, final_path.name)
                success = True
                break

            except Exception as exc:  # noqa: BLE001
                last_error = str(exc)[:400]
                if _is_unavailable_error(last_error):
                    log.warning("  %s %s: unavailable (%s)", kind, video, last_error[:100])
                    final_status = "unavailable"
                    final_error = last_error[:200]
                    break
                wait = backoff_s * attempt
                log.warning(
                    "  %s %s: attempt %d/%d failed (%s); retry in %.0fs.",
                    kind, video, attempt, retries, last_error[:80], wait,
                )
                if attempt < retries:
                    time.sleep(wait)

        if not success and final_status == "ok":
            final_status = "failed"
            final_error = last_error[:200]

        # Clean up any .tmp files left behind.
        for tmp in master_dir.glob(f"{video}.{kind}.*.tmp"):
            try:
                tmp.unlink()
            except OSError:
                pass

    if final_status != "ok":
        return None, None, final_status, final_error

    return result_paths["video"], result_paths["audio"], "ok", ""


# ---------------------------------------------------------------------------
# §6.3 Build tables
# ---------------------------------------------------------------------------

from respsync.schema import MANIFEST_COLUMNS  # noqa: E402 (after dataclass def)


def _empty_sidecar() -> pd.DataFrame:
    return pd.DataFrame(columns=list(SIDECAR_COLUMNS))


def _manifest_row(seg: Segment) -> dict:
    """Build a manifest row for one segment (§4.1)."""
    row = {col: "" for col in MANIFEST_COLUMNS}
    row.update(
        {
            "clip_id": seg.clip_id,
            "dataset": "hdtf",
            "subset": "rvra",
            "label": 0,
            "generator": "none",
            "source_id": seg.video,
            "split": "unassigned",
            "duration_s": float(seg.end_s - seg.start_s),
            "fps": "",
            "audio_sr": "",
            "signal_path": "",
            "extract_version": "",
            "status": "pending",
            "note": "",
            "hf_file": "",
        }
    )
    return row


def _sidecar_row(seg: Segment) -> dict:
    """Build a sidecar row for one segment (§4.2)."""
    return {
        "clip_id": seg.clip_id,
        "video": seg.video,
        "speaker": seg.speaker,
        "group": seg.group,
        "url": seg.url,
        "seg_idx": seg.seg_idx,
        "start_s": seg.start_s,
        "end_s": seg.end_s,
        "master_video": "",
        "master_audio": "",
        "download_status": "pending",
        "download_error": "",
        "native_fps": "",
        "cfr": "",
        "width": "",
        "height": "",
        "audio_sr": "",
        "audio_ch": "",
        "av_gap_s": "",
        "roi_x": "",
        "roi_y": "",
        "roi_w": "",
        "roi_h": "",
        "face_found_frac": "",
        "shoulders_in_frame": "",
        "n_frames": "",
        "static_frac_roi": "",
        "longest_static_s": "",
        "dup_frac": "",
        "mean_motion_roi": "",
        "qc_pass": "",
        "qc_reason": "",
        "max_motion_roi": "",
        "face_x": "",
        "face_y": "",
        "face_w": "",
        "face_h": "",
        "caption_spike_rate": "",
        "has_captions": "",
    }


def build_tables(
    segments: list[Segment],
    existing_sidecar: pd.DataFrame | None = None,
    existing_manifest: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build (or merge) the manifest and sidecar DataFrames.

    Existing rows (keyed by ``clip_id``) are preserved; only new segments are
    appended.  Running twice gives identical output (idempotent).

    Parameters
    ----------
    segments : list[Segment]
        All parsed segments.
    existing_sidecar : pd.DataFrame | None
        Existing sidecar to merge into.
    existing_manifest : pd.DataFrame | None
        Existing manifest to merge into.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        ``(manifest_df, sidecar_df)`` — both keyed by ``clip_id``.
    """
    if existing_sidecar is None or existing_sidecar.empty:
        existing_sidecar = _empty_sidecar()
    if existing_manifest is None or existing_manifest.empty:
        existing_manifest = pd.DataFrame(columns=list(MANIFEST_COLUMNS))

    existing_sidecar_ids: set[str] = set(existing_sidecar["clip_id"])
    existing_manifest_ids: set[str] = set(existing_manifest["clip_id"])

    new_manifest_rows = []
    new_sidecar_rows = []

    for seg in segments:
        if seg.clip_id not in existing_manifest_ids:
            new_manifest_rows.append(_manifest_row(seg))
        if seg.clip_id not in existing_sidecar_ids:
            new_sidecar_rows.append(_sidecar_row(seg))

    manifest_df = pd.concat(
        [existing_manifest, pd.DataFrame(new_manifest_rows, columns=list(MANIFEST_COLUMNS))],
        ignore_index=True,
    )
    sidecar_df = pd.concat(
        [existing_sidecar, pd.DataFrame(new_sidecar_rows, columns=list(SIDECAR_COLUMNS))],
        ignore_index=True,
    )

    return manifest_df, sidecar_df


# ---------------------------------------------------------------------------
# §6.4 Format checks
# ---------------------------------------------------------------------------


def run_format_checks(
    sidecar: pd.DataFrame,
    root: PathLike,
    videos: list[str] | None = None,
) -> pd.DataFrame:
    """Fill format columns in the sidecar for segments with download_status == ok.

    Parameters
    ----------
    sidecar : pd.DataFrame
        The sidecar table (mutated in place, also returned).
    root : str | Path
        Project root (for resolving relative master paths).
    videos : list[str] | None
        Restrict to these video names; None = all ok videos.

    Returns
    -------
    pd.DataFrame
        Updated sidecar.
    """
    from respsync.media import probe_audio, probe_video

    root = Path(root)
    mask = sidecar["download_status"] == "ok"
    if videos:
        mask &= sidecar["video"].isin(videos)

    for idx in sidecar[mask].index:
        row = sidecar.loc[idx]
        mv = root / row["master_video"] if row["master_video"] else None
        ma = root / row["master_audio"] if row["master_audio"] else None

        if not mv or not mv.exists():
            log.warning("format_checks: master_video missing for %s", row["clip_id"])
            continue

        try:
            vinfo = probe_video(mv)
            sidecar.at[idx, "native_fps"] = vinfo["fps"]
            sidecar.at[idx, "cfr"] = vinfo["cfr"]
            sidecar.at[idx, "width"] = vinfo["width"]
            sidecar.at[idx, "height"] = vinfo["height"]
            sidecar.at[idx, "n_frames"] = vinfo["n_frames"]
            v_dur = vinfo["duration_s"]

            # Check segment does not exceed master video duration.
            end_s = float(row["end_s"])
            if end_s > v_dur + 1.0:  # 1s tolerance for rounding
                qr = str(sidecar.at[idx, "qc_reason"] or "")
                reasons = [r for r in qr.split(";") if r]
                if "segment_beyond_video" not in reasons:
                    reasons.append("segment_beyond_video")
                sidecar.at[idx, "qc_reason"] = ";".join(reasons)

        except Exception as exc:  # noqa: BLE001
            log.warning("format_checks: probe_video failed for %s: %s", row["clip_id"], exc)

        if ma and ma.exists():
            try:
                ainfo = probe_audio(ma)
                sidecar.at[idx, "audio_sr"] = ainfo["audio_sr"]
                sidecar.at[idx, "audio_ch"] = ainfo["audio_ch"]
                a_dur = ainfo["duration_s"]

                if v_dur is not None:
                    sidecar.at[idx, "av_gap_s"] = round(abs(v_dur - a_dur), 4)
            except Exception as exc:  # noqa: BLE001
                log.warning("format_checks: probe_audio failed for %s: %s", row["clip_id"], exc)
        else:
            log.warning("format_checks: master_audio missing for %s", row["clip_id"])

    return sidecar


# ---------------------------------------------------------------------------
# §6.5 ROI detection
# ---------------------------------------------------------------------------


def check_shoulders_in_frame(
    fx: float,
    fy: float,
    fw: float,
    fh: float,
    native_w: int,
    native_h: int,
    shoulder_band_h: list[float] | tuple[float, float] = (1.1, 1.9),
) -> int:
    """Determine if shoulders are in frame using the shoulder band rule.

    Parameters
    ----------
    fx, fy, fw, fh : float
        Face bounding box in native pixels.
    native_w, native_h : int
        Native video dimensions.
    shoulder_band_h : list[float] | tuple[float, float]
        Fractions of face height below face_y defining the band [top, bottom].

    Returns
    -------
    int
        1 if the band keeps >= 50% of its height when clipped to the frame
        AND the horizontal check passes; 0 otherwise.
    """
    frac_top = float(shoulder_band_h[0])
    frac_bot = float(shoulder_band_h[1])

    band_y0 = fy + frac_top * fh
    band_y1 = fy + frac_bot * fh
    orig_band_h = band_y1 - band_y0

    clipped_y0 = max(0.0, band_y0)
    clipped_y1 = min(float(native_h), band_y1)
    clipped_h = max(0.0, clipped_y1 - clipped_y0)

    band_ok = (orig_band_h > 0) and (clipped_h / orig_band_h >= 0.5)

    x0 = fx - int(round(0.9 * fw))
    x1 = fx + int(round(1.9 * fw))
    x_margin = int(round(0.10 * (x1 - x0)))  # 10 % of ROI width
    x_ok = (x0 + x_margin >= 0) and (x1 - x_margin <= native_w)

    return 1 if (band_ok and x_ok) else 0


def detect_roi(
    master_video: PathLike,
    start_s: float,
    end_s: float,
    cfg: dict[str, Any],
) -> dict:
    """Detect face and upper-body ROI for one annotated segment.

    Samples one frame every ``roi_sample_every_s`` seconds over the segment.
    Decodes at width 640 for speed, then scales ROI coordinates back to native.

    Parameters
    ----------
    master_video : str | Path
        Path to the master video file.
    start_s, end_s : float
        Segment boundaries in seconds.
    cfg : dict
        The ``hdtf.qc`` sub-dict.

    Returns
    -------
    dict with keys: ``roi_x``, ``roi_y``, ``roi_w``, ``roi_h``,
        ``face_found_frac``, ``shoulders_in_frame``.
    """
    import subprocess

    import cv2  # type: ignore[import]

    from respsync.media import find_ffmpeg, probe_video

    master_video = Path(master_video)
    sample_every_s: float = float(cfg.get("roi_sample_every_s", 0.5))
    dur_s = end_s - start_s

    # Probe native resolution.
    try:
        vinfo = probe_video(master_video)
        native_w = vinfo["width"]
        native_h = vinfo["height"]
    except Exception as exc:  # noqa: BLE001
        log.warning("detect_roi: probe_video failed: %s", exc)
        return _empty_roi()

    decode_width = 640
    sample_fps = 1.0 / sample_every_s if sample_every_s > 0 else 2.0
    vf = f"fps={sample_fps},scale={decode_width}:-2"

    cmd = [
        find_ffmpeg(),
        "-hide_banner",
        "-ss", str(start_s),
        "-i", str(master_video),
        "-t", str(dur_s),
        "-vf", vf,
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    raw_bytes, stderr_bytes = proc.communicate(timeout=600)
    if proc.returncode != 0 or not raw_bytes:
        err_tail = stderr_bytes.decode(errors="replace")[-200:]
        log.warning("detect_roi: sample decode failed: %s", err_tail)
        return _empty_roi()

    stderr_text = stderr_bytes.decode(errors="replace")
    m = re.findall(r"Stream #.*?: Video:.*? (\d{2,5})x(\d{2,5})", stderr_text)
    if not m:
        log.warning("detect_roi: could not parse frame dimensions for %s", master_video)
        return _empty_roi()

    actual_w, actual_h = int(m[-1][0]), int(m[-1][1])
    frame_size = actual_w * actual_h * 3
    n_samples = len(raw_bytes) // frame_size
    if n_samples == 0:
        return _empty_roi()

    # Determine scale factors back to native.
    scale_x = native_w / actual_w if actual_w > 0 else 1.0
    scale_y = native_h / actual_h if actual_h > 0 else 1.0

    # Load Haar cascade.
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)

    found_boxes: list[tuple[int, int, int, int]] = []  # in native pixels
    n_detected = 0

    for i in range(n_samples):
        frame_raw = raw_bytes[i * frame_size : (i + 1) * frame_size]
        frame = np.frombuffer(frame_raw, dtype=np.uint8).reshape((actual_h, actual_w, 3))
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )

        if len(faces) > 0:
            # Keep the largest face.
            largest = max(faces, key=lambda f: f[2] * f[3])
            x, y, w, h = [int(v) for v in largest]
            # Scale back to native.
            nx = int(round(x * scale_x))
            ny = int(round(y * scale_y))
            nw = int(round(w * scale_x))
            nh = int(round(h * scale_y))
            found_boxes.append((nx, ny, nw, nh))
            n_detected += 1

    face_found_frac = n_detected / n_samples


    if n_detected == 0:
        return {
            "roi_x": "",
            "roi_y": "",
            "roi_w": "",
            "roi_h": "",
            "face_found_frac": round(face_found_frac, 4),
            "shoulders_in_frame": 0,
            "face_x": "",
            "face_y": "",
            "face_w": "",
            "face_h": "",
        }

    # Median face box in native pixels.
    arr = np.array(found_boxes)
    fx = int(np.median(arr[:, 0]))
    fy = int(np.median(arr[:, 1]))
    fw = int(np.median(arr[:, 2]))
    fh = int(np.median(arr[:, 3]))

    # Shoulder check with band rule.
    shoulder_band_h = cfg.get("shoulder_band_h", [1.1, 1.9])
    shoulders_in_frame = check_shoulders_in_frame(
        fx, fy, fw, fh, native_w, native_h, shoulder_band_h
    )

    # Compute upper-body ROI from face box (unchanged).
    x0 = fx - int(round(0.9 * fw))
    x1 = fx + int(round(1.9 * fw))
    y0 = fy - int(round(0.2 * fh))
    y1 = fy + int(round(2.4 * fh))

    # Clip ROI to frame bounds and make dimensions even.
    rx = max(0, x0)
    ry = max(0, y0)
    rx1 = min(native_w, x1)
    ry1 = min(native_h, y1)
    rw = rx1 - rx
    rh = ry1 - ry
    # Round to even numbers (ffmpeg crop requirement).
    rw = rw - (rw % 2)
    rh = rh - (rh % 2)

    return {
        "roi_x": rx,
        "roi_y": ry,
        "roi_w": rw,
        "roi_h": rh,
        "face_found_frac": round(face_found_frac, 4),
        "shoulders_in_frame": shoulders_in_frame,
        "face_x": fx,
        "face_y": fy,
        "face_w": fw,
        "face_h": fh,
    }


def _empty_roi() -> dict:
    return {
        "roi_x": "",
        "roi_y": "",
        "roi_w": "",
        "roi_h": "",
        "face_found_frac": 0.0,
        "shoulders_in_frame": 0,
        "face_x": "",
        "face_y": "",
        "face_w": "",
        "face_h": "",
    }


# ---------------------------------------------------------------------------
# §6.6 Freeze and motion QC
# ---------------------------------------------------------------------------


def compute_freeze_and_caption_metrics(
    master_video: PathLike,
    start_s: float,
    end_s: float,
    roi: dict,
    native_fps: float,
    cfg: dict[str, Any],
) -> dict:
    """Decode upper-body ROI once at width 128 to compute freeze and caption metrics.

    Decodes the upper-body ROI once (gray, width 128, native fps, no fps filter)
    and computes the caption band by slicing that array.
    Freeze metrics are computed on the full array.
    """
    from respsync.media import read_gray

    freeze_thr: float = float(cfg.get("freeze_thr", 0.1))
    dur_s = end_s - start_s

    rx, ry, rw, rh = roi.get("roi_x"), roi.get("roi_y"), roi.get("roi_w"), roi.get("roi_h")
    empty_res = {
        "n_frames": 0,
        "static_frac_roi": "",
        "longest_static_s": "",
        "dup_frac": "",
        "mean_motion_roi": "",
        "max_motion_roi": "",
        "caption_spike_rate": "",
        "has_captions": "",
    }

    crop: str | None = None
    if all(v not in ("", None) for v in (rx, ry, rw, rh)):
        crop = f"{int(rw)}:{int(rh)}:{int(rx)}:{int(ry)}"

    try:
        frames, fps = read_gray(master_video, start_s, dur_s, width=128, crop=crop)
    except Exception as exc:  # noqa: BLE001
        log.warning("compute_freeze_and_caption_metrics: read_gray failed: %s", exc)
        return empty_res

    effective_fps = fps if fps > 0 else (native_fps if native_fps > 0 else 25.0)

    if len(frames) < 2:
        res = dict(empty_res)
        res["n_frames"] = len(frames)
        return res

    # 1. Freeze metrics on the full upper-body ROI array
    frames_i16 = frames.astype(np.int16)
    d_full = np.abs(np.diff(frames_i16, axis=0)).mean(axis=(1, 2))  # (T-1,) float

    static_mask = d_full < freeze_thr
    static_frac = float(static_mask.mean())
    dup_frac = float((d_full == 0).mean())
    mean_motion = float(d_full.mean())
    max_motion = round(float(np.max(d_full)), 4)

    # Longest run of static frames.
    best_run = cur_run = 0
    for s in static_mask:
        if s:
            cur_run += 1
            best_run = max(best_run, cur_run)
        else:
            cur_run = 0
    longest_static_s = best_run / effective_fps if effective_fps > 0 else 0.0

    # 2. Caption metrics by slicing the shoulder band from the decoded array
    cap_rate: Any = ""
    has_captions: Any = ""
    fx = roi.get("face_x")
    fy = roi.get("face_y")
    fw = roi.get("face_w")
    fh = roi.get("face_h")
    thr = cfg.get("caption_spike_rate_thr")

    if all(v not in ("", None) for v in (fx, fy, fw, fh, ry, rh)):
        fx, fy, fw, fh = float(fx), float(fy), float(fw), float(fh)
        ry_val, rh_val = float(ry), float(rh)
        H_dec = frames.shape[1]

        shoulder_band_h = cfg.get("shoulder_band_h", [1.1, 1.9])
        frac_top = float(shoulder_band_h[0])
        frac_bot = float(shoulder_band_h[1])

        by0 = fy + frac_top * fh
        by1 = fy + frac_bot * fh
        rel_top = by0 - ry_val
        rel_bot = by1 - ry_val

        scale_y = H_dec / rh_val if rh_val > 0 else 1.0
        row_start = max(0, min(H_dec, int(round(rel_top * scale_y))))
        row_end = max(0, min(H_dec, int(round(rel_bot * scale_y))))

        if row_end > row_start:
            band_frames = frames[:, row_start:row_end, :]
            band_i16 = band_frames.astype(np.int16)
            d_band = np.abs(np.diff(band_i16, axis=0)).mean(axis=(1, 2))
            n_spikes = detect_caption_spikes(d_band, effective_fps, merge_window_s=0.5)

            if dur_s > 0:
                cap_rate = round((n_spikes * 60.0) / dur_s, 4)
            else:
                cap_rate = 0.0

            if thr is not None and thr != "":
                try:
                    has_captions = 1 if cap_rate >= float(thr) else 0
                except (ValueError, TypeError):
                    has_captions = ""

    return {
        "n_frames": len(frames),
        "static_frac_roi": round(static_frac, 4),
        "longest_static_s": round(longest_static_s, 4),
        "dup_frac": round(dup_frac, 4),
        "mean_motion_roi": round(mean_motion, 4),
        "max_motion_roi": max_motion,
        "caption_spike_rate": cap_rate,
        "has_captions": has_captions,
    }


def compute_freeze_metrics(
    master_video: PathLike,
    start_s: float,
    end_s: float,
    roi: dict,
    native_fps: float,
    cfg: dict[str, Any],
) -> dict:
    """Compute freeze / motion metrics on the ROI of one segment."""
    res = compute_freeze_and_caption_metrics(master_video, start_s, end_s, roi, native_fps, cfg)
    return {
        "n_frames": res["n_frames"],
        "static_frac_roi": res["static_frac_roi"],
        "longest_static_s": res["longest_static_s"],
        "dup_frac": res["dup_frac"],
        "mean_motion_roi": res["mean_motion_roi"],
        "max_motion_roi": res["max_motion_roi"],
    }


# ---------------------------------------------------------------------------
# §6.7 Caption metrics
# ---------------------------------------------------------------------------


def detect_caption_spikes(
    d: np.ndarray,
    fps: float,
    merge_window_s: float = 0.5,
) -> int:
    """Count caption spikes in motion diff array d with merge_window_s merging.

    Spike = d_t > max(4 * median(d), 1.0).
    Spikes closer than merge_window_s are merged into a single event.

    Parameters
    ----------
    d : np.ndarray
        Array of per-frame mean pixel differences (T-1,).
    fps : float
        Frame rate in Hz.
    merge_window_s : float
        Cooldown / merge window in seconds (default 0.5s).

    Returns
    -------
    int
        Count of merged caption spike events.
    """
    if len(d) == 0:
        return 0
    med_d = float(np.median(d))
    thr = max(4.0 * med_d, 1.0)
    spike_indices = np.where(d > thr)[0]
    if len(spike_indices) == 0:
        return 0

    effective_fps = fps if fps > 0 else 25.0
    spike_times = spike_indices / effective_fps

    n_spikes = 1
    last_event_t = spike_times[0]
    for t in spike_times[1:]:
        if t - last_event_t >= merge_window_s:
            n_spikes += 1
            last_event_t = t
    return n_spikes


def compute_caption_metrics(
    master_video: PathLike,
    start_s: float,
    end_s: float,
    face_box: dict,
    native_w: int,
    native_h: int,
    native_fps: float,
    cfg: dict[str, Any],
) -> dict:
    """Compute caption spike rate on the shoulder band."""
    roi = dict(face_box)
    if "roi_x" not in roi or roi["roi_x"] in ("", None):
        fx = roi.get("face_x")
        fy = roi.get("face_y")
        fw = roi.get("face_w")
        fh = roi.get("face_h")
        if all(v not in ("", None) for v in (fx, fy, fw, fh)):
            fx, fy, fw, fh = float(fx), float(fy), float(fw), float(fh)
            rx = max(0, int(round(fx - 0.9 * fw)))
            ry = max(0, int(round(fy - 0.2 * fh)))
            rw = min(native_w, int(round(fx + 1.9 * fw))) - rx
            rh = min(native_h, int(round(fy + 2.4 * fh))) - ry
            roi["roi_x"] = rx - (rx % 2)
            roi["roi_y"] = ry - (ry % 2)
            roi["roi_w"] = rw - (rw % 2)
            roi["roi_h"] = rh - (rh % 2)
    res = compute_freeze_and_caption_metrics(master_video, start_s, end_s, roi, native_fps, cfg)
    return {
        "caption_spike_rate": res["caption_spike_rate"],
        "has_captions": res["has_captions"],
    }


# ---------------------------------------------------------------------------
# §6.8 QC verdict
# ---------------------------------------------------------------------------


def compute_qc_verdict(row: pd.Series, cfg: dict[str, Any]) -> tuple[int, str]:
    """Compute the QC pass/fail verdict for one sidecar row.

    Parameters
    ----------
    row : pd.Series
        One row of the sidecar DataFrame.
    cfg : dict
        The ``hdtf.qc`` sub-dict.

    Returns
    -------
    tuple[int, str]
        ``(qc_pass, qc_reason)`` where ``qc_pass ∈ {0, 1}`` and
        ``qc_reason`` is a ``;``-joined list of every failed check.
    """
    min_face_frac: float = float(cfg.get("min_face_found_frac", 0.8))
    freeze_max_run_s: float = float(cfg.get("freeze_max_run_s", 1.0))
    max_av_gap_s: float = float(cfg.get("max_av_gap_s", 0.5))

    failures: list[str] = []

    if str(row.get("download_status", "")) != "ok":
        failures.append("download_not_ok")

    if str(row.get("cfr", "")) not in ("1", "1.0", 1):
        try:
            if int(float(str(row.get("cfr", "")))) != 1:
                failures.append("not_cfr")
        except (ValueError, TypeError):
            failures.append("not_cfr")

    try:
        av_gap = float(row.get("av_gap_s", "nan"))
        if av_gap > max_av_gap_s:
            failures.append("av_gap_too_large")
    except (ValueError, TypeError):
        failures.append("av_gap_unknown")

    try:
        face_frac = float(row.get("face_found_frac", "nan"))
        if face_frac < min_face_frac:
            failures.append("face_found_frac_low")
    except (ValueError, TypeError):
        failures.append("face_found_frac_unknown")

    if str(row.get("shoulders_in_frame", "")) not in ("1", "1.0", 1):
        try:
            if int(float(str(row.get("shoulders_in_frame", "")))) != 1:
                failures.append("shoulders_not_in_frame")
        except (ValueError, TypeError):
            failures.append("shoulders_not_in_frame")

    try:
        longest_s = float(row.get("longest_static_s", "nan"))
        if longest_s >= freeze_max_run_s:
            failures.append("freeze_too_long")
    except (ValueError, TypeError):
        failures.append("freeze_unknown")

    # Check segment_beyond_video (pre-filled by run_format_checks).
    existing_reason = str(row.get("qc_reason", "") or "")
    if "segment_beyond_video" in existing_reason:
        if "segment_beyond_video" not in failures:
            failures.append("segment_beyond_video")

    qc_pass = 1 if not failures else 0
    qc_reason = ";".join(failures)
    return qc_pass, qc_reason
