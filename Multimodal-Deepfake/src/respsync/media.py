"""Low-level media helpers: ffmpeg discovery and raw decode primitives.

All functions use the discovered ffmpeg binary via subprocess (never shell=True).
No re-encoding occurs; frames are read as raw pixel bytes and audio as raw PCM.

Reused by hdtf.py (PLAN_02a) and future plans.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np

PathLike = str | Path

# ---------------------------------------------------------------------------
# ffmpeg discovery
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def find_ffmpeg() -> str:
    """Return the path to a working ffmpeg binary.

    Strategy (same as hdtf_sample_check.find_ffmpeg):
    1. ``shutil.which("ffmpeg")`` (system PATH).
    2. ``imageio_ffmpeg.get_ffmpeg_exe()`` (bundled binary).

    Returns the first candidate whose ``-version`` exits 0 and whose stdout
    contains ``"ffmpeg version"``.

    Raises
    ------
    RuntimeError
        If no working ffmpeg is found.
    """
    candidates: list[str | None] = [shutil.which("ffmpeg")]
    try:
        import imageio_ffmpeg  # type: ignore[import]

        candidates.append(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:  # noqa: BLE001
        pass

    for c in candidates:
        if not c:
            continue
        try:
            r = subprocess.run(
                [c, "-version"],
                capture_output=True,
                text=True,
                timeout=20,
            )
            if r.returncode == 0 and "ffmpeg version" in r.stdout:
                return c
        except Exception:  # noqa: BLE001
            pass

    raise RuntimeError(
        "No working ffmpeg found. Install imageio-ffmpeg: pip install imageio-ffmpeg"
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _run(cmd: list[str], *, capture_output: bool = True) -> subprocess.CompletedProcess:
    """Run a subprocess command and raise RuntimeError on non-zero exit."""
    result = subprocess.run(cmd, capture_output=capture_output, timeout=600)
    if result.returncode != 0:
        stderr_tail = (result.stderr or b"").decode(errors="replace")[-800:]
        raise RuntimeError(
            f"ffmpeg command failed (rc={result.returncode}):\n"
            f"  cmd: {' '.join(cmd[:6])}...\n"
            f"  stderr tail:\n{stderr_tail}"
        )
    return result


# ---------------------------------------------------------------------------
# probe_video
# ---------------------------------------------------------------------------


@lru_cache(maxsize=512)
def _probe_video_cached(path_str: str) -> dict:
    ffmpeg = find_ffmpeg()
    cmd = [
        ffmpeg, "-hide_banner",
        "-i", path_str,
        "-map", "0:v:0",
        "-c", "copy",
        "-f", "framemd5", "-",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    stdout = result.stdout
    stderr = result.stderr

    # Parse time base: e.g. "#tb 0: 1/30000"
    tb_m = re.search(r"#tb\s+\d+:\s*(\d+)/(\d+)", stdout)
    if tb_m:
        tb = int(tb_m.group(1)) / int(tb_m.group(2))
    else:
        tb = 1.0

    # Parse dimensions from #dimensions in framemd5 header or Video: line in stderr
    dim_m = re.search(r"#dimensions\s+\d+:\s*(\d{2,5})x(\d{2,5})", stdout)
    if dim_m:
        width = int(dim_m.group(1))
        height = int(dim_m.group(2))
    else:
        size_m = re.search(r"Video:.*?(\d{2,5})x(\d{2,5})", stderr)
        width = int(size_m.group(1)) if size_m else 0
        height = int(size_m.group(2)) if size_m else 0

    pts_list: list[float] = []
    for line in stdout.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 6:
            try:
                pts_list.append(int(parts[2]) * tb)
            except ValueError:
                pass

    pts_times = np.array(pts_list, dtype=np.float64)
    pts_times.sort()

    if len(pts_times) < 2:
        raise RuntimeError(
            f"probe_video: could not parse pts_time from framemd5 output for {path_str}.\n"
            f"stderr tail:\n{stderr[-600:]}"
        )

    dt = np.diff(pts_times)
    fps = (len(pts_times) - 1) / (pts_times[-1] - pts_times[0])
    cfr = int(len(dt) > 0 and dt.std() / dt.mean() < 0.05)

    n_frames = len(pts_times)
    duration_s = float(pts_times[-1] - pts_times[0]) + (1.0 / fps if fps > 0 else 0)

    return {
        "width": width,
        "height": height,
        "fps": round(float(fps), 3),
        "cfr": cfr,
        "n_frames": n_frames,
        "duration_s": round(duration_s, 4),
    }


def probe_video(path: PathLike) -> dict:
    """Probe video stream properties using ffmpeg framemd5 without decoding.

    Uses ``-map 0:v:0 -c copy -f framemd5 -`` to get packet timestamps and time_base.
    Width/height are parsed from the header or ``Video:`` line.

    Results are cached per resolved path.
    """
    resolved = str(Path(path).resolve())
    # Return a shallow copy so callers cannot mutate the cache
    return dict(_probe_video_cached(resolved))


# ---------------------------------------------------------------------------
# probe_audio
# ---------------------------------------------------------------------------


@lru_cache(maxsize=512)
def _probe_audio_cached(path_str: str) -> dict:
    ffmpeg = find_ffmpeg()

    probe_cmd = [ffmpeg, "-hide_banner", "-i", path_str]
    probe_result = subprocess.run(probe_cmd, capture_output=True, text=True, timeout=60)
    stderr = probe_result.stderr

    aud_m = re.search(r"Audio:.*?(\d+) Hz,\s*([^\n,]+)", stderr)
    if not aud_m:
        raise RuntimeError(
            f"probe_audio: no Audio stream found in {path_str}.\nstderr:\n{stderr[-400:]}"
        )
    audio_sr = int(aud_m.group(1))
    audio_ch = aud_m.group(2).strip()

    decode_cmd = [
        ffmpeg, "-v", "error",
        "-i", path_str,
        "-ac", "1",
        "-ar", str(audio_sr),
        "-f", "s16le", "-",
    ]
    decode_result = subprocess.run(decode_cmd, capture_output=True, timeout=600)
    if decode_result.returncode != 0:
        stderr_tail = decode_result.stderr.decode(errors="replace")[-600:]
        raise RuntimeError(
            f"probe_audio: decode failed for {path_str}.\nstderr:\n{stderr_tail}"
        )
    n_samples = len(decode_result.stdout) // 2
    duration_s = n_samples / audio_sr if audio_sr > 0 else 0.0

    return {
        "audio_sr": audio_sr,
        "audio_ch": audio_ch,
        "duration_s": round(duration_s, 4),
    }


def probe_audio(path: PathLike) -> dict:
    """Probe audio stream properties.

    Results are cached per resolved path.
    """
    resolved = str(Path(path).resolve())
    return dict(_probe_audio_cached(resolved))


# ---------------------------------------------------------------------------
# read_gray
# ---------------------------------------------------------------------------


def read_gray(
    path: PathLike,
    start_s: float,
    dur_s: float,
    width: int | None = None,
    crop: str | None = None,
) -> tuple[np.ndarray, float]:
    """Decode grayscale frames from a segment of a video file.

    Seeks with ``-ss`` before ``-i`` (fast, keyframe-accurate) then trims
    with ``-t dur_s``. Optionally applies a ``crop=w:h:x:y`` filter then
    ``scale=<width>:-2``. **No fps filter** — native frame rate is preserved.

    Parameters
    ----------
    path : str | Path
        Source video file.
    start_s : float
        Segment start in seconds.
    dur_s : float
        Segment duration in seconds.
    width : int | None
        If set, scale the output to this width (height proportional, even).
    crop : str | None
        ffmpeg crop filter value, e.g. ``"640:360:0:0"`` (w:h:x:y).

    Returns
    -------
    tuple[np.ndarray, float]
        ``(frames, fps)`` where ``frames`` is ``uint8`` of shape ``(T, H, W)``
        and ``fps`` is measured from the decoded frame timestamps.
    """
    ffmpeg = find_ffmpeg()

    # Build filter chain.
    filters: list[str] = []
    if crop:
        filters.append(f"crop={crop}")
    if width:
        filters.append(f"scale={width}:-2")
    filters.append("showinfo")  # so we can measure fps from pts_time

    vf = ",".join(filters)

    # We need to capture both stdout (raw frames) and stderr (showinfo output).
    # Use Popen to stream stdout while capturing stderr at end.
    cmd = [
        ffmpeg, "-hide_banner",
        "-ss", str(start_s),
        "-i", str(path),
        "-t", str(dur_s),
        "-vf", vf,
        "-f", "rawvideo",
        "-pix_fmt", "gray",
        "-",
    ]

    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    raw_bytes, stderr_bytes = proc.communicate(timeout=600)
    if proc.returncode != 0:
        stderr_tail = stderr_bytes.decode(errors="replace")[-800:]
        raise RuntimeError(
            f"read_gray failed for {path} [start={start_s}, dur={dur_s}].\n"
            f"stderr:\n{stderr_tail}"
        )

    stderr_text = stderr_bytes.decode(errors="replace")

    # showinfo writes "s:WxH" in each frame line, e.g. "s:320x240".
    # Also accept "WxH" from the stream info line "320x240".
    wh_m = re.search(r"\bs:(\d+)x(\d+)\b", stderr_text)
    if not wh_m:
        # Fallback: parse from stream header line e.g. "320x240 [SAR"
        wh_m = re.search(r"(\d{2,5})x(\d{2,5})\s", stderr_text)
    if not wh_m:
        raise RuntimeError(
            f"read_gray: cannot determine frame dimensions from ffmpeg output.\n"
            f"stderr:\n{stderr_text[-600:]}"
        )
    W = int(wh_m.group(1))
    H = int(wh_m.group(2))
    n_pixels_per_frame = H * W

    if n_pixels_per_frame == 0:
        raise RuntimeError(f"read_gray: zero-size frame dimensions ({W}x{H})")

    n_bytes = len(raw_bytes)
    n_frames_raw = n_bytes // n_pixels_per_frame
    frames = np.frombuffer(raw_bytes[: n_frames_raw * n_pixels_per_frame], dtype=np.uint8)
    frames = frames.reshape(n_frames_raw, H, W)

    # Measure fps from pts_time in stderr.
    pts_times = np.array(
        [float(x) for x in re.findall(r"pts_time:\s*([0-9.eE+\-]+)", stderr_text)]
    )
    if len(pts_times) >= 2:
        fps = (len(pts_times) - 1) / (pts_times[-1] - pts_times[0])
    elif len(pts_times) == 1:
        fps = 1.0 / dur_s if dur_s > 0 else 0.0
    else:
        fps = 0.0

    return frames, float(fps)


# ---------------------------------------------------------------------------
# read_rgb
# ---------------------------------------------------------------------------


def read_rgb(
    path: PathLike,
    start_s: float,
    dur_s: float,
    width: int | None = None,
    crop: str | None = None,
) -> tuple[np.ndarray, float]:
    """Decode RGB frames from a segment of a video file.

    Same as :func:`read_gray` but returns ``rgb24`` frames as ``(T, H, W, 3)``
    uint8 in **RGB** order.

    Parameters
    ----------
    path : str | Path
        Source video file.
    start_s : float
        Segment start in seconds.
    dur_s : float
        Segment duration in seconds.
    width : int | None
        If set, scale the output to this width (height proportional, even).
    crop : str | None
        ffmpeg crop filter value, e.g. ``"640:360:0:0"`` (w:h:x:y).

    Returns
    -------
    tuple[np.ndarray, float]
        ``(frames, fps)`` where ``frames`` is ``uint8`` of shape ``(T, H, W, 3)``
        (RGB order) and ``fps`` is measured from decoded timestamps.
    """
    ffmpeg = find_ffmpeg()

    filters: list[str] = []
    if crop:
        filters.append(f"crop={crop}")
    if width:
        filters.append(f"scale={width}:-2")
    filters.append("showinfo")

    vf = ",".join(filters)

    cmd = [
        ffmpeg, "-hide_banner",
        "-ss", str(start_s),
        "-i", str(path),
        "-t", str(dur_s),
        "-vf", vf,
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-",
    ]

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    raw_bytes, stderr_bytes = proc.communicate(timeout=600)
    if proc.returncode != 0:
        stderr_tail = stderr_bytes.decode(errors="replace")[-800:]
        raise RuntimeError(
            f"read_rgb failed for {path} [start={start_s}, dur={dur_s}].\n"
            f"stderr:\n{stderr_tail}"
        )

    stderr_text = stderr_bytes.decode(errors="replace")

    # showinfo writes "s:WxH" in each frame line.
    wh_m = re.search(r"\bs:(\d+)x(\d+)\b", stderr_text)
    if not wh_m:
        wh_m = re.search(r"(\d{2,5})x(\d{2,5})\s", stderr_text)
    if not wh_m:
        raise RuntimeError(
            f"read_rgb: cannot determine frame dimensions.\nstderr:\n{stderr_text[-600:]}"
        )
    W = int(wh_m.group(1))
    H = int(wh_m.group(2))
    n_pixels_per_frame = H * W * 3

    if n_pixels_per_frame == 0:
        raise RuntimeError(f"read_rgb: zero-size frame dimensions ({W}x{H})")

    n_frames_raw = len(raw_bytes) // n_pixels_per_frame
    frames = np.frombuffer(raw_bytes[: n_frames_raw * n_pixels_per_frame], dtype=np.uint8)
    frames = frames.reshape(n_frames_raw, H, W, 3)

    pts_times = np.array(
        [float(x) for x in re.findall(r"pts_time:\s*([0-9.eE+\-]+)", stderr_text)]
    )
    if len(pts_times) >= 2:
        fps = (len(pts_times) - 1) / (pts_times[-1] - pts_times[0])
    elif len(pts_times) == 1:
        fps = 1.0 / dur_s if dur_s > 0 else 0.0
    else:
        fps = 0.0

    return frames, float(fps)


# ---------------------------------------------------------------------------
# read_audio
# ---------------------------------------------------------------------------


def read_audio(
    path: PathLike,
    start_s: float,
    dur_s: float,
    sr: int = 16000,
) -> np.ndarray:
    """Decode a segment of audio as mono float32 at the given sample rate.

    Parameters
    ----------
    path : str | Path
        Source audio/container file.
    start_s : float
        Segment start in seconds.
    dur_s : float
        Segment duration in seconds.
    sr : int
        Output sample rate (default 16000 Hz).

    Returns
    -------
    np.ndarray
        Mono float32 array of shape ``(N,)``.
    """
    ffmpeg = find_ffmpeg()

    cmd = [
        ffmpeg, "-v", "error",
        "-ss", str(start_s),
        "-i", str(path),
        "-t", str(dur_s),
        "-ac", "1",
        "-ar", str(sr),
        "-f", "s16le", "-",
    ]

    result = subprocess.run(cmd, capture_output=True, timeout=600)
    if result.returncode != 0:
        stderr_tail = result.stderr.decode(errors="replace")[-800:]
        raise RuntimeError(
            f"read_audio failed for {path} [start={start_s}, dur={dur_s}].\n"
            f"stderr:\n{stderr_tail}"
        )

    samples = np.frombuffer(result.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    return samples
