#!/usr/bin/env python3
"""
audio_utils.py
--------------
Extract audio from a video file to a temporary WAV file.

Uses respsync.media.find_ffmpeg() which discovers ffmpeg from:
  1. System PATH (ffmpeg binary)
  2. imageio-ffmpeg bundled binary (pip install imageio-ffmpeg)
"""

import os
import subprocess
import sys
import tempfile
import logging

logger = logging.getLogger(__name__)


def _get_ffmpeg() -> str:
    """
    Return the path to a working ffmpeg binary.
    Delegates to respsync.media.find_ffmpeg() which also checks imageio-ffmpeg.
    """
    try:
        from respsync.media import find_ffmpeg  # noqa: PLC0415
        return find_ffmpeg()
    except ImportError:
        pass
    except RuntimeError:
        pass

    # Final fallback: try system PATH directly
    import shutil
    ff = shutil.which("ffmpeg")
    if ff:
        return ff

    raise RuntimeError(
        "No working ffmpeg found.\n"
        "Fix option 1 (easiest): pip install imageio-ffmpeg\n"
        "Fix option 2: brew install ffmpeg"
    )


def extract_audio_to_wav(video_path: str, max_duration_s: float = 30.0) -> str:
    """
    Extract audio from a video file and write it to a temporary WAV file.

    Parameters
    ----------
    video_path : str
        Absolute path to the input video file.
    max_duration_s : float
        Maximum duration (seconds) to extract. Defaults to 30 s.

    Returns
    -------
    str
        Path to the temporary WAV file. The caller is responsible for
        deleting this file when done.

    Raises
    ------
    RuntimeError
        If ffmpeg fails or produces no output.
    """
    ffmpeg = _get_ffmpeg()

    tmp_fd, tmp_wav = tempfile.mkstemp(suffix=".wav")
    os.close(tmp_fd)

    cmd = [
        ffmpeg,
        "-y",                        # overwrite output without prompting
        "-i", video_path,            # input video
        "-t", str(max_duration_s),   # limit duration
        "-vn",                       # no video stream
        "-acodec", "pcm_s16le",      # PCM 16-bit little-endian
        "-ar", "16000",              # 16 kHz sample rate (respsync default)
        "-ac", "1",                  # mono
        tmp_wav,
    ]

    try:
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=120,
        )
    except subprocess.TimeoutExpired:
        _safe_remove(tmp_wav)
        raise RuntimeError("ffmpeg timed out while extracting audio.")

    if result.returncode != 0:
        _safe_remove(tmp_wav)
        stderr_msg = result.stderr.decode("utf-8", errors="replace")[-500:]
        raise RuntimeError(
            f"ffmpeg exited with code {result.returncode}:\n{stderr_msg}"
        )

    if not os.path.exists(tmp_wav) or os.path.getsize(tmp_wav) == 0:
        _safe_remove(tmp_wav)
        raise RuntimeError("ffmpeg produced an empty audio file.")

    logger.info("Audio extracted to %s", tmp_wav)
    return tmp_wav


def get_video_duration(video_path: str) -> float:
    """
    Return the duration of a video file in seconds.

    Uses ffprobe if available, otherwise falls back to ffmpeg stderr parsing.
    Returns 0.0 on any failure (caller should substitute a default).
    """
    # Try ffprobe first (same directory as ffmpeg)
    try:
        import shutil
        ffprobe = shutil.which("ffprobe")
        if ffprobe:
            cmd = [
                ffprobe,
                "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                video_path,
            ]
            result = subprocess.run(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30
            )
            if result.returncode == 0:
                raw = result.stdout.decode("utf-8", errors="replace").strip()
                return float(raw)
    except Exception as exc:
        logger.debug("ffprobe failed: %s", exc)

    # Fallback: parse duration from ffmpeg -i stderr
    try:
        ffmpeg = _get_ffmpeg()
        result = subprocess.run(
            [ffmpeg, "-i", video_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=30,
        )
        stderr = result.stderr.decode("utf-8", errors="replace")
        # Look for "Duration: HH:MM:SS.ss"
        import re
        m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", stderr)
        if m:
            h, mn, s = int(m.group(1)), int(m.group(2)), float(m.group(3))
            return h * 3600 + mn * 60 + s
    except Exception as exc:
        logger.warning("Duration detection failed: %s", exc)

    return 0.0


def _safe_remove(path: str) -> None:
    """Remove a file silently, ignoring errors."""
    try:
        os.remove(path)
    except OSError:
        pass
