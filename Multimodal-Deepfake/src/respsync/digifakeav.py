"""DigiFakeAV tar → clips → manifest rows.

This module groups tar members by clip base name, decodes frames and audio,
and converts clips to manifest rows following the data contract in schema.py.
"""

from __future__ import annotations

import io
import json
import logging
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

# Max number of incomplete (open) clips buffered at once before a warning.
_MAX_OPEN_CLIPS = 3

# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------

_FVFA_GEN_RE = re.compile(r"FVFA_with_audio/DigiFakeAV_(?P<gen>[^_/]+)_\d+_\d+\.tar")


def subset_from_path(hf_file: str, folders: dict[str, str]) -> str:
    """Derive the subset key (``'rvra'``, ``'fvfa'``, ``'fvra'``) from *hf_file*.

    Parameters
    ----------
    hf_file : str
        Tar path inside the HF repo.
    folders : dict[str, str]
        Mapping subset key → folder name from config.

    Returns
    -------
    str
        The matched subset key, or ``'unknown'`` if no folder matches.
    """
    for subset_key, folder in folders.items():
        if hf_file.startswith(folder + "/") or f"/{folder}/" in hf_file:
            return subset_key
    return "unknown"


def generator_from_path(hf_file: str) -> str:
    """Parse the generator name from a DigiFakeAV tar filename.

    - Real tars → ``'none'``
    - FVFA tars → the generator name embedded in the filename
      (e.g. ``'sonic'``, ``'hallo'``, ``'echomimic'``)
    - FVRA tars → ``'unknown'`` (generator not in filename)

    Parameters
    ----------
    hf_file : str
        Tar path inside the HF repo.

    Returns
    -------
    str
        Generator name or ``'none'`` / ``'unknown'``.
    """
    if "Real_with_audio" in hf_file:
        return "none"
    m = _FVFA_GEN_RE.search(hf_file)
    if m:
        return m.group("gen")
    if "FVRA_with_audio" in hf_file:
        return "unknown"
    return "unknown"


# ---------------------------------------------------------------------------
# Clip dataclass
# ---------------------------------------------------------------------------


@dataclass
class Clip:
    """One decoded clip from a DigiFakeAV tar file."""

    base_name: str
    subset: str
    hf_file: str
    frames: np.ndarray  # (T, H, W, 3) uint8
    audio: np.ndarray  # (N,) float32 mono
    audio_sr: int
    fps: float
    meta: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Member grouping
# ---------------------------------------------------------------------------


def _base_and_suffix(member_name: str) -> tuple[str, str]:
    """Split a tar member name into (base_name, suffix).

    Example: ``'clips/real_videos_13.frames.npy'`` →
    ``('real_videos_13', 'frames.npy')``.
    """
    fname = member_name.split("/")[-1]  # strip directory prefix
    # Split on first dot to get the base name, rest is the suffix.
    dot = fname.find(".")
    if dot == -1:
        return fname, ""
    return fname[:dot], fname[dot + 1 :]


def group_members(
    members: Iterator[tuple[str, bytes]],
) -> Iterator[dict[str, bytes]]:
    """Group consecutive tar members by clip base name.

    Yields one ``dict[suffix, bytes]`` per clip (plus a ``'_base_name'`` key
    with the clip's base name). The ``'_base_name'`` key is always present.

    If members of the same clip are **not** consecutive, up to
    :data:`_MAX_OPEN_CLIPS` clips are kept open simultaneously. A warning is
    logged when that limit is exceeded.

    Parameters
    ----------
    members : Iterator[tuple[str, bytes]]
        Sequence of ``(member_name, data)`` pairs from a tar stream.

    Yields
    ------
    dict[str, bytes]
        Parts of one clip, keyed by suffix (e.g. ``'frames.npy'``).
    """
    # open_clips: ordered dict of base_name → parts_dict
    open_clips: dict[str, dict[str, bytes]] = {}

    for name, data in members:
        base, suffix = _base_and_suffix(name)
        if not base:
            continue

        if base not in open_clips:
            if len(open_clips) >= _MAX_OPEN_CLIPS:
                # Emit the oldest clip even if incomplete.
                oldest = next(iter(open_clips))
                log.warning(
                    "Buffer full (%d open clips); emitting incomplete clip '%s'.",
                    _MAX_OPEN_CLIPS,
                    oldest,
                )
                yield open_clips.pop(oldest)
            open_clips[base] = {"_base_name": base.encode()}

        open_clips[base][suffix] = data

        # Heuristic: if we see the same base_name again (impossible in a linear
        # stream) or the stream moved to a different base, emit the previous.
        # This is handled naturally by the next iteration; nothing to do here.

    # Emit all remaining clips.
    yield from open_clips.values()


# ---------------------------------------------------------------------------
# Clip parser
# ---------------------------------------------------------------------------


def _load_frames(data: bytes, meta: dict) -> np.ndarray:
    """Decode a frames blob. Tries ``np.load`` first, then raw reshape."""
    buf = io.BytesIO(data)
    # Check for npy magic: \x93NUMPY
    if data[:6] == b"\x93NUMPY":
        arr = np.load(buf, allow_pickle=False)
        # Ensure (T, H, W, 3) layout.
        if arr.ndim == 3:
            # (T, H*W*3) → need shape metadata
            h = meta.get("height") or meta.get("h")
            w = meta.get("width") or meta.get("w")
            if h and w:
                arr = arr.reshape(-1, int(h), int(w), 3)
        return arr.astype(np.uint8)
    # Fallback: treat as raw bytes and reshape using metadata.
    h = meta.get("height") or meta.get("h")
    w = meta.get("width") or meta.get("w")
    n = meta.get("n_frames") or meta.get("frame_count")
    if h is None or w is None:
        raise ValueError("Cannot decode frames: no height/width in metadata.")
    arr = np.frombuffer(data, dtype=np.uint8)
    t = len(arr) // (int(h) * int(w) * 3)
    if n is not None and t != int(n):
        log.warning("Frame count mismatch: metadata=%s bytes-derived=%d", n, t)
    return arr.reshape(t, int(h), int(w), 3)


def _load_audio(data: bytes) -> tuple[np.ndarray, int]:
    """Decode a WAV blob. Returns ``(samples_float32_mono, sample_rate)``."""
    import soundfile as sf

    buf = io.BytesIO(data)
    audio, sr = sf.read(buf, dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)  # stereo → mono
    return audio.astype(np.float32), int(sr)


def _parse_meta(data: bytes) -> dict:
    """Best-effort parse of a metadata blob (JSON or key=value text)."""
    text = data.decode(errors="replace").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    result: dict = {}
    for line in text.splitlines():
        if "=" in line:
            k, _, v = line.partition("=")
            k, v = k.strip(), v.strip()
            try:
                result[k] = int(v)
            except ValueError:
                try:
                    result[k] = float(v)
                except ValueError:
                    result[k] = v
        elif ":" in line:
            k, _, v = line.partition(":")
            k, v = k.strip(), v.strip()
            try:
                result[k] = int(v)
            except ValueError:
                try:
                    result[k] = float(v)
                except ValueError:
                    result[k] = v
    return result


def parse_clip(
    parts: dict[str, bytes],
    subset: str,
    hf_file: str,
    fps_default: float,
) -> Clip:
    """Decode a clip from its raw parts dict.

    Parameters
    ----------
    parts : dict[str, bytes]
        Mapping of file suffix → raw bytes (from :func:`group_members`).
    subset : str
        Clip subset key.
    hf_file : str
        Source tar path.
    fps_default : float
        Fallback frame rate when not found in metadata.

    Returns
    -------
    Clip
        Decoded clip.

    Raises
    ------
    ValueError
        If required parts (frames or audio) are missing, or shapes are invalid.
    """
    base_name = parts.get("_base_name", b"").decode()

    # --- Metadata (parse first; needed for frame reshape) ---
    meta: dict = {}
    for suffix, data in parts.items():
        if suffix.startswith("_"):
            continue
        low = suffix.lower()
        if low in ("meta", "meta.json", "meta.txt", "txt", "json"):
            meta.update(_parse_meta(data))
        elif low.endswith(".json") or low.endswith(".txt"):
            meta.update(_parse_meta(data))

    # --- FPS ---
    fps = float(meta.get("fps") or meta.get("frame_rate") or fps_default)

    # --- Frames ---
    frames_data: bytes | None = None
    for suffix, data in parts.items():
        if suffix.startswith("_"):
            continue
        low = suffix.lower()
        if "frame" in low and (low.endswith(".npy") or low.endswith(".frames")):
            frames_data = data
            break
    # Also try plain .npy
    if frames_data is None:
        for suffix, data in parts.items():
            if suffix.startswith("_"):
                continue
            if suffix.lower().endswith(".npy"):
                frames_data = data
                break

    if frames_data is None:
        raise ValueError(f"Clip '{base_name}': no frames found in parts {list(parts.keys())}")

    frames = _load_frames(frames_data, meta)
    if frames.ndim != 4 or frames.shape[3] != 3:
        raise ValueError(
            f"Clip '{base_name}': frames must be (T,H,W,3) uint8, got shape={frames.shape}"
        )

    # --- Audio ---
    audio_data: bytes | None = None
    for suffix, data in parts.items():
        if suffix.startswith("_"):
            continue
        if suffix.lower().endswith(".wav") or "audio" in suffix.lower():
            audio_data = data
            break

    if audio_data is None:
        raise ValueError(f"Clip '{base_name}': no audio found in parts {list(parts.keys())}")

    audio, audio_sr = _load_audio(audio_data)

    return Clip(
        base_name=base_name,
        subset=subset,
        hf_file=hf_file,
        frames=frames,
        audio=audio,
        audio_sr=audio_sr,
        fps=fps,
        meta=meta,
    )


# ---------------------------------------------------------------------------
# clip → manifest row
# ---------------------------------------------------------------------------


def clip_to_row(clip: Clip) -> dict:
    """Build a manifest row dict from a decoded :class:`Clip`.

    Follows the column mapping in PLAN-01 §5.2.

    Parameters
    ----------
    clip : Clip
        A decoded clip.

    Returns
    -------
    dict
        A dict with all 15 ``MANIFEST_COLUMNS`` keys.
    """
    subset = clip.subset
    base = clip.base_name
    clip_id = f"digifakeav:{subset}_{base}"
    label = 0 if subset == "rvra" else 1
    generator = generator_from_path(clip.hf_file)
    # Try to refine generator from metadata for FVRA.
    if generator == "unknown":
        generator = clip.meta.get("generator", "unknown")
    source_id = (
        clip.meta.get("source_id")
        or clip.meta.get("identity")
        or clip.meta.get("person_id")
        or "unknown"
    )
    n_frames = clip.frames.shape[0]
    duration_s = round(n_frames / clip.fps, 4) if clip.fps else 0.0

    return {
        "clip_id": clip_id,
        "dataset": "digifakeav",
        "subset": subset,
        "label": label,
        "generator": str(generator),
        "source_id": str(source_id),
        "split": "unassigned",
        "duration_s": duration_s,
        "fps": clip.fps,
        "audio_sr": clip.audio_sr,
        "signal_path": "",
        "extract_version": "",
        "status": "pending",
        "note": "",
        "hf_file": clip.hf_file,
    }


# ---------------------------------------------------------------------------
# Full streaming pipeline
# ---------------------------------------------------------------------------


def iter_clips(
    repo_id: str,
    hf_file: str,
    token: str | None,
    fps_default: float,
    skip: set[str] | None = None,
    folders: dict[str, str] | None = None,
) -> Iterator[Clip | tuple[str, Exception]]:
    """Full streaming pipeline: open tar → group members → parse clips.

    Yields decoded :class:`Clip` objects, or ``(base_name, exception)`` tuples
    for clips that fail to parse.

    Parameters
    ----------
    repo_id : str
        HF dataset repo ID.
    hf_file : str
        Path of the tar inside the repo.
    token : str | None
        HF access token.
    fps_default : float
        Fallback frame rate.
    skip : set[str] | None
        Clip base names to skip.
    folders : dict[str, str] | None
        Folder mapping for :func:`subset_from_path`.
    """
    from respsync.hf import iter_tar_members_with_retry

    if skip is None:
        skip = set()
    if folders is None:
        folders = {
            "rvra": "Real_with_audio",
            "fvfa": "FVFA_with_audio",
            "fvra": "FVRA_with_audio",
        }

    subset = subset_from_path(hf_file, folders)

    raw_members = iter_tar_members_with_retry(repo_id, hf_file, token, skip=skip)
    groups = group_members(raw_members)

    for parts in groups:
        base_name = parts.get("_base_name", b"").decode()
        if base_name in skip:
            continue
        try:
            clip = parse_clip(parts, subset, hf_file, fps_default)
            yield clip
        except Exception as exc:
            log.warning("Failed to parse clip '%s': %s", base_name, exc)
            yield (base_name, exc)
