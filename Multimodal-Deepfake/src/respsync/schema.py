"""Data contracts: manifest columns, signal keys, and validation constants.

Names defined here are **frozen** — never rename without team-lead approval.
New fields may be *added*; existing ones are never removed or renamed.
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Manifest contract (§5.1)
# ---------------------------------------------------------------------------

MANIFEST_COLUMNS: tuple[str, ...] = (
    "clip_id",
    "dataset",
    "subset",
    "label",
    "generator",
    "source_id",
    "split",
    "duration_s",
    "fps",
    "audio_sr",
    "signal_path",
    "extract_version",
    "status",
    "note",
    "hf_file",
)

SUBSETS: frozenset[str] = frozenset({"rvra", "fvfa", "fvra", "rvfa"})
SPLITS: frozenset[str] = frozenset({"train", "val", "test", "unassigned"})
STATUSES: frozenset[str] = frozenset({"pending", "ok", "failed"})

# Subset → expected label mapping.
_SUBSET_LABEL: dict[str, int] = {
    "rvra": 0,
    "fvfa": 1,
    "fvra": 1,
    "rvfa": 1,
}

# ---------------------------------------------------------------------------
# Signal file contract (§5.2)
# ---------------------------------------------------------------------------

SIGNAL_KEYS: dict[str, tuple[int, type, str]] = {
    "meta_json": (0, np.str_, "JSON: clip_id, fps, audio_sr, extract_version, created_utc"),
    "audio_speech_mask": (1, np.uint8, "1 = speech, at hop_s resolution"),
    "audio_breath_prob": (1, np.float16, "Breath probability per audio hop"),
    "face_landmarks": (3, np.float16, "Normalised landmark coordinates (Tv, 468, 3)"),
    "face_valid": (1, np.uint8, "1 = face detected in frame"),
    "roi_rgb_mean": (3, np.float32, "Mean RGB per ROI per frame (Tv, R, 3)"),
    "head_motion": (1, np.float32, "Vertical head trajectory (unfiltered)"),
    "shoulder_motion": (1, np.float32, "Upward shoulder displacement, band-passed, 10 Hz"),
    "rppg_bvp": (1, np.float32, "Pulse waveform"),
    "rppg_sqi": (0, np.float32, "Signal quality index"),
}


def clip_file_name(clip_id: str) -> str:
    """Convert a clip ID to a filesystem-safe file stem.

    Replaces ``':'`` with ``'__'`` so that ``'digifakeav:clip001'`` becomes
    ``'digifakeav__clip001.npz'``.

    Parameters
    ----------
    clip_id : str
        The unique clip identifier (``<dataset>:<original_id>``).

    Returns
    -------
    str
        File name with ``.npz`` extension.
    """
    return clip_id.replace(":", "__") + ".npz"
