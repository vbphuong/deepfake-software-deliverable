"""Offline tests for the DigiFakeAV data pipeline.

All tests use synthetic data built in tmp_path — no network access required.
Network tests are marked with @pytest.mark.network and skipped by default.
"""

from __future__ import annotations

import io
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from respsync.digifakeav import (
    clip_to_row,
    generator_from_path,
    group_members,
    parse_clip,
)
from respsync.hf import iter_tar_members
from respsync.io import read_manifest, validate_manifest, write_manifest
from respsync.schema import MANIFEST_COLUMNS

# ---------------------------------------------------------------------------
# Helpers: synthetic tar builder
# ---------------------------------------------------------------------------

FPS = 25.0
AUDIO_SR = 16000
N_FRAMES = 5
H, W = 8, 8
AUDIO_DURATION_S = 0.2


def _make_frames_npy() -> bytes:
    """Create a minimal (N_FRAMES, H, W, 3) uint8 frames .npy blob."""
    arr = np.zeros((N_FRAMES, H, W, 3), dtype=np.uint8)
    buf = io.BytesIO()
    np.save(buf, arr)
    return buf.getvalue()


def _make_audio_wav() -> bytes:
    """Create a short mono float32 WAV blob at AUDIO_SR."""
    n_samples = int(AUDIO_SR * AUDIO_DURATION_S)
    audio = np.zeros(n_samples, dtype=np.float32)
    buf = io.BytesIO()
    sf.write(buf, audio, AUDIO_SR, format="WAV")
    return buf.getvalue()


def _make_meta_bytes() -> bytes:
    """Create a JSON metadata blob."""
    import json

    meta = {"height": H, "width": W, "n_frames": N_FRAMES, "fps": FPS}
    return json.dumps(meta).encode()


def _make_tar(
    tmp_path: Path,
    clip_names: list[str],
    interleave: bool = False,
) -> Path:
    """Write a synthetic .tar file with `clip_names` clips.

    Parameters
    ----------
    tmp_path : Path
        Directory for the output tar.
    clip_names : list[str]
        Base names for each clip, e.g. ``['real_videos_13', 'FVFA_20805']``.
    interleave : bool
        If True, members are interleaved (non-consecutive) to test buffering.

    Returns
    -------
    Path
        Path to the created tar file.
    """
    tar_path = tmp_path / "test_clips.tar"
    frames_data = _make_frames_npy()
    audio_data = _make_audio_wav()
    meta_data = _make_meta_bytes()

    # Build list of (member_name, data) in desired order.
    if interleave and len(clip_names) >= 2:
        # Interleave: frame1, frame2, audio1, audio2, meta1, meta2, ...
        entries: list[tuple[str, bytes]] = []
        suffixes = [
            ("frames.npy", frames_data),
            ("audio.wav", audio_data),
            ("meta.json", meta_data),
        ]
        for suf, data in suffixes:
            for name in clip_names:
                entries.append((f"{name}.{suf}", data))
    else:
        entries = []
        for name in clip_names:
            entries.append((f"{name}.frames.npy", frames_data))
            entries.append((f"{name}.audio.wav", audio_data))
            entries.append((f"{name}.meta.json", meta_data))

    with tarfile.open(str(tar_path), "w") as tf:
        for member_name, data in entries:
            info = tarfile.TarInfo(name=member_name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))

    return tar_path


class _NonSeekableStream(io.RawIOBase):
    """Wraps a BytesIO so that seek/tell raise UnsupportedOperation."""

    def __init__(self, data: bytes):
        self._inner = io.BytesIO(data)

    def read(self, n: int = -1) -> bytes:
        return self._inner.read(n)

    def readinto(self, b) -> int:
        data = self._inner.read(len(b))
        n = len(data)
        b[:n] = data
        return n

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return False

    def seek(self, *args):
        raise io.UnsupportedOperation("seek")

    def tell(self):
        raise io.UnsupportedOperation("tell")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

CLIP_NAMES = ["real_videos_13", "FVFA_20805", "FVRA_7"]


@pytest.fixture()
def synthetic_tar(tmp_path: Path) -> Path:
    """A tar with 3 consecutive clips."""
    return _make_tar(tmp_path, CLIP_NAMES)


@pytest.fixture()
def synthetic_tar_interleaved(tmp_path: Path) -> Path:
    """A tar with 2 clips interleaved (non-consecutive members)."""
    return _make_tar(tmp_path, CLIP_NAMES[:2], interleave=True)


@pytest.fixture()
def fvfa_hf_file() -> str:
    return "FVFA_with_audio/DigiFakeAV_sonic_0_100.tar"


@pytest.fixture()
def rvra_hf_file() -> str:
    return "Real_with_audio/DigiFakeAV_real_0_100.tar"


@pytest.fixture()
def fvra_hf_file() -> str:
    return "FVRA_with_audio/DigiFakeAV_FVRA_0_100.tar"


# ---------------------------------------------------------------------------
# Test 1: iter_tar_members on a non-seekable stream
# ---------------------------------------------------------------------------


def test_iter_tar_members_non_seekable(synthetic_tar: Path) -> None:
    """iter_tar_members works on a non-seekable stream."""
    data = synthetic_tar.read_bytes()
    stream = _NonSeekableStream(data)
    assert not stream.seekable()

    members = list(iter_tar_members(stream))  # type: ignore[arg-type]
    # Each clip has 3 parts × 3 clips = 9 members.
    assert len(members) == len(CLIP_NAMES) * 3
    names = [name for name, _ in members]
    # All names end with known suffixes.
    for name in names:
        assert name.endswith((".npy", ".wav", ".json"))


# ---------------------------------------------------------------------------
# Test 2: group_members yields correct groups
# ---------------------------------------------------------------------------


def test_group_members_consecutive(synthetic_tar: Path) -> None:
    """group_members yields one dict per clip with correct parts."""
    data = synthetic_tar.read_bytes()
    members = list(iter_tar_members(io.BytesIO(data)))
    groups = list(group_members(iter(members)))

    assert len(groups) == len(CLIP_NAMES)
    for group, expected_name in zip(groups, CLIP_NAMES, strict=False):
        assert group["_base_name"].decode() == expected_name
        assert "frames.npy" in group
        assert "audio.wav" in group
        assert "meta.json" in group


def test_group_members_non_consecutive(synthetic_tar_interleaved: Path) -> None:
    """group_members handles interleaved (non-consecutive) members."""
    data = synthetic_tar_interleaved.read_bytes()
    members = list(iter_tar_members(io.BytesIO(data)))
    groups = list(group_members(iter(members)))

    # Both clips should still be emitted.
    base_names = {g["_base_name"].decode() for g in groups}
    assert base_names == set(CLIP_NAMES[:2])
    # Each group should have all 3 parts.
    for group in groups:
        assert "frames.npy" in group
        assert "audio.wav" in group
        assert "meta.json" in group


# ---------------------------------------------------------------------------
# Test 3: parse_clip returns correct shapes/dtypes; missing parts raise
# ---------------------------------------------------------------------------


def _make_parts(subset: str = "rvra", hf_file: str = "Real_with_audio/x.tar") -> dict:
    return {
        "_base_name": b"real_videos_13",
        "frames.npy": _make_frames_npy(),
        "audio.wav": _make_audio_wav(),
        "meta.json": _make_meta_bytes(),
    }


def test_parse_clip_shapes() -> None:
    """parse_clip returns correct frames shape and audio dtype."""
    parts = _make_parts()
    clip = parse_clip(parts, subset="rvra", hf_file="Real_with_audio/x.tar", fps_default=FPS)

    assert clip.frames.shape == (N_FRAMES, H, W, 3)
    assert clip.frames.dtype == np.uint8
    assert clip.audio.dtype == np.float32
    assert clip.audio_sr == AUDIO_SR
    assert clip.fps == FPS
    assert clip.base_name == "real_videos_13"


def test_parse_clip_missing_frames_raises() -> None:
    """parse_clip raises ValueError when frames are missing."""
    parts = _make_parts()
    del parts["frames.npy"]
    with pytest.raises(ValueError, match="no frames"):
        parse_clip(parts, subset="rvra", hf_file="Real_with_audio/x.tar", fps_default=FPS)


def test_parse_clip_missing_audio_raises() -> None:
    """parse_clip raises ValueError when audio is missing."""
    parts = _make_parts()
    del parts["audio.wav"]
    with pytest.raises(ValueError, match="no audio"):
        parse_clip(parts, subset="rvra", hf_file="Real_with_audio/x.tar", fps_default=FPS)


# ---------------------------------------------------------------------------
# Test 4: clip_to_row passes validate_manifest
# ---------------------------------------------------------------------------


def test_clip_to_row_valid(rvra_hf_file: str) -> None:
    """clip_to_row produces a row that passes validate_manifest."""
    parts = _make_parts()
    clip = parse_clip(parts, subset="rvra", hf_file=rvra_hf_file, fps_default=FPS)
    row = clip_to_row(clip)

    assert row["label"] == 0
    assert row["subset"] == "rvra"
    assert row["generator"] == "none"  # real
    assert row["status"] == "pending"
    assert row["hf_file"] == rvra_hf_file
    assert list(row.keys()) == list(MANIFEST_COLUMNS)

    df = pd.DataFrame([row], columns=list(MANIFEST_COLUMNS))
    validate_manifest(df)  # must not raise


def test_clip_to_row_fvfa(fvfa_hf_file: str) -> None:
    """FVFA clip has label=1 and generator from filename."""
    parts = _make_parts()
    parts["_base_name"] = b"FVFA_20805"
    clip = parse_clip(parts, subset="fvfa", hf_file=fvfa_hf_file, fps_default=FPS)
    row = clip_to_row(clip)

    assert row["label"] == 1
    assert row["subset"] == "fvfa"
    assert row["generator"] == "sonic"


def test_clip_to_row_fvra(fvra_hf_file: str) -> None:
    """FVRA clip has label=1 and generator=unknown (not in filename)."""
    parts = _make_parts()
    parts["_base_name"] = b"FVRA_7"
    clip = parse_clip(parts, subset="fvra", hf_file=fvra_hf_file, fps_default=FPS)
    row = clip_to_row(clip)

    assert row["label"] == 1
    assert row["subset"] == "fvra"
    assert row["generator"] == "unknown"


# ---------------------------------------------------------------------------
# Test 5: generator_from_path for all naming patterns
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "hf_file, expected",
    [
        ("Real_with_audio/DigiFakeAV_real_0_100.tar", "none"),
        ("FVFA_with_audio/DigiFakeAV_sonic_0_100.tar", "sonic"),
        ("FVFA_with_audio/DigiFakeAV_hallo_200_400.tar", "hallo"),
        ("FVFA_with_audio/DigiFakeAV_echomimic_500_700.tar", "echomimic"),
        ("FVRA_with_audio/DigiFakeAV_FVRA_0_100.tar", "unknown"),
    ],
)
def test_generator_from_path(hf_file: str, expected: str) -> None:
    assert generator_from_path(hf_file) == expected


# ---------------------------------------------------------------------------
# Test 6: Manifest merge — running twice does not duplicate rows
# ---------------------------------------------------------------------------


def test_manifest_no_duplicate_on_rerun(tmp_path: Path, rvra_hf_file: str) -> None:
    """Writing the same clip twice does not produce duplicate rows."""
    manifest_path = tmp_path / "digifakeav.csv"

    def _make_row(i: int) -> dict:
        parts = _make_parts()
        parts["_base_name"] = f"real_videos_{i}".encode()
        clip = parse_clip(parts, subset="rvra", hf_file=rvra_hf_file, fps_default=FPS)
        return clip_to_row(clip)

    # First pass: write 2 clips.
    rows1 = [_make_row(0), _make_row(1)]
    df1 = pd.DataFrame(rows1, columns=list(MANIFEST_COLUMNS))
    write_manifest(df1, manifest_path)

    # Second pass: write the same 2 clips again via merge logic.
    loaded = read_manifest(manifest_path)
    existing_ids = set(loaded["clip_id"])
    rows2 = [r for r in [_make_row(0), _make_row(1)] if r["clip_id"] not in existing_ids]
    new_df = pd.concat(
        [loaded, pd.DataFrame(rows2, columns=list(MANIFEST_COLUMNS))], ignore_index=True
    )
    write_manifest(new_df, manifest_path)

    result = read_manifest(manifest_path)
    assert len(result) == 2, f"Expected 2 rows, got {len(result)}"
    assert result["clip_id"].nunique() == 2


# ---------------------------------------------------------------------------
# Network tests (skipped by default)
# ---------------------------------------------------------------------------


pytestmark_network = pytest.mark.network


@pytest.mark.network
def test_list_repo_tars_network() -> None:
    """list_repo_tars returns a non-empty DataFrame for cambrain/DigiFakeAV."""
    from respsync.hf import list_repo_tars

    folders = {
        "rvra": "Real_with_audio",
        "fvfa": "FVFA_with_audio",
        "fvra": "FVRA_with_audio",
    }
    df = list_repo_tars("cambrain/DigiFakeAV", folders, token=None)
    assert not df.empty
    assert "hf_file" in df.columns
