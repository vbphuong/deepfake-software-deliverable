"""Tests for manifest and signal I/O."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from respsync.io import (
    load_signals,
    read_manifest,
    save_signals,
    validate_manifest,
    write_manifest,
)
from respsync.schema import MANIFEST_COLUMNS


@pytest.fixture()
def synthetic_manifest() -> pd.DataFrame:
    """A minimal valid manifest with two clips."""
    data = {
        "clip_id": ["digifakeav:clip001", "digifakeav:clip002"],
        "dataset": ["digifakeav", "digifakeav"],
        "subset": ["rvra", "fvfa"],
        "label": [0, 1],
        "generator": ["none", "wav2lip"],
        "source_id": ["person_01", "person_02"],
        "split": ["train", "val"],
        "duration_s": [5.0, 7.5],
        "fps": [25.0, 30.0],
        "audio_sr": [16000, 16000],
        "signal_path": ["", ""],
        "extract_version": ["", ""],
        "status": ["pending", "pending"],
        "note": ["", ""],
        "hf_file": ["", ""],
    }
    return pd.DataFrame(data, columns=list(MANIFEST_COLUMNS))


@pytest.fixture()
def synthetic_signals() -> dict[str, np.ndarray]:
    """A small signal dict for round-trip tests."""
    rng = np.random.default_rng(42)
    return {
        "face_valid": rng.integers(0, 2, size=(10,), dtype=np.uint8),
        "head_motion": rng.standard_normal(10).astype(np.float32),
        "rppg_bvp": rng.standard_normal(10).astype(np.float32),
        "rppg_sqi": np.float32(0.85),
    }


# ── Manifest validation tests ────────────────────────────────────────


def test_manifest_round_trip(tmp_path, synthetic_manifest):
    """A valid manifest round-trips through write → read."""
    path = tmp_path / "manifest.csv"
    write_manifest(synthetic_manifest, path)
    loaded = read_manifest(path)
    assert list(loaded.columns) == list(MANIFEST_COLUMNS)
    assert len(loaded) == len(synthetic_manifest)


def test_missing_column(synthetic_manifest):
    """Dropping a column raises ValueError."""
    bad = synthetic_manifest.drop(columns=["note"])
    with pytest.raises(ValueError, match="columns mismatch"):
        validate_manifest(bad)


def test_wrong_column_order(synthetic_manifest):
    """Swapped columns raise ValueError."""
    cols = list(synthetic_manifest.columns)
    cols[0], cols[1] = cols[1], cols[0]
    bad = synthetic_manifest[cols]
    with pytest.raises(ValueError, match="columns mismatch"):
        validate_manifest(bad)


def test_bad_subset(synthetic_manifest):
    """Invalid subset value raises ValueError."""
    bad = synthetic_manifest.copy()
    bad.loc[0, "subset"] = "invalid_subset"
    with pytest.raises(ValueError, match="Invalid subset"):
        validate_manifest(bad)


def test_label_subset_mismatch(synthetic_manifest):
    """Label inconsistent with subset raises ValueError."""
    bad = synthetic_manifest.copy()
    bad.loc[0, "label"] = 1  # rvra should be 0
    with pytest.raises(ValueError, match="Label/subset mismatch"):
        validate_manifest(bad)


def test_duplicate_clip_id(synthetic_manifest):
    """Duplicate clip_id raises ValueError."""
    bad = pd.concat([synthetic_manifest, synthetic_manifest], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate clip_id"):
        validate_manifest(bad)


# ── Signal store tests ───────────────────────────────────────────────


def test_signal_round_trip(tmp_path, synthetic_signals):
    """Signals round-trip through save → load."""
    path = tmp_path / "test.npz"
    save_signals(path, **synthetic_signals)
    loaded = load_signals(path)
    for key, arr in synthetic_signals.items():
        np.testing.assert_array_equal(loaded[key], arr.astype(loaded[key].dtype))


def test_unknown_key_raises(tmp_path):
    """An unknown signal key raises KeyError."""
    path = tmp_path / "bad.npz"
    with pytest.raises(KeyError, match="Unknown signal key"):
        save_signals(path, not_a_real_key=np.zeros(5))


def test_wrong_ndim_raises(tmp_path):
    """Wrong ndim raises ValueError."""
    path = tmp_path / "bad.npz"
    with pytest.raises(ValueError, match="expected ndim=1"):
        save_signals(path, head_motion=np.zeros((3, 3), dtype=np.float32))


def test_no_tmp_file_after_save(tmp_path, synthetic_signals):
    """Atomic write leaves no .tmp file."""
    path = tmp_path / "test.npz"
    save_signals(path, **synthetic_signals)
    tmp_files = list(tmp_path.glob("*.tmp.*"))
    assert tmp_files == [], f"Leftover temp files: {tmp_files}"
