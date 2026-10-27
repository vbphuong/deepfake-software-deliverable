"""Unit tests for Baseline A feature extraction and classification (tests/test_featbase.py)."""

from __future__ import annotations

import numpy as np
import pytest

from respsync.featbase import (
    FEATURE_NAMES,
    BaselineAClassifier,
    compute_window_features,
)


def test_featbase_features_on_synthetic_signal_with_known_lag():
    """Verify that cross-correlation peak and lag accurately detect a known lag."""
    rate_hz = 10
    T = 100  # 10 s at 10 Hz
    t = np.arange(T) / rate_hz

    # Audio energy: sinusoid at 0.3 Hz
    audio_energy = np.sin(2 * np.pi * 0.3 * t).astype(np.float32)

    # Known lag: shoulder motion lags audio by 0.5 s (5 steps)
    known_lag_s = 0.5
    known_lag_steps = int(round(known_lag_s * rate_hz))
    r_shoulder = np.roll(audio_energy, known_lag_steps)

    # Pause onsets at 2.0 s and 6.0 s
    pause_onset = np.zeros(T, dtype=np.float32)
    pause_onset[20] = 1.0
    pause_onset[60] = 1.0

    pause_duration = np.zeros(T, dtype=np.float32)
    pause_duration[20] = 0.8
    pause_duration[60] = 1.2

    motion_energy = np.ones(T, dtype=np.float32) * 0.5

    feats = compute_window_features(
        audio_energy,
        r_shoulder,
        pause_onset,
        pause_duration,
        motion_energy,
        rate_hz=rate_hz,
    )

    # 1. Check all 13 features are present
    assert set(feats.keys()) == set(FEATURE_NAMES)
    for _k, v in feats.items():
        assert isinstance(v, float)
        assert not np.isnan(v)

    # 2. Check cross-correlation lag matches known lag (0.5 s)
    assert abs(feats["xcorr_lag"] - known_lag_s) <= 0.1
    assert feats["xcorr_peak"] > 0.8

    # 3. Check event count and pause duration mean
    assert feats["event_count"] == 2.0
    assert abs(feats["pause_dur_mean"] - 1.0) < 1e-4  # (0.8 + 1.2) / 2 = 1.0
    assert feats["motion_energy_mean"] == 0.5


def test_featbase_classifier_fallback():
    """Test that BaselineAClassifier trains and predicts probability cleanly."""
    np.random.seed(42)
    X = np.random.randn(20, 13).astype(np.float32)
    y = np.array([0] * 10 + [1] * 10)

    clf = BaselineAClassifier(random_state=42)
    clf.fit(X, y)
    probs = clf.predict_proba(X)

    assert probs.shape == (20,)
    assert np.all(probs >= 0.0)
    assert np.all(probs <= 1.0)


def test_featbase_guard_rejects_test_and_f3():
    """Verify that featbase training strictly rejects split=='test' and type=='F3'."""
    from respsync.featbase import train_and_score_baseline_a

    real_items_test = [{
        "window_id": "w1", "type": "real", "split": "test", "speaker": "spk1", "file_stem": "w1"
    }]
    with pytest.raises(PermissionError):
        train_and_score_baseline_a(real_items_test, [], "outputs/h1/out_b4a/sig10_pose", "tmp.csv")

    fake_items_f3 = [{
        "window_id": "w1", "type": "F3", "split": "train", "speaker": "spk1", "file_stem": "F3__w1"
    }]
    with pytest.raises(PermissionError):
        train_and_score_baseline_a([], fake_items_f3, "outputs/h1/out_b4a/sig10_pose", "tmp.csv")
