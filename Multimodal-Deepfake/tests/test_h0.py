"""Offline tests for H0 feasibility pipeline (PLAN_02b §9).

All tests use synthetic audio, frames, and event arrays in memory or tmp_path.
No network access and no real video downloads required.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import mock_open, patch

import cv2
import numpy as np
import pandas as pd
import pytest

from respsync.breath import (
    compute_speech_mask,
    detect_breath_events,
    extract_audio_features,
)
from respsync.coupling import (
    compute_breath_specificity_gate,
    compute_event_response,
    compute_h0_permutation_test,
    compute_window_study,
    extract_pause_events,
    generate_derangement,
    holm_pass,
)
from respsync.io import load_signals, save_signals
from respsync.motion import (
    compute_roi_velocity,
    compute_rois,
    detect_scene_cuts,
    extract_roi_motion,
    extract_shoulder_motion,
    process_velocity_to_motion,
)

# ---------------------------------------------------------------------------
# 1. Breath detector tests
# ---------------------------------------------------------------------------


def test_breath_detector_silence():
    """Breath detector produces no detections in pure silence."""
    sr = 16000
    audio = np.zeros(sr * 3, dtype=np.float32)  # 3 seconds silence
    feats = extract_audio_features(audio, sr=sr)
    mask = compute_speech_mask(feats["E"], feats["N"])
    breath_prob, events = detect_breath_events(feats["E"], feats["F"], mask, feats["N"])

    assert len(events) == 0
    assert float(np.max(breath_prob)) == 0.0


def test_breath_detector_tone_and_bursts():
    """Breath detector detects low-level broadband noise in pauses between tones."""
    sr = 16000
    dur = 4.0
    t = np.linspace(0, dur, int(sr * dur), endpoint=False)
    audio = np.zeros_like(t)

    rng = np.random.default_rng(42)

    # Tone bursts (simulating speech): 0 to 1s, 2 to 3s
    audio[int(0.0 * sr) : int(1.0 * sr)] = 0.5 * np.sin(2 * np.pi * 440 * t[: int(1.0 * sr)])
    audio[int(2.0 * sr) : int(3.0 * sr)] = 0.5 * np.sin(2 * np.pi * 440 * t[: int(1.0 * sr)])

    # Background low noise floor
    audio += 0.001 * rng.standard_normal(len(audio))

    # Broadband noise burst (simulating breath): 1.2 to 1.6s (0.4s long, ~8 dB above noise)
    noise_start = int(1.2 * sr)
    noise_end = int(1.6 * sr)
    audio[noise_start:noise_end] += 0.0025 * rng.standard_normal(noise_end - noise_start)

    feats = extract_audio_features(audio, sr=sr)
    mask = compute_speech_mask(feats["E"], feats["N"], speech_db=15.0)

    # Pause at 1.0-2.0s should be non-speech
    assert mask[int(1.3 / 0.01)] == 0

    breath_prob, events = detect_breath_events(
        feats["E"],
        feats["F"],
        mask,
        feats["N"],
        params={
            "speech_db": 15.0,
            "low_db": 4.0,
            "flat_thr": 0.2,
            "min_dur": 0.15,
            "max_dur": 0.8,
        },
    )

    # Should detect the breath burst around 1.2s within 0.08s
    assert len(events) >= 1
    found_onsets = [ev["onset_s"] for ev in events]
    closest = min(found_onsets, key=lambda x: abs(x - 1.2))
    assert abs(closest - 1.2) <= 0.08


def test_compute_speech_mask_speech_db():
    """compute_speech_mask respects the speech_db parameter for thresholding."""
    n_frames = 50
    N = 0.0
    # Energy at 18 dB: above 15 dB threshold, but below 25 dB threshold
    E = np.full(n_frames, 18.0, dtype=np.float32)

    mask_low = compute_speech_mask(E, N, speech_db=15.0)
    mask_high = compute_speech_mask(E, N, speech_db=25.0)

    # With speech_db=15.0, E exceeds threshold, so frames become speech (1)
    assert np.all(mask_low[10:] == 1)
    # With speech_db=25.0, E is below threshold, so frames remain non-speech (0)
    assert np.all(mask_high == 0)


def test_cmd_extract_passes_speech_db_from_breath_params():
    """cmd_extract passes speech_db from breath_params to compute_speech_mask."""
    import scripts.h0 as h0

    with (
        patch("scripts.h0._load_cfg") as mock_cfg,
        patch("scripts.h0.pd.read_csv") as mock_csv,
        patch("scripts.h0.Path.exists", return_value=True),
        patch("scripts.h0.detect_scene_cuts", return_value=([(0.0, 10.0)], [])),
        patch(
            "scripts.h0.compute_rois",
            return_value=("10:10:0:0", "10:10:0:0", "10:10:0:0"),
        ),
        patch("scripts.h0.read_audio", return_value=None),
        patch(
            "scripts.h0.extract_audio_features",
            return_value={"E": np.zeros(10), "N": np.zeros(10), "F": np.zeros(10)},
        ),
        patch("scripts.h0.compute_speech_mask") as mock_mask,
        patch("scripts.h0.detect_breath_events", return_value=(np.zeros(10), [])),
        patch(
            "scripts.h0.extract_shoulder_motion",
            return_value=(
                np.linspace(0, 1, 100, dtype=np.float32),
                {"shoulder_sides": 2, "corr_lr": 0.5, "cm_dm_ratio": 1.0},
            ),
        ),
        patch(
            "scripts.h0.extract_roi_motion",
            return_value=np.linspace(0, 1, 100, dtype=np.float32),
        ),
        patch("scripts.h0.save_signals"),
        patch("scripts.h0._write_atomic_json"),
        patch("scripts.h0.plt"),
        patch("scripts.h0.pd.DataFrame.to_csv"),
        patch("builtins.open", mock_open(read_data=json.dumps({"speech_db": 22.5}))),
    ):
        mock_cfg.return_value = {
            "paths": {
                "root": Path("."),
                "manifests": Path("."),
                "signals": Path("."),
                "outputs": Path("."),
            },
            "h0": {},
        }
        sel_df = pd.DataFrame([
            {
                "clip_id": "c1",
                "role": "dev",
                "start_s": 0,
                "duration_s": 10,
                "start_s_used": 0,
                "end_s_used": 10,
            }
        ])
        sidecar_df = pd.DataFrame([
            {
                "clip_id": "c1",
                "master_video": "v.mp4",
                "master_audio": "a.wav",
                "face_x": 0,
                "face_y": 0,
                "face_w": 10,
                "face_h": 10,
                "group": "g1",
            }
        ])
        mock_csv.side_effect = [sel_df, sidecar_df, pd.DataFrame()]

        args = argparse.Namespace(role="dev", limit=1)
        h0.cmd_extract(args)

        mock_mask.assert_called_once()
        assert mock_mask.call_args.kwargs.get("speech_db") == 22.5


# ---------------------------------------------------------------------------
# 2. Event response S(t) and Derangements
# ---------------------------------------------------------------------------


def test_event_response_step():
    """S(t) correctly measures upward step following onset."""
    rate_hz = 10
    r = np.zeros(100, dtype=np.float32)

    # Onset at t = 3.0s (idx = 30)
    # Pre-window: [t-1.0, t] -> idx 20 to 30: value = 0.0
    # Post-window: [t+0.5, t+2.0] -> idx 35 to 50: value = 2.0
    onset_idx = 30
    r[35:50] = 2.0

    s_val = compute_event_response(r, onset_idx, rate_hz=rate_hz)
    assert s_val is not None
    assert abs(s_val - 2.0) < 1e-5


def test_event_response_nan_or_boundary():
    """S(t) returns None if window touches NaN or boundaries."""
    r = np.zeros(30, dtype=np.float32)
    assert compute_event_response(r, 5) is None  # pre-window underflows (5 - 10 < 0)
    assert compute_event_response(r, 25) is None  # post-window overflows (25 + 20 > 30)

    r_nan = np.zeros(50, dtype=np.float32)
    r_nan[36] = np.nan
    assert compute_event_response(r_nan, 20) is None


def test_derangement_properties():
    """Derangement never has fixed points (perm[i] != i)."""
    rng = np.random.default_rng(123)
    for n in [5, 10, 50]:
        perm = generate_derangement(n, rng)
        assert len(perm) == n
        assert not np.any(perm == np.arange(n))
        assert set(perm) == set(range(n))


# ---------------------------------------------------------------------------
# 3. Permutation test
# ---------------------------------------------------------------------------


def test_permutation_test_coupled_vs_uncoupled():
    """Coupled synthetic signals yield p < 0.01; uncoupled yield p > 0.05."""
    rng = np.random.default_rng(42)
    n_spks = 12
    rate_hz = 10
    dur_s = 60
    n_samples = dur_s * rate_hz

    # 1. Coupled speakers: each speaker i has distinct onsets followed by upward step
    coupled_data = []
    for spk_i in range(n_spks):
        r = 0.1 * rng.standard_normal(n_samples).astype(np.float32)
        # Distinct onset times for each speaker
        events = [30 + spk_i * 4 + k * 80 for k in range(5)]
        for ev in events:
            r[ev + 5 : ev + 20] += 3.0  # upward motion post-onset
        coupled_data.append({"speaker": f"spk_{spk_i}", "r_shoulder": r, "events": events})

    res_coupled = compute_h0_permutation_test(coupled_data, n_perm=500, seed=42)
    assert res_coupled["p_value"] < 0.01

    # 2. Uncoupled speakers: random noise in r, no correlation with onsets
    uncoupled_data = []
    for spk_i in range(n_spks):
        r = rng.standard_normal(n_samples).astype(np.float32)
        events = [30 + spk_i * 4 + k * 80 for k in range(5)]
        uncoupled_data.append({"speaker": f"spk_{spk_i}", "r_shoulder": r, "events": events})

    res_uncoupled = compute_h0_permutation_test(uncoupled_data, n_perm=500, seed=42)
    assert res_uncoupled["p_value"] > 0.05


# ---------------------------------------------------------------------------
# 4. Window study test
# ---------------------------------------------------------------------------


def test_window_study_coverage():
    """Window coverage correctly computes coverage fractions."""
    rate_hz = 10
    seg_samples = 30 * rate_hz  # 30 seconds
    r = np.zeros(seg_samples, dtype=np.float32)

    # Events at 5.0s (50) and 25.0s (250)
    events = [50, 250]
    data = [{"speaker": "spk_1", "sub_id": "sub_1", "r_shoulder": r, "events": events}]

    # For window L=15s: 2 windows [0, 15s] and [15, 30s]
    # Window 1 contains event at 5.0s (covered)
    # Window 2 contains event at 25.0s (covered)
    # Both have >= 1 event -> coverage1 = 1.0
    study = compute_window_study(data, windows_s=[15], n_boot=10, seed=42)
    assert study["by_L"][15]["coverage1"] == 1.0


def test_window_study_drops_when_no_surrogate_eligible():
    """compute_window_study never imputes 0.0 and records drops when surrogate cannot be found."""
    rate_hz = 10
    # Speaker 1 has 30s with an event and positive response
    r1 = np.zeros(30 * rate_hz, dtype=np.float32)
    ev1 = 50  # t = 5.0s
    r1[ev1 + 5 : ev1 + 20] = 2.0  # upward step
    spk1_data = {
        "speaker": "spk_1",
        "sub_id": "sub_1",
        "r_shoulder": r1,
        "events": [ev1],
    }

    # Speaker 2 only has a 5s segment, shorter than w_end (15s = 150 samples)
    r2_short = np.zeros(5 * rate_hz, dtype=np.float32)
    spk2_data = {
        "speaker": "spk_2",
        "sub_id": "sub_2",
        "r_shoulder": r2_short,
        "events": [20],
    }

    study = compute_window_study(
        [spk1_data, spk2_data],
        windows_s=[15],
        n_boot=10,
        seed=42,
    )
    # Speaker 1's window cannot find any surrogate of length >= 150 from speaker 2
    # So the pair is dropped, drops count increments, and AUC defaults to 0.5 (no 0.0 imputation)
    assert study["by_L"][15]["drops"] >= 1
    assert study["by_L"][15]["auc"] == 0.5


def test_window_study_samples_among_all_speaker_subsegments():
    """compute_window_study selects from all subsegments of a surrogate speaker."""
    rate_hz = 10
    # Speaker 1: 30s segment with event at 5s
    r1 = np.zeros(30 * rate_hz, dtype=np.float32)
    ev1 = 50
    r1[ev1 + 5 : ev1 + 20] = 2.0
    spk1_data = {
        "speaker": "spk_1",
        "sub_id": "sub_1",
        "r_shoulder": r1,
        "events": [ev1],
    }

    # Speaker 2 has two subsegments:
    # sub_0 is short (5s) -> cannot serve as surrogate
    # sub_1 is long (30s) -> valid surrogate
    r2_short = np.zeros(5 * rate_hz, dtype=np.float32)
    r2_long = np.zeros(30 * rate_hz, dtype=np.float32)
    r2_long[ev1 + 5 : ev1 + 20] = 1.0

    spk2_sub0 = {
        "speaker": "spk_2",
        "sub_id": "sub_2_0",
        "r_shoulder": r2_short,
        "events": [20],
    }
    spk2_sub1 = {
        "speaker": "spk_2",
        "sub_id": "sub_2_1",
        "r_shoulder": r2_long,
        "events": [ev1],
    }

    study = compute_window_study(
        [spk1_data, spk2_sub0, spk2_sub1],
        windows_s=[15],
        n_boot=10,
        seed=42,
    )
    # Candidate draw should pick sub_2_1 within 20 draws, resulting in 0 drops for spk_1 window
    assert study["by_L"][15]["drops"] == 0


# ---------------------------------------------------------------------------
# 5. Schema: save_signals accepts shoulder_motion
# ---------------------------------------------------------------------------


def test_save_signals_shoulder_motion(tmp_path):
    """save_signals accepts shoulder_motion and preserves ndim/dtype."""
    out_file = tmp_path / "test_shoulder.npz"
    r_shoulder = np.linspace(-1, 1, 100, dtype=np.float32)
    save_signals(out_file, shoulder_motion=r_shoulder)

    loaded = load_signals(out_file)
    assert "shoulder_motion" in loaded
    assert loaded["shoulder_motion"].shape == (100,)
    assert loaded["shoulder_motion"].dtype == np.float32
    np.testing.assert_allclose(loaded["shoulder_motion"], r_shoulder)


# ---------------------------------------------------------------------------
# 6. Motion extraction tests
# ---------------------------------------------------------------------------


def test_extract_roi_motion_padlen_robustness():
    """extract_roi_motion raises ValueError when frames too short for default padlen (§3.5)."""
    # Very short frame sequence (< default padlen for butterworth)
    short_frames = np.ones((10, 30, 30), dtype=np.uint8)
    with patch("respsync.motion.read_gray", return_value=(short_frames, 25.0)):
        with pytest.raises(ValueError, match="Filter failed"):
            extract_roi_motion(
                "dummy.mp4", start_s=0.0, dur_s=0.4, native_fps=25.0, crop="10:10:0:0"
            )

    # Standard frame sequence (> default padlen)
    frames = np.ones((50, 30, 30), dtype=np.uint8)
    with patch("respsync.motion.read_gray", return_value=(frames, 25.0)):
        sig = extract_roi_motion(
            "dummy.mp4", start_s=0.0, dur_s=2.0, native_fps=25.0, crop="10:10:0:0"
        )
        assert len(sig) == 20
        assert not np.any(np.isnan(sig))


# ---------------------------------------------------------------------------
# 7. Amendment 06 tests: Head ROI and Breath-Specificity Gate
# ---------------------------------------------------------------------------


def test_head_roi_never_includes_rows_below_half_height():
    """Head ROI crop rectangle never includes rows below y + 0.5h (Amendment 06 §1)."""
    native_w, native_h = 1280, 720
    test_boxes = [
        {"face_x": 100, "face_y": 100, "face_w": 100, "face_h": 100},
        {"face_x": 150, "face_y": 121, "face_w": 85, "face_h": 97},
        {"face_x": 50, "face_y": 10, "face_w": 200, "face_h": 151},
        {"face_x": 300, "face_y": 500, "face_w": 120, "face_h": 200},
        {"face_x": 0, "face_y": 0, "face_w": 64, "face_h": 64},
    ]

    for fb in test_boxes:
        *_, head_crop = compute_rois(fb, native_w, native_h)
        hw, hh, hx, hy = [int(v) for v in head_crop.split(":")]
        max_y = hy + hh
        allowed_max = fb["face_y"] + 0.5 * fb["face_h"]
        assert max_y <= allowed_max, f"Failed for {fb}: max_y={max_y} > {allowed_max}"


def test_pause_events_exclude_runs_containing_breath_candidate():
    """Pause events are non-speech runs of 0.25-2.0s excluding any with breath candidate."""
    # 10 seconds of speech mask at 100 fps (0.01s hop)
    sr_mask = 100
    mask = np.ones(10 * sr_mask, dtype=np.uint8)

    # Pause 1: t in [2.0, 3.0]s (duration 1.0s) -> contains breath candidate at 2.5s
    mask[int(2.0 * sr_mask) : int(3.0 * sr_mask)] = 0

    # Pause 2: t in [5.0, 6.0]s (duration 1.0s) -> clean pause, no breath candidate
    mask[int(5.0 * sr_mask) : int(6.0 * sr_mask)] = 0

    # Pause 3: t in [7.0, 7.1]s (duration 0.1s) -> too short (< 0.25s)
    mask[int(7.0 * sr_mask) : int(7.1 * sr_mask)] = 0

    breath_onsets = [2.5]
    pause_indices = extract_pause_events(
        mask, breath_onsets, pause_dur_s=(0.25, 2.0), hop_s=0.010, rate_hz=10
    )

    # Only Pause 2 should be captured (start at t=5.0s -> idx 50 at 10 Hz)
    assert len(pause_indices) == 1
    assert pause_indices[0] == 50


def test_specificity_gate_synthetic_b_gt_p_and_b_eq_p():
    """Specificity gate p < 0.05 when B > P and p > 0.05 when B == P (fixed seed)."""
    rng = np.random.default_rng(42)
    n_speakers = 35
    rate_hz = 10
    dur_samples = 60 * rate_hz  # 60s

    breath_evs = [50, 150, 250, 350]
    pause_evs = [100, 200, 300, 400]

    # Case A: B > P (breath has upward step +2.0, pause has 0.0)
    data_gt = []
    for spk_i in range(n_speakers):
        r = 0.05 * rng.standard_normal(dur_samples).astype(np.float32)
        for ev in breath_evs:
            r[ev + 5 : ev + 20] += 2.0  # upward step for breath
        data_gt.append({
            "speaker": f"spk_{spk_i}",
            "r_head": r,
            "events": breath_evs,
            "pause_events": pause_evs,
        })

    res_gt = compute_breath_specificity_gate(
        data_gt, motion_key="r_head", min_speakers=30, seed=42
    )
    assert res_gt["gate_passed"] is True
    assert res_gt["status"] == "passed"
    assert res_gt["D"] > 0
    assert res_gt["p_value"] < 0.05

    # Case B: B == P (pure noise for both breath and pause)
    rng_eq = np.random.default_rng(123)
    data_eq = []
    for spk_i in range(n_speakers):
        r = 0.05 * rng_eq.standard_normal(dur_samples).astype(np.float32)
        evs_b = [30 + k * 50 for k in range(10)]
        evs_p = [55 + k * 50 for k in range(10)]
        data_eq.append({
            "speaker": f"spk_{spk_i}",
            "r_head": r,
            "events": evs_b,
            "pause_events": evs_p,
        })

    res_eq = compute_breath_specificity_gate(
        data_eq, motion_key="r_head", min_speakers=30, seed=42
    )
    assert res_eq["gate_passed"] is False
    assert res_eq["p_value"] > 0.05


def test_specificity_gate_inconclusive_when_fewer_than_min_speakers():
    """Gate is inconclusive when fewer than spec_min_speakers qualify."""
    rate_hz = 10
    dur_samples = 60 * rate_hz
    # Only 10 qualifying speakers (< 30)
    data_few = []
    for i in range(10):
        r = np.zeros(dur_samples, dtype=np.float32)
        r[55:70] = 2.0
        data_few.append({
            "speaker": f"spk_{i}",
            "r_head": r,
            "events": [50, 150, 250],
            "pause_events": [100, 200, 300],
        })

    res = compute_breath_specificity_gate(
        data_few, motion_key="r_head", min_speakers=30, seed=42
    )
    assert res["status"] == "inconclusive"
    assert res["gate_passed"] is False
    assert res["n_qualifying_speakers"] == 10


# ---------------------------------------------------------------------------
# 8. Amendment 07 tests: Lateral Shoulder ROI, Flow Texture, Holm, Common Mode
# ---------------------------------------------------------------------------


def test_lateral_boxes_neck_exclusion_and_fallback():
    """Lateral boxes never overlap [x - 0.1w, x + 1.1w] and handle one-side fallback."""
    # Test 1: Standard centered face
    fb = {"face_x": 400, "face_y": 150, "face_w": 100, "face_h": 100}
    sl, sr, _ = compute_rois(fb, native_w=1280, native_h=720)
    assert sl is not None and sr is not None

    lw, lh, lx, ly = [int(v) for v in sl.split(":")]
    rw, rh, rx, ry = [int(v) for v in sr.split(":")]

    neck_left = fb["face_x"] - 0.1 * fb["face_w"]  # 390
    neck_right = fb["face_x"] + 1.1 * fb["face_w"]  # 510

    assert lx + lw <= neck_left, f"Left shoulder {lx + lw} overlaps neck {neck_left}"
    assert rx >= neck_right, f"Right shoulder {rx} overlaps neck {neck_right}"

    # Test 2: Face near left edge -> left side clipped, fallback to right side only
    fb_left = {"face_x": 30, "face_y": 100, "face_w": 100, "face_h": 100}
    sl_c, sr_c, _ = compute_rois(fb_left, native_w=1280, native_h=720)
    assert sl_c is None
    assert sr_c is not None

    # Test 3: Face near right edge -> right side clipped, fallback to left side only
    fb_right = {"face_x": 1200, "face_y": 100, "face_w": 100, "face_h": 100}
    sl_r, sr_r, _ = compute_rois(fb_right, native_w=1280, native_h=720)
    assert sl_r is not None
    assert sr_r is None

    # Test 4: Face filling frame -> neither side usable
    fb_huge = {"face_x": 0, "face_y": 50, "face_w": 1280, "face_h": 500}
    sl_h, sr_h, _ = compute_rois(fb_huge, native_w=1280, native_h=720)
    assert sl_h is None
    assert sr_h is None


def test_textured_median_flow_velocity():
    """60% flat background + texture moving up 2 px yields velocity ~ 2 (+-0.3)."""
    # 2 frames, 100x100
    # Top 60 rows flat (val 128), bottom 40 rows high-contrast texture
    rng = np.random.RandomState(42)
    base = cv2.GaussianBlur(rng.randint(0, 255, (120, 100), dtype=np.uint8), (5, 5), 1.5)
    f0 = np.full((100, 100), 128, dtype=np.uint8)
    f1 = np.full((100, 100), 128, dtype=np.uint8)

    # In f0, rows 60..100 come from base[20:60]
    f0[60:100] = base[20:60]
    # Moving UP by 2 px means feature at row y in f0 moves to row y - 2 in f1
    # So f1[60:100] gets base[22:62]
    f1[60:100] = base[22:62]

    frames = np.stack([f0, f1], axis=0)
    v = compute_roi_velocity(frames, flow_stride=1, flow_texture_q=0.75)
    assert len(v) == 1
    assert abs(v[0] - 2.0) <= 0.3, f"Expected velocity ~2.0 (+-0.3), got {v[0]}"


def test_common_mode_shoulder_motion_behavior():
    """L up / R down equally yields ~0 common mode; both up yields positive common mode."""
    dur_s = 5.0
    effective_fps = 10.0
    n = int(dur_s * effective_fps)

    # 1. Equal and opposite: L up (+2), R down (-2)
    v_L_opp = np.full(n, 2.0, dtype=np.float32)
    v_R_opp = np.full(n, -2.0, dtype=np.float32)
    v_cm_opp = 0.5 * (v_L_opp + v_R_opp)
    assert np.allclose(v_cm_opp, 0.0)

    # 2. Both up: L up (+2), R up (+2)
    v_L_both = np.full(n, 2.0, dtype=np.float32)
    v_R_both = np.full(n, 2.0, dtype=np.float32)
    v_cm_both = 0.5 * (v_L_both + v_R_both)
    assert np.allclose(v_cm_both, 2.0)

    # 3. Dynamic test through extract_shoulder_motion with mocks
    t = np.linspace(0, dur_s, n)
    sine = np.sin(2 * np.pi * 0.3 * t).astype(np.float32)
    with patch("respsync.motion.read_gray") as mock_rg:
        frames_dummy = np.ones((n + 1, 30, 30), dtype=np.uint8)
        mock_rg.return_value = (frames_dummy, effective_fps)
        with patch("respsync.motion.compute_roi_velocity", side_effect=[sine, -sine, sine, -sine]):
            _, qc = extract_shoulder_motion(
                "dummy.mp4",
                0.0,
                dur_s,
                native_fps=effective_fps,
                crop_left="30:30:0:0",
                crop_right="30:30:100:0",
            )
            # Opposite motion: corr_lr is strongly negative
            assert qc["corr_lr"] < -0.9
            # Differential dominates over common mode
            assert qc["cm_dm_ratio"] < 0.1


def test_holm_pass_decision_and_tie_order():
    """holm_pass correctly evaluates Holm step-down thresholds and tie-breaking order."""
    # (0.004, 0.009) both pass
    res1 = holm_pass({"H0-S": 0.004, "H0-H": 0.009}, alpha=0.01, m=2)
    assert res1 == {"H0-S": True, "H0-H": True}

    # (0.006, 0.006) none pass
    res2 = holm_pass({"H0-S": 0.006, "H0-H": 0.006}, alpha=0.01, m=2)
    assert res2 == {"H0-S": False, "H0-H": False}

    # (0.004, 0.02) first only passes
    res3 = holm_pass({"H0-S": 0.004, "H0-H": 0.02}, alpha=0.01, m=2)
    assert res3 == {"H0-S": True, "H0-H": False}

    # Tie order: tie goes to H0-S first
    res4 = holm_pass({"H0-H": 0.0049, "H0-S": 0.0049}, alpha=0.01, m=2)
    assert res4 == {"H0-S": True, "H0-H": True}

    # If p_H = 0.008, p_S = 0.004:
    # H0-S tested first at alpha/2 = 0.005 -> passes
    # H0-H tested second at alpha = 0.01 -> passes
    res5 = holm_pass({"H0-H": 0.008, "H0-S": 0.004}, alpha=0.01, m=2)
    assert res5 == {"H0-S": True, "H0-H": True}


# ---------------------------------------------------------------------------
# 9. Missing v2 §9 tests
# ---------------------------------------------------------------------------


def test_texture_moving_up_positive_signal_and_correlation():
    """Texture oscillating vertically produces positive upward signal with corr > 0.9."""
    fps = 25.0
    dur_s = 6.0
    n_frames = int(dur_s * fps)
    freq = 0.3

    rng = np.random.RandomState(42)
    tex = cv2.GaussianBlur(rng.randint(0, 255, (200, 100), dtype=np.uint8), (7, 7), 2.0)

    t = np.arange(n_frames) / fps
    amplitude = 4.0
    disp_true = amplitude * np.sin(2 * np.pi * freq * t)

    frames = np.zeros((n_frames, 80, 100), dtype=np.uint8)
    for i, d in enumerate(disp_true):
        # Upward displacement: row y moves to y - d
        # So frame at row y samples tex at row 50 + d + y
        offset = int(round(50 + d))
        frames[i] = tex[offset : offset + 80, :]

    v = compute_roi_velocity(frames, flow_stride=1, flow_texture_q=0.5)
    sig = process_velocity_to_motion(
        v, effective_fps=fps, dur_s=dur_s, resp_rate_hz=10, zscore=True
    )

    t_10 = np.arange(len(sig)) / 10.0
    disp_ref = amplitude * np.sin(2 * np.pi * freq * t_10)
    disp_ref_z = (disp_ref - np.mean(disp_ref)) / np.std(disp_ref)

    corr = float(np.corrcoef(sig, disp_ref_z)[0, 1])
    assert corr > 0.90, f"Expected correlation > 0.90 with true displacement, got {corr:.4f}"


def test_scene_cut_split_with_one_second_removed():
    """One hard cut splits segment with 1s removed each side (§5.1)."""
    fps = 25.0
    n_frames = int(50.0 * fps)
    frames = np.zeros((n_frames, 32, 64), dtype=np.uint8)
    cut_frame = int(25.0 * fps)
    frames[cut_frame:] = 255

    with patch("respsync.motion.read_gray", return_value=(frames, fps)):
        sub_segments, cuts = detect_scene_cuts(
            "dummy.mp4",
            start_s=0.0,
            dur_s=50.0,
            cut_diff_thr=25.0,
            cut_pad_s=1.0,
            min_segment_s=20.0,
        )

    assert len(cuts) == 1
    assert abs(cuts[0] - 25.0) <= 0.1
    assert len(sub_segments) == 2
    assert abs(sub_segments[0][0] - 0.0) < 1e-3
    assert abs(sub_segments[0][1] - 24.0) < 0.1
    assert abs(sub_segments[1][0] - 26.0) < 0.1
    assert abs(sub_segments[1][1] - 50.0) < 1e-3


def test_events_touching_nan_gap_invalid_in_derangement_null():
    """Events touching a NaN gap are invalid in compute_h0_permutation_test null (§6.3, v2 §9)."""
    rate_hz = 10
    dur_samples = 30 * rate_hz
    rng = np.random.default_rng(42)

    r0 = rng.standard_normal(dur_samples).astype(np.float32)
    spk0 = {"speaker": "spk_0", "r_shoulder": r0, "events": [50, 150]}

    r1 = rng.standard_normal(dur_samples).astype(np.float32)
    r1[45:65] = np.nan
    spk1 = {"speaker": "spk_1", "r_shoulder": r1, "events": [150, 250]}

    assert compute_event_response(r1, 50, rate_hz=rate_hz) is None
    assert compute_event_response(r1, 150, rate_hz=rate_hz) is not None

    res = compute_h0_permutation_test([spk0, spk1], n_perm=50, seed=42)
    assert "p_value" in res
    assert not np.isnan(res["p_value"])


# ---------------------------------------------------------------------------
# 10. Amendment 08 tests (§9)
# ---------------------------------------------------------------------------


def test_detect_pause_events_gaps_and_edges():
    """detect_pause_events captures 0.25s and 0.5s gaps, excludes 0.1s and 2.5s gaps."""
    from respsync.breath import detect_pause_events

    hop_s = 0.010
    # Create energy array E with speech (+10 dB) and pauses (-50 dB)
    # Total duration: 10s = 1000 frames
    E = np.full(1000, 10.0, dtype=np.float32)
    N = -50.0

    # Edge gap at start: t in [0.0, 0.5s] -> frames 0..50 (should be excluded as touches edge)
    E[0:50] = -50.0

    # Gap 1: 0.10s -> t in [1.5, 1.6s] -> frames 150..160 (too short: < 0.15s)
    E[150:160] = -50.0

    # Gap 2: 0.25s -> t in [3.0, 3.25s] -> frames 300..325 (valid: onset 3.0s, dur 0.25s)
    E[300:325] = -50.0

    # Gap 3: 0.50s -> t in [5.0, 5.5s] -> frames 500..550 (valid: onset 5.0s, dur 0.50s)
    E[500:550] = -50.0

    # Gap 4: 2.50s -> t in [6.5, 9.0s] -> frames 650..900 (too long: > 2.0s)
    E[650:900] = -50.0

    # Edge gap at end: t in [9.5, 10.0s] -> frames 950..1000 (should be excluded as touches edge)
    E[950:1000] = -50.0

    speech_mask, breath_prob, events = detect_pause_events(
        E, N, k_db=6.0, smooth_frames=1, min_s=0.15, max_s=2.0, hop_s=hop_s, fill_s=0.05
    )

    # Exactly 2 events should be captured (Gap 2 and Gap 3)
    assert len(events) == 2

    # Check onsets within 0.03s
    onsets = [ev["onset_s"] for ev in events]
    assert abs(onsets[0] - 3.0) <= 0.03
    assert abs(onsets[1] - 5.0) <= 0.03

    # Check durations
    assert abs(events[0]["duration_s"] - 0.25) <= 0.02
    assert abs(events[1]["duration_s"] - 0.50) <= 0.02

    # Breath prob is 1.0 inside accepted pause runs
    assert float(np.mean(breath_prob[300:325])) == 1.0
    assert float(np.mean(breath_prob[500:550])) == 1.0
    assert float(np.max(breath_prob[650:900])) == 0.0


def test_matching_in_question_handling():
    """match_onsets_to_labels treats in? as neither TP nor FP, and never counts in? as FN."""
    from scripts.h0 import match_onsets_to_labels

    labels_in = [(1.0, 1.2), (3.0, 3.2)]
    labels_in_q = [(5.0, 5.2)]

    # Case A: onsets [1.05, 5.1]
    # 1.05 matches (1.0, 1.2) -> TP=1
    # 5.1 matches in? -> neutral (neither TP nor FP)
    # (3.0, 3.2) unmatched -> FN=1
    f1, p, r, tp, fp, fn = match_onsets_to_labels([1.05, 5.1], labels_in, labels_in_q, tol=0.25)
    assert tp == 1
    assert fp == 0
    assert fn == 1
    assert p == 1.0
    assert r == 0.5
    assert abs(f1 - (2 * 1.0 * 0.5) / 1.5) < 1e-4

    # Case B: one-to-one matching: two detections in same in span -> 1 TP, 1 FP
    f1_b, p_b, r_b, tp_b, fp_b, fn_b = match_onsets_to_labels(
        [1.05, 1.15, 7.0], labels_in, labels_in_q, tol=0.25
    )
    assert tp_b == 1
    assert fp_b == 2  # second detection in span + unmatched detection at 7.0
    assert fn_b == 1


def test_tune_picks_known_setting_synthetic(tmp_path):
    """cmd_tune picks known optimal setting on synthetic dev labels with tie-break."""
    from scripts.h0 import cmd_tune

    labels_dir = tmp_path / "outputs" / "h0" / "labels"
    audio_dir = tmp_path / "outputs" / "h0" / "labelling"
    labels_dir.mkdir(parents=True, exist_ok=True)
    audio_dir.mkdir(parents=True, exist_ok=True)

    # Synthetic audio with background noise floor and speech bursts around a 0.3s pause at t=2.0s
    sr = 16000
    dur_s = 5.0
    rng = np.random.default_rng(42)
    audio = 0.0001 * rng.standard_normal(int(dur_s * sr)).astype(np.float32)
    s1, e1 = int(0.5 * sr), int(2.0 * sr)
    s2, e2 = int(2.3 * sr), int(4.5 * sr)
    audio[s1:e1] += 0.2 * rng.standard_normal(e1 - s1).astype(np.float32)
    audio[s2:e2] += 0.2 * rng.standard_normal(e2 - s2).astype(np.float32)
    wav_path = audio_dir / "hdtf__SynthSpk_0.wav"
    import soundfile as sf
    sf.write(str(wav_path), audio, sr)

    # Label matching that 0.3s gap
    lbl_file = labels_dir / "hdtf__SynthSpk_0.txt"
    lbl_file.write_text("2.02\t2.28\tin\n", encoding="utf-8")

    # Selection file
    sel_path = tmp_path / "outputs" / "h0" / "selection.csv"
    sel_path.write_text(
        "speaker,group,role,clip_id,start_s,end_s_used\nSynthSpk,WDA,dev,hdtf:SynthSpk_0,0.0,5.0\n",
        encoding="utf-8",
    )

    mock_cfg = {
        "paths": {"outputs": str(tmp_path / "outputs")},
        "h0": {
            "pause_grid": {
                "k_db": [6],
                "smooth_frames": [1],
                "min_s": [0.2],
                "max_s": [1.5],
            },
            "pause_fill_s": 0.05,
        },
    }

    with patch("scripts.h0._load_cfg", return_value=mock_cfg):
        cmd_tune(argparse.Namespace())

    out_params = tmp_path / "outputs" / "h0" / "breath_params.json"
    assert out_params.exists()
    with open(out_params, encoding="utf-8") as f:
        params = json.load(f)

    assert params["detector"] == "pause_onset"
    assert params["k_db"] == 6.0
    assert params["dev_mean_f1"] == 1.0


def test_atomic_write_overwrites_leftover_tmp(tmp_path):
    """Atomic write ignores and overwrites any leftover .tmp file (§4.2, §9)."""
    from scripts.h0 import _write_atomic_json

    target = tmp_path / "test.json"
    tmp_file = tmp_path / "test.json.tmp"
    tmp_file.write_text("CORRUPTED OLD TMP", encoding="utf-8")

    clean_data = {"status": "ok", "value": 42}
    _write_atomic_json(target, clean_data)

    assert target.exists()
    assert not tmp_file.exists()
    with open(target, encoding="utf-8") as f:
        loaded = json.load(f)
    assert loaded == clean_data


def test_resume_and_hash_recompute(tmp_path):
    """Extraction skips units with matching hash and recomputes on hash change (§4.3)."""
    from scripts.h0 import _process_one_unit

    parts_dir = tmp_path / "parts"
    signals_dir = tmp_path / "signals"
    parts_dir.mkdir(parents=True, exist_ok=True)
    signals_dir.mkdir(parents=True, exist_ok=True)

    # Unit definition
    u = {
        "cid": "c1",
        "sub_k": 0,
        "sub_id": "c1",
        "stem": "c1",
        "sub_start": 0.0,
        "sub_end": 10.0,
        "dur_s": 10.0,
        "mv_path": "dummy.mp4",
        "ma_path": "dummy.wav",
        "native_fps": 25.0,
        "native_w": 1280,
        "native_h": 720,
        "face_box": {"face_x": 100, "face_y": 100, "face_w": 100, "face_h": 100},
        "role": "dev",
        "signals_dir": str(signals_dir),
        "parts_dir": str(parts_dir),
        "dev_plots_dir": str(tmp_path / "plots"),
        "shoulder_band_h": [1.1, 1.9],
        "head_roi_h": [0.0, 0.5],
        "shoulder_lateral_x_w": [[-0.9, -0.1], [1.1, 1.9]],
        "shoulder_min_side_w": 0.4,
        "shoulder_decode_w_max": 320,
        "flow_texture_q": 0.75,
        "flow_stride": 2,
        "resp_band_hz": [0.1, 0.7],
        "resp_rate_hz": 10,
        "breath_params": {"detector": "pause_onset", "k_db": 6},
        "params_hash": "hash_v1",
        "config_hash": "cfg_v1",
        "force": False,
    }

    # Simulate unit 1 completed
    part_file = parts_dir / "c1.json"
    part_file.write_text(
        json.dumps({
            "status": "ok",
            "extract_version": "h0-v3",
            "breath_params_hash": "hash_v1",
            "config_hash": "cfg_v1",
            "events": [],
            "motion_qc": {},
        }),
        encoding="utf-8",
    )
    sig_file = signals_dir / "c1.npz"
    sig_file.touch()

    # Re-run should skip
    res_skip = _process_one_unit(u)
    assert res_skip.get("skipped") is True

    # Changed hash should force recompute
    u_new = dict(u, params_hash="hash_v2")
    with patch("scripts.h0.read_audio", side_effect=ValueError("recompute triggered")):
        res_recompute = _process_one_unit(u_new)
        assert res_recompute["status"] == "failed"
        assert "Audio extraction failed" in res_recompute["note"]


def test_run_refuses_on_hash_mismatch(tmp_path):
    """cmd_run refuses to run when test unit hash mismatches breath_params.json (§5.1)."""
    from scripts.h0 import cmd_run

    out_dir = tmp_path / "outputs" / "h0"
    parts_dir = out_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    # breath_params.json with hash_A
    bp_path = out_dir / "breath_params.json"
    bp_path.write_text(json.dumps({"detector": "pause_onset", "k_db": 6.0}), encoding="utf-8")

    # selection with 1 test clip
    sel_path = out_dir / "selection.csv"
    sel_path.write_text(
        "speaker,group,role,clip_id,start_s,end_s_used\nSpk1,WDA,test,hdtf:Spk1_0,0.0,10.0\n",
        encoding="utf-8",
    )

    # part file with hash_B (mismatched)
    part_file = parts_dir / "hdtf__Spk1_0.json"
    part_file.write_text(
        json.dumps({
            "clip_id": "hdtf:Spk1_0",
            "status": "ok",
            "breath_params_hash": "mismatched_hash",
        }),
        encoding="utf-8",
    )

    mock_cfg = {
        "paths": {"outputs": str(tmp_path / "outputs"), "signals": str(tmp_path / "signals")},
        "h0": {},
    }

    with patch("scripts.h0._load_cfg", return_value=mock_cfg):
        with pytest.raises(SystemExit):
            cmd_run(argparse.Namespace())


def test_holm_pass_m_1():
    """holm_pass with m=1 reduces to p < alpha (§3, §9)."""
    from respsync.coupling import holm_pass

    res_pass = holm_pass({"H0-S": 0.009}, alpha=0.01, m=1)
    assert res_pass == {"H0-S": True}

    res_fail = holm_pass({"H0-S": 0.011}, alpha=0.01, m=1)
    assert res_fail == {"H0-S": False}


def test_detect_pause_events_silence_at_start_no_event():
    """Silence at clip start gives no false event due to boundary artifacts."""
    from respsync.breath import detect_pause_events

    hop_s = 0.010
    # 10s clip: first 1.0s is silence (-60 dB), followed by speech (-10 dB)
    E = np.full(1000, -10.0, dtype=np.float32)
    E[:100] = -60.0  # first 1.0s is quiet
    N = -60.0
    _, _, events = detect_pause_events(
        E, N, k_db=6.0, smooth_frames=5, min_s=0.2, max_s=1.5, hop_s=hop_s
    )
    # The pause touches frame 0, so it must not produce an event
    assert len(events) == 0


def test_cmd_run_end_to_end_synthetic_coupling(tmp_path):
    """End-to-end test: 3 synthetic speakers with non-zero start_s and known coupling.

    Verifies correct event indices (relative to subsegment start) and p < 0.01 (Item 1).
    """
    from respsync.io import save_signals
    from scripts.h0 import cmd_run

    out_dir = tmp_path / "outputs" / "h0"
    parts_dir = out_dir / "parts"
    signals_dir = tmp_path / "signals" / "hdtf"
    parts_dir.mkdir(parents=True, exist_ok=True)
    signals_dir.mkdir(parents=True, exist_ok=True)

    # 1. breath_params.json
    bp = {
        "detector": "pause_onset",
        "k_db": 6.0,
        "smooth_frames": 5,
        "min_s": 0.2,
        "max_s": 1.5,
        "loso_pooled": {"f1": 0.65},
    }
    bp_path = out_dir / "breath_params.json"
    bp_path.write_text(json.dumps(bp), encoding="utf-8")
    b_hash = hashlib.sha256(json.dumps(bp, sort_keys=True).encode()).hexdigest()[:8]

    # 2. selection.csv with 3 test speakers having non-zero start_s
    sel_rows = [
        "speaker,group,role,clip_id,start_s,end_s_used",
        "Spk1,WDA,test,hdtf:Spk1_0,10.0,40.0",
        "Spk2,WDA,test,hdtf:Spk2_0,15.0,45.0",
        "Spk3,WDA,test,hdtf:Spk3_0,20.0,50.0",
    ]
    sel_path = out_dir / "selection.csv"
    sel_path.write_text("\n".join(sel_rows) + "\n", encoding="utf-8")

    # Rate is 10 Hz. Duration is 30s = 300 samples.
    rate_hz = 10
    n_samples = 300

    # 3. Create signals and part files with known strong coupling per speaker
    speakers_info = [
        ("Spk1", "hdtf:Spk1_0", 10.0, 40.0, [5.0, 15.0]),
        ("Spk2", "hdtf:Spk2_0", 15.0, 45.0, [8.0, 18.0]),
        ("Spk3", "hdtf:Spk3_0", 20.0, 50.0, [11.0, 22.0]),
    ]

    for _spk, cid, s_start, s_end, rel_onsets in speakers_info:
        c_stem = cid.replace(":", "__")
        r_sh = np.zeros(n_samples, dtype=np.float32)
        r_hd = np.zeros(n_samples, dtype=np.float32)
        expected_indices = [int(t * rate_hz) for t in rel_onsets]
        for idx in expected_indices:
            r_sh[idx + 5 : idx + 20] = 10.0

        sig_path = signals_dir / f"{c_stem}.npz"
        save_signals(
            sig_path,
            shoulder_motion=r_sh,
            head_motion=r_hd,
            meta_json=np.array(json.dumps({"sub_id": cid}), dtype=np.str_),
        )

        evs = [
            {"onset_s": round(s_start + rel_t, 4), "duration_s": 0.5, "score": 1.0}
            for rel_t in rel_onsets
        ]
        part_data = {
            "clip_id": cid,
            "sub_id": cid,
            "sub": 0,
            "status": "ok",
            "extract_version": "h0-v3",
            "start_s": s_start,
            "end_s": s_end,
            "breath_params_hash": b_hash,
            "events": evs,
            "motion_qc": {"corr_sh_head": 0.1},
        }
        (parts_dir / f"{c_stem}.json").write_text(json.dumps(part_data), encoding="utf-8")

    mock_cfg = {
        "paths": {
            "outputs": str(tmp_path / "outputs"),
            "signals": str(tmp_path / "signals"),
        },
        "h0": {
            "resp_rate_hz": 10,
            "n_perm": 200,
            "n_boot": 50,
            "alpha": 0.01,
            "windows_s": [4, 8],
            "duration_bins_s": [0.15, 0.3, 0.4, 0.6, 1.0, 2.0],
        },
    }

    with patch("scripts.h0._load_cfg", return_value=mock_cfg):
        args = argparse.Namespace(date="test_e2e")
        cmd_run(args)

    run_dir = tmp_path / "outputs" / "runs" / "h0_test_e2e"
    assert run_dir.exists()
    assert (run_dir / "results.json").exists()
    assert (run_dir / "per_speaker.csv").exists()
    assert (run_dir / "windows.csv").exists()
    assert (run_dir / "null_T.npy").exists()
    assert (run_dir / "config_snapshot.yaml").exists()
    assert (run_dir / "breath_params.json").exists()
    assert (run_dir / "auc_vs_L.png").exists()
    assert (run_dir / "eta.png").exists()
    assert (run_dir / "duration_bins.png").exists()

    with open(run_dir / "results.json", encoding="utf-8") as f:
        res = json.load(f)

    # Subtraction of s_start ensured event responses aligned with steps (+10.0)
    assert res["H0-S"]["T_real"] > 5.0
    assert res["H0-S"]["p_value"] < 0.01
    assert res["H0-S"]["valid_speakers_count"] == 3


def test_cmd_run_refuses_when_status_not_ok(tmp_path):
    """cmd_run refuses to run when any test unit has status != 'ok' (Item 2)."""
    from scripts.h0 import cmd_run

    out_dir = tmp_path / "outputs" / "h0"
    parts_dir = out_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    bp = {"detector": "pause_onset", "k_db": 6.0}
    bp_path = out_dir / "breath_params.json"
    bp_path.write_text(json.dumps(bp), encoding="utf-8")
    b_hash = hashlib.sha256(json.dumps(bp, sort_keys=True).encode()).hexdigest()[:8]

    sel_path = out_dir / "selection.csv"
    sel_path.write_text(
        "speaker,group,role,clip_id,start_s,end_s_used\nSpk1,WDA,test,hdtf:Spk1_0,0.0,10.0\n",
        encoding="utf-8",
    )

    part_file = parts_dir / "hdtf__Spk1_0.json"
    part_file.write_text(
        json.dumps({
            "clip_id": "hdtf:Spk1_0",
            "status": "failed",
            "note": "no shoulder roi",
            "breath_params_hash": b_hash,
        }),
        encoding="utf-8",
    )

    mock_cfg = {
        "paths": {"outputs": str(tmp_path / "outputs"), "signals": str(tmp_path / "signals")},
        "h0": {},
    }

    with patch("scripts.h0._load_cfg", return_value=mock_cfg):
        with pytest.raises(SystemExit):
            cmd_run(argparse.Namespace())


def test_cmd_run_refuses_when_missing_start_s(tmp_path):
    """cmd_run refuses to run when a part file is missing start_s (Item 3)."""
    from scripts.h0 import cmd_run

    out_dir = tmp_path / "outputs" / "h0"
    parts_dir = out_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    bp = {"detector": "pause_onset", "k_db": 6.0}
    bp_path = out_dir / "breath_params.json"
    bp_path.write_text(json.dumps(bp), encoding="utf-8")
    b_hash = hashlib.sha256(json.dumps(bp, sort_keys=True).encode()).hexdigest()[:8]

    sel_path = out_dir / "selection.csv"
    sel_path.write_text(
        "speaker,group,role,clip_id,start_s,end_s_used\nSpk1,WDA,test,hdtf:Spk1_0,0.0,10.0\n",
        encoding="utf-8",
    )

    # Status is 'ok' but start_s is absent
    part_file = parts_dir / "hdtf__Spk1_0.json"
    part_file.write_text(
        json.dumps({
            "clip_id": "hdtf:Spk1_0",
            "status": "ok",
            "breath_params_hash": b_hash,
            "events": [],
        }),
        encoding="utf-8",
    )

    mock_cfg = {
        "paths": {"outputs": str(tmp_path / "outputs"), "signals": str(tmp_path / "signals")},
        "h0": {},
    }

    with patch("scripts.h0._load_cfg", return_value=mock_cfg):
        with pytest.raises(SystemExit):
            cmd_run(argparse.Namespace())


def test_cmd_run_counts_empty_subsegments_as_excluded_scene_cuts(tmp_path):
    """Clip with empty sub_segments in parts/<stem>_cuts.json is counted as excluded (Item 2)."""
    from respsync.io import save_signals
    from scripts.h0 import cmd_run

    out_dir = tmp_path / "outputs" / "h0"
    parts_dir = out_dir / "parts"
    signals_dir = tmp_path / "signals" / "hdtf"
    manifests_dir = tmp_path / "manifests"
    parts_dir.mkdir(parents=True, exist_ok=True)
    signals_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir.mkdir(parents=True, exist_ok=True)

    bp = {"detector": "pause_onset", "k_db": 6.0}
    bp_path = out_dir / "breath_params.json"
    bp_path.write_text(json.dumps(bp), encoding="utf-8")
    b_hash = hashlib.sha256(json.dumps(bp, sort_keys=True).encode()).hexdigest()[:8]

    # Two speakers, Spk1 has valid part, Spk2 has empty cuts cache
    sel_path = out_dir / "selection.csv"
    sel_path.write_text(
        "speaker,group,role,clip_id,start_s,end_s_used\n"
        "Spk1,WDA,test,hdtf:Spk1_0,0.0,10.0\n"
        "Spk2,WDA,test,hdtf:Spk2_0,0.0,10.0\n",
        encoding="utf-8",
    )

    # Spk1: valid part and signal
    r_sh = np.zeros(100, dtype=np.float32)
    save_signals(
        signals_dir / "hdtf__Spk1_0.npz",
        shoulder_motion=r_sh,
        head_motion=r_sh,
    )
    (parts_dir / "hdtf__Spk1_0.json").write_text(
        json.dumps({
            "clip_id": "hdtf:Spk1_0",
            "sub_id": "hdtf:Spk1_0",
            "status": "ok",
            "start_s": 0.0,
            "end_s": 10.0,
            "breath_params_hash": b_hash,
            "events": [],
        }),
        encoding="utf-8",
    )

    # Spk2: no part files, but parts/<stem>_cuts.json exists with empty sub_segments
    (parts_dir / "hdtf__Spk2_0_cuts.json").write_text(
        json.dumps({
            "clip_id": "hdtf:Spk2_0",
            "sub_segments": [],
        }),
        encoding="utf-8",
    )

    mock_cfg = {
        "paths": {
            "outputs": str(tmp_path / "outputs"),
            "signals": str(tmp_path / "signals"),
            "manifests": str(manifests_dir),
        },
        "h0": {
            "resp_rate_hz": 10,
            "n_perm": 10,
            "n_boot": 10,
            "alpha": 0.01,
            "windows_s": [4],
        },
    }

    with patch("scripts.h0._load_cfg", return_value=mock_cfg):
        args = argparse.Namespace(date="test_cuts")
        cmd_run(args)

    run_dir = tmp_path / "outputs" / "runs" / "h0_test_cuts"
    assert (run_dir / "results.json").exists()
    with open(run_dir / "results.json", encoding="utf-8") as f:
        res = json.load(f)

    assert "hdtf:Spk2_0" in res["excluded_scene_cuts"]
    assert res["excluded_units"]["count"] == 1


def test_cmd_run_high_motion_sensitivity_uses_sidecar(tmp_path):
    """high_motion_sensitivity excludes speakers based on sidecar max_motion_roi (Item 1)."""
    from respsync.io import save_signals
    from scripts.h0 import cmd_run

    out_dir = tmp_path / "outputs" / "h0"
    parts_dir = out_dir / "parts"
    signals_dir = tmp_path / "signals" / "hdtf"
    manifests_dir = tmp_path / "manifests"
    parts_dir.mkdir(parents=True, exist_ok=True)
    signals_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir.mkdir(parents=True, exist_ok=True)

    bp = {"detector": "pause_onset", "k_db": 6.0}
    bp_path = out_dir / "breath_params.json"
    bp_path.write_text(json.dumps(bp), encoding="utf-8")
    b_hash = hashlib.sha256(json.dumps(bp, sort_keys=True).encode()).hexdigest()[:8]

    # 3 speakers: Spk1 (max_motion=2.0), Spk2 (max_motion=3.0), Spk3 (max_motion=20.0 - extreme)
    sel_rows = [
        "speaker,group,role,clip_id,start_s,end_s_used",
        "Spk1,WDA,test,hdtf:Spk1_0,0.0,10.0",
        "Spk2,WDA,test,hdtf:Spk2_0,0.0,10.0",
        "Spk3,WDA,test,hdtf:Spk3_0,0.0,10.0",
    ]
    (out_dir / "selection.csv").write_text("\n".join(sel_rows) + "\n", encoding="utf-8")

    # Sidecar with max_motion_roi
    sc_rows = [
        "clip_id,speaker,max_motion_roi",
        "hdtf:Spk1_0,Spk1,2.0",
        "hdtf:Spk2_0,Spk2,3.0",
        "hdtf:Spk3_0,Spk3,20.0",
    ]
    (manifests_dir / "hdtf_segments.csv").write_text("\n".join(sc_rows) + "\n", encoding="utf-8")

    r_sh = np.zeros(100, dtype=np.float32)
    r_sh[10:30] = 5.0
    for _spk, cid in [("Spk1", "hdtf:Spk1_0"), ("Spk2", "hdtf:Spk2_0"), ("Spk3", "hdtf:Spk3_0")]:
        c_stem = cid.replace(":", "__")
        save_signals(
            signals_dir / f"{c_stem}.npz",
            shoulder_motion=r_sh,
            head_motion=r_sh,
        )
        (parts_dir / f"{c_stem}.json").write_text(
            json.dumps({
                "clip_id": cid,
                "sub_id": cid,
                "status": "ok",
                "start_s": 0.0,
                "end_s": 10.0,
                "breath_params_hash": b_hash,
                "events": [{"onset_s": 1.0, "duration_s": 0.5, "score": 1.0}],
            }),
            encoding="utf-8",
        )

    mock_cfg = {
        "paths": {
            "outputs": str(tmp_path / "outputs"),
            "signals": str(tmp_path / "signals"),
            "manifests": str(manifests_dir),
        },
        "h0": {
            "resp_rate_hz": 10,
            "n_perm": 20,
            "n_boot": 10,
            "alpha": 0.01,
            "windows_s": [4],
        },
    }

    with patch("scripts.h0._load_cfg", return_value=mock_cfg):
        args = argparse.Namespace(date="test_motion_sens")
        cmd_run(args)

    run_dir = tmp_path / "outputs" / "runs" / "h0_test_motion_sens"
    with open(run_dir / "results.json", encoding="utf-8") as f:
        res = json.load(f)

    h_sens = res["high_motion_sensitivity"]
    # Spk3 has motion 20.0 which exceeds 95th percentile, so Spk3 is excluded
    assert h_sens["n_speakers_included"] == 2
    assert h_sens["n_speakers_excluded"] == 1
    assert "p95_max_motion_roi" in h_sens





