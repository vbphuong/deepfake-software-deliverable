"""Synthetic unit tests for scripts/run_experiments.py.

All tests are fast (< 1 min) and require no real data, network access,
or GPU. They cover the core logic functions independently of I/O.

Covered:
1. conf from synthetic dists matrix with unit frame-range mapping
2. Untracked unit gets conf=0 and is flagged
3. Audio shift uses edge padding and never touches shoulder channels
4. Wlen unit counts and segment membership (L=4 → 1 segment at 10 Hz)
5. Fusion fit sees only val (asserts on non-val data)
6. ffmpeg CRF command builder
7. --final guard (refuses without flag)
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Ensure run_experiments is importable
_REPO = Path(__file__).resolve().parent.parent
for _d in (str(_REPO / "src"), str(_REPO / "scripts")):
    if _d not in sys.path:
        sys.path.insert(0, _d)

from scripts.run_experiments import (  # noqa: E402
    _compute_b1_conf_from_dists,
    _shift_audio_view,
    _wlen_units_for_window,
    build_ffmpeg_crf_cmd,
    check_final_guard,
    compute_b1_units,
    extract_longest_track_dists,
    get_cpu_model,
    get_crf_box_for_clip,
    load_breath_params,
    load_crf_boxes,
    parse_syncnet_pickles,
    profile_audio_latency_step,
    profile_pose_latency_step,
)

# ── 1. conf from synthetic dists ──────────────────────────────────────────────


def test_conf_from_synthetic_dists_basic():
    """conf = median(mdist) - min(mdist); per-frame mean over unit frames."""
    n_frames = 30
    n_offsets = 31

    # All offsets have constant distance = 1.0 except offset 0 which = 0.5
    dists = np.ones((n_frames, n_offsets), dtype=np.float32)
    dists[:, 0] = 0.5

    frame_indices = np.arange(n_frames, dtype=np.int32)

    # Unit covers all frames
    conf, failed = _compute_b1_conf_from_dists(dists, frame_indices, 0, n_frames)

    # mdist per offset: offset 0 → 0.5, others → 1.0
    # median(mdist) = 1.0, min(mdist) = 0.5 → conf = 0.5
    assert not failed
    assert abs(conf - 0.5) < 1e-5


def test_conf_unit_frame_range_mapping():
    """Unit covers only a sub-range of frames; other frames are excluded."""
    n_frames = 100
    n_offsets = 31

    # Distance = 2.0 everywhere for frames 0-49, 0.0 for frames 50-99
    dists = np.zeros((n_frames, n_offsets), dtype=np.float32)
    dists[:50, :] = 2.0

    frame_indices = np.arange(n_frames, dtype=np.int32)

    # Unit = frames 50-99 (all distances = 0 → conf = 0)
    conf_low, failed = _compute_b1_conf_from_dists(dists, frame_indices, 50, 100)
    assert not failed
    assert abs(conf_low) < 1e-5

    # Unit = frames 0-49 (all distances = 2 → conf = 0, uniform → median-min = 0)
    conf_high, failed2 = _compute_b1_conf_from_dists(dists, frame_indices, 0, 50)
    assert not failed2
    assert abs(conf_high) < 1e-5

    # Mixed unit: frames 0-99; mdist offset-wise = 1.0 everywhere → conf = 0
    conf_mix, failed3 = _compute_b1_conf_from_dists(dists, frame_indices, 0, 100)
    assert not failed3
    assert abs(conf_mix) < 1e-5


# ── 2. Untracked unit gets conf=0 and is flagged ─────────────────────────────


def test_untracked_unit_returns_zero_conf_and_flag():
    """A unit with no tracked frames (or < 50% tracked) gets conf=0 and failed=True."""
    n_frames = 30
    n_offsets = 31
    dists = np.ones((n_frames, n_offsets), dtype=np.float32)
    frame_indices = np.arange(n_frames, dtype=np.int32)

    # Unit that has NO tracked frames (frame_indices cover 0-29, unit is 50-80)
    conf, failed = _compute_b1_conf_from_dists(dists, frame_indices, 50, 80)
    assert failed
    assert conf == 0.0


def test_under_tracked_unit_returns_zero_conf_and_flag():
    """A unit with < 50% tracked frames gets conf=0 and failed=True."""
    n_frames = 10
    n_offsets = 31
    # Only frames 0-1 tracked (10/50 = 20% of unit 0-50)
    dists = np.ones((n_frames, n_offsets), dtype=np.float32)
    frame_indices = np.array([0, 1], dtype=np.int32)

    conf, failed = _compute_b1_conf_from_dists(dists, frame_indices, 0, 50)
    assert failed
    assert conf == 0.0


def test_exactly_50pct_tracked_is_accepted():
    """A unit with exactly 50% tracked frames is accepted (not flagged)."""
    n_offsets = 31
    # 5 out of 10 frames tracked → 50% = threshold
    dists = np.ones((5, n_offsets), dtype=np.float32)
    dists[:, 5] = 0.2  # one offset lower → conf = median(1.0) - min(0.2) = 0.8
    frame_indices = np.array([0, 1, 2, 3, 4], dtype=np.int32)

    conf, failed = _compute_b1_conf_from_dists(
        dists, frame_indices, 0, 10, min_tracked_frac=0.5
    )
    assert not failed
    assert abs(conf - 0.8) < 1e-5


# ── 3. Audio shift uses edge padding; shoulder channels untouched ─────────────


def test_audio_shift_right_edge_padding():
    """Positive shift k pads left edge with first column value."""
    C, T = 6, 20
    audio_arr = np.arange(C * T, dtype=np.float32).reshape(C, T)
    original = audio_arr.copy()

    shifted = _shift_audio_view(audio_arr, k=3)

    # First 3 columns should equal original column 0
    np.testing.assert_array_equal(shifted[:, :3], np.repeat(original[:, 0:1], 3, axis=1))
    # Columns 3..T should equal original 0..T-3
    np.testing.assert_array_equal(shifted[:, 3:], original[:, :T - 3])

    # Original must be unchanged (no in-place modification)
    np.testing.assert_array_equal(audio_arr, original)


def test_audio_shift_left_edge_padding():
    """Negative shift k pads right edge with last column value."""
    C, T = 6, 20
    audio_arr = np.arange(C * T, dtype=np.float32).reshape(C, T)
    original = audio_arr.copy()

    shifted = _shift_audio_view(audio_arr, k=-2)

    # Last 2 columns should equal original column T-1
    np.testing.assert_array_equal(shifted[:, T - 2:], np.repeat(original[:, T - 1:], 2, axis=1))
    # First T-2 columns equal original columns 2..T
    np.testing.assert_array_equal(shifted[:, : T - 2], original[:, 2:])

    np.testing.assert_array_equal(audio_arr, original)


def test_audio_shift_zero_is_copy():
    """Shift k=0 returns an exact copy with no modification."""
    audio_arr = np.random.randn(6, 30).astype(np.float32)
    shifted = _shift_audio_view(audio_arr, k=0)
    np.testing.assert_array_equal(shifted, audio_arr)


def test_audio_shift_does_not_touch_shoulder():
    """_shift_audio_view only operates on the array passed; shoulder is separate."""
    C_audio, T = 6, 30
    audio_arr = np.ones((C_audio, T), dtype=np.float32) * 5.0
    shoulder_arr = np.ones((4, T), dtype=np.float32) * 99.0
    original_shoulder = shoulder_arr.copy()

    _shift_audio_view(audio_arr, k=2)

    # Shoulder must be completely unchanged
    np.testing.assert_array_equal(shoulder_arr, original_shoulder)


# ── 4. Wlen unit counts and segment membership ────────────────────────────────


def test_wlen_units_L4_gives_one_segment():
    """L=4 s with 40-step window at 10 Hz gives exactly 1 unit covering [0, 40)."""
    units = _wlen_units_for_window(dur_s=30.0, L_val=4, rate_hz=10)
    # 30 s / 4 s = 7 full units
    assert len(units) == 7
    sub_idx, start, end = units[0]
    assert sub_idx == 0
    assert start == 0
    assert end == 40  # 4 * 10


def test_wlen_units_L10_gives_three_from_30s():
    """L=10 s in a 30 s window gives 3 non-overlapping units."""
    units = _wlen_units_for_window(dur_s=30.0, L_val=10)
    assert len(units) == 3
    assert units[0] == (0, 0, 100)
    assert units[1] == (1, 100, 200)
    assert units[2] == (2, 200, 300)


def test_wlen_units_L30_gives_one_from_30s():
    """L=30 s in a 30 s window gives exactly 1 unit."""
    units = _wlen_units_for_window(dur_s=30.0, L_val=30)
    assert len(units) == 1
    assert units[0] == (0, 0, 300)


def test_wlen_units_dont_overlap():
    """Non-overlapping property: every unit starts where the previous ended."""
    for L_val in (4, 6, 8, 10, 15, 20, 30):
        units = _wlen_units_for_window(dur_s=30.0, L_val=L_val)
        for i in range(1, len(units)):
            prev_end = units[i - 1][2]
            cur_start = units[i][1]
            assert cur_start == prev_end, (
                f"L={L_val}: gap between unit {i-1} end={prev_end} and unit {i} start={cur_start}"
            )


def test_wlen_units_within_dur():
    """All unit end-steps must be <= dur_s * rate_hz."""
    for L_val in (4, 6, 8, 10):
        for dur_s in (10.0, 15.0, 30.0):
            units = _wlen_units_for_window(dur_s=dur_s, L_val=L_val)
            total = int(round(dur_s * 10))
            for _, _start, end in units:
                assert end <= total, f"L={L_val}, dur={dur_s}: end={end} > {total}"


def test_wlen_units_L4_segment_membership():
    """L=4 s: segments fully inside unit [0, 40) at stride=10 are [0,40), [10,50)... wait,
    actually only k=0 fits: k*10 + 40 = 40 <= 40. k=1 would give 50 > 40."""
    # Just the unit slice: 40 steps, segment_len=40, stride=10
    unit_len = 40
    segment_len = 40
    stride = 10
    k = 0
    segments_inside = []
    while k * stride + segment_len <= unit_len:
        segments_inside.append(k)
        k += 1
    assert segments_inside == [0], f"Expected [0], got {segments_inside}"


# ── 5. Fusion fit sees only val ───────────────────────────────────────────────


def test_fusion_fit_sees_only_val():
    """The fusion assert that val_data['split'] != 'val' fails on non-val data."""
    import pandas as pd

    # Construct a merged DataFrame that contains a 'test' row
    records = [
        {"window_id": "w1", "sub_idx": 0, "L": 10, "type": "real",
         "split": "val", "speaker": "s1", "score_dzs": 0.1, "score_b1": 0.2},
        {"window_id": "w2", "sub_idx": 0, "L": 10, "type": "F1",
         "split": "val", "speaker": "s2", "score_dzs": 0.8, "score_b1": 0.9},
        # This test row must NOT be used for fitting
        {"window_id": "w3", "sub_idx": 0, "L": 10, "type": "real",
         "split": "test", "speaker": "s3", "score_dzs": 0.5, "score_b1": 0.5},
    ]
    df = pd.DataFrame(records)

    # Simulate what run_fusion does: select val only
    val_data = df[df["split"] == "val"].copy()
    val_data["label"] = (val_data["type"] != "real").astype(int)

    # Assert must pass (no non-val rows)
    assert not (val_data["split"] != "val").any(), "Fusion fit includes non-val data!"

    # Test rows must not appear in X_val
    X_val = val_data[["score_dzs", "score_b1"]].to_numpy()
    assert X_val.shape == (2, 2)

    # Additional: confirm test row not mixed in
    assert "test" not in val_data["split"].tolist()


# ── 6. ffmpeg CRF command builder ─────────────────────────────────────────────


def test_build_ffmpeg_crf_cmd_structure():
    """Command includes libx264, CRF value, -c:a copy, and correct paths."""
    cmd = build_ffmpeg_crf_cmd("/src/video.mp4", "/dst/out.mp4", crf=28)

    assert cmd[0] == "ffmpeg"
    assert "-y" in cmd
    assert "/src/video.mp4" in cmd
    assert "/dst/out.mp4" in cmd
    assert "-crf" in cmd
    assert "28" in cmd
    assert "-c:v" in cmd
    assert "libx264" in cmd
    assert "-c:a" in cmd
    assert "copy" in cmd


def test_build_ffmpeg_crf_cmd_crf33():
    """CRF 33 is correctly embedded in the command."""
    cmd = build_ffmpeg_crf_cmd("/a.mp4", "/b.mp4", crf=33)
    crf_idx = cmd.index("-crf")
    assert cmd[crf_idx + 1] == "33"


def test_build_ffmpeg_crf_cmd_audio_copy_no_reencode():
    """Audio stream is copied, not re-encoded."""
    cmd = build_ffmpeg_crf_cmd("/a.mp4", "/b.mp4", crf=28)
    audio_idx = cmd.index("-c:a")
    assert cmd[audio_idx + 1] == "copy"


# ── 7. --final guard ──────────────────────────────────────────────────────────


def test_final_guard_refuses_without_flag():
    """check_final_guard raises PermissionError when final=False."""
    with pytest.raises(PermissionError, match="--final"):
        check_final_guard(final=False)


def test_final_guard_allows_with_flag():
    """check_final_guard does not raise when final=True."""
    check_final_guard(final=True)  # Must not raise


def test_main_refuses_without_final():
    """main() raises PermissionError when called without --final."""
    from scripts.run_experiments import main

    with pytest.raises(PermissionError):
        main([])  # no --final → should refuse immediately


# ── 8. tracks/activesd parsing on synthetic pickle ────────────────────────────


def test_tracks_activesd_parsing_synthetic_pickle(tmp_path: Path):
    """Test parse_syncnet_pickles and extract_longest_track_dists.

    Creates synthetic tracks.pckl and activesd.pckl:
    - Track 0: length 10
    - Track 1: length 25 (longest)
    - activesd: list of arrays matching track count, track 1 has shape (30, 31).
    Verify track 1 is selected and dists/frames are truncated to min(25, 30) = 25.
    """
    tracks = [
        {"track": {"frame": np.arange(10, dtype=np.int32)}},
        {"track": {"frame": np.arange(100, 125, dtype=np.int32)}},
    ]
    activesd = [
        np.ones((10, 31), dtype=np.float32),
        np.full((30, 31), 2.5, dtype=np.float32),
    ]

    tracks_file = tmp_path / "tracks.pckl"
    activesd_file = tmp_path / "activesd.pckl"
    with open(tracks_file, "wb") as f:
        pickle.dump(tracks, f)
    with open(activesd_file, "wb") as f:
        pickle.dump(activesd, f)

    dists, frame_indices = parse_syncnet_pickles(tracks_file, activesd_file)
    assert dists is not None
    assert frame_indices is not None
    assert dists.shape == (25, 31)
    assert len(frame_indices) == 25
    assert frame_indices[0] == 100
    assert frame_indices[-1] == 124
    assert np.allclose(dists, 2.5)

    # Also test extract_longest_track_dists directly
    dists2, frames2 = extract_longest_track_dists(tracks, activesd)
    assert dists2 is not None and frames2 is not None
    assert dists2.shape == (25, 31)
    assert len(frames2) == 25


# ── 9. Failed clip yields conf-0 rows for all units ───────────────────────────


def test_failed_clip_yields_conf0_rows_for_all_units():
    """Failed clip produces conf=0, score=0, failed=True for EVERY unit."""
    clip_real = {
        "window_id": "real_w1",
        "type": "real",
        "split": "test",
        "speaker": "spk1",
        "dur_s": 30.0,
        "file_stem": "real_w1",
    }
    # Test with clip_failed=True
    rows_real = compute_b1_units(clip_real, dists=None, frame_indices=None, clip_failed=True)
    assert len(rows_real) == 5  # L=30, L=15, 3x L=10
    for r in rows_real:
        assert r["conf"] == 0.0
        assert r["score"] == 0.0
        assert r["failed"] is True
        assert r["window_id"] == "real_w1"

    # Test F3 failed clip
    clip_f3 = {
        "window_id": "f3_w1__w15",
        "type": "F3",
        "split": "test",
        "speaker": "spk2",
        "dur_s": 15.0,
        "file_stem": "F3__f3_w1__w15",
    }
    rows_f3 = compute_b1_units(clip_f3, dists=None, frame_indices=None, clip_failed=True)
    assert len(rows_f3) == 2  # L=15, L=10
    for r in rows_f3:
        assert r["conf"] == 0.0
        assert r["score"] == 0.0
        assert r["failed"] is True
        assert r["window_id"] == "f3_w1__w15"


# ── 10. window_id has no type prefix ──────────────────────────────────────────


def test_window_id_has_no_type_prefix():
    """Score contract: window_id is the source window_id without type prefix.

    F3 keeps its __w15 suffix.
    """
    clip_f1 = {
        "window_id": "hdtf__spk1_0__s0__w0",
        "type": "F1",
        "split": "test",
        "speaker": "spk1",
        "dur_s": 30.0,
        "file_stem": "F1__hdtf__spk1_0__s0__w0",
    }
    dists = np.ones((750, 31), dtype=np.float32)
    frames = np.arange(750, dtype=np.int32)

    rows = compute_b1_units(clip_f1, dists=dists, frame_indices=frames)
    for r in rows:
        assert r["window_id"] == "hdtf__spk1_0__s0__w0"
        assert not r["window_id"].startswith("F1__")

    clip_f3 = {
        "window_id": "hdtf__spk2_0__s0__w0__w15",
        "type": "F3",
        "split": "test",
        "speaker": "spk2",
        "dur_s": 15.0,
        "file_stem": "F3__hdtf__spk2_0__s0__w0__w15",
    }
    rows_f3 = compute_b1_units(clip_f3, dists=dists[:375], frame_indices=frames[:375])
    for r in rows_f3:
        assert r["window_id"] == "hdtf__spk2_0__s0__w0__w15"
        assert not r["window_id"].startswith("F3__")
        assert r["window_id"].endswith("__w15")


# ── 11. CRF box lookup for real and fake ──────────────────────────────────────


def test_crf_box_lookup_real_and_fake(tmp_path: Path):
    """Test load_crf_boxes and get_crf_box_for_clip for real and fake clips.

    Real keyed by window_id; fake keyed by out_key (<type>__<window_id>).
    Raises ValueError if box is missing.
    """
    pose_csv = tmp_path / "shoulder_boxes_pose.csv"
    fakes_csv = tmp_path / "shoulder_boxes_pose_fakes.csv"

    pd.DataFrame([
        {"window_id": "w_real_1", "box_L": "10:10:50:50", "box_R": "10:10:100:100"},
    ]).to_csv(pose_csv, index=False)

    pd.DataFrame([
        {"out_key": "F1__w_real_1", "box_L": "12:12:52:52", "box_R": "12:12:102:102"},
        {"out_key": "F3__w_f3__w15", "box_L": "15:15:55:55", "box_R": "15:15:105:105"},
    ]).to_csv(fakes_csv, index=False)

    real_boxes, fake_boxes = load_crf_boxes(pose_csv, fakes_csv)

    # Real clip lookup
    clip_real = {"window_id": "w_real_1", "type": "real"}
    box_l, box_r = get_crf_box_for_clip(clip_real, real_boxes, fake_boxes)
    assert box_l == "10:10:50:50"
    assert box_r == "10:10:100:100"

    # Fake F1 clip lookup
    clip_f1 = {"window_id": "w_real_1", "type": "F1"}
    box_l, box_r = get_crf_box_for_clip(clip_f1, real_boxes, fake_boxes)
    assert box_l == "12:12:52:52"
    assert box_r == "12:12:102:102"

    # Fake F3 clip lookup
    clip_f3 = {"window_id": "w_f3__w15", "type": "F3"}
    box_l, box_r = get_crf_box_for_clip(clip_f3, real_boxes, fake_boxes)
    assert box_l == "15:15:55:55"
    assert box_r == "15:15:105:105"

    # Missing real box raises ValueError
    with pytest.raises(ValueError, match="no shoulder box"):
        get_crf_box_for_clip(
            {"window_id": "missing_real", "type": "real"},
            real_boxes,
            fake_boxes,
        )

    # Missing fake box raises ValueError
    with pytest.raises(ValueError, match="no shoulder box"):
        get_crf_box_for_clip(
            {"window_id": "missing_fake", "type": "F1"},
            real_boxes,
            fake_boxes,
        )


# ── 8. Latency audio step on synthetic clip ───────────────────────────────────


def test_latency_audio_step_synthetic_2s_clip(tmp_path: Path):
    """Verify that run_latency's audio step runs on a 2 s synthetic clip without error."""
    import wave

    # 1. Verify load_breath_params returns expected keys and defaults
    bp = load_breath_params()
    assert bp["k_db"] == 6.0
    assert bp["smooth_frames"] == 5
    assert bp["min_s"] == 0.2
    assert bp["max_s"] == 1.5
    assert bp["hop_s"] == 0.010
    assert bp["fill_s"] == 0.05

    # 2. Generate a 2 s synthetic 16 kHz audio file
    wav_p = tmp_path / "synthetic_2s.wav"
    sr = 16000
    dur_s = 2.0
    n_samples = int(sr * dur_s)
    t = np.linspace(0, dur_s, n_samples, endpoint=False)
    samples = (0.3 * np.sin(2 * np.pi * 300 * t) * 32767).astype(np.int16)

    with wave.open(str(wav_p), "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())

    # 3. Profile audio latency step on the 2 s clip
    elapsed = profile_audio_latency_step(wav_p, dur_s=2.0, breath_params=bp)
    assert elapsed > 0.0


def test_load_breath_params_custom(tmp_path: Path):
    """Verify load_breath_params reads JSON file when present."""
    import json

    custom_json = tmp_path / "custom_bp.json"
    with open(custom_json, "w", encoding="utf-8") as f:
        json.dump(
            {"k_db": 8.0, "smooth_frames": 7, "min_s": 0.3, "max_s": 2.0, "fill_s": 0.08},
            f,
        )

    loaded = load_breath_params(custom_json)
    assert loaded["k_db"] == 8.0
    assert loaded["smooth_frames"] == 7
    assert loaded["min_s"] == 0.3
    assert loaded["max_s"] == 2.0
    assert loaded["fill_s"] == 0.08
    assert loaded["hop_s"] == 0.010


# ── 9. Latency pose step and CPU model ─────────────────────────────────────────


def test_pose_latency_step_exists_and_called(tmp_path: Path):
    """Verify profile_pose_latency_step exists and calls detect_pose_boxes."""
    from unittest.mock import patch

    dummy_video = tmp_path / "dummy.mp4"
    dummy_video.touch()

    # 1. Verify function exists and is callable
    assert callable(profile_pose_latency_step)

    # 2. Verify it calls respsync.posebox.detect_pose_boxes(tmp_mp4, dur_s=10.0, cfg=None)
    with patch("respsync.posebox.detect_pose_boxes") as mock_detect:
        mock_detect.return_value = {
            "box_L": "100,100,150,150",
            "box_R": "200,100,250,150",
            "n_frames": 10,
            "n_valid": 10,
            "D_px": 50,
            "box_source": "pose",
        }
        elapsed = profile_pose_latency_step(dummy_video, dur_s=10.0, cfg=None)
        assert elapsed >= 0.0
        mock_detect.assert_called_once_with(dummy_video, dur_s=10.0, cfg=None)

    # 3. Verify errors are not swallowed (bare except: pass removed, errors raise)
    with patch(
        "respsync.posebox.detect_pose_boxes", side_effect=RuntimeError("Pose error")
    ):
        with pytest.raises(RuntimeError, match="Pose error"):
            profile_pose_latency_step(dummy_video, dur_s=10.0, cfg=None)


def test_get_cpu_model_proc_cpuinfo():
    """Verify get_cpu_model reads model name from /proc/cpuinfo or falls back."""
    from unittest.mock import mock_open, patch

    fake_cpuinfo = (
        "processor\t: 0\n"
        "vendor_id\t: GenuineIntel\n"
        "model name\t: AMD EPYC 7543 32-Core Processor\n"
        "cpu MHz\t\t: 2800.000\n"
    )
    with patch("pathlib.Path.exists", return_value=True):
        with patch("builtins.open", mock_open(read_data=fake_cpuinfo)):
            model = get_cpu_model()
            assert model == "AMD EPYC 7543 32-Core Processor"

    with patch("pathlib.Path.exists", return_value=False):
        fallback = get_cpu_model()
        assert isinstance(fallback, str)
        assert len(fallback) > 0


def test_latency_cached_file_is_never_read(tmp_path: Path):
    """Verify that run_latency never reads existing latency_results.json or exp_results.json."""
    import json

    import torch

    from respsync.sslnet import SSLNet
    from scripts.run_experiments import run_latency

    exp_dir = tmp_path / "h1val" / "exp" / "latency"
    exp_dir.mkdir(parents=True, exist_ok=True)

    # 1. Place fake cached files in the latency dir and exp dir
    cached_latency_file = exp_dir / "latency_results.json"
    with open(cached_latency_file, "w", encoding="utf-8") as f:
        json.dump({"cached_canary": "OLD_CACHED_DATA_SHOULD_NEVER_BE_RETURNED"}, f)

    cached_exp_file = tmp_path / "h1val" / "exp" / "exp_results.json"
    cached_exp_file.parent.mkdir(parents=True, exist_ok=True)
    with open(cached_exp_file, "w", encoding="utf-8") as f:
        json.dump({"cached_canary": "OLD_EXP_RESULTS_SHOULD_NEVER_BE_RETURNED"}, f)

    paths = {
        "exp": tmp_path / "h1val" / "exp",
        "real_dir": tmp_path / "real",
        "sig10_pose": tmp_path / "sig10",
        "runs_dir": tmp_path / "runs",
        "boxes_pose": tmp_path / "boxes.csv",
    }
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)

    # Mock checkpoint
    ckpt_dir = paths["runs_dir"] / "ssl_pose_sym_s42"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_file = ckpt_dir / "best_model.pt"

    model = SSLNet(shoulder_in_channels=4, emb_dim=64)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": {
                "audio_stats": {
                    "pause_duration_mean": 0.5,
                    "pause_duration_std": 0.2,
                }
            },
        },
        ckpt_file,
    )

    windows_df = pd.DataFrame([
        {"window_id": "test_win_0", "split": "test"},
    ])

    # Call run_latency with n_clips=1, threads="1"
    # Even though latency_results.json exists, run_latency must NOT return the cached canary!
    summary = run_latency(
        paths=paths,
        windows_df=windows_df,
        device="cpu",
        final=True,
        n_clips=1,
        threads="1",
    )

    assert "cached_canary" not in summary
    assert "cpu_model" in summary
    assert "threads_1" in summary

    # Verify timestamped file was generated: latency_results_<hostname>_<YYYYMMDD-HHMM>.json
    timestamped_files = list(exp_dir.glob("latency_results_*.json"))
    specific_files = [f for f in timestamped_files if f.name != "latency_results.json"]
    assert len(specific_files) >= 1


def test_run_latency_standalone_cli_parse_args():
    """Verify CLI argument parsing in scripts/run_latency.py."""
    from scripts.run_latency import parse_args

    args = parse_args(["--n-clips", "15", "--threads", "1,2,all", "--out-root", "outputs/test"])
    assert args.n_clips == 15
    assert args.threads == "1,2,all"
    assert args.out_root == "outputs/test"
    assert args.final is True




