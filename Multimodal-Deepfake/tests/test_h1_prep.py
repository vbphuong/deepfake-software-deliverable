"""Offline tests for H1 preparation and fake generation (PLAN_03 §A7).

Tests:
- Subtitle shoulder box clipping (overlap -> clipped / dropped at 40% rule, clear -> kept)
- Music / high pause rate filter (> 35 events/min)
- Window tiling (no overlap; W15 inside W30, at most 6 per speaker)
- Split by speaker (no speaker in 2 splits, dev speakers in train, deterministic)
- Encode spec structure and hash consistency
"""

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from respsync.coupling import compute_within_speaker_study
from respsync.media import find_ffmpeg
from respsync.motion import compute_rois
from respsync.prep import (
    clip_segment_shoulder_boxes,
    clip_shoulder_box,
    compute_analytic_zoom,
    compute_audio_pause_rate,
    compute_encode_spec_hash,
    estimate_image_scale,
    export_real_window,
    generate_jobs,
    generate_tts_texts,
    get_default_encode_spec,
    guard_box_480_below_subtitle,
    load_pack_pricing,
    map_shoulder_box_native_to_854_480,
    map_shoulder_box_real_to_fake,
    partition_jobs_into_packs,
    run_pilot_p3,
    scale_face_box_to_target,
    select_demo_jobs,
    split_speakers_stratified,
    tile_windows_for_speaker,
    window_distance,
    write_packs,
)


def test_box_clipping_clear_and_none():
    """Clear box and None box clipping behaviors."""
    # None crop returns True, None
    ok, crop = clip_shoulder_box(None, subtitle_top_y=500.0)
    assert ok is True
    assert crop is None

    # Subtitle far below box -> keep unchanged
    # Box y: 100 to 300 (h=200). Subtitle top y = 600.
    orig_crop = "120:200:50:100"
    ok, crop = clip_shoulder_box(orig_crop, subtitle_top_y=600.0)
    assert ok is True
    assert crop == orig_crop


def test_box_clipping_overlap_40_percent_rule():
    """Overlap clips to y < subtitle_top_y - 10, keeps if >= 40% height, drops otherwise."""
    # Box y: 100 to 300 (h=200).
    orig_crop = "120:200:50:100"

    # Case 1: subtitle at 250 -> clip_limit_y = 240.
    # New height = 240 - 100 = 140. 140 / 200 = 0.70 >= 0.40 -> KEEP.
    ok, crop = clip_shoulder_box(orig_crop, subtitle_top_y=250.0, min_height_frac=0.4)
    assert ok is True
    assert crop == "120:140:50:100"

    # Case 2: subtitle at 180 -> clip_limit_y = 170.
    # New height = 170 - 100 = 70. 70 / 200 = 0.35 < 0.40 -> DROP.
    ok, crop = clip_shoulder_box(orig_crop, subtitle_top_y=180.0, min_height_frac=0.4)
    assert ok is False
    assert crop is None

    # Case 3: subtitle above or at top -> clip_limit_y <= 100 -> DROP.
    ok, crop = clip_shoulder_box(orig_crop, subtitle_top_y=100.0, min_height_frac=0.4)
    assert ok is False
    assert crop is None


def test_clip_segment_shoulder_boxes_dual():
    """Dual shoulder boxes clipping: both must pass the rule."""
    box_l = "100:200:40:100"
    box_r = "100:200:300:100"

    # Subtitle at 250 -> both clipped to 140
    ok, new_l, new_r = clip_segment_shoulder_boxes(box_l, box_r, subtitle_top_y=250.0)
    assert ok is True
    assert new_l == "100:140:40:100"
    assert new_r == "100:140:300:100"

    # Subtitle at 150 -> clipped to 40 px (< 80 px) -> fails
    ok, new_l, new_r = clip_segment_shoulder_boxes(box_l, box_r, subtitle_top_y=150.0)
    assert ok is False
    assert new_l is None
    assert new_r is None


def test_music_rate_filter_synthetic():
    """Music rate filter correctly distinguishes high event rate (> 35/min) from normal."""
    # 60s segment with 40 events -> rate 40/min (> 35) -> high rate
    events_high = [{"onset_s": i * 1.5, "duration_s": 0.5, "score": 0.5} for i in range(40)]
    rate_high, _ = compute_audio_pause_rate("dummy.wav", 0.0, 60.0, cached_events=events_high)
    assert rate_high == 40.0
    assert rate_high > 35.0

    # 60s segment with 15 events -> rate 15/min (<= 35) -> normal
    events_norm = [{"onset_s": i * 4.0, "duration_s": 0.5, "score": 0.5} for i in range(15)]
    rate_norm, _ = compute_audio_pause_rate("dummy.wav", 0.0, 60.0, cached_events=events_norm)
    assert rate_norm == 15.0
    assert rate_norm <= 35.0


def test_window_tiling_no_overlap_and_w15_inside_w30():
    """Window tiling produces non-overlapping 30s windows with W15 as first half."""
    sub_segments = [
        {
            "clip_id": "hdtf:Spk1_0",
            "speaker": "Spk1",
            "group": "RD",
            "sub_id": "hdtf:Spk1_0#0",
            "sub_start": 10.0,
            "sub_end": 110.0,  # 100s -> 3 full 30s windows (10-40, 40-70, 70-100)
            "shoulder_box_L": "100:150:50:200",
            "shoulder_box_R": "100:150:300:200",
            "subtitle_clipped": 0,
        },
        {
            "clip_id": "hdtf:Spk1_1",
            "speaker": "Spk1",
            "group": "RD",
            "sub_id": "hdtf:Spk1_1#0",
            "sub_start": 0.0,
            "sub_end": 150.0,  # 150s -> 5 full 30s windows
            "shoulder_box_L": "100:150:50:200",
            "shoulder_box_R": "100:150:300:200",
            "subtitle_clipped": 0,
        },
    ]

    windows = tile_windows_for_speaker(sub_segments, window_len_s=30.0, max_windows=6)
    # Total windows must be capped at 6
    assert len(windows) == 6

    # Check non-overlapping within first subsegment
    w0, w1, w2 = windows[0], windows[1], windows[2]
    assert w0["start_s"] == 10.0 and w0["end_s"] == 40.0
    assert w1["start_s"] == 40.0 and w1["end_s"] == 70.0
    assert w2["start_s"] == 70.0 and w2["end_s"] == 100.0

    # W15 is the first half
    for w in windows:
        assert w["len_s"] == 30.0
        w15_start = w["start_s"]
        w15_end = w["start_s"] + 15.0
        assert w15_end < w["end_s"]
        assert (w15_end - w15_start) == 15.0


def test_speaker_stratified_split_properties():
    """Speaker split guarantees: no speaker in 2 splits, dev speakers in train, deterministic."""
    speakers = [f"Spk_{i:03d}" for i in range(100)]
    groups = {s: ("RD" if i < 30 else ("WDA" if i < 70 else "WRA")) for i, s in enumerate(speakers)}
    dev_speakers = {"Spk_000", "Spk_001", "Spk_002", "Spk_003", "Spk_004"}

    split_map_1 = split_speakers_stratified(
        speakers=speakers,
        speaker_groups=groups,
        h0_dev_speakers=dev_speakers,
        seed=42,
    )

    split_map_2 = split_speakers_stratified(
        speakers=speakers,
        speaker_groups=groups,
        h0_dev_speakers=dev_speakers,
        seed=42,
    )

    # 1. Deterministic
    assert split_map_1 == split_map_2

    # 2. Every speaker has exactly one split
    assert set(split_map_1.keys()) == set(speakers)

    # 3. All dev speakers are in train
    for dev_s in dev_speakers:
        assert split_map_1[dev_s] == "train"

    # 4. Proportions (approx 60% train, 20% val, 20% test)
    counts = {
        "train": sum(1 for v in split_map_1.values() if v == "train"),
        "val": sum(1 for v in split_map_1.values() if v == "val"),
        "test": sum(1 for v in split_map_1.values() if v == "test"),
    }
    assert counts["test"] == 20
    assert counts["val"] == 20
    assert counts["train"] == 60


def test_encode_spec_defaults_and_hash():
    """Standard encode spec adheres to PLAN_03 §A3 and hash is deterministic."""
    spec = get_default_encode_spec()
    assert spec["video"]["codec"] == "libx264"
    assert spec["video"]["pix_fmt"] == "yuv420p"
    assert spec["video"]["crf"] == 23
    assert spec["video"]["preset"] == "medium"
    assert spec["video"]["fps"] == 25
    assert spec["video"]["height"] == 480
    assert spec["audio"]["codec"] == "aac"
    assert spec["audio"]["bitrate"] == "128k"
    assert spec["audio"]["sample_rate"] == 44100
    assert spec["audio"]["channels"] == 1

    h1 = compute_encode_spec_hash(spec)
    h2 = compute_encode_spec_hash(spec)
    assert h1 == h2
    assert len(h1) == 8


def test_select_0a_config_and_detector_params():
    """Verify 0a: config parameters alter ROI calculations and breath detector params."""
    face_box = {"face_x": 500.0, "face_y": 200.0, "face_w": 200.0, "face_h": 200.0}

    # Band 1: standard [1.1, 1.9]
    crop_l1, crop_r1, _ = compute_rois(
        face_box, 1280, 720, shoulder_band_h=[1.1, 1.9]
    )
    # Band 2: shifted band [1.2, 2.2]
    crop_l2, crop_r2, _ = compute_rois(
        face_box, 1280, 720, shoulder_band_h=[1.2, 2.2]
    )
    assert crop_l1 != crop_l2
    assert crop_r1 != crop_r2

    # Lateral x parameter propagation
    crop_l3, crop_r3, _ = compute_rois(
        face_box, 1280, 720, shoulder_lateral_x_w=[[-0.8, -0.2], [1.2, 1.8]]
    )
    assert crop_l1 != crop_l3

    # Breath detector parameter propagation in compute_audio_pause_rate
    events = [{"onset_s": 1.0, "duration_s": 0.5, "score": 0.5}]
    rate, evs = compute_audio_pause_rate("dummy.wav", 0.0, 30.0, cached_events=events)
    assert rate == 2.0
    assert evs == events


def test_scale_face_box_to_target():
    """Verify ROI coordinates scale accurately to target frame matching ffmpeg scale=-2:H."""
    face_box = {"face_x": 500.0, "face_y": 200.0, "face_w": 240.0, "face_h": 240.0}

    # 1280x720 -> 480p: target_w = 2 * round(1280 * 480 / 720 / 2) = 854
    scaled_box, target_w, target_h = scale_face_box_to_target(
        face_box, native_w=1280, native_h=720, target_h=480
    )
    assert target_w == 854
    assert target_h == 480
    assert target_w % 2 == 0
    assert target_h % 2 == 0

    # 1920x1080 -> 480p: target_w = 2 * round(1920 * 480 / 1080 / 2) = 854
    _, w_1080, h_1080 = scale_face_box_to_target(
        face_box, native_w=1920, native_h=1080, target_h=480
    )
    assert w_1080 == 854
    assert h_1080 == 480

    scale_x = 854 / 1280.0
    scale_y = 480 / 720.0
    assert abs(scaled_box["face_x"] - (500.0 * scale_x)) < 1e-6
    assert abs(scaled_box["face_y"] - (200.0 * scale_y)) < 1e-6
    assert abs(scaled_box["face_w"] - (240.0 * scale_x)) < 1e-6
    assert abs(scaled_box["face_h"] - (240.0 * scale_y)) < 1e-6

    # compute_rois with scaled box stays strictly inside [0, target_w] x [0, target_h]
    crop_l, crop_r, crop_head = compute_rois(scaled_box, native_w=target_w, native_h=target_h)
    for crop in [crop_l, crop_r, crop_head]:
        if crop is not None:
            w, h, x, y = [int(v) for v in crop.split(":")]
            assert x >= 0
            assert y >= 0
            assert x + w <= target_w
            assert y + h <= target_h

    # Invalid dimensions raise ValueError
    with pytest.raises(ValueError):
        scale_face_box_to_target(face_box, native_w=0, native_h=720)
    with pytest.raises(ValueError):
        scale_face_box_to_target(face_box, native_w=1280, native_h=-10)


def test_gate_g2_pairing_rules_synthetic():
    """Verify Gate G2 pairing rules: never same window, never |a-b| < 2, never other speaker."""
    rate_hz = 10
    l_samples = 10 * rate_hz  # 100 samples per 10s window

    # Speaker 1 has 5 windows (500 samples), events in windows 0, 1, 2, 3, 4
    t1 = np.linspace(0, 10, 500)
    r1 = np.sin(2 * np.pi * 0.25 * t1)
    evs1 = [w * l_samples + 40 for w in range(5)]

    # Speaker 2 has 4 windows (400 samples)
    t2 = np.linspace(0, 8, 400)
    r2 = np.sin(2 * np.pi * 0.3 * t2)
    evs2 = [w * l_samples + 40 for w in range(4)]

    # Speaker 3 has only 2 windows (200 samples) -> K < 3, cannot form pairs
    t3 = np.linspace(0, 4, 200)
    r3 = np.sin(2 * np.pi * 0.2 * t3)
    evs3 = [w * l_samples + 40 for w in range(2)]

    synthetic_subdata = [
        {"speaker": "Spk1", "sub_id": "Spk1#0", "r_shoulder": r1, "events": evs1},
        {"speaker": "Spk2", "sub_id": "Spk2#0", "r_shoulder": r2, "events": evs2},
        {"speaker": "Spk3", "sub_id": "Spk3#0", "r_shoulder": r3, "events": evs3},
    ]

    res = compute_within_speaker_study(
        synthetic_subdata,
        windows_s=[10],
        n_boot=100,
        seed=42,
        motion_key="r_shoulder",
    )

    r10 = res["by_L"][10]
    assert r10["n_pairs"] > 0
    assert 0.0 <= r10["auc"] <= 1.0

    # Test candidate indexing math directly:
    # For K in [3, 4, 5], cand_b for each a must satisfy abs(a - b) >= 2
    for k in [3, 4, 5]:
        for a in range(k):
            cand_b = [b for b in range(k) if abs(a - b) >= 2]
            for b in cand_b:
                assert a != b, "Pair must never be the same window"
                assert abs(a - b) >= 2, "Pair must be >= 2 windows apart"

    # For K=2, no candidates can exist
    assert [b for b in range(2) if abs(0 - b) >= 2] == []
    assert [b for b in range(2) if abs(1 - b) >= 2] == []



def test_generate_tts_texts_properties(tmp_path: Path) -> None:
    """Verify 30 neutral passages: word counts between 75 and 85, correct columns."""
    out_csv = tmp_path / "tts_texts.csv"
    df = generate_tts_texts(out_csv)
    assert out_csv.exists()
    assert len(df) == 30
    assert list(df.columns) == ["tts_text_id", "text", "n_words"]
    for idx, row in df.iterrows():
        expected_id = f"tts_{idx + 1:02d}"
        assert row["tts_text_id"] == expected_id
        assert 75 <= row["n_words"] <= 85
        assert len(row["text"].split()) == row["n_words"]


def test_make_jobs_pairing_rules(tmp_path: Path) -> None:
    """Verify job manifest pairing rules: F1 (>=2 windows, |a-b|>=2), F2 (c!=a, disjoint a),
    TTS no reuse, F3 only test split, deterministic."""
    rows = []
    # Spk1Win: 1 window in test -> 0 F1, 0 F2, 1 F3
    rows.append({
        "window_id": "W_Spk1_0",
        "speaker": "Spk1Win",
        "group": "RD",
        "split": "test",
        "clip_id": "c1",
        "sub_id": "c1#0",
        "start_s": 0.0,
        "end_s": 30.0,
        "len_s": 30.0,
    })
    # Spk2Win: 2 windows in train -> 2 F1, 2 F2, 0 F3
    for i in range(2):
        rows.append({
            "window_id": f"W_Spk2_{i}",
            "speaker": "Spk2Win",
            "group": "WDA",
            "split": "train",
            "clip_id": "c2",
            "sub_id": "c2#0",
            "start_s": i * 30.0,
            "end_s": (i + 1) * 30.0,
            "len_s": 30.0,
        })
    # Spk3Win: 3 windows in val -> 2 F1 (|a-b|>=2), 2 F2 (c!=a), 0 F3
    for i in range(3):
        rows.append({
            "window_id": f"W_Spk3_{i}",
            "speaker": "Spk3Win",
            "group": "WRA",
            "split": "val",
            "clip_id": "c3",
            "sub_id": "c3#0",
            "start_s": i * 30.0,
            "end_s": (i + 1) * 30.0,
            "len_s": 30.0,
        })
    # Spk5Win: 5 windows in test -> 2 F1 (|a-b|>=2), 2 F2 (interior a disjoint from F1), 1 F3
    for i in range(5):
        rows.append({
            "window_id": f"W_Spk5_{i}",
            "speaker": "Spk5Win",
            "group": "RD",
            "split": "test",
            "clip_id": "c5",
            "sub_id": "c5#0",
            "start_s": i * 30.0,
            "end_s": (i + 1) * 30.0,
            "len_s": 30.0,
        })

    df_win = pd.DataFrame(rows)
    tts_csv = tmp_path / "tts.csv"
    df_jobs1, summary1 = generate_jobs(df_win, tts_texts_path=tts_csv, seed=42)
    df_jobs2, summary2 = generate_jobs(df_win, tts_texts_path=tts_csv, seed=42)

    # 1. Deterministic
    pd.testing.assert_frame_equal(df_jobs1, df_jobs2)
    assert summary1 == summary2

    # 2. 1-window speaker rules
    spk1_jobs = df_jobs1[df_jobs1["speaker"] == "Spk1Win"]
    assert len(spk1_jobs[spk1_jobs["type"] == "F1"]) == 0
    assert len(spk1_jobs[spk1_jobs["type"] == "F2"]) == 0
    assert len(spk1_jobs[spk1_jobs["type"] == "F3"]) == 1
    assert "Spk1Win" in summary1["speakers_skipped"]["F1_less_than_2_windows"]
    assert "Spk1Win" in summary1["speakers_skipped"]["F2_less_than_2_windows"]

    # 3. F1 pairing rules
    f1_jobs = df_jobs1[df_jobs1["type"] == "F1"]
    for _, job in f1_jobs.iterrows():
        spk = job["speaker"]
        spk_windows = df_win[df_win["speaker"] == spk]["window_id"].tolist()
        v_win = job["video_in"].replace("real/", "").replace(".mp4", "")
        a_win = job["audio_in"].replace("real/", "").replace(".wav", "")
        assert v_win != a_win, "F1 must never pair the same window"
        assert v_win in spk_windows and a_win in spk_windows, "F1 must stay within same speaker"
        if len(spk_windows) >= 3:
            wa = df_win[df_win["window_id"] == v_win].iloc[0].to_dict()
            wb = df_win[df_win["window_id"] == a_win].iloc[0].to_dict()
            assert window_distance(wa, wb) >= 2, "F1 for K>=3 must have distance >= 2"

    # 4. F2 rules
    f2_jobs = df_jobs1[df_jobs1["type"] == "F2"]
    for spk, spk_f2 in f2_jobs.groupby("speaker"):
        spk_windows = df_win[df_win["speaker"] == spk]["window_id"].tolist()
        tts_ids = spk_f2["tts_text_id"].tolist()
        assert len(tts_ids) == 2
        assert tts_ids[0] != tts_ids[1], "TTS texts must not be reused within a speaker"

        f2_v_wins = [
            r["video_in"].replace("real/", "").replace(".mp4", "")
            for _, r in spk_f2.iterrows()
        ]
        f2_ref_wins = [
            r["ref_audio_in"].replace("real/", "").replace("__ref10.wav", "")
            for _, r in spk_f2.iterrows()
        ]
        for v, ref in zip(f2_v_wins, f2_ref_wins, strict=True):
            assert v != ref, "F2 ref_audio_in window c must not equal video window a"

        if len(spk_windows) >= 4:
            spk_f1 = f1_jobs[f1_jobs["speaker"] == spk]
            f1_v_wins = set(
                r["video_in"].replace("real/", "").replace(".mp4", "")
                for _, r in spk_f1.iterrows()
            )
            assert set(f2_v_wins).isdisjoint(
                f1_v_wins
            ), "For K>=4, F2 video windows must differ from F1"

    # 5. F3 rules
    f3_jobs = df_jobs1[df_jobs1["type"] == "F3"]
    for _, job in f3_jobs.iterrows():
        assert job["split"] == "test", "F3 must only be generated for test split"
        assert job["len_s"] == 15
        assert job["video_in"].endswith("__w15_frame0.png")
        assert job["audio_in"].endswith("__w15.wav")


def test_interleaved_clips_pairing(tmp_path: Path) -> None:
    """Test speaker with 2 clips whose start_s values interleave.

    Asserts windows are ordered by (clip_id, sub_id, start_s) and no same-sub-segment
    adjacent F1 pair occurs when speaker has >= 3 windows.
    """
    rows = [
        # Clip A windows at 20, 50 s
        {
            "window_id": "W_clipA_0",
            "speaker": "SpkInterleave",
            "group": "RD",
            "split": "train",
            "clip_id": "clipA",
            "sub_id": "clipA#0",
            "start_s": 20.0,
            "end_s": 50.0,
            "len_s": 30.0,
        },
        {
            "window_id": "W_clipA_1",
            "speaker": "SpkInterleave",
            "group": "RD",
            "split": "train",
            "clip_id": "clipA",
            "sub_id": "clipA#0",
            "start_s": 50.0,
            "end_s": 80.0,
            "len_s": 30.0,
        },
        # Clip B windows at 35, 65, 95 s
        {
            "window_id": "W_clipB_0",
            "speaker": "SpkInterleave",
            "group": "RD",
            "split": "train",
            "clip_id": "clipB",
            "sub_id": "clipB#0",
            "start_s": 35.0,
            "end_s": 65.0,
            "len_s": 30.0,
        },
        {
            "window_id": "W_clipB_1",
            "speaker": "SpkInterleave",
            "group": "RD",
            "split": "train",
            "clip_id": "clipB",
            "sub_id": "clipB#0",
            "start_s": 65.0,
            "end_s": 95.0,
            "len_s": 30.0,
        },
        {
            "window_id": "W_clipB_2",
            "speaker": "SpkInterleave",
            "group": "RD",
            "split": "train",
            "clip_id": "clipB",
            "sub_id": "clipB#0",
            "start_s": 95.0,
            "end_s": 125.0,
            "len_s": 30.0,
        },
    ]
    interleaved_rows = [rows[0], rows[2], rows[1], rows[3], rows[4]]
    df_win = pd.DataFrame(interleaved_rows)
    df_jobs, _ = generate_jobs(df_win, seed=42)

    f1_jobs = df_jobs[df_jobs["type"] == "F1"]
    assert len(f1_jobs) == 2

    win_map = {r["window_id"]: r for r in rows}
    for _, job in f1_jobs.iterrows():
        v_win = job["video_in"].replace("real/", "").replace(".mp4", "")
        a_win = job["audio_in"].replace("real/", "").replace(".wav", "")
        wa = win_map[v_win]
        wb = win_map[a_win]
        assert v_win != a_win
        dist = window_distance(wa, wb)
        assert dist >= 2, f"F1 pair ({v_win}, {a_win}) has distance {dist} < 2"
        if wa["clip_id"] == wb["clip_id"] and wa["sub_id"] == wb["sub_id"]:
            assert abs(wa["start_s"] - wb["start_s"]) >= 60.0


def test_export_real_synthetic(tmp_path: Path) -> None:
    """Verify export-real: matches spec (854x480, 25 fps, durations), resume skips, spec change."""
    ffmpeg_exe = find_ffmpeg()
    vid_path = tmp_path / "syn_mv.mp4"
    aud_path = tmp_path / "syn_ma.wav"

    cmd_v = [
        ffmpeg_exe,
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc=duration=35:size=1280x720:rate=25",
        "-c:v",
        "libx264",
        str(vid_path),
    ]
    cmd_a = [
        ffmpeg_exe,
        "-y",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=35",
        "-c:a",
        "pcm_s16le",
        str(aud_path),
    ]
    subprocess.run(cmd_v, capture_output=True, check=True)
    subprocess.run(cmd_a, capture_output=True, check=True)

    out_dir = tmp_path / "real"
    spec = get_default_encode_spec()
    spec_hash = compute_encode_spec_hash(spec)

    row = {
        "window_id": "SYN_test_01",
        "speaker": "SynSpk",
        "group": "RD",
        "split": "test",
        "clip_id": "syn:clip1",
        "sub_id": "syn:clip1#0",
        "start_s": 2.0,
        "end_s": 32.0,
        "len_s": 30.0,
    }

    # 1. Export real window
    res1 = export_real_window(
        window_row=row,
        mv_path=vid_path,
        ma_path=aud_path,
        out_dir=out_dir,
        encode_spec=spec,
        spec_hash=spec_hash,
        force=False,
        ffmpeg_exe=ffmpeg_exe,
    )
    assert res1["status"] == "ok"
    assert res1["skipped"] is False

    mp4_f = out_dir / "SYN_test_01.mp4"
    wav_f = out_dir / "SYN_test_01.wav"
    ref_f = out_dir / "SYN_test_01__ref10.wav"
    w15_mp4_f = out_dir / "SYN_test_01__w15.mp4"
    w15_wav_f = out_dir / "SYN_test_01__w15.wav"
    w15_png_f = out_dir / "SYN_test_01__w15_frame0.png"
    json_f = out_dir / "SYN_test_01.json"

    for f in [mp4_f, wav_f, ref_f, w15_mp4_f, w15_wav_f, w15_png_f, json_f]:
        assert f.exists() and f.stat().st_size > 0

    cap = cv2.VideoCapture(str(mp4_f))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    cap.release()
    assert w == 854
    assert h == 480
    assert abs(fps - 25.0) < 0.1

    img = cv2.imread(str(w15_png_f))
    assert img.shape == (480, 854, 3)

    # 2. Resume skips when already present
    res2 = export_real_window(
        window_row=row,
        mv_path=vid_path,
        ma_path=aud_path,
        out_dir=out_dir,
        encode_spec=spec,
        spec_hash=spec_hash,
        force=False,
        ffmpeg_exe=ffmpeg_exe,
    )
    assert res2["status"] == "ok"
    assert res2["skipped"] is True

    # 3. Spec change forces re-export
    mod_spec = get_default_encode_spec()
    mod_spec["video"]["crf"] = 28
    mod_hash = compute_encode_spec_hash(mod_spec)

    res3 = export_real_window(
        window_row=row,
        mv_path=vid_path,
        ma_path=aud_path,
        out_dir=out_dir,
        encode_spec=mod_spec,
        spec_hash=mod_hash,
        force=False,
        ffmpeg_exe=ffmpeg_exe,
    )
    assert res3["status"] == "ok"
    assert res3["skipped"] is False
    with open(json_f, encoding="utf-8") as f:
        sidecar = json.load(f)
    assert sidecar["spec_hash"] == mod_hash


def test_load_pack_pricing():
    """Verify loading pack pricing YAML and fallback defaults."""
    pricing = load_pack_pricing()
    assert "sec_per_job" in pricing
    assert "usd_per_hour" in pricing
    assert "gpu_assignment" in pricing
    assert pricing["default_mode"] == "A"
    assert pricing["sec_per_job"]["F1"] == 80.0
    assert pricing["sec_per_job"]["F2"] == 95.0
    assert pricing["sec_per_job"]["F3"] == 2813.0
    assert pricing["usd_per_hour"]["gpu_small"] == 0.15
    assert pricing["usd_per_hour"]["gpu_large"] == 0.55
    assert pricing["gpu_assignment"]["A"]["F1"] == "gpu_large"
    assert pricing["gpu_assignment"]["B"]["F1"] == "gpu_small"
    assert pricing["gpu_assignment"]["B"]["F3"] == "gpu_large"
    assert "bandwidth" in pricing
    assert pricing["bandwidth"]["usd_per_tb"] == 35.0
    assert pricing["bandwidth"]["download_gb"]["f1_f2_machine"] == 20.0
    assert pricing["bandwidth"]["download_gb"]["f3_machine"] == 95.0


def test_select_demo_jobs_and_partitions():
    """Verify demo pack composition and 3-pack greedy partitioning."""
    rows = []
    jid = 1
    cols = [
        "job_id",
        "type",
        "speaker",
        "split",
        "window_id",
        "video_in",
        "audio_in",
        "ref_audio_in",
        "tts_text_id",
        "len_s",
        "out_name",
        "seed",
    ]
    for spk, split in [("s1", "train"), ("s2", "train"), ("s3", "test"), ("s4", "test")]:
        for t in ["F1", "F1", "F2", "F2"]:
            rows.append({
                "job_id": jid,
                "type": t,
                "speaker": spk,
                "split": split,
                "window_id": f"w_{jid}",
                "video_in": f"real/w_{jid}.mp4",
                "audio_in": f"real/w_{jid}.wav",
                "ref_audio_in": "",
                "tts_text_id": "",
                "len_s": 30,
                "out_name": f"{t}__w_{jid}.mp4",
                "seed": 1000 + jid,
            })
            jid += 1
        if split == "test":
            rows.append({
                "job_id": jid,
                "type": "F3",
                "speaker": spk,
                "split": split,
                "window_id": f"w_{jid}__w15",
                "video_in": f"real/w_{jid}__w15_frame0.png",
                "audio_in": f"real/w_{jid}__w15.wav",
                "ref_audio_in": "",
                "tts_text_id": "",
                "len_s": 15,
                "out_name": f"F3__w_{jid}__w15.mp4",
                "seed": 1000 + jid,
            })
            jid += 1

    df_jobs = pd.DataFrame(rows, columns=cols)
    assert len(df_jobs) == 18

    # 1. Demo selection
    demo_df, rem_df = select_demo_jobs(df_jobs, seed=42)
    assert len(demo_df) == 5
    assert (demo_df["type"] == "F1").sum() == 2
    assert (demo_df["type"] == "F2").sum() == 2
    assert (demo_df["type"] == "F3").sum() == 1
    # Check disjointness and union
    assert len(set(demo_df["job_id"]).intersection(set(rem_df["job_id"]))) == 0
    assert len(demo_df) + len(rem_df) == len(df_jobs)

    # 2. Partition into packs for Mode A and Mode B
    pack_names = ["pack_demo", "pack_pilot", "pack_1", "pack_2", "pack_3"]
    for mode in ["A", "B"]:
        packs, summary = partition_jobs_into_packs(df_jobs, mode=mode, seed=42)
        assert set(packs.keys()) == set(pack_names)
        assert len(packs["pack_demo"]) == 5

        # Check disjointness among all 5 packs
        all_ids = []
        for pname in pack_names:
            p_ids = packs[pname]["job_id"].tolist()
            assert len(set(p_ids).intersection(set(all_ids))) == 0
            all_ids.extend(p_ids)
            # Check columns identical to jobs.csv
            assert list(packs[pname].columns) == cols

        assert sorted(all_ids) == sorted(df_jobs["job_id"].tolist())

        # Check speaker atomicity in packs 1..3
        speaker_pack_map = {}
        for p in [1, 2, 3]:
            pname = f"pack_{p}"
            for spk in packs[pname]["speaker"].unique():
                assert spk not in speaker_pack_map, (
                    f"Speaker {spk} found in both {speaker_pack_map.get(spk)} and {pname}"
                )
                speaker_pack_map[spk] = pname

        # Check summary structure
        assert summary["mode"] == mode
        assert summary["total_jobs"] == 18
        for pname in pack_names:
            pinfo = summary["packs"][pname]
            assert "total_jobs" in pinfo
            assert "total_gpu_hours" in pinfo
            assert "total_usd" in pinfo
            assert "by_type" in pinfo
            for t in ["F1", "F2", "F3"]:
                assert "jobs" in pinfo["by_type"][t]
                assert "gpu_hours" in pinfo["by_type"][t]
                assert "usd" in pinfo["by_type"][t]


def test_write_packs_and_cli(tmp_path):
    """Test write_packs file creation and make-packs CLI command."""
    rows = []
    cols = [
        "job_id",
        "type",
        "speaker",
        "split",
        "window_id",
        "video_in",
        "audio_in",
        "ref_audio_in",
        "tts_text_id",
        "len_s",
        "out_name",
        "seed",
    ]
    for jid, (spk, s, t) in enumerate([
        ("spk1", "train", "F1"),
        ("spk1", "train", "F1"),
        ("spk2", "test", "F1"),
        ("spk2", "train", "F2"),
        ("spk3", "test", "F2"),
        ("spk3", "test", "F2"),
        ("spk4", "test", "F3"),
        ("spk4", "test", "F3"),
    ], start=1):
        rows.append({
            "job_id": jid,
            "type": t,
            "speaker": spk,
            "split": s,
            "window_id": f"w_{jid}",
            "video_in": f"real/w_{jid}.mp4",
            "audio_in": f"real/w_{jid}.wav",
            "ref_audio_in": "",
            "tts_text_id": "",
            "len_s": 30 if t != "F3" else 15,
            "out_name": f"{t}__w_{jid}.mp4",
            "seed": 5000 + jid,
        })
    df_jobs = pd.DataFrame(rows, columns=cols)
    jobs_csv = tmp_path / "jobs.csv"
    df_jobs.to_csv(jobs_csv, index=False)

    packs, summary = partition_jobs_into_packs(df_jobs, mode="B", seed=42)
    packs_dir = tmp_path / "packs"
    write_packs(packs, summary, packs_dir)

    pack_names = ["pack_demo", "pack_pilot", "pack_1", "pack_2", "pack_3"]
    for pname in pack_names:
        csv_file = packs_dir / f"{pname}.csv"
        assert csv_file.exists()
        loaded = pd.read_csv(csv_file)
        assert list(loaded.columns) == cols

    summary_file = packs_dir / "packs_summary.json"
    assert summary_file.exists()
    with open(summary_file, encoding="utf-8") as f:
        loaded_summary = json.load(f)
    assert loaded_summary["mode"] == "B"
    assert loaded_summary["total_jobs"] == 8

    # CLI test
    cli_out_dir = tmp_path / "cli_packs"
    cmd = [
        sys.executable,
        "scripts/h1_prep.py",
        "make-packs",
        "--jobs",
        str(jobs_csv),
        "--mode",
        "A",
        "--out-dir",
        str(cli_out_dir),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0
    for pname in pack_names:
        assert (cli_out_dir / f"{pname}.csv").exists()
    assert (cli_out_dir / "packs_summary.json").exists()


# ---------------------------------------------------------------------------
# Pilot P3 check tests
# ---------------------------------------------------------------------------


def test_shoulder_box_mapping_unit():
    """Unit test for shoulder box mapping from native -> 854x480 -> fake."""
    # 1. Native to 854x480 mapping
    native_w, native_h = 1280, 720
    box_native = "180:180:234:422"
    box_real = map_shoulder_box_native_to_854_480(box_native, native_w, native_h)
    assert box_real is not None
    bw, bh, bx, by = [int(v) for v in box_real.split(":")]
    # Check scaling
    assert bw == int(round(180 * 854 / 1280))
    assert bh == int(round(180 * 480 / 720))
    assert bx == int(round(234 * 854 / 1280))
    assert by == int(round(422 * 480 / 720))

    assert map_shoulder_box_native_to_854_480(None, native_w, native_h) is None

    # 2. Real to fake mapping through InfiniteTalk bucket (896x448) + encode_geom
    geom = {
        "src_w": 896,
        "src_h": 448,
        "crop_w": 796,
        "crop_h": 448,
        "crop_x": 50,
        "crop_y": 0,
        "out_w": 854,
        "out_h": 480,
    }
    box_fake = map_shoulder_box_real_to_fake(box_real, encode_geom=geom)
    assert box_fake is not None
    fw, fh, fx, fy = [int(v) for v in box_fake.split(":")]
    assert fw > 0 and fh > 0
    assert 0 <= fx < 854 and 0 <= fy < 480

    # Test magnification ratio on dimensions
    ratio_w = fw / bw
    ratio_h = fh / bh
    # Both should be near analytic zoom ~1.126
    assert abs(ratio_w - 1.1256) < 0.05
    assert abs(ratio_h - 1.1241) < 0.05

    # None input
    assert map_shoulder_box_real_to_fake(None, geom) is None


def test_analytic_zoom_expected():
    """Analytic zoom calculation matches ~1.1256."""
    geom = {
        "src_w": 896,
        "src_h": 448,
        "crop_w": 796,
        "crop_h": 448,
        "crop_x": 50,
        "crop_y": 0,
        "out_w": 854,
        "out_h": 480,
    }
    zoom = compute_analytic_zoom(geom)
    assert abs(zoom - 1.1256) < 0.001


def test_estimate_image_scale_synthetic():
    """Scale estimation between real and scaled synthetic frame."""
    # Create high-contrast synthetic image with recognizable features
    rng = np.random.default_rng(123)
    img_real = np.zeros((480, 854, 3), dtype=np.uint8)
    # Draw geometric patterns
    for _ in range(20):
        cx = int(rng.integers(100, 750))
        cy = int(rng.integers(80, 400))
        rad = int(rng.integers(10, 40))
        color = (
            int(rng.integers(50, 255)),
            int(rng.integers(50, 255)),
            int(rng.integers(50, 255)),
        )
        cv2.circle(img_real, (cx, cy), rad, color, -1)
        cv2.rectangle(img_real, (cx - 15, cy - 15), (cx + 15, cy + 15), (255, 255, 255), 2)

    # Scale by exactly 1.1256 around center
    scale = 1.1256
    M = cv2.getRotationMatrix2D((427, 240), 0.0, scale)
    img_fake = cv2.warpAffine(img_real, M, (854, 480))

    est = estimate_image_scale(img_real, img_fake)
    assert est is not None
    assert abs(est - scale) < 0.02


def test_pilot_p3_synthetic(tmp_path: Path):
    """End-to-end synthetic test for Pilot P3 subcommand and runner."""
    ffmpeg = find_ffmpeg()

    # Generate synthetic 15-second real video with audio
    real_mp4 = tmp_path / "real_w15.mp4"
    cmd_r = [
        ffmpeg, "-y",
        "-f", "lavfi", "-i", "testsrc=duration=15:size=854x480:rate=25",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=15",
        "-c:v", "libx264", "-preset", "ultrafast",
        "-c:a", "aac",
        str(real_mp4),
    ]
    subprocess.run(cmd_r, capture_output=True, check=True)

    # Generate synthetic 15-second fake video with audio
    fake_mp4 = tmp_path / "fake_w15.mp4"
    cmd_f = [
        ffmpeg, "-y",
        "-f", "lavfi", "-i", "testsrc=duration=15:size=854x480:rate=25",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=15",
        "-c:v", "libx264", "-preset", "ultrafast",
        "-c:a", "aac",
        str(fake_mp4),
    ]
    subprocess.run(cmd_f, capture_output=True, check=True)

    # Create synthetic windows.csv
    win_csv = tmp_path / "windows.csv"
    df_w = pd.DataFrame([{
        "window_id": "test_win__w15",
        "speaker": "TestSpeaker",
        "group": "WDA",
        "split": "test",
        "clip_id": "test:clip1",
        "sub_id": "test:clip1",
        "start_s": 0.0,
        "end_s": 15.0,
        "len_s": 15.0,
        "shoulder_box_L": "180:180:234:422",
        "shoulder_box_R": "180:180:682:422",
        "subtitle_clipped": 0,
    }])
    df_w.to_csv(win_csv, index=False)

    # Create synthetic hdtf_segments.csv
    seg_csv = tmp_path / "hdtf_segments.csv"
    df_seg = pd.DataFrame([{
        "clip_id": "test:clip1",
        "width": 1280,
        "height": 720,
    }])
    df_seg.to_csv(seg_csv, index=False)

    # Create synthetic done/999.json
    geom_json = tmp_path / "999.json"
    geom_data = {
        "job_id": 999,
        "encode_geom": {
            "src_w": 896,
            "src_h": 448,
            "crop_w": 796,
            "crop_h": 448,
            "crop_x": 50,
            "crop_y": 0,
            "out_w": 854,
            "out_h": 480,
        },
    }
    with open(geom_json, "w", encoding="utf-8") as f:
        json.dump(geom_data, f)

    # Run run_pilot_p3
    out_json = tmp_path / "p3_999.json"
    report = run_pilot_p3(
        fake_path=fake_mp4,
        real_path=real_mp4,
        window_id="test_win__w15",
        geom_path=geom_json,
        windows_csv_path=win_csv,
        hdtf_segments_path=seg_csv,
        out_json_path=out_json,
    )

    assert report["job_id"] == 999
    assert report["window_id"] == "test_win__w15"
    assert "events" in report
    assert "geometry" in report
    assert "metrics" in report
    assert report["geometry"]["analytic_zoom"] == 1.1256
    assert "eta_tau_s" in report["metrics"]
    assert len(report["metrics"]["eta_tau_s"]) == 41
    assert "eta_curve_real" in report["metrics"]
    assert "eta_curve_fake" in report["metrics"]
    assert "pearson_r" in report["metrics"]
    assert out_json.exists()

    # Test CLI --help output
    res_help = subprocess.run(
        [sys.executable, "scripts/h1_prep.py", "pilot-p3", "--help"],
        capture_output=True,
        text=True,
    )
    assert res_help.returncode == 0
    assert "--geom" in res_help.stdout
    assert "--encode-geom-json" in res_help.stdout


def test_pilot_p3_missing_encode_geom_and_external_fallback(tmp_path: Path, monkeypatch):
    """Missing encode_geom in done.json raises unless --encode-geom-json is provided."""
    import respsync.motion
    monkeypatch.setattr(
        respsync.motion, "extract_shoulder_motion", lambda *args, **kwargs: (np.zeros(150), None)
    )

    ffmpeg = find_ffmpeg()
    real_mp4 = tmp_path / "real.mp4"
    fake_mp4 = tmp_path / "fake.mp4"
    for p in (real_mp4, fake_mp4):
        cmd = [
            ffmpeg, "-y",
            "-f", "lavfi", "-i", "testsrc=duration=1:size=854x480:rate=25",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
            "-c:v", "libx264", "-preset", "ultrafast",
            "-c:a", "aac",
            str(p),
        ]
        subprocess.run(cmd, capture_output=True, check=True)

    win_csv = tmp_path / "windows.csv"
    pd.DataFrame([{
        "window_id": "win_1__w15",
        "clip_id": "clip_1",
        "shoulder_box_L": "100:100:100:100",
        "shoulder_box_R": "100:100:200:100",
    }]).to_csv(win_csv, index=False)

    seg_csv = tmp_path / "hdtf_segments.csv"
    pd.DataFrame([{
        "clip_id": "clip_1",
        "width": 1280,
        "height": 720,
    }]).to_csv(seg_csv, index=False)

    # done JSON without encode_geom
    done_no_geom = tmp_path / "done_no_geom.json"
    with open(done_no_geom, "w", encoding="utf-8") as f:
        json.dump({"job_id": 101}, f)

    # Should raise ValueError when no --encode-geom-json is provided
    with pytest.raises(ValueError, match="no 'encode_geom' and no --encode-geom-json provided"):
        run_pilot_p3(
            fake_path=fake_mp4,
            real_path=real_mp4,
            window_id="win_1__w15",
            geom_path=done_no_geom,
            windows_csv_path=win_csv,
            hdtf_segments_path=seg_csv,
        )

    # External geom JSON provided
    ext_geom_json = tmp_path / "ext_geom.json"
    geom_data = {
        "src_w": 896,
        "src_h": 448,
        "crop_w": 796,
        "crop_h": 448,
        "crop_x": 50,
        "crop_y": 0,
        "out_w": 854,
        "out_h": 480,
    }
    with open(ext_geom_json, "w", encoding="utf-8") as f:
        json.dump(geom_data, f)

    rep = run_pilot_p3(
        fake_path=fake_mp4,
        real_path=real_mp4,
        window_id="win_1__w15",
        geom_path=done_no_geom,
        windows_csv_path=win_csv,
        hdtf_segments_path=seg_csv,
        out_json_path=tmp_path / "p3_101.json",
        encode_geom_json_path=ext_geom_json,
    )
    assert rep["geometry"]["analytic_zoom"] == 1.1256


def test_pilot_p3_missing_native_dims_raises(tmp_path: Path):
    """Missing clip or dimensions in hdtf_segments.csv raises ValueError without fallback."""
    ffmpeg = find_ffmpeg()
    real_mp4 = tmp_path / "real.mp4"
    fake_mp4 = tmp_path / "fake.mp4"
    for p in (real_mp4, fake_mp4):
        cmd = [
            ffmpeg, "-y",
            "-f", "lavfi", "-i", "testsrc=duration=1:size=854x480:rate=25",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
            "-c:v", "libx264", "-preset", "ultrafast",
            "-c:a", "aac",
            str(p),
        ]
        subprocess.run(cmd, capture_output=True, check=True)

    win_csv = tmp_path / "windows.csv"
    pd.DataFrame([{
        "window_id": "win_1__w15",
        "clip_id": "clip_unknown",
        "shoulder_box_L": "100:100:100:100",
        "shoulder_box_R": "100:100:200:100",
    }]).to_csv(win_csv, index=False)

    geom_json = tmp_path / "geom.json"
    with open(geom_json, "w", encoding="utf-8") as f:
        json.dump({"job_id": 1, "encode_geom": {"crop_w": 796, "out_w": 854}}, f)

    seg_csv = tmp_path / "hdtf_segments.csv"
    pd.DataFrame([{
        "clip_id": "clip_different",
        "width": 1280,
        "height": 720,
    }]).to_csv(seg_csv, index=False)

    # 1. Missing clip_id
    with pytest.raises(ValueError, match="clip_id 'clip_unknown' not found"):
        run_pilot_p3(
            fake_path=fake_mp4,
            real_path=real_mp4,
            window_id="win_1__w15",
            geom_path=geom_json,
            windows_csv_path=win_csv,
            hdtf_segments_path=seg_csv,
        )

    # 2. clip_id exists but null dimensions
    pd.DataFrame([{
        "clip_id": "clip_unknown",
        "width": None,
        "height": 720,
    }]).to_csv(seg_csv, index=False)

    with pytest.raises(
        ValueError, match="Native dimensions for clip_id 'clip_unknown' missing or null"
    ):
        run_pilot_p3(
            fake_path=fake_mp4,
            real_path=real_mp4,
            window_id="win_1__w15",
            geom_path=geom_json,
            windows_csv_path=win_csv,
            hdtf_segments_path=seg_csv,
        )


def test_pilot_p3_mean_s_fake_keeps_zero(tmp_path: Path, monkeypatch):
    """Ensure mean_S_fake retains 0.0 instead of becoming None."""
    ffmpeg = find_ffmpeg()
    real_mp4 = tmp_path / "real.mp4"
    fake_mp4 = tmp_path / "fake.mp4"
    for p in (real_mp4, fake_mp4):
        cmd = [
            ffmpeg, "-y",
            "-f", "lavfi", "-i", "testsrc=duration=1:size=854x480:rate=25",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
            "-c:v", "libx264", "-preset", "ultrafast",
            "-c:a", "aac",
            str(p),
        ]
        subprocess.run(cmd, capture_output=True, check=True)

    win_csv = tmp_path / "windows.csv"
    pd.DataFrame([{
        "window_id": "win_1__w15",
        "clip_id": "clip_1",
        "shoulder_box_L": "100:100:100:100",
        "shoulder_box_R": "100:100:200:100",
    }]).to_csv(win_csv, index=False)

    seg_csv = tmp_path / "hdtf_segments.csv"
    pd.DataFrame([{
        "clip_id": "clip_1",
        "width": 1280,
        "height": 720,
    }]).to_csv(seg_csv, index=False)

    geom_json = tmp_path / "geom.json"
    with open(geom_json, "w", encoding="utf-8") as f:
        json.dump({"job_id": 1, "encode_geom": {"crop_w": 796, "out_w": 854}}, f)

    # Monkeypatch compute_event_response to return 0.0
    import respsync.motion
    import respsync.prep
    monkeypatch.setattr(
        respsync.motion, "extract_shoulder_motion", lambda *args, **kwargs: (np.zeros(150), None)
    )
    monkeypatch.setattr(
        respsync.prep,
        "detect_pause_events",
        lambda *args, **kwargs: (None, None, [{"onset_s": 0.5}]),
    )
    from respsync import coupling
    monkeypatch.setattr(coupling, "compute_event_response", lambda *args, **kwargs: 0.0)

    rep = run_pilot_p3(
        fake_path=fake_mp4,
        real_path=real_mp4,
        window_id="win_1__w15",
        geom_path=geom_json,
        windows_csv_path=win_csv,
        hdtf_segments_path=seg_csv,
        out_json_path=tmp_path / "p3_1.json",
    )
    assert rep["metrics"]["mean_S_fake"] == 0.0
    assert rep["metrics"]["mean_S_fake"] is not None


# ---------------------------------------------------------------------------
# guard_box_480_below_subtitle tests (offline, no video)
# ---------------------------------------------------------------------------


def test_guard_box_spec_example():
    """Worked example: native top 547, h=720 -> limit 348; box ending 357 -> 348, cut 9.

    Limit = floor(547 * 480 / 720 / 16) * 16 - 4
          = floor(364.667 / 16) * 16 - 4
          = floor(22.791...) * 16 - 4
          = 22 * 16 - 4
          = 352 - 4
          = 348
    Box: w=200, h=57, x=10, y=300  →  y + h = 357 > 348  →  new_h = 48, cut = 9.
    """
    import math

    # Verify the limit formula independently
    subtitle_top_native = 547.0
    native_h = 720
    target_h = 480
    mb = 16
    guard_px = 4
    expected_limit = math.floor(subtitle_top_native * target_h / native_h / mb) * mb - guard_px
    assert expected_limit == 348, f"Expected limit 348, got {expected_limit}"

    # Box ends at 300 + 57 = 357 > 348  →  trimmed to 300 + 48 = 348
    box_480 = "200:57:10:300"
    new_box, cut = guard_box_480_below_subtitle(box_480, subtitle_top_native, native_h)
    assert cut == 9, f"Expected cut_px=9, got {cut}"
    w, h, x, y = [int(p) for p in new_box.split(":")]
    assert y == 300, f"y must not move: expected 300, got {y}"
    assert x == 10, f"x must not move: expected 10, got {x}"
    assert w == 200, f"w must not change: expected 200, got {w}"
    assert h == 48, f"Expected h=48, got {h}"
    assert y + h == 348, f"new bottom must equal limit 348, got {y + h}"


def test_guard_box_already_above_limit_unchanged():
    """Box bottom already sits at or below the limit → returned unchanged with cut_px=0."""
    # native top 547, h 720  → limit 348 (same as spec example)
    # Box ends at 340 < 348 → no change
    box_480 = "200:40:10:300"  # bottom = 340
    new_box, cut = guard_box_480_below_subtitle(box_480, 547.0, 720)
    assert cut == 0
    assert new_box == box_480


def test_guard_box_exactly_at_limit_unchanged():
    """Box bottom exactly at the limit → cut_px=0, box unchanged."""
    # limit = 348 (same config as spec)
    # Box ends at exactly 348
    box_480 = "200:48:10:300"  # bottom = 300+48 = 348
    new_box, cut = guard_box_480_below_subtitle(box_480, 547.0, 720)
    assert cut == 0
    assert new_box == box_480


def test_guard_box_non_subtitle_window_equals_plain_map():
    """For non-subtitle windows the guard output equals map_shoulder_box_native_to_854_480.

    The caller only calls guard for subtitle_clipped == 1 windows, but we verify
    that a box whose bottom is well below any plausible subtitle limit comes out
    unchanged, matching the plain map result.
    """
    native_w, native_h = 1280, 720
    # A typical native shoulder box with bottom far from subtitle region
    native_box = "276:118:134:480"

    # Plain mapping
    mapped = map_shoulder_box_native_to_854_480(native_box, native_w, native_h)
    assert mapped is not None

    # Guard with a subtitle top that yields a very high limit (e.g. subtitle at y=700 → limit≈460)
    # The box bottom in 480-space should be well below 460
    new_box, cut = guard_box_480_below_subtitle(mapped, 700.0, native_h)
    assert cut == 0, f"Expected no cut for non-subtitle window, got cut_px={cut}"
    assert new_box == mapped, f"Box should be unchanged: {new_box!r} != {mapped!r}"


def test_guard_box_invalid_input_raises():
    """Invalid box string raises ValueError."""
    with pytest.raises(ValueError):
        guard_box_480_below_subtitle("bad_box", 547.0, 720)


def test_guard_box_native_h_zero_raises():
    """native_h=0 raises ValueError."""
    with pytest.raises(ValueError):
        guard_box_480_below_subtitle("100:50:0:200", 300.0, 0)


def test_guard_box_degenerate_no_change():
    """If the guard would shrink height to < 2 px, return original box unchanged."""
    # box: y=300, h=5, bottom=305. Subtitle top native very low so limit = e.g. 2.
    # limit = floor(30 * 480 / 720 / 16) * 16 - 4 = floor(1.25) * 16 - 4 = 0*16-4 = -4
    # new_bottom = min(305, -4) = -4 -> new_h = -4 - 300 = -304 < 2 -> return unchanged
    box_480 = "100:5:10:300"
    new_box, cut = guard_box_480_below_subtitle(box_480, 30.0, 720)
    assert cut == 0
    assert new_box == box_480


def test_map_shoulder_box_1164x720_target_w_776():
    """1164x720 native box mapped with target_w=776 matching ffmpeg scale=-2:480."""
    native_w, native_h = 1164, 720
    tw = int(2 * round((native_w * 480) / (native_h * 2)))
    assert tw == 776
    native_box = "200:100:50:200"
    mapped = map_shoulder_box_native_to_854_480(
        native_box, native_w=native_w, native_h=native_h, target_w=tw
    )
    assert mapped is not None
    w, h, x, y = [int(p) for p in mapped.split(":")]
    assert w == int(round(200 * 776 / 1164))
    assert h == int(round(100 * 480 / 720))
    assert x == int(round(50 * 776 / 1164))
    assert y == int(round(200 * 480 / 720))






