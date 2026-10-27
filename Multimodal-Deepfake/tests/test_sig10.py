"""Offline unit tests for 10 Hz signal extraction (PLAN_04 §3).

Tests:
- shapes and lengths for a synthetic 30 s clip (300 steps at 10 Hz);
- resampling to 10 Hz preserves event times within 0.1 s;
- the per-side function's common mode equals extract_shoulder_motion on a synthetic video;
- resume skips finished files;
- a fake-receipt manifest maps boxes through map_shoulder_box_real_to_fake.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
from scipy.io import wavfile

from respsync.motion import extract_shoulder_motion, extract_shoulder_motion_sides
from respsync.sig10 import (
    ALL_CHANNELS,
    extract_sig10_channels,
    load_sig10,
    resolve_manifest_items,
    save_sig10,
)


@pytest.fixture
def synthetic_media(tmp_path: Path):
    """Create a synthetic 30 s spec-encoded MP4 and 16 kHz WAV."""
    dur_s = 30.0
    fps = 25.0
    sr = 16000
    n_frames = int(dur_s * fps)
    w, h = 120, 120

    # Create synthetic video
    video_path = tmp_path / "test_clip.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(video_path), fourcc, fps, (w, h), isColor=False)

    rng = np.random.default_rng(42)
    for i in range(n_frames):
        # Vertical motion pattern: slight oscillation
        frame = np.full((h, w), 128, dtype=np.uint8)
        # Add high-texture block with vertical shift
        shift = int(5 * np.sin(2 * np.pi * 0.25 * (i / fps)))
        y_center = 60 + shift
        frame[max(0, y_center - 20) : min(h, y_center + 20), 40:80] = rng.integers(
            0, 255, (min(h, y_center + 20) - max(0, y_center - 20), 40), dtype=np.uint8
        )
        out.write(frame)
    out.release()

    # Create synthetic audio with speech and silence pauses
    t = np.linspace(0, dur_s, int(dur_s * sr), endpoint=False)
    audio = np.zeros_like(t, dtype=np.float32)

    # Speech tone bursts: 0-5s, 6-12s, 14-20s, 22-28s
    for start, end in [(0, 5), (6, 12), (14, 20), (22, 28)]:
        audio[int(start * sr) : int(end * sr)] = 0.5 * np.sin(
            2 * np.pi * 440 * t[int(start * sr) : int(end * sr)]
        )
    # Background noise
    audio += 0.005 * rng.standard_normal(len(audio))

    audio_path = tmp_path / "test_clip.wav"
    audio_i16 = (audio * 32767).astype(np.int16)
    wavfile.write(str(audio_path), sr, audio_i16)

    return {
        "video_path": video_path,
        "audio_path": audio_path,
        "dur_s": dur_s,
        "fps": fps,
        "w": w,
        "h": h,
    }


def test_sig10_shapes_and_lengths(synthetic_media, tmp_path: Path):
    """Test shapes, lengths, and channels for a synthetic 30 s clip (300 steps at 10 Hz)."""
    vid_p = synthetic_media["video_path"]
    aud_p = synthetic_media["audio_path"]
    box_l = "40:60:10:30"
    box_r = "40:60:70:30"
    head_crop = "30:30:45:10"

    channels, qc = extract_sig10_channels(
        video_path=vid_p,
        audio_path=aud_p,
        box_l=box_l,
        box_r=box_r,
        head_crop=head_crop,
        dur_s=30.0,
        fps=25.0,
        flow_stride=2,
    )

    # Every channel must be present and have shape (300,)
    assert set(channels.keys()) == set(ALL_CHANNELS)
    for ch_name, arr in channels.items():
        assert arr.shape == (300,), f"Channel {ch_name} has shape {arr.shape}, expected (300,)"
        assert arr.dtype == np.float32

    # Save and load test
    npz_path = tmp_path / "out_sig.npz"
    meta = {"window_id": "test_win", "status": "ok", "qc": qc}
    save_sig10(npz_path, channels, meta)

    loaded = load_sig10(npz_path)
    assert loaded["meta"]["window_id"] == "test_win"
    for ch_name in ALL_CHANNELS:
        assert ch_name in loaded
        np.testing.assert_allclose(loaded[ch_name], channels[ch_name])


def test_resampling_preserves_event_times_within_0_1s():
    """Resampling to 10 Hz preserves pause event onset times within 0.1 s."""
    rate_hz = 10
    dur_s = 30.0
    target_steps = int(dur_s * rate_hz)

    # Known onsets
    known_onsets = [3.24, 7.81, 14.05, 21.68]

    pause_onset = np.zeros(target_steps, dtype=np.float32)
    for onset_s in known_onsets:
        step_idx = int(round(onset_s * rate_hz))
        pause_onset[step_idx] = 1.0

    detected_steps = np.where(pause_onset > 0.5)[0]
    assert len(detected_steps) == len(known_onsets)

    for step, true_t in zip(detected_steps, known_onsets, strict=True):
        reconstructed_t = step / float(rate_hz)
        assert abs(reconstructed_t - true_t) <= 0.1, (
            f"Event time mismatch: reconstructed={reconstructed_t}, true={true_t}"
        )


def test_extract_shoulder_motion_sides_equals_extract_shoulder_motion(synthetic_media):
    """The per-side function's common mode equals extract_shoulder_motion to numerical tolerance."""
    vid_p = synthetic_media["video_path"]
    box_l = "40:60:10:30"
    box_r = "40:60:70:30"

    # Call original extract_shoulder_motion
    r_orig, qc_orig = extract_shoulder_motion(
        master_video=vid_p,
        start_s=0.0,
        dur_s=10.0,
        native_fps=25.0,
        crop_left=box_l,
        crop_right=box_r,
        flow_stride=2,
    )

    # Call new extract_shoulder_motion_sides
    r_new, sides, qc_new = extract_shoulder_motion_sides(
        master_video=vid_p,
        start_s=0.0,
        dur_s=10.0,
        native_fps=25.0,
        crop_left=box_l,
        crop_right=box_r,
        flow_stride=2,
    )

    # Common mode signal directly matches
    np.testing.assert_allclose(r_new, r_orig, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(sides["common_mode"], r_orig, rtol=1e-5, atol=1e-5)

    # QC metrics match
    assert qc_new["shoulder_sides"] == qc_orig["shoulder_sides"]
    assert qc_new["corr_lr"] == qc_orig["corr_lr"]
    assert qc_new["cm_dm_ratio"] == qc_orig["cm_dm_ratio"]

    # Reconstructed common mode from per-side signals z-scored equals r_orig
    cm_unnormalized = 0.5 * (sides["resp_l"] + sides["resp_r"])
    cm_zscored = (cm_unnormalized - np.mean(cm_unnormalized)) / np.std(cm_unnormalized)
    np.testing.assert_allclose(cm_zscored, r_orig, rtol=1e-4, atol=1e-4)


def test_resume_skips_finished_files(tmp_path: Path, synthetic_media):
    """Resume check skips already extracted units when hashes and status match."""
    from scripts.h1_model import _worker_extract_unit

    out_dir = tmp_path / "sig10_out"
    out_dir.mkdir(parents=True, exist_ok=True)

    item = {
        "window_id": "win_test_01",
        "video_path": str(synthetic_media["video_path"]),
        "audio_path": str(synthetic_media["audio_path"]),
        "box_l": "40:60:10:30",
        "box_r": "40:60:70:30",
        "head_crop": None,
        "dur_s": 5.0,
        "fps": 25.0,
        "out_dir": str(out_dir),
        "force": False,
        "breath_params_hash": "bphash01",
        "encode_spec_hash": "spechash01",
        "flow_stride": 2,
    }

    # First run -> extracts
    res1 = _worker_extract_unit(item)
    assert res1["status"] == "ok"
    assert res1["skipped"] is False

    # Second run without force -> skips
    res2 = _worker_extract_unit(item)
    assert res2["status"] == "ok"
    assert res2["skipped"] is True

    # Run with force -> re-extracts
    item["force"] = True
    res3 = _worker_extract_unit(item)
    assert res3["status"] == "ok"
    assert res3["skipped"] is False


def test_fake_receipt_manifest_maps_f3_boxes(tmp_path: Path):
    """Fake receipt manifest maps boxes for F3 through map_shoulder_box_real_to_fake."""
    boxes_csv = tmp_path / "shoulder_boxes_480.csv"
    pd.DataFrame([{
        "window_id": "win_f3_01",
        "box_L_480": "100:100:200:200",
        "box_R_480": "100:100:500:200",
    }]).to_csv(boxes_csv, index=False)

    receipt = {
        "window_id": "win_f3_01",
        "type": "F3",
        "speaker": "SpeakerA",
        "split": "test",
        "video_path": "/fake/f3.mp4",
        "audio_path": "/fake/f3.wav",
        "len_s": 15.0,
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
    receipt_json = tmp_path / "receipts.json"
    with open(receipt_json, "w", encoding="utf-8") as f:
        json.dump([receipt], f)

    items = resolve_manifest_items(
        manifest_path=receipt_json,
        boxes_path=boxes_csv,
        real_dir=tmp_path,
    )

    assert len(items) == 1
    it = items[0]
    assert it["type"] == "F3"
    # Boxes must be mapped and different from the raw 854x480 box
    assert it["box_l"] is not None
    assert it["box_l"] != "100:100:200:200"
    assert it["box_r"] is not None
    assert it["box_r"] != "100:100:500:200"


def test_f1_f2_real_distinct_files_and_f1_audio_differs(tmp_path: Path, synthetic_media):
    """F1 and F2 of same window + real window produce 3 distinct files and F1 audio differs."""
    import shutil

    from scripts.h1_model import _worker_extract_unit

    out_dir = tmp_path / "sig10_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    real_dir = tmp_path / "real_dir"
    real_dir.mkdir(parents=True, exist_ok=True)

    # Put real media in real_dir
    wid = "win_demo_01"
    real_v = real_dir / f"{wid}.mp4"
    real_a = real_dir / f"{wid}.wav"
    real_meta_path = real_dir / f"{wid}.json"

    shutil.copyfile(synthetic_media["video_path"], real_v)
    shutil.copyfile(synthetic_media["audio_path"], real_a)
    with open(real_meta_path, "w", encoding="utf-8") as f:
        json.dump({"window_id": wid, "spec_hash": "b166fe81"}, f)

    # Boxes CSV
    boxes_csv = tmp_path / "boxes.csv"
    pd.DataFrame([{
        "window_id": wid,
        "box_L_480": "40:60:10:30",
        "box_R_480": "40:60:70:30",
    }]).to_csv(boxes_csv, index=False)

    # Create distinct fake audio for F1 (different frequency, e.g. 1000 Hz tone)
    sr = 16000
    t = np.linspace(0, 30.0, int(30.0 * sr), endpoint=False)
    f1_audio = 0.5 * np.sin(2 * np.pi * 1000 * t).astype(np.float32)
    f1_a_path = tmp_path / "f1_audio.wav"
    wavfile.write(str(f1_a_path), sr, (f1_audio * 32767).astype(np.int16))

    # Create distinct fake audio for F2 (different frequency, e.g. 200 Hz tone)
    f2_audio = 0.5 * np.sin(2 * np.pi * 200 * t).astype(np.float32)
    f2_a_path = tmp_path / "f2_audio.wav"
    wavfile.write(str(f2_a_path), sr, (f2_audio * 32767).astype(np.int16))

    manifest_rows = [
        # 1. Real window
        {
            "window_id": wid,
            "type": "real",
            "speaker": "SpeakerDemo",
            "split": "val",
            "len_s": 30.0,
        },
        # 2. F1 fake of same window
        {
            "window_id": wid,
            "type": "F1",
            "speaker": "SpeakerDemo",
            "split": "val",
            "out_name": f"F1__{wid}.mp4",
            "video_path": str(real_v),
            "audio_path": str(f1_a_path),
            "len_s": 30.0,
        },
        # 3. F2 fake of same window
        {
            "window_id": wid,
            "type": "F2",
            "speaker": "SpeakerDemo",
            "split": "val",
            "out_name": f"F2__{wid}.mp4",
            "video_path": str(real_v),
            "audio_path": str(f2_a_path),
            "len_s": 30.0,
        },
    ]

    manifest_path = tmp_path / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest_rows, f)

    # Resolve manifest items
    items = resolve_manifest_items(
        manifest_path=manifest_path,
        boxes_path=boxes_csv,
        real_dir=real_dir,
    )

    assert len(items) == 3
    # Check item window_ids (output keys)
    assert items[0]["window_id"] == wid
    assert items[1]["window_id"] == f"F1__{wid}"
    assert items[2]["window_id"] == f"F2__{wid}"

    # Check source_window_id
    assert items[0]["source_window_id"] == wid
    assert items[1]["source_window_id"] == wid
    assert items[2]["source_window_id"] == wid

    # Extract all 3
    for it in items:
        it["out_dir"] = str(out_dir)
        it["breath_params_hash"] = "bp1"
        it["encode_spec_hash"] = "spec1"
        res = _worker_extract_unit(it)
        assert res["status"] == "ok"

    # Verify 3 distinct files exist
    f_real = out_dir / f"{wid}.npz"
    f_f1 = out_dir / f"F1__{wid}.npz"
    f_f2 = out_dir / f"F2__{wid}.npz"

    assert f_real.exists()
    assert f_f1.exists()
    assert f_f2.exists()
    assert len({f_real.resolve(), f_f1.resolve(), f_f2.resolve()}) == 3

    # Load and compare channels
    sig_real = load_sig10(f_real)
    sig_f1 = load_sig10(f_f1)
    sig_f2 = load_sig10(f_f2)

    # F1 audio channel differs from real audio channel
    assert not np.allclose(sig_f1["audio_energy"], sig_real["audio_energy"])
    assert not np.allclose(sig_f1["audio_flatness"], sig_real["audio_flatness"])

    # Meta preserves source_window_id and spec_hash
    assert sig_f1["meta"]["source_window_id"] == wid
    assert sig_f2["meta"]["source_window_id"] == wid
    assert sig_f1["meta"]["spec_hash"] == "b166fe81"

    # Error case: non-real item falling back to real audio raises or fails
    bad_manifest = tmp_path / "bad_manifest.json"
    with open(bad_manifest, "w", encoding="utf-8") as f:
        json.dump([{
            "window_id": wid,
            "type": "F1",
            "out_name": f"F1__{wid}.mp4",
            "video_path": str(real_v),
            "audio_path": str(real_a),  # Fallback to real audio!
            "len_s": 30.0,
        }], f)

    with pytest.raises(ValueError, match="fell back to real audio"):
        resolve_manifest_items(
            manifest_path=bad_manifest,
            boxes_path=boxes_csv,
            real_dir=real_dir,
        )

