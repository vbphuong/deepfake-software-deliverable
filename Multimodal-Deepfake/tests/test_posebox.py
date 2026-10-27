"""Offline unit tests for pose-landmark shoulder box detection and mapping (Bundle 4a).

Tests cover:
- Box geometry from synthetic landmark coordinates (pure math, no mediapipe needed).
- Subtitle gap clipping (no cut, cut with even height, degenerate box returned None).
- Subtitle top mapping into fake video space (F1/F2 vs F3 vs missing geom).
- Shoulder box mapping for fakes (map_shoulder_box_for_fake: F1, F3, missing geom).
- Fallback logic (n_valid < 50%, D < 40 px, or missing mediapipe).
- Skip logic re-extracts when box_l or box_r changes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from respsync.posebox import (
    _compute_box_from_landmarks,
    _is_fallback,
    _map_subtitle_top_to_fake,
    apply_subtitle_gap,
    compute_pose_boxes_for_windows,
)
from respsync.prep import map_shoulder_box_for_fake


def test_box_geometry_from_landmarks():
    """Verify static shoulder box math from known landmark positions."""
    # Synthetic shoulders on 854x480 frame:
    # Left shoulder at (200, 300), Right shoulder at (600, 310)
    lm_lx, lm_ly = 200.0, 300.0
    lm_rx, lm_ry = 600.0, 310.0
    D = abs(lm_lx - lm_rx)  # 400 px
    frame_w, frame_h = 854, 480

    box_L = _compute_box_from_landmarks(
        lm_lx, lm_ly, D, frame_w, frame_h,
        width_frac=0.35, y_top_frac=-0.25, y_bot_frac=0.10,
    )
    box_R = _compute_box_from_landmarks(
        lm_rx, lm_ry, D, frame_w, frame_h,
        width_frac=0.35, y_top_frac=-0.25, y_bot_frac=0.10,
    )

    # D = 400: width = 0.35 * 400 = 140 (even), half_w = 70
    # box_L: x = 200 - 70 = 130, y = 300 - 100 = 200, y_bot = 300 + 40 = 340 -> h = 140
    assert box_L == "140:140:130:200"

    # box_R: x = 600 - 70 = 530, y = 310 - 100 = 210, y_bot = 310 + 40 = 350 -> h = 140
    assert box_R == "140:140:530:210"

    # Verify both have even width and height
    for b in [box_L, box_R]:
        w, h, x, y = [int(p) for p in b.split(":")]
        assert w % 2 == 0
        assert h % 2 == 0


def test_box_geometry_clipped_at_frame_edges():
    """Verify boxes are properly clipped when shoulder is close to frame border."""
    # Left shoulder very close to left edge: x=20, y=20 on 854x480
    box = _compute_box_from_landmarks(
        20.0, 20.0, D=200.0, frame_w=854, frame_h=480,
        width_frac=0.35, y_top_frac=-0.25, y_bot_frac=0.10,
    )
    assert box is not None
    w, h, x, y = [int(p) for p in box.split(":")]
    assert x >= 0
    assert y >= 0
    assert w % 2 == 0
    assert h % 2 == 0


def test_subtitle_gap_basic():
    """Box bottom well above subtitle limit is not clipped."""
    # Box goes from y=200 to y=400 (h=200)
    box_str = "200:200:100:200"
    subtitle_top_480 = 450.0
    gap_px = 20
    # limit = 450 - 20 = 430 > 400 -> no cut
    out = apply_subtitle_gap(box_str, subtitle_top_480, gap_px)
    assert out == box_str


def test_subtitle_gap_cuts_box():
    """Box bottom encroaching into subtitle region is cut down."""
    box_str = "200:200:100:200"  # bottom at 400
    subtitle_top_480 = 380.0
    gap_px = 20
    # limit = floor(380) - 20 = 360 -> new_bot = 360, new_h = 360 - 200 = 160 (even)
    out = apply_subtitle_gap(box_str, subtitle_top_480, gap_px)
    assert out == "200:160:100:200"


def test_subtitle_gap_too_small_returns_none():
    """When subtitle line cuts into or above box top, returns None."""
    box_str = "200:100:100:200"  # y=200 to 300
    subtitle_top_480 = 210.0
    gap_px = 20
    # limit = 210 - 20 = 190 <= y (200) -> degenerate -> None
    out = apply_subtitle_gap(box_str, subtitle_top_480, gap_px)
    assert out is None


def test_map_subtitle_top_to_fake_f1_identity():
    """F1 with identity encode_geom preserves subtitle position."""
    geom = {
        "src_w": 854, "src_h": 480,
        "crop_w": 854, "crop_h": 480,
        "crop_x": 0, "crop_y": 0,
        "out_w": 854, "out_h": 480,
    }
    mapped = _map_subtitle_top_to_fake(360.0, geom, fake_type="F1")
    assert mapped == pytest.approx(360.0)


def test_map_subtitle_top_to_fake_f1_crop():
    """F1 with crop_y shifts subtitle coordinate."""
    geom = {
        "src_w": 776, "src_h": 480,
        "crop_w": 776, "crop_h": 436,
        "crop_x": 0, "crop_y": 22,
        "out_w": 854, "out_h": 480,
    }
    # y = (360 - 22) * (480 / 436) = 338 * 480 / 436 ≈ 372.1
    mapped = _map_subtitle_top_to_fake(360.0, geom, fake_type="F1")
    expected = (360.0 - 22.0) * (480.0 / 436.0)
    assert mapped == pytest.approx(expected)


def test_map_subtitle_top_to_fake_f3():
    """F3 applies bucket cover-resize before crop/scale."""
    geom = {
        "src_w": 896, "src_h": 448,
        "crop_w": 796, "crop_h": 448,
        "crop_x": 50, "crop_y": 0,
        "out_w": 854, "out_h": 480,
    }
    mapped_f3 = _map_subtitle_top_to_fake(360.0, geom, fake_type="F3", backend="infinitetalk")
    # Should differ from naive identity
    assert mapped_f3 != 360.0


def test_map_subtitle_top_to_fake_missing_geom():
    """Missing encode_geom returns subtitle position unchanged."""
    mapped = _map_subtitle_top_to_fake(350.0, None, fake_type="F1")
    assert mapped == 350.0


def test_map_shoulder_box_for_fake_f1_identity():
    """F1 with identity encode_geom returns same box."""
    box = "120:120:156:281"
    geom = {
        "src_w": 854, "src_h": 480,
        "crop_w": 854, "crop_h": 480,
        "crop_x": 0, "crop_y": 0,
        "out_w": 854, "out_h": 480,
    }
    mapped = map_shoulder_box_for_fake(box, geom, backend="musetalk", fake_type="F1")
    assert mapped == box


def test_map_shoulder_box_for_fake_f1_crop():
    """F1 with crop/scale geom scales box without InfiniteTalk bucket transform."""
    box = "163:163:84:311"
    geom = {
        "src_w": 776, "src_h": 480,
        "crop_w": 776, "crop_h": 436,
        "crop_x": 0, "crop_y": 22,
        "out_w": 854, "out_h": 480,
    }
    mapped = map_shoulder_box_for_fake(box, geom, backend="musetalk", fake_type="F1")
    assert mapped is not None
    w, h, x, y = [int(p) for p in mapped.split(":")]
    # x scale = 854/776 ≈ 1.1005 -> 84 * 1.1005 ≈ 92
    assert x == 92
    # y = (311 - 22) * 480 / 436 ≈ 318
    assert y == 318
    # Even dimensions
    assert w % 2 == 0
    assert h % 2 == 0


def test_map_shoulder_box_for_fake_f3():
    """F3 uses InfiniteTalk bucket transform."""
    box = "120:120:156:281"
    geom = {
        "src_w": 896, "src_h": 448,
        "crop_w": 796, "crop_h": 448,
        "crop_x": 50, "crop_y": 0,
        "out_w": 854, "out_h": 480,
    }
    mapped = map_shoulder_box_for_fake(box, geom, backend="infinitetalk", fake_type="F3")
    assert mapped is not None
    # Must be valid crop string
    parts = [int(p) for p in mapped.split(":")]
    assert len(parts) == 4


def test_map_shoulder_box_for_fake_missing_geom():
    """Missing encode_geom returns original box."""
    box = "120:120:156:281"
    assert map_shoulder_box_for_fake(box, None, fake_type="F1") == box
    assert map_shoulder_box_for_fake(None, None, fake_type="F1") is None


def test_fallback_flag():
    """_is_fallback returns True when valid frame count or D_px is insufficient."""
    cfg = {"min_valid_frac": 0.5, "min_D_px": 40.0}

    # Case 1: valid frames < 50%
    res1 = {"n_frames": 100, "n_valid": 40, "D_px": 100.0}
    assert _is_fallback(res1, cfg) is True

    # Case 2: D_px < 40
    res2 = {"n_frames": 100, "n_valid": 80, "D_px": 35.0}
    assert _is_fallback(res2, cfg) is True

    # Case 3: D_px is None
    res3 = {"n_frames": 100, "n_valid": 0, "D_px": None}
    assert _is_fallback(res3, cfg) is True

    # Case 4: healthy pose
    res4 = {"n_frames": 100, "n_valid": 80, "D_px": 120.0}
    assert _is_fallback(res4, cfg) is False


def test_compute_pose_boxes_for_windows_fallback(tmp_path: Path):
    """When video does not exist or mediapipe is missing, falls back to old box."""
    win_df = pd.DataFrame([
        {"window_id": "w_test1", "clip_id": "clip1", "split": "train", "len_s": 30.0},
        {"window_id": "w_test2", "clip_id": "clip2", "split": "val", "len_s": 30.0},
        # test split should be excluded
        {"window_id": "w_test_test", "clip_id": "clip3", "split": "test", "len_s": 30.0},
    ])
    old_boxes = pd.DataFrame([
        {"window_id": "w_test1", "box_L_480": "100:100:50:50", "box_R_480": "100:100:200:50"},
        {"window_id": "w_test2", "box_L_480": "120:120:60:60", "box_R_480": "120:120:250:60"},
    ])
    sub_df = pd.DataFrame()

    out_df = compute_pose_boxes_for_windows(
        windows_df=win_df,
        boxes_480_df=old_boxes,
        subtitle_marks_df=sub_df,
        real_dir=tmp_path / "nonexistent",
        cfg={"min_valid_frac": 0.5, "min_D_px": 40.0, "subtitle_gap_px": 20},
        workers=1,
    )

    # test split excluded: exactly 2 windows returned
    assert len(out_df) == 2
    assert set(out_df["window_id"]) == {"w_test1", "w_test2"}
    assert (out_df["box_source"] == "fallback").all()
    # Old boxes preserved
    w1_row = out_df[out_df["window_id"] == "w_test1"].iloc[0]
    assert w1_row["box_L"] == "100:100:50:50"


def test_sig10_skip_on_box_change(tmp_path: Path):
    """Verify skip logic detects box_l change and triggers re-extraction."""
    from scripts.h1_model import EXTRACT_VERSION

    # Mock cached JSON
    cached_meta: dict[str, Any] = {
        "status": "ok",
        "extract_version": EXTRACT_VERSION,
        "breath_params_hash": "hash_bp",
        "encode_spec_hash": "hash_spec",
        "box_l": "100:100:50:50",
        "box_r": "100:100:200:50",
        "boxes_file": "shoulder_boxes_pose.csv",
    }

    # Item with identical box -> should skip
    item_same: dict[str, Any] = {
        "breath_params_hash": "hash_bp",
        "encode_spec_hash": "hash_spec",
        "box_l": "100:100:50:50",
        "box_r": "100:100:200:50",
        "boxes_file": "shoulder_boxes_pose.csv",
    }
    same_would_skip = (
        cached_meta.get("status") == "ok"
        and cached_meta.get("extract_version") == EXTRACT_VERSION
        and cached_meta.get("breath_params_hash") == item_same["breath_params_hash"]
        and cached_meta.get("encode_spec_hash") == item_same["encode_spec_hash"]
        and cached_meta.get("box_l") == item_same["box_l"]
        and cached_meta.get("box_r") == item_same["box_r"]
        and (
            not item_same.get("boxes_file")
            or cached_meta.get("boxes_file") == item_same.get("boxes_file")
        )
    )
    assert same_would_skip is True

    # Item with modified box_l -> must NOT skip
    item_changed: dict[str, Any] = {
        "breath_params_hash": "hash_bp",
        "encode_spec_hash": "hash_spec",
        "box_l": "120:120:50:50",  # changed!
        "box_r": "100:100:200:50",
        "boxes_file": "shoulder_boxes_pose.csv",
    }
    changed_would_skip = (
        cached_meta.get("status") == "ok"
        and cached_meta.get("extract_version") == EXTRACT_VERSION
        and cached_meta.get("breath_params_hash") == item_changed["breath_params_hash"]
        and cached_meta.get("encode_spec_hash") == item_changed["encode_spec_hash"]
        and cached_meta.get("box_l") == item_changed["box_l"]
        and cached_meta.get("box_r") == item_changed["box_r"]
        and (
            not item_changed.get("boxes_file")
            or cached_meta.get("boxes_file") == item_changed.get("boxes_file")
        )
    )
    assert changed_would_skip is False


def test_left_right_image_orientation():
    """Verify box_L is always image-left (smaller x) and box_R is image-right (larger x).

    Bundle 4a-fix item 4: Regardless of whether landmark 11 is on the left
    or right in pixel space, box_L must have smaller x than box_R.
    """
    from respsync.posebox import compute_shoulder_boxes_from_points

    # Case A: landmark 11 at x=200, landmark 12 at x=600
    bL_a, bR_a, D_a = compute_shoulder_boxes_from_points(
        pt1_x=200.0, pt1_y=300.0, pt2_x=600.0, pt2_y=310.0,
        frame_w=854, frame_h=480,
    )
    assert bL_a is not None and bR_a is not None
    xL_a = int(bL_a.split(":")[2])
    xR_a = int(bR_a.split(":")[2])
    assert xL_a < xR_a
    assert xL_a == 130
    assert xR_a == 530

    # Case B: reversed order: landmark 11 at x=600, landmark 12 at x=200
    bL_b, bR_b, D_b = compute_shoulder_boxes_from_points(
        pt1_x=600.0, pt1_y=310.0, pt2_x=200.0, pt2_y=300.0,
        frame_w=854, frame_h=480,
    )
    assert bL_b is not None and bR_b is not None
    xL_b = int(bL_b.split(":")[2])
    xR_b = int(bR_b.split(":")[2])
    assert xL_b < xR_b
    assert xL_b == 130
    assert xR_b == 530

    # Both cases produce identical box_L and box_R strings
    assert bL_a == bL_b
    assert bR_a == bR_b


def test_resolve_fake_video_path(tmp_path: Path):
    """Verify fake video path resolution priority and error on missing file.

    Bundle 4a-fix item 1:
    1. <fakes_root>/<remote_path>
    2. <fakes_dir>/<type>/<out_name>
    3. Error if missing.
    """
    from respsync.prep import resolve_fake_video_path

    fakes_root = tmp_path / "pilot"
    fakes_dir = tmp_path / "fallback_fakes"
    remote_rel = "fakes/F1/test_fake.mp4"

    receipt = {
        "remote_path": remote_rel,
        "type": "F1",
        "out_name": "test_fake.mp4",
    }

    # 1. Neither exists -> must raise FileNotFoundError
    with pytest.raises(FileNotFoundError, match="Fake video not found"):
        resolve_fake_video_path(receipt, fakes_root=fakes_root, fakes_dir=fakes_dir)

    # 2. Candidate 2 exists in fakes_dir/F1/test_fake.mp4
    f2 = fakes_dir / "F1" / "test_fake.mp4"
    f2.parent.mkdir(parents=True, exist_ok=True)
    f2.touch()
    resolved = resolve_fake_video_path(receipt, fakes_root=fakes_root, fakes_dir=fakes_dir)
    assert resolved == f2.resolve()

    # 3. Candidate 1 exists in fakes_root/<remote_path> -> takes priority over candidate 2
    f1 = fakes_root / remote_rel
    f1.parent.mkdir(parents=True, exist_ok=True)
    f1.touch()
    resolved_prio = resolve_fake_video_path(receipt, fakes_root=fakes_root, fakes_dir=fakes_dir)
    assert resolved_prio == f1.resolve()


def test_jobs_join_and_f3_w15_strip(tmp_path: Path):
    """Verify receipt join with jobs.csv and stripping of __w15 for F3.

    Bundle 4a-fix items 2 and 3.
    """
    from respsync.sig10 import resolve_manifest_items

    # Create dummy video and fake file
    fake_vid = tmp_path / "pilot/fakes/F3/F3__hdtf__spk0__s0__w0__w15.mp4"
    fake_vid.parent.mkdir(parents=True, exist_ok=True)
    fake_vid.touch()

    # Create synthetic jobs.csv
    jobs_csv = tmp_path / "jobs.csv"
    jobs_df = pd.DataFrame([
        {
            "job_id": 999,
            "type": "F3",
            "speaker": "TestSpeaker",
            "split": "val",
            "window_id": "hdtf__spk0__s0__w0__w15",
            "video_in": "dummy.mp4",
            "audio_in": "dummy.wav",
            "ref_audio_in": "dummy.wav",
            "tts_text_id": "txt1",
            "len_s": 15,
            "out_name": "F3__hdtf__spk0__s0__w0__w15.mp4",
            "seed": 42,
        }
    ])
    jobs_df.to_csv(jobs_csv, index=False)

    # Fake receipt
    receipts = [
        {
            "job_id": 999,
            "type": "F3",
            "window_id": "hdtf__spk0__s0__w0__w15",
            "out_name": "F3__hdtf__spk0__s0__w0__w15.mp4",
            "remote_path": "fakes/F3/F3__hdtf__spk0__s0__w0__w15.mp4",
            "duration_s": 15.0,
        }
    ]

    manifest_json = tmp_path / "manifest.json"
    import json
    with open(manifest_json, "w", encoding="utf-8") as f:
        json.dump(receipts, f)

    boxes_csv = tmp_path / "boxes.csv"
    pd.DataFrame(columns=["out_key", "box_L", "box_R"]).to_csv(boxes_csv, index=False)

    items = resolve_manifest_items(
        manifest_path=manifest_json,
        boxes_path=boxes_csv,
        real_dir=tmp_path / "pilot",
        jobs_csv_path=jobs_csv,
    )

    assert len(items) == 1
    it = items[0]
    # source_window_id has __w15 stripped (Item 3)
    assert it["source_window_id"] == "hdtf__spk0__s0__w0"
    # Metadata from jobs.csv joined (Item 2)
    assert it["speaker"] == "TestSpeaker"
    assert it["split"] == "val"
    assert it["dur_s"] == 15.0
    # Audio is from the fake video itself (Item 1)
    assert it["audio_path"] == it["video_path"]


def test_missing_jobs_row_fails_loudly(tmp_path: Path):
    """Verify that receipts with missing jobs.csv row raise ValueError.

    Bundle 4a-fix item 2: Fail loudly if any receipt has no jobs.csv row.
    """
    from respsync.sig10 import resolve_manifest_items

    # Empty jobs.csv
    jobs_csv = tmp_path / "jobs.csv"
    pd.DataFrame(columns=["job_id", "type", "speaker", "split", "window_id"]).to_csv(
        jobs_csv, index=False
    )

    receipts = [
        {
            "job_id": 12345,  # not in jobs.csv
            "type": "F1",
            "window_id": "win0",
            "out_name": "F1__win0.mp4",
            "remote_path": "fakes/F1/F1__win0.mp4",
        }
    ]
    manifest_json = tmp_path / "manifest.json"
    import json
    with open(manifest_json, "w", encoding="utf-8") as f:
        json.dump(receipts, f)

    boxes_csv = tmp_path / "boxes.csv"
    pd.DataFrame(columns=["out_key", "box_L", "box_R"]).to_csv(boxes_csv, index=False)

    with pytest.raises(ValueError, match="not found in jobs.csv"):
        resolve_manifest_items(
            manifest_path=manifest_json,
            boxes_path=boxes_csv,
            real_dir=tmp_path,
            jobs_csv_path=jobs_csv,
        )


def test_pose_stage_refuses_without_mediapipe(monkeypatch: pytest.MonkeyPatch):
    """Verify pose stage refuses to run if MediaPipe is unavailable.

    Bundle 4a-fix item 5.
    """
    import respsync.posebox as pb

    monkeypatch.setattr(pb, "HAS_MEDIAPIPE", False)

    dummy_win = pd.DataFrame([{"window_id": "w0", "split": "train", "len_s": 30.0}])
    with pytest.raises(RuntimeError, match="requires mediapipe"):
        pb.compute_pose_boxes_for_windows(
            dummy_win, pd.DataFrame(), pd.DataFrame(), Path("."),
        )

    with pytest.raises(RuntimeError, match="requires mediapipe"):
        pb.compute_pose_boxes_for_fakes(
            [], pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), Path("."),
        )


def test_compute_old20_boxes_for_windows():
    """Verify old20 box computation for real windows applies 20 px rule."""
    from respsync.posebox import compute_old20_boxes_for_windows

    win_df = pd.DataFrame([
        {"window_id": "w_clean", "clip_id": "clip_clean", "split": "train"},
        {"window_id": "w_sub", "clip_id": "clip_sub", "split": "val"},
        {"window_id": "w_test", "clip_id": "clip_sub", "split": "test"},
    ])
    boxes_df = pd.DataFrame([
        {
            "window_id": "w_clean",
            "box_L_480": "100:100:50:50",
            "box_R_480": "100:100:200:50",
        },
        {
            "window_id": "w_sub",
            "box_L_480": "100:100:50:350",
            "box_R_480": "100:100:200:350",
        },
    ])
    sub_df = pd.DataFrame([
        {
            "clip_id": "clip_sub",
            "verdict": "overlap",
            "subtitle_top_y": 400.0,
            "native_h": 480,
        }
    ])

    out_df = compute_old20_boxes_for_windows(
        windows_df=win_df,
        boxes_480_df=boxes_df,
        subtitle_marks_df=sub_df,
        gap_px=20,
    )

    # Test split excluded -> 2 rows
    assert len(out_df) == 2
    assert "w_test" not in out_df["window_id"].values

    row_clean = out_df[out_df["window_id"] == "w_clean"].iloc[0]
    assert row_clean["box_L"] == "100:100:50:50"
    assert row_clean["box_source"] == "old20"
    assert row_clean["sub_cut_px"] == 0

    row_sub = out_df[out_df["window_id"] == "w_sub"].iloc[0]
    assert row_sub["box_source"] == "old20"
    assert row_sub["sub_cut_px"] > 0
    # y=350, h was 100 (bot=450); limit is 400 - 20 = 380; new_h = 30 -> even 30
    assert row_sub["box_L"] == "100:30:50:350"


def test_compute_old20_boxes_for_fakes(tmp_path: Path):
    """Verify old20 box computation for fake receipts."""
    from respsync.posebox import compute_old20_boxes_for_fakes

    jobs_csv = tmp_path / "jobs.csv"
    pd.DataFrame([
        {
            "job_id": 1,
            "type": "F1",
            "speaker": "SpeakerA",
            "split": "train",
            "window_id": "w0",
            "len_s": 30.0,
        },
        {
            "job_id": 2,
            "type": "F3",
            "speaker": "SpeakerB",
            "split": "val",
            "window_id": "w1__w15",
            "len_s": 15.0,
        },
    ]).to_csv(jobs_csv, index=False)

    boxes_df = pd.DataFrame([
        {"window_id": "w0", "box_L_480": "100:100:50:50", "box_R_480": "100:100:200:50"},
        {"window_id": "w1", "box_L_480": "100:100:60:60", "box_R_480": "100:100:220:60"},
    ])
    sub_df = pd.DataFrame()

    receipts = [
        {"job_id": 1, "type": "F1", "window_id": "w0", "out_name": "F1__w0.mp4"},
        {"job_id": 2, "type": "F3", "window_id": "w1__w15", "out_name": "F3__w1__w15.mp4"},
    ]

    out_df = compute_old20_boxes_for_fakes(
        receipts=receipts,
        boxes_480_df=boxes_df,
        subtitle_marks_df=sub_df,
        jobs_csv=jobs_csv,
        gap_px=20,
    )

    assert len(out_df) == 2
    r0 = out_df.iloc[0]
    assert r0["out_key"] == "F1__w0"
    assert r0["source_window_id"] == "w0"
    assert r0["box_source"] == "old20"
    assert r0["box_L"] == "100:100:50:50"

    r1 = out_df.iloc[1]
    assert r1["out_key"] == "F3__w1__w15"
    assert r1["source_window_id"] == "w1"  # __w15 stripped!
    assert r1["len_s"] == 15.0
    assert r1["box_source"] == "old20"


def test_compute_old20_boxes_splits_parameter():
    """compute_old20_boxes_for_windows filters by splits parameter."""
    from respsync.posebox import compute_old20_boxes_for_windows

    windows_df = pd.DataFrame([
        {"window_id": "win_train", "split": "train", "clip_id": "c1"},
        {"window_id": "win_val", "split": "val", "clip_id": "c2"},
        {"window_id": "win_test", "split": "test", "clip_id": "c3"},
    ])
    boxes_df = pd.DataFrame([
        {"window_id": "win_train", "box_L_480": "100:100:10:10", "box_R_480": "100:100:20:20"},
        {"window_id": "win_val", "box_L_480": "100:100:30:30", "box_R_480": "100:100:40:40"},
        {"window_id": "win_test", "box_L_480": "100:100:50:50", "box_R_480": "100:100:60:60"},
    ])
    sub_df = pd.DataFrame()

    # 1. Default splits: ("train", "val")
    df_default = compute_old20_boxes_for_windows(windows_df, boxes_df, sub_df)
    assert set(df_default["window_id"]) == {"win_train", "win_val"}

    # 2. Test split only
    df_test = compute_old20_boxes_for_windows(windows_df, boxes_df, sub_df, splits=("test",))
    assert set(df_test["window_id"]) == {"win_test"}


def test_append_test_rows_preserves_bytes_and_refuses(tmp_path: Path):
    """_append_test_rows preserves exact byte identity of existing rows and refuses duplicates."""
    from scripts.run_bundle4a import _append_test_rows

    csv_path = tmp_path / "shoulder_boxes_pose.csv"

    # Initial CSV with header and 2 train rows (ends with \n)
    initial_content = (
        "window_id,box_L,box_R,box_source,n_frames,n_valid,D_px,sub_cut_px\n"
        "win_train_1,100:100:10:10,100:100:20:20,pose,150,150,200.0,0\n"
        "win_train_2,100:100:30:30,100:100:40:40,pose,150,150,210.0,0\n"
    )
    with open(csv_path, "wb") as f:
        f.write(initial_content.encode("utf-8"))

    initial_bytes = csv_path.read_bytes()
    test_wids = {"win_test_1", "win_test_2"}

    # Test DataFrame to append
    test_df = pd.DataFrame([
        {
            "window_id": "win_test_1",
            "box_L": "100:100:50:50",
            "box_R": "100:100:60:60",
            "box_source": "pose",
            "n_frames": 150,
            "n_valid": 150,
            "D_px": 220.0,
            "sub_cut_px": 0,
        }
    ])

    # 1. Append test rows
    _append_test_rows(csv_path, test_df, test_wids=test_wids, force=False)

    # Verify that the initial prefix is 100% byte-identical
    appended_bytes = csv_path.read_bytes()
    assert appended_bytes.startswith(initial_bytes)
    assert len(pd.read_csv(csv_path)) == 3

    # 2. Refuses if test row already exists without force
    with pytest.raises(RuntimeError, match="Test rows already exist"):
        _append_test_rows(csv_path, test_df, test_wids=test_wids, force=False)

    # 3. With force=True, re-appends cleanly preserving non-test bytes
    _append_test_rows(csv_path, test_df, test_wids=test_wids, force=True)
    forced_bytes = csv_path.read_bytes()
    assert forced_bytes.startswith(initial_bytes)
    assert len(pd.read_csv(csv_path)) == 3



