"""Offline tests for the HDTF data pipeline (PLAN_02a).

All tests use synthetic data built in tmp_path — no network access, no YouTube.
Tests that require a working ffmpeg binary are skipped when none is found.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# Helpers: locate ffmpeg (skip ffmpeg-dependent tests gracefully)
# ---------------------------------------------------------------------------


def _find_ffmpeg_or_skip() -> str:
    """Return the ffmpeg path or skip the current test."""
    try:
        from respsync.media import find_ffmpeg
        return find_ffmpeg()
    except RuntimeError:
        pytest.skip("No working ffmpeg found — skipping ffmpeg-dependent test.")


# ---------------------------------------------------------------------------
# Annotation file builders
# ---------------------------------------------------------------------------


def _write_annotation_files(tmp_path: Path) -> Path:
    """Write a minimal HDTF-style annotation directory."""
    ann = tmp_path / "HDTF_dataset"
    ann.mkdir()

    # ------------------------------------------------------------------
    # RD group: BOM, .mp4 suffix, multi-segment, short segment, bad range.
    # ------------------------------------------------------------------
    # URL file: with UTF-8 BOM
    (ann / "RD_video_url.txt").write_bytes(
        b"\xef\xbb\xbf"  # UTF-8 BOM
        b"KathyCastor1 https://youtube.com/watch?v=AAA\n"
        b"Radio10 https://youtube.com/watch?v=BBB\n"
        b"Radio34 https://youtube.com/watch?v=EEE\n"
        b"OnlyInTime https://youtube.com/watch?v=CCC\n"
    )
    # Time file: mp4 suffix, multi-segment, segment < 10 s, bad range
    (ann / "RD_annotion_time.txt").write_text(
        "KathyCastor1.mp4 00:00-01:45 02:00-02:05\n"  # seg 0 ok (105s), seg 1 short (5s)
        "Radio10.mp4 00:10-02:00\n"                   # ok (110s)
        "Radio34.mp4 00:00-01:30 02:00-04:00\n"        # 2 segs; each different speaker
        "OnlyInTime.mp4 01:00-00:30\n"                 # malformed (end < start)
        "NoURLVideo.mp4 00:00-01:00\n",                # no URL → skip
        encoding="utf-8",
    )

    # ------------------------------------------------------------------
    # WDA group: one video, one segment.
    # ------------------------------------------------------------------
    (ann / "WDA_video_url.txt").write_text(
        "JohnSmith2 https://youtube.com/watch?v=DDD\n", encoding="utf-8"
    )
    (ann / "WDA_annotion_time.txt").write_text(
        "JohnSmith2.mp4 00:00-00:30\n", encoding="utf-8"
    )

    # WRA group: missing files (should be skipped gracefully).
    # (no files created)

    return ann


# ---------------------------------------------------------------------------
# §8.1  parse_annotations
# ---------------------------------------------------------------------------


def test_parse_annotations_basic(tmp_path: Path) -> None:
    """parse_annotations returns expected segments from synthetic files."""
    from respsync.hdtf import parse_annotations

    ann = _write_annotation_files(tmp_path)
    segs = parse_annotations(ann, min_segment_s=10)

    # Should have: KathyCastor1 seg 0, Radio10 seg 0, JohnSmith2 seg 0.
    # KathyCastor1 seg 1 (5s) dropped; OnlyInTime malformed; NoURLVideo no-url; WRA missing.
    clip_ids = [s.clip_id for s in segs]
    assert "hdtf:KathyCastor1_0" in clip_ids
    assert "hdtf:Radio10_0" in clip_ids
    assert "hdtf:JohnSmith2_0" in clip_ids
    # Short segment must be dropped.
    assert "hdtf:KathyCastor1_1" not in clip_ids
    # Malformed range must be dropped.
    assert "hdtf:OnlyInTime_0" not in clip_ids
    # Video without URL must be dropped.
    assert "hdtf:NoURLVideo_0" not in clip_ids


def test_parse_annotations_bom(tmp_path: Path) -> None:
    """BOM in URL file does not corrupt video names."""
    from respsync.hdtf import parse_annotations

    ann = _write_annotation_files(tmp_path)
    segs = parse_annotations(ann, min_segment_s=10)
    videos = {s.video for s in segs}
    assert "KathyCastor1" in videos
    # Must NOT contain BOM-corrupted names.
    for v in videos:
        assert "\ufeff" not in v


def test_parse_annotations_segment_values(tmp_path: Path) -> None:
    """Segment start/end/duration values are correctly parsed."""
    from respsync.hdtf import parse_annotations

    ann = _write_annotation_files(tmp_path)
    segs = parse_annotations(ann, min_segment_s=10)

    kathycastor = next(s for s in segs if s.video == "KathyCastor1")
    assert kathycastor.start_s == 0
    assert kathycastor.end_s == 105  # 1:45
    assert kathycastor.seg_idx == 0


# ---------------------------------------------------------------------------
# §8.2  clip_id / speaker construction
# ---------------------------------------------------------------------------


def test_clip_id_format(tmp_path: Path) -> None:
    """clip_id follows the hdtf:<video>_<k> pattern."""
    from respsync.hdtf import parse_annotations

    ann = _write_annotation_files(tmp_path)
    segs = parse_annotations(ann, min_segment_s=10)
    for s in segs:
        assert s.clip_id.startswith("hdtf:")
        parts = s.clip_id[5:].rsplit("_", 1)
        assert len(parts) == 2
        assert parts[1].isdigit()


@pytest.mark.parametrize(
    "video, expected_speaker",
    [
        ("KathyCastor1", "KathyCastor"),
        ("Radio10", "Radio"),
        ("JohnSmith2", "JohnSmith"),
        ("NoDigits", "NoDigits"),
    ],
)
def test_speaker_stripping(video: str, expected_speaker: str) -> None:
    """_strip_speaker_digits removes trailing digits correctly."""
    from respsync.hdtf import _strip_speaker_digits

    assert _strip_speaker_digits(video) == expected_speaker


def test_rd_group_speaker_is_video(tmp_path: Path) -> None:
    """RD-group videos (except Radio34) use the video name as speaker."""
    from respsync.hdtf import parse_annotations

    ann = _write_annotation_files(tmp_path)
    segs = parse_annotations(ann, min_segment_s=10)

    radio10 = next(s for s in segs if s.video == "Radio10")
    assert radio10.speaker == "Radio10", (
        f"Expected speaker 'Radio10', got {radio10.speaker!r}"
    )
    # WDA group should still strip digits
    john = next(s for s in segs if s.video == "JohnSmith2")
    assert john.speaker == "JohnSmith", (
        f"Expected speaker 'JohnSmith', got {john.speaker!r}"
    )


def test_radio34_segments_have_unique_speakers(tmp_path: Path) -> None:
    """Radio34 segments each get a distinct per-segment speaker (not 'Radio34')."""
    from respsync.hdtf import parse_annotations

    ann = _write_annotation_files(tmp_path)
    segs = parse_annotations(ann, min_segment_s=10)

    radio34_segs = [s for s in segs if s.video == "Radio34"]
    assert len(radio34_segs) == 2, f"Expected 2 Radio34 segments, got {len(radio34_segs)}"
    speakers = [s.speaker for s in radio34_segs]
    # Speakers must be distinct
    assert len(set(speakers)) == 2, f"Expected unique speakers for Radio34, got {speakers}"
    # Each speaker must NOT be just "Radio34"
    for s in radio34_segs:
        assert s.speaker != "Radio34", (
            f"Radio34 segment speaker should not be 'Radio34', got {s.speaker!r}"
        )
        # speaker should encode the segment index
        assert str(s.seg_idx) in s.speaker, (
            f"Expected seg_idx {s.seg_idx} in speaker {s.speaker!r}"
        )

# ---------------------------------------------------------------------------
# §8.3  Manifest rows pass validate_manifest
# ---------------------------------------------------------------------------


def test_manifest_rows_valid(tmp_path: Path) -> None:
    """build_tables produces manifest rows that pass validate_manifest."""
    from respsync.hdtf import build_tables, parse_annotations
    from respsync.io import validate_manifest

    ann = _write_annotation_files(tmp_path)
    segs = parse_annotations(ann, min_segment_s=10)
    manifest_df, _ = build_tables(segs)

    manifest_df = manifest_df.where(pd.notna(manifest_df), other="")
    validate_manifest(manifest_df)  # must not raise


def test_manifest_label_and_subset(tmp_path: Path) -> None:
    """All HDTF manifest rows have label=0 and subset='rvra'."""
    from respsync.hdtf import build_tables, parse_annotations

    ann = _write_annotation_files(tmp_path)
    segs = parse_annotations(ann, min_segment_s=10)
    manifest_df, _ = build_tables(segs)

    assert (manifest_df["label"].astype(str) == "0").all()
    assert (manifest_df["subset"] == "rvra").all()


# ---------------------------------------------------------------------------
# §8.4  Merge idempotency
# ---------------------------------------------------------------------------


def test_build_tables_idempotent(tmp_path: Path) -> None:
    """Running build_tables twice gives the same table (no duplicates)."""
    from respsync.hdtf import build_tables, parse_annotations

    ann = _write_annotation_files(tmp_path)
    segs = parse_annotations(ann, min_segment_s=10)

    manifest1, sidecar1 = build_tables(segs)
    manifest2, sidecar2 = build_tables(segs, existing_sidecar=sidecar1, existing_manifest=manifest1)

    assert len(manifest2) == len(manifest1), "Duplicate manifest rows after second build_tables"
    assert manifest2["clip_id"].nunique() == len(manifest1)
    assert len(sidecar2) == len(sidecar1), "Duplicate sidecar rows after second build_tables"
    assert sidecar2["clip_id"].nunique() == len(sidecar1)


# ---------------------------------------------------------------------------
# §8.5  probe_video / read_gray on synthetic ffmpeg testsrc clip
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def synthetic_video(tmp_path_factory) -> Path:
    """Generate a 5-second 24fps 320x240 testsrc video using ffmpeg."""
    ffmpeg = _find_ffmpeg_or_skip()
    out = tmp_path_factory.mktemp("synth") / "testsrc_24fps.mp4"
    cmd = [
        ffmpeg, "-y",
        "-f", "lavfi", "-i", "testsrc=duration=5:size=320x240:rate=24",
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        str(out),
    ]
    result = subprocess.run(cmd, capture_output=True, timeout=60)
    if result.returncode != 0:
        pytest.skip(f"Could not generate synthetic video: {result.stderr.decode()[-200:]}")
    return out


def test_probe_video_fps(synthetic_video: Path) -> None:
    """probe_video reports fps ≈ 24 and cfr=1 for testsrc 24fps clip."""
    from respsync.media import probe_video

    info = probe_video(synthetic_video)
    assert abs(info["fps"] - 24.0) < 1.0, f"Expected fps≈24, got {info['fps']}"
    assert info["cfr"] == 1, f"Expected cfr=1, got {info['cfr']}"
    assert info["width"] == 320
    assert info["height"] == 240


def test_probe_video_n_frames(synthetic_video: Path) -> None:
    """probe_video n_frames ≈ 24 × 5 = 120 for a 5-second 24fps clip."""
    from respsync.media import probe_video

    info = probe_video(synthetic_video)
    # Allow ±2 frames tolerance for encoding/decoding boundary effects.
    assert 118 <= info["n_frames"] <= 122, f"Expected ~120 frames, got {info['n_frames']}"


def test_read_gray_frame_count(synthetic_video: Path) -> None:
    """read_gray returns the correct number of frames for a given duration."""
    from respsync.media import read_gray

    frames, fps = read_gray(synthetic_video, start_s=0, dur_s=2.0)
    assert frames.ndim == 3  # (T, H, W)
    assert frames.dtype == np.uint8
    # 2s at 24fps = 48 frames; allow ±3.
    assert 45 <= len(frames) <= 51, f"Expected ~48 frames, got {len(frames)}"
    assert abs(fps - 24.0) < 2.0, f"Expected fps≈24, got {fps}"


# ---------------------------------------------------------------------------
# §8.6  Freeze metrics on synthetic clip with a 2-second still section
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def video_with_freeze(tmp_path_factory) -> Path:
    """Generate a synthetic 3-second 24fps video with 1s moving testsrc + 2s freeze."""
    ffmpeg = _find_ffmpeg_or_skip()
    out = tmp_path_factory.mktemp("freeze") / "with_freeze.mp4"
    cmd = [
        ffmpeg, "-y",
        "-f", "lavfi", "-i", "testsrc=duration=1:size=320x240:rate=24",
        "-vf", "tpad=stop_mode=clone:stop_duration=2",
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        str(out),
    ]
    r = subprocess.run(cmd, capture_output=True, timeout=60)
    if r.returncode != 0:
        pytest.skip(f"Could not generate freeze video: {r.stderr.decode()[-200:]}")
    return out


def test_freeze_metrics_still_section(video_with_freeze: Path) -> None:
    """compute_freeze_metrics detects ≈2s freeze in a synthetic clip."""
    from respsync.hdtf import compute_freeze_metrics

    qc_cfg = {"freeze_thr": 0.1, "freeze_max_run_s": 1.0}
    roi = {}  # no crop → full frame
    metrics = compute_freeze_metrics(
        video_with_freeze, start_s=0, end_s=3, roi=roi, native_fps=24.0, cfg=qc_cfg
    )
    assert metrics["longest_static_s"] is not None
    assert metrics["longest_static_s"] != ""
    longest = float(metrics["longest_static_s"])
    assert 1.8 <= longest <= 2.2, f"Expected longest_static_s≈2, got {longest}"
    # max_motion_roi must be present and >= 0 (moving section has motion > freeze threshold)
    assert "max_motion_roi" in metrics
    assert metrics["max_motion_roi"] != ""
    assert float(metrics["max_motion_roi"]) >= 0.0


# ---------------------------------------------------------------------------
# §8.7  detect_roi: no face → face_found_frac == 0
# ---------------------------------------------------------------------------


def test_detect_roi_no_face(synthetic_video: Path) -> None:
    """detect_roi returns face_found_frac == 0 for a clip with no face."""
    from respsync.hdtf import detect_roi

    qc_cfg = {"roi_sample_every_s": 0.5}
    result = detect_roi(synthetic_video, start_s=0, end_s=5, cfg=qc_cfg)

    # testsrc has no human face → should find none.
    assert float(result["face_found_frac"]) == 0.0


def test_detect_roi_no_face_qc_reason(tmp_path: Path, synthetic_video: Path) -> None:
    """QC verdict contains face_found_frac_low when face not found."""
    from respsync.hdtf import compute_qc_verdict, detect_roi

    qc_cfg = {
        "roi_sample_every_s": 0.5,
        "min_face_found_frac": 0.8,
        "freeze_max_run_s": 1.0,
        "max_av_gap_s": 0.1,
    }
    roi = detect_roi(synthetic_video, start_s=0, end_s=5, cfg=qc_cfg)

    # Build a mock sidecar row.
    row = pd.Series(
        {
            "clip_id": "hdtf:test_0",
            "download_status": "ok",
            "cfr": 1,
            "av_gap_s": 0.0,
            "face_found_frac": roi["face_found_frac"],
            "shoulders_in_frame": roi["shoulders_in_frame"],
            "longest_static_s": 0.0,
            "qc_reason": "",
        }
    )
    qc_pass, qc_reason = compute_qc_verdict(row, qc_cfg)
    assert qc_pass == 0
    assert "face_found_frac_low" in qc_reason


# ---------------------------------------------------------------------------
# §8.8  download_master: mock yt-dlp → retry count, unavailable, temp rename
# ---------------------------------------------------------------------------


def _make_fake_ydl_class(fail_n: int = 0, unavailable: bool = False):
    """Factory for a fake YoutubeDL context manager."""
    call_count = {"n": 0}

    class FakeYDL:
        def __init__(self, opts):
            self.opts = opts

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def extract_info(self, url, download=True):
            call_count["n"] += 1
            if unavailable:
                raise Exception("This video is unavailable")
            if call_count["n"] <= fail_n:
                raise Exception("HTTP Error 403: Forbidden")
            # Simulate a successful download: create the tmp file.
            outtmpl: str = self.opts["outtmpl"]
            # Replace %(ext)s with mp4.
            out = outtmpl.replace("%(ext)s", "mp4")
            Path(out).parent.mkdir(parents=True, exist_ok=True)
            Path(out).write_bytes(b"FAKE_VIDEO_DATA")
            return {"ext": "mp4", "id": "fakeid", "title": "fake", "_filename": out}

        def prepare_filename(self, info):
            outtmpl: str = self.opts["outtmpl"]
            return outtmpl.replace("%(ext)s", "mp4")

    return FakeYDL, call_count


def test_download_master_success(tmp_path: Path) -> None:
    """download_master returns ok status and creates the final file."""
    from respsync.hdtf import download_master

    FakeYDL, call_count = _make_fake_ydl_class(fail_n=0)
    dl_cfg = {"retries": 3, "backoff_s": 0, "sleep_between_s": 0}

    with patch("respsync.hdtf.time.sleep"), \
         patch("yt_dlp.YoutubeDL", FakeYDL):
        vpath, apath, status, error = download_master(
            "TestVideo", "https://youtube.com/v", tmp_path, dl_cfg
        )

    assert status == "ok", f"Expected ok, got {status}: {error}"
    assert vpath is not None and vpath.exists()
    assert apath is not None and apath.exists()


def test_download_master_unavailable(tmp_path: Path) -> None:
    """download_master returns 'unavailable' for permanently removed videos."""
    from respsync.hdtf import download_master

    FakeYDL, _ = _make_fake_ydl_class(unavailable=True)
    dl_cfg = {"retries": 3, "backoff_s": 0, "sleep_between_s": 0}

    with patch("respsync.hdtf.time.sleep"), \
         patch("yt_dlp.YoutubeDL", FakeYDL):
        _, _, status, error = download_master(
            "GoneVideo", "https://youtube.com/v", tmp_path, dl_cfg
        )

    assert status == "unavailable"
    assert "unavailable" in error.lower()


def test_download_master_retry_then_success(tmp_path: Path) -> None:
    """download_master retries on transient errors and eventually succeeds."""
    from respsync.hdtf import download_master

    FakeYDL, call_count = _make_fake_ydl_class(fail_n=2)  # fail first 2 attempts per stream
    dl_cfg = {"retries": 4, "backoff_s": 0, "sleep_between_s": 0}

    with patch("respsync.hdtf.time.sleep"), \
         patch("yt_dlp.YoutubeDL", FakeYDL):
        vpath, apath, status, error = download_master(
            "RetryVideo", "https://youtube.com/v", tmp_path, dl_cfg
        )

    assert status == "ok", f"Expected ok, got {status}: {error}"
    # Should have been called 3 times for video (2 fails + 1 success) + same for audio.
    assert call_count["n"] >= 3


def test_download_master_all_retries_exhausted(tmp_path: Path) -> None:
    """download_master returns 'failed' when all retries are exhausted."""
    from respsync.hdtf import download_master

    FakeYDL, _ = _make_fake_ydl_class(fail_n=99)  # always fail
    dl_cfg = {"retries": 2, "backoff_s": 0, "sleep_between_s": 0}

    with patch("respsync.hdtf.time.sleep"), \
         patch("yt_dlp.YoutubeDL", FakeYDL):
        _, _, status, error = download_master(
            "FailVideo", "https://youtube.com/v", tmp_path, dl_cfg
        )

    assert status == "failed"
    assert error  # error message must not be empty


# ---------------------------------------------------------------------------
# §8.9  shoulders_in_frame band rule & caption spike detection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "native_h, expected",
    [
        (500, 1),  # inside: band [210, 290] fully inside native_h=500
        (250, 1),  # half-clipped: band [210, 250] keeps 40/80 = 50% height
        (230, 0),  # mostly out: band [210, 230] keeps 20/80 = 25% < 50%
    ],
)
def test_shoulders_in_frame_band_rule(native_h: int, expected: int) -> None:
    """shoulders_in_frame adheres to the shoulder band >=50% height rule."""
    from respsync.hdtf import check_shoulders_in_frame

    # Face box: fx=200, fy=100, fw=100, fh=100 in native_w=500
    # Shoulder band [1.1, 1.9]: y0 = 100 + 1.1*100 = 210, y1 = 100 + 1.9*100 = 290 (orig_h = 80)
    result = check_shoulders_in_frame(
        fx=200.0,
        fy=100.0,
        fw=100.0,
        fh=100.0,
        native_w=500,
        native_h=native_h,
        shoulder_band_h=[1.1, 1.9],
    )
    assert result == expected


def test_shoulders_in_frame_horizontal_clip() -> None:
    """Horizontal check failure sets shoulders_in_frame to 0 even if vertical band is inside."""
    from respsync.hdtf import check_shoulders_in_frame

    # Face too close to left border: x0 = 5 - 90 = -85, margin = 28, -85 + 28 = -57 < 0
    result = check_shoulders_in_frame(
        fx=5.0,
        fy=100.0,
        fw=100.0,
        fh=100.0,
        native_w=500,
        native_h=500,
        shoulder_band_h=[1.1, 1.9],
    )
    assert result == 0


def test_caption_spike_detection_and_merge() -> None:
    """detect_caption_spikes detects spikes and merges those closer than 0.5 s."""
    from respsync.hdtf import detect_caption_spikes

    fps = 10.0  # 1 frame = 0.1s
    d = np.full(100, 0.1)  # 10 seconds baseline at 0.1 (median = 0.1, thr = 1.0)

    # Empty array -> 0
    assert detect_caption_spikes(np.array([]), fps=fps) == 0

    # No spikes above thr=1.0 -> 0
    assert detect_caption_spikes(d, fps=fps) == 0

    # Place spike cluster 1: indices 10 and 12 (t = 1.0s, 1.2s -> dt = 0.2s < 0.5s -> merged)
    d[10] = 3.0
    d[12] = 2.5

    # Place isolated spike 2: index 30 (t = 3.0s -> dt = 1.8s >= 0.5s -> separate)
    d[30] = 4.0

    # Place spike cluster 3: indices 60, 61, 63 (t = 6.0s, 6.1s, 6.3s -> all < 0.5s -> merged)
    d[60] = 2.0
    d[61] = 2.2
    d[63] = 2.1

    assert detect_caption_spikes(d, fps=fps, merge_window_s=0.5) == 3


# ---------------------------------------------------------------------------
# §8.10  Performance fix (2026-10-07) tests
# ---------------------------------------------------------------------------


def test_framemd5_probe_synthetic(synthetic_video: Path) -> None:
    """framemd5 probe on synthetic 24 fps clip gives the expected fps and n_frames."""
    from respsync.media import probe_video

    info = probe_video(synthetic_video)
    assert abs(info["fps"] - 24.0) < 1.0, f"Expected fps≈24, got {info['fps']}"
    assert info["cfr"] == 1
    assert info["width"] == 320
    assert info["height"] == 240
    assert 118 <= info["n_frames"] <= 122


def test_band_slice_vs_direct_crop() -> None:
    """band slice rows match direct band crop height within ±1 px."""
    native_w, native_h = 1280, 720
    fx, fy, fw, fh = 568.0, 92.0, 346.0, 346.0

    # Direct band crop dimensions
    bx0 = max(0, int(round(fx - 0.9 * fw)))
    bx1 = min(native_w, int(round(fx + 1.9 * fw)))
    by0 = max(0, int(round(fy + 1.1 * fh)))
    by1 = min(native_h, int(round(fy + 1.9 * fh)))
    bw = bx1 - bx0
    bh = by1 - by0
    direct_h = int(round(bh * (128.0 / bw)))

    # Upper-body ROI
    x0 = max(0, int(round(fx - 0.9 * fw)))
    x1 = min(native_w, int(round(fx + 1.9 * fw)))
    y0 = max(0, int(round(fy - 0.2 * fh)))
    y1 = min(native_h, int(round(fy + 2.4 * fh)))
    rw = x1 - x0
    rh = y1 - y0

    # Sliced band in ROI array of width 128
    H_dec = int(round(rh * (128.0 / rw)))
    scale_y = H_dec / float(rh)
    rel_top = by0 - y0
    rel_bot = by1 - y0
    row_start = max(0, min(H_dec, int(round(rel_top * scale_y))))
    row_end = max(0, min(H_dec, int(round(rel_bot * scale_y))))
    slice_h = row_end - row_start

    assert abs(slice_h - direct_h) <= 1, (
        f"Expected slice_h={slice_h} to be within ±1 px of direct_h={direct_h}"
    )


def test_parallel_vs_serial_synthetic_segments(synthetic_video: Path) -> None:
    """Parallel and serial runs give identical sidecar rows on 3 synthetic segments."""
    import concurrent.futures
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from hdtf import _qc_worker_segment

    qc_cfg = {
        "roi_sample_every_s": 0.5,
        "freeze_thr": 0.1,
        "freeze_max_run_s": 1.0,
        "shoulder_band_h": [1.1, 1.9],
        "caption_spike_rate_thr": None,
    }

    # 3 segments on synthetic video (durations 1s each)
    items = [
        (0, "synth:0_0", 0.0, 1.0, str(synthetic_video), 24.0, qc_cfg, ""),
        (1, "synth:0_1", 1.0, 2.0, str(synthetic_video), 24.0, qc_cfg, ""),
        (2, "synth:0_2", 2.0, 3.0, str(synthetic_video), 24.0, qc_cfg, ""),
    ]

    # Serial run
    serial_results = {}
    for item in items:
        idx, cid, comp = _qc_worker_segment(item)
        serial_results[cid] = comp

    # Parallel run with 2 workers
    parallel_results = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as executor:
        futures = {executor.submit(_qc_worker_segment, item): item for item in items}
        for f in concurrent.futures.as_completed(futures):
            idx, cid, comp = f.result()
            parallel_results[cid] = comp

    assert set(serial_results.keys()) == set(parallel_results.keys())
    for cid in serial_results:
        s_res = serial_results[cid]
        p_res = parallel_results[cid]
        assert s_res.keys() == p_res.keys()
        for k in s_res:
            assert s_res[k] == p_res[k], f"Mismatch for {cid} key {k}: {s_res[k]} != {p_res[k]}"


