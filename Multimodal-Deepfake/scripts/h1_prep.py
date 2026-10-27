"""CLI for H1 preparation and fake generation (PLAN_03).

Subcommands
-----------
select            Build extended pool, tile windows, create stratified splits (§A1–A3).
gate-g1           Run Gate G1 re-encode and re-extract check on 40 H0-test speakers (§A4).
gate-g2           Run Gate G2 simulated F1 within-speaker audio swap (§A5).
export-real       Export W30/W15 real windows per encode spec to outputs/h1/real/ (§A6).
make-jobs         Generate outputs/h1/jobs.csv manifest for fake generation (§A6).

Usage
-----
    python scripts/h1_prep.py select
    python scripts/h1_prep.py gate-g1
    python scripts/h1_prep.py gate-g2
    python scripts/h1_prep.py export-real
    python scripts/h1_prep.py make-jobs
"""

from __future__ import annotations

import argparse
import concurrent.futures
import glob
import json
import logging
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import yaml

# Ensure line-buffered stdout
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

# Ensure package importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from respsync.breath import detect_pause_events, extract_audio_features
from respsync.config import load_config
from respsync.coupling import compute_window_study, compute_within_speaker_study
from respsync.io import load_signals, save_signals
from respsync.media import find_ffmpeg, read_audio
from respsync.motion import (
    compute_rois,
    detect_scene_cuts,
    extract_roi_motion,
    extract_shoulder_motion,
)
from respsync.prep import (
    clip_segment_shoulder_boxes,
    compute_audio_pause_rate,
    export_real_dataset,
    generate_jobs,
    generate_tts_texts,
    get_default_encode_spec,
    guard_box_480_below_subtitle,
    load_pack_pricing,
    map_shoulder_box_native_to_854_480,
    parse_subtitle_marks,
    partition_jobs_into_packs,
    scale_face_box_to_target,
    split_speakers_stratified,
    tile_windows_for_speaker,
    write_encode_spec,
    write_jobs_manifest,
    write_packs,
)
from respsync.schema import clip_file_name

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger(__name__)


def _load_cfg() -> dict:
    repo_root = Path(__file__).resolve().parent.parent
    return load_config(repo_root / "config.yaml")


def cmd_select(args: argparse.Namespace) -> pd.DataFrame:
    """Build extended pool, tile windows, create splits, write spec (§A1–A3)."""
    cfg = _load_cfg()
    seed = int(cfg.get("seed", 42))

    manifest_dir = Path(cfg["paths"]["manifests"])
    sidecar_path = manifest_dir / "hdtf_segments.csv"
    labels_path = manifest_dir / "hdtf_caption_labels.csv"

    out_h1 = Path(cfg["paths"]["outputs"]) / "h1"
    out_h1.mkdir(parents=True, exist_ok=True)
    parts_h1 = out_h1 / "parts"
    parts_h1.mkdir(parents=True, exist_ok=True)

    parts_h0 = Path(cfg["paths"]["outputs"]) / "h0" / "parts"
    sub_chk_dir = Path(cfg["paths"]["outputs"]) / "hdtf_subtitle_check"
    subtitle_marks_path = sub_chk_dir / "subtitle_marks.csv"

    # Step A0: Load config parameters
    h0_cfg = cfg.get("h0", {})
    hdtf_qc = cfg.get("hdtf", {}).get("qc", {})

    shoulder_band_h = hdtf_qc.get("shoulder_band_h", [1.1, 1.9])
    head_roi_h = h0_cfg.get("head_roi_h", [0.0, 0.5])
    shoulder_lateral_x_w = h0_cfg.get("shoulder_lateral_x_w", [[-0.9, -0.1], [1.1, 1.9]])
    shoulder_min_side_w = float(h0_cfg.get("shoulder_min_side_w", 0.4))

    cut_diff_thr = float(h0_cfg.get("cut_diff_thr", 25.0))
    cut_pad_s = float(h0_cfg.get("cut_pad_s", 1.0))
    min_segment_s = float(h0_cfg.get("min_segment_s", 20.0))

    # Detector params from outputs/h0/breath_params.json
    bp_path = Path(cfg["paths"]["outputs"]) / "h0" / "breath_params.json"
    if bp_path.exists():
        with open(bp_path, encoding="utf-8") as f:
            bp_cfg = json.load(f)
        det_k_db = float(bp_cfg.get("k_db", 6.0))
        det_smooth_frames = int(bp_cfg.get("smooth_frames", 5))
        det_min_s = float(bp_cfg.get("min_s", 0.2))
        det_max_s = float(bp_cfg.get("max_s", 1.5))
        det_fill_s = float(bp_cfg.get("fill_s", 0.05))
    else:
        det_k_db = 6.0
        det_smooth_frames = 5
        det_min_s = 0.2
        det_max_s = 1.5
        det_fill_s = 0.05

    # Step A3: Write standard encode spec
    spec_path = out_h1 / "encode_spec.yaml"
    spec_hash = write_encode_spec(spec_path)
    log.info("Wrote encode spec to %s (hash: %s)", spec_path, spec_hash)

    # 1. Load manifests
    if not sidecar_path.exists() or not labels_path.exists():
        log.error("Missing manifest files.")
        sys.exit(1)

    sidecar = pd.read_csv(sidecar_path)
    labels = pd.read_csv(labels_path)

    # Merge on clip_id
    merged = sidecar.merge(
        labels[["clip_id", "overlay", "usable_view"]],
        on="clip_id",
        how="inner",
    )

    print("\n========================================================")
    print("PLAN_03 Part A §A1 — Extended Real Pool Selection")
    print("========================================================")
    print(f"Total merged segments: {len(merged)}")

    # 2. Filter initial: qc_pass == 1, usable_view == 1, overlay in none, static_overlay, subtitle
    # news_graphics stays excluded
    filter_stats = {
        "qc_fail": 0,
        "unusable_view": 0,
        "news_graphics": 0,
        "dur_under_20": 0,
        "initial_candidates": 0,
    }

    candidates: list[pd.Series] = []
    for _, row in merged.iterrows():
        try:
            qc = int(float(row.get("qc_pass", 0)))
        except (ValueError, TypeError):
            qc = 0
        try:
            uv = int(float(row.get("usable_view", 0)))
        except (ValueError, TypeError):
            uv = 0

        overlay = str(row.get("overlay", "")).strip()

        if qc != 1:
            filter_stats["qc_fail"] += 1
            continue
        if uv != 1:
            filter_stats["unusable_view"] += 1
            continue
        if overlay == "news_graphics":
            filter_stats["news_graphics"] += 1
            continue
        if overlay not in ("none", "static_overlay", "subtitle"):
            continue

        dur = float(row["end_s"]) - float(row["start_s"])
        if dur < 20.0:
            filter_stats["dur_under_20"] += 1
            continue

        candidates.append(row)

    print(f"  Excluded: QC failure: {filter_stats['qc_fail']}")
    print(f"  Excluded: Unusable view: {filter_stats['unusable_view']}")
    print(f"  Excluded: News graphics: {filter_stats['news_graphics']}")
    print(f"  Excluded: Duration < 20s: {filter_stats['dur_under_20']}")
    print(f"  Initial eligible candidates: {len(candidates)}")

    # 3. Subtitle mark evaluation
    sub_marks = parse_subtitle_marks(subtitle_marks_path)
    non_null_subtitles = sum(
        1 for m in sub_marks.values() if m["verdict"] not in ("empty", "unsure")
    )

    print("\nSubtitle check (subtitle_marks.csv):")
    print(f"  Total subtitle rows: {len(sub_marks)}")
    print(f"  Non-empty verdicts: {non_null_subtitles}")

    kept_segments: list[dict[str, Any]] = []
    subtitle_dropped = {
        "empty_or_unsure": 0,
        "overlap_failed_height": 0,
        "no_shoulder_box": 0,
    }
    subtitle_kept = {"clear": 0, "overlap_clipped": 0}

    for row in candidates:
        cid = row["clip_id"]
        overlay = row["overlay"]
        native_w = int(row["width"])
        native_h = int(row["height"])
        face_box = {
            "face_x": float(row["face_x"]),
            "face_y": float(row["face_y"]),
            "face_w": float(row["face_w"]),
            "face_h": float(row["face_h"]),
        }

        # Shoulder ROIs from configuration
        crop_l, crop_r, _ = compute_rois(
            face_box=face_box,
            native_w=native_w,
            native_h=native_h,
            shoulder_band_h=shoulder_band_h,
            head_roi_h=head_roi_h,
            shoulder_lateral_x_w=shoulder_lateral_x_w,
            shoulder_min_side_w=shoulder_min_side_w,
        )

        subtitle_clipped = 0

        if overlay == "subtitle":
            mark = sub_marks.get(cid)
            if not mark or mark["verdict"] in ("empty", "unsure"):
                subtitle_dropped["empty_or_unsure"] += 1
                continue

            verdict = mark["verdict"]
            if verdict == "clear":
                subtitle_kept["clear"] += 1
            elif verdict == "overlap":
                top_y = mark.get("subtitle_top_y")
                if top_y is None:
                    subtitle_dropped["empty_or_unsure"] += 1
                    continue

                ok, new_l, new_r = clip_segment_shoulder_boxes(crop_l, crop_r, subtitle_top_y=top_y)
                if not ok:
                    subtitle_dropped["overlap_failed_height"] += 1
                    continue
                crop_l, crop_r = new_l, new_r
                subtitle_clipped = 1
                subtitle_kept["overlap_clipped"] += 1
            else:
                subtitle_dropped["empty_or_unsure"] += 1
                continue

        if crop_l is None and crop_r is None:
            subtitle_dropped["no_shoulder_box"] += 1
            continue

        kept_segments.append({
            "clip_id": cid,
            "speaker": row["speaker"],
            "group": row["group"],
            "overlay": overlay,
            "start_s": float(row["start_s"]),
            "end_s": float(row["end_s"]),
            "dur_s": float(row["end_s"]) - float(row["start_s"]),
            "master_video": row["master_video"],
            "master_audio": row["master_audio"],
            "shoulder_box_L": crop_l,
            "shoulder_box_R": crop_r,
            "subtitle_clipped": subtitle_clipped,
        })

    if non_null_subtitles == 0:
        print("  NOTICE: All subtitle marks are currently empty/unverified.")
        print("  Per PLAN_03 Part C Stop 1: Running with subtitle segments excluded.")
    else:
        print(
            f"  Subtitle kept clear: {subtitle_kept['clear']}, "
            f"overlap clipped: {subtitle_kept['overlap_clipped']}"
        )
        print(f"  Subtitle dropped: {subtitle_dropped}")

    print(f"\nSegments passing initial & subtitle filter: {len(kept_segments)}")

    # 4. Scene-cut guard (load cache from H0 or H1 parts)
    print("\nRunning scene-cut guard...")
    sub_segments: list[dict[str, Any]] = []
    cuts_count = 0

    for seg in kept_segments:
        cid = seg["clip_id"]
        c_stem = cid.replace(":", "__")
        h0_cuts_file = parts_h0 / f"{c_stem}_cuts.json"
        h1_cuts_file = parts_h1 / f"{c_stem}_cuts.json"

        subs = None
        if h0_cuts_file.exists():
            try:
                with open(h0_cuts_file, encoding="utf-8") as f:
                    cdata = json.load(f)
                subs = [tuple(x) for x in cdata.get("sub_segments", [])]
            except Exception:
                subs = None
        elif h1_cuts_file.exists():
            try:
                with open(h1_cuts_file, encoding="utf-8") as f:
                    cdata = json.load(f)
                subs = [tuple(x) for x in cdata.get("sub_segments", [])]
            except Exception:
                subs = None

        if subs is None:
            subs, detected_cuts = detect_scene_cuts(
                seg["master_video"],
                start_s=seg["start_s"],
                dur_s=seg["dur_s"],
                cut_diff_thr=cut_diff_thr,
                cut_pad_s=cut_pad_s,
                min_segment_s=min_segment_s,
            )
            with open(h1_cuts_file, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "clip_id": cid,
                        "start_s": seg["start_s"],
                        "dur_s": seg["dur_s"],
                        "sub_segments": subs,
                        "cuts": detected_cuts,
                    },
                    f,
                    indent=2,
                )
            if detected_cuts:
                cuts_count += 1

        for sub_idx, (sub_start, sub_end) in enumerate(subs):
            sub_dur = sub_end - sub_start
            if sub_dur >= 20.0:
                sub_id = cid if len(subs) == 1 else f"{cid}#{sub_idx}"
                sub_segments.append({
                    "clip_id": cid,
                    "sub_id": sub_id,
                    "sub_idx": sub_idx,
                    "speaker": seg["speaker"],
                    "group": seg["group"],
                    "sub_start": sub_start,
                    "sub_end": sub_end,
                    "dur_s": sub_dur,
                    "master_audio": seg["master_audio"],
                    "shoulder_box_L": seg["shoulder_box_L"],
                    "shoulder_box_R": seg["shoulder_box_R"],
                    "subtitle_clipped": seg["subtitle_clipped"],
                })

    print(f"Total sub-segments (>=20s) after scene-cut guard: {len(sub_segments)}")

    # 5. Music / noisy-audio QC (> 35 pause events/min dropped)
    print("\nRunning music/noisy-audio QC (>35 events/min)...")

    # Load existing H0 parts for fast reuse
    h0_parts: dict[tuple[str, int], dict] = {}
    if parts_h0.exists():
        for p in glob.glob(str(parts_h0 / "*.json")):
            if p.endswith("_cuts.json"):
                continue
            try:
                with open(p, encoding="utf-8") as f:
                    part_data = json.load(f)
                if part_data.get("status") == "ok":
                    h0_parts[(part_data["clip_id"], part_data.get("sub", 0))] = part_data
            except Exception:
                pass

    dropped_music: list[dict[str, Any]] = []
    clean_sub_segments: list[dict[str, Any]] = []

    for sub in sub_segments:
        cid = sub["clip_id"]
        sub_idx = sub["sub_idx"]
        dur_s = sub["dur_s"]

        cached_evs = None
        if (cid, sub_idx) in h0_parts:
            cached_evs = h0_parts[(cid, sub_idx)].get("events", [])

        # Check cached H1 audio part if available
        c_stem = cid.replace(":", "__")
        h1_part_path = parts_h1 / f"{c_stem}__s{sub_idx}.json"
        if cached_evs is None and h1_part_path.exists():
            try:
                with open(h1_part_path, encoding="utf-8") as f:
                    h1_part = json.load(f)
                cached_evs = h1_part.get("events", [])
            except Exception:
                pass

        rate, evs = compute_audio_pause_rate(
            sub["master_audio"],
            start_s=sub["sub_start"],
            dur_s=dur_s,
            k_db=det_k_db,
            smooth_frames=det_smooth_frames,
            min_s=det_min_s,
            max_s=det_max_s,
            fill_s=det_fill_s,
            cached_events=cached_evs,
        )

        # Cache to H1 parts if computed
        if cached_evs is None:
            try:
                with open(h1_part_path, "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "clip_id": cid,
                            "sub_idx": sub_idx,
                            "dur_s": dur_s,
                            "events": evs,
                            "rate": rate,
                        },
                        f,
                        indent=2,
                    )
            except Exception:
                pass

        if rate > 35.0:
            dropped_music.append({
                "clip_id": cid,
                "sub_idx": sub_idx,
                "speaker": sub["speaker"],
                "dur_s": round(dur_s, 1),
                "n_events": len(evs),
                "rate": round(rate, 1),
            })
        else:
            sub["events"] = evs
            clean_sub_segments.append(sub)

    print(f"Dropped sub-segments with pause rate > 35/min: {len(dropped_music)}")
    for d in dropped_music:
        print(
            f"  - {d['clip_id']} (sub {d['sub_idx']}) spk={d['speaker']} "
            f"dur={d['dur_s']}s evs={d['n_events']} rate={d['rate']}/min"
        )

    print(f"Clean sub-segments passing audio QC: {len(clean_sub_segments)}")

    # 6. Speaker duration >= 60s
    spk_durs: dict[str, float] = {}
    for sub in clean_sub_segments:
        spk = sub["speaker"]
        spk_durs[spk] = spk_durs.get(spk, 0.0) + sub["dur_s"]

    eligible_speakers = sorted([s for s, d in spk_durs.items() if d >= 60.0])
    dropped_speakers_under_60 = sorted([s for s, d in spk_durs.items() if d < 60.0])

    print("\nSpeaker qualification (usable dur >= 60s):")
    print(f"  Total speakers considered: {len(spk_durs)}")
    print(f"  Eligible speakers (dur >= 60s): {len(eligible_speakers)}")
    print(f"  Dropped speakers (dur < 60s): {len(dropped_speakers_under_60)}")

    # Filter sub-segments to eligible speakers only
    final_subsegments = [s for s in clean_sub_segments if s["speaker"] in eligible_speakers]

    # Group mapping per speaker
    spk_group_map = {s["speaker"]: s["group"] for s in final_subsegments}

    # 7. Step A2: Windows and Splits
    print("\n========================================================")
    print("PLAN_03 Part A §A2 — Windows and Splits")
    print("========================================================")

    # Load H0 dev speakers from selection.csv
    h0_dev_speakers = set()
    h0_test_speakers = set()
    h0_sel_path = Path(cfg["paths"]["outputs"]) / "h0" / "selection.csv"
    if h0_sel_path.exists():
        h0_sel = pd.read_csv(h0_sel_path)
        h0_dev_speakers = set(h0_sel[h0_sel["role"] == "dev"]["speaker"].unique())
        h0_test_speakers = set(h0_sel[h0_sel["role"] == "test"]["speaker"].unique())

    # Stratified split
    splits = split_speakers_stratified(
        speakers=eligible_speakers,
        speaker_groups=spk_group_map,
        h0_dev_speakers=h0_dev_speakers,
        seed=seed,
        train_ratio=0.60,
        val_ratio=0.20,
        test_ratio=0.20,
    )

    # Tile windows (at most 6 W30 windows per speaker)
    all_windows: list[dict[str, Any]] = []
    for spk in eligible_speakers:
        spk_subs = [s for s in final_subsegments if s["speaker"] == spk]
        # Sort subsegments in chronological order
        spk_subs.sort(key=lambda s: (s["clip_id"], s["sub_start"]))
        spk_wins = tile_windows_for_speaker(spk_subs, window_len_s=30.0, max_windows=6)
        for w in spk_wins:
            w["split"] = splits[spk]
            all_windows.append(w)

    df_windows = pd.DataFrame(all_windows)
    windows_csv_path = out_h1 / "windows.csv"
    cols = [
        "window_id",
        "speaker",
        "group",
        "split",
        "clip_id",
        "sub_id",
        "start_s",
        "end_s",
        "len_s",
        "shoulder_box_L",
        "shoulder_box_R",
        "subtitle_clipped",
    ]
    df_windows = df_windows[cols]
    df_windows.to_csv(windows_csv_path, index=False)
    log.info("Saved %d windows to %s", len(df_windows), windows_csv_path)

    # Split report
    print("\n--- Split Summary (by Speaker) ---")
    spk_df = pd.DataFrame([
        {"speaker": s, "group": spk_group_map[s], "split": splits[s]}
        for s in eligible_speakers
    ])
    split_group_table = (
        spk_df.groupby(["split", "group"])["speaker"].count().unstack(fill_value=0)
    )
    print(split_group_table.to_string())
    print("\nTotal speakers per split:")
    print(spk_df["split"].value_counts().to_string())

    print("\n--- Windows Summary (by Split) ---")
    win_group_table = (
        df_windows.groupby(["split", "group"])["window_id"].count().unstack(fill_value=0)
    )
    print(win_group_table.to_string())
    print("\nTotal windows per split:")
    print(df_windows["split"].value_counts().to_string())

    # H0 overlap analysis
    print("\n--- H0 Overlap Breakdown ---")
    dev_in_splits = spk_df[spk_df["speaker"].isin(h0_dev_speakers)]["split"].value_counts()
    print("H0 Dev speakers assignment (must all be train):")
    print(dev_in_splits.to_string())

    test_in_splits = spk_df[spk_df["speaker"].isin(h0_test_speakers)]["split"].value_counts()
    print("\nH0 Test speakers assignment across H1 splits:")
    print(test_in_splits.to_string())

    return df_windows


def _write_atomic_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    tmp.replace(path)


def _process_g1_unit(u: dict[str, Any]) -> dict[str, Any]:
    """Re-encode and re-extract a single unit for Gate G1 (PLAN_03 §A4)."""
    cv2.setNumThreads(1)

    stem = u["stem"]
    parts_dir = Path(u["parts_dir"])
    signals_dir = Path(u["signals_dir"])
    encoded_dir = Path(u["encoded_dir"])

    part_path = parts_dir / f"{stem}.json"
    sig_path = signals_dir / clip_file_name(u["sub_id"])
    encoded_mp4 = encoded_dir / f"{stem}.mp4"

    # Skip check
    if not u.get("force", False) and part_path.exists() and sig_path.exists():
        try:
            with open(part_path, encoding="utf-8") as f:
                cached = json.load(f)
            if cached.get("status") == "ok" and cached.get("extract_version") == "h1-spec":
                cached["skipped"] = True
                return cached
        except Exception:
            pass

    t0 = time.perf_counter()
    cid = u["clip_id"]
    sub_k = u["sub_k"]
    sub_id = u["sub_id"]
    start_s = float(u["start_s"])
    dur_s = float(u["dur_s"])
    mv_path = Path(u["mv_path"])
    ma_path = Path(u["ma_path"])

    spec = u["encode_spec"]
    v_spec = spec.get("video", {})
    a_spec = spec.get("audio", {})

    target_h = int(v_spec.get("height", 480))
    scale_filter = str(v_spec.get("scale_filter", f"scale=-2:{target_h}"))
    fps = int(v_spec.get("fps", 25))
    c_v = str(v_spec.get("codec", "libx264"))
    crf = int(v_spec.get("crf", 23))
    preset = str(v_spec.get("preset", "medium"))
    pix_fmt = str(v_spec.get("pix_fmt", "yuv420p"))

    c_a = str(a_spec.get("codec", "aac"))
    b_a = str(a_spec.get("bitrate", "128k"))
    ar_a = int(a_spec.get("sample_rate", 44100))
    ac_a = int(a_spec.get("channels", 1))

    # Re-encode if needed
    if u.get("force", False) or not encoded_mp4.exists() or encoded_mp4.stat().st_size == 0:
        encoded_dir.mkdir(parents=True, exist_ok=True)
        tmp_mp4 = encoded_dir / f"{stem}.tmp.mp4"
        ffmpeg_exe = find_ffmpeg()
        cmd = [
            ffmpeg_exe,
            "-y",
            "-ss",
            f"{start_s:.4f}",
            "-t",
            f"{dur_s:.4f}",
            "-i",
            str(mv_path),
            "-ss",
            f"{start_s:.4f}",
            "-t",
            f"{dur_s:.4f}",
            "-i",
            str(ma_path),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-vf",
            f"{scale_filter},fps={fps}",
            "-c:v",
            c_v,
            "-crf",
            str(crf),
            "-preset",
            preset,
            "-pix_fmt",
            pix_fmt,
            "-c:a",
            c_a,
            "-b:a",
            b_a,
            "-ar",
            str(ar_a),
            "-ac",
            str(ac_a),
            str(tmp_mp4),
        ]
        ret = subprocess.run(cmd, capture_output=True, text=True)
        if ret.returncode != 0 or not tmp_mp4.exists() or tmp_mp4.stat().st_size == 0:
            err_msg = ret.stderr.strip() if ret.stderr else f"ffmpeg error code {ret.returncode}"
            res = {
                "clip_id": cid,
                "sub_id": sub_id,
                "sub": sub_k,
                "speaker": u["speaker"],
                "status": "failed",
                "note": f"ffmpeg encode failed: {err_msg}",
                "extract_version": "h1-spec",
                "start_s": 0.0,
                "end_s": dur_s,
                "events": [],
                "timing": {"dur_s": dur_s, "elapsed_s": round(time.perf_counter() - t0, 2)},
                "skipped": False,
            }
            _write_atomic_json(part_path, res)
            return res
        tmp_mp4.replace(encoded_mp4)

    # Audio extraction & pause detection from encoded mp4
    try:
        audio = read_audio(encoded_mp4, start_s=0.0, dur_s=dur_s, sr=16000)
        feats = extract_audio_features(audio, sr=16000)
        bp = u.get("breath_params", {})
        speech_mask, breath_prob, raw_events = detect_pause_events(
            feats["E"],
            feats["N"],
            k_db=float(bp.get("k_db", 6.0)),
            smooth_frames=int(bp.get("smooth_frames", 5)),
            min_s=float(bp.get("min_s", 0.2)),
            max_s=float(bp.get("max_s", 1.5)),
            hop_s=0.010,
            fill_s=float(bp.get("fill_s", 0.05)),
        )
    except Exception as exc:
        res = {
            "clip_id": cid,
            "sub_id": sub_id,
            "sub": sub_k,
            "speaker": u["speaker"],
            "status": "failed",
            "note": f"Audio extraction failed: {exc}",
            "extract_version": "h1-spec",
            "start_s": 0.0,
            "end_s": dur_s,
            "events": [],
            "timing": {"dur_s": dur_s, "elapsed_s": round(time.perf_counter() - t0, 2)},
            "skipped": False,
        }
        _write_atomic_json(part_path, res)
        return res

    events = [
        {
            "clip_id": cid,
            "sub": sub_k,
            "onset_s": round(ev["onset_s"], 4),
            "duration_s": ev["duration_s"],
            "score": ev["score"],
        }
        for ev in raw_events
    ]

    # Video ROI scaling and motion extraction
    mp = u.get("motion_params", {})
    scaled_box, target_w, target_h = scale_face_box_to_target(
        u["face_box"],
        native_w=u["native_w"],
        native_h=u["native_h"],
        target_h=target_h,
    )

    crop_l, crop_r, crop_head = compute_rois(
        face_box=scaled_box,
        native_w=target_w,
        native_h=target_h,
        shoulder_band_h=mp.get("shoulder_band_h", [1.1, 1.9]),
        head_roi_h=mp.get("head_roi_h", [0.0, 0.5]),
        shoulder_lateral_x_w=mp.get("shoulder_lateral_x_w", [[-0.9, -0.1], [1.1, 1.9]]),
        shoulder_min_side_w=float(mp.get("shoulder_min_side_w", 0.4)),
    )

    if crop_l is None and crop_r is None:
        res = {
            "clip_id": cid,
            "sub_id": sub_id,
            "sub": sub_k,
            "speaker": u["speaker"],
            "status": "failed",
            "note": "no shoulder roi",
            "extract_version": "h1-spec",
            "start_s": 0.0,
            "end_s": dur_s,
            "events": events,
            "timing": {"dur_s": dur_s, "elapsed_s": round(time.perf_counter() - t0, 2)},
            "skipped": False,
        }
        _write_atomic_json(part_path, res)
        return res

    try:
        r_shoulder, sh_qc = extract_shoulder_motion(
            encoded_mp4,
            start_s=0.0,
            dur_s=dur_s,
            native_fps=float(fps),
            crop_left=crop_l,
            crop_right=crop_r,
            decode_w_max=int(mp.get("shoulder_decode_w_max", 320)),
            flow_stride=int(mp.get("flow_stride", 2)),
            flow_texture_q=float(mp.get("flow_texture_q", 0.75)),
            resp_band_hz=mp.get("resp_band_hz", [0.1, 0.7]),
            resp_rate_hz=int(mp.get("resp_rate_hz", 10)),
        )
        r_head = extract_roi_motion(
            encoded_mp4,
            start_s=0.0,
            dur_s=dur_s,
            native_fps=float(fps),
            crop=crop_head,
            decode_w_max=160,
            flow_stride=int(mp.get("flow_stride", 2)),
            flow_texture_q=float(mp.get("flow_texture_q", 0.75)),
            resp_band_hz=mp.get("resp_band_hz", [0.1, 0.7]),
            resp_rate_hz=int(mp.get("resp_rate_hz", 10)),
        )
    except Exception as exc:
        res = {
            "clip_id": cid,
            "sub_id": sub_id,
            "sub": sub_k,
            "speaker": u["speaker"],
            "status": "failed",
            "note": f"Motion extraction failed: {exc}",
            "extract_version": "h1-spec",
            "start_s": 0.0,
            "end_s": dur_s,
            "events": events,
            "timing": {"dur_s": dur_s, "elapsed_s": round(time.perf_counter() - t0, 2)},
            "skipped": False,
        }
        _write_atomic_json(part_path, res)
        return res

    corr_sh_head = float(np.corrcoef(r_shoulder, r_head)[0, 1])
    motion_qc = {
        "clip_id": cid,
        "sub": sub_k,
        "shoulder_sides": sh_qc["shoulder_sides"],
        "corr_lr": sh_qc["corr_lr"],
        "corr_sh_head": round(corr_sh_head, 4),
        "cm_dm_ratio": sh_qc["cm_dm_ratio"],
    }

    signals_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "clip_id": cid,
        "sub_id": sub_id,
        "sub_idx": sub_k,
        "start_s": 0.0,
        "end_s": dur_s,
        "native_fps": float(fps),
        "audio_sr": 16000,
        "hop_s": 0.01,
        "resp_rate_hz": int(mp.get("resp_rate_hz", 10)),
        "extract_version": "h1-spec",
    }
    save_signals(
        sig_path,
        meta_json=np.array(json.dumps(meta), dtype=np.str_),
        audio_speech_mask=speech_mask.astype(np.uint8),
        audio_breath_prob=breath_prob.astype(np.float16),
        head_motion=r_head.astype(np.float32),
        shoulder_motion=r_shoulder.astype(np.float32),
    )

    elapsed = time.perf_counter() - t0
    res = {
        "clip_id": cid,
        "sub_id": sub_id,
        "sub": sub_k,
        "speaker": u["speaker"],
        "status": "ok",
        "note": "",
        "extract_version": "h1-spec",
        "start_s": 0.0,
        "end_s": dur_s,
        "events": events,
        "motion_qc": motion_qc,
        "timing": {
            "dur_s": dur_s,
            "elapsed_s": round(elapsed, 2),
        },
        "skipped": False,
    }
    _write_atomic_json(part_path, res)
    return res


def cmd_gate_g1(args: argparse.Namespace) -> dict[str, Any]:
    """Execute Gate G1: re-encode and re-extract check on 40 H0-test speakers (§A4)."""
    cfg = _load_cfg()
    seed = int(cfg.get("seed", 42))

    manifest_dir = Path(cfg["paths"]["manifests"])
    sidecar_path = manifest_dir / "hdtf_segments.csv"
    h0_sel_path = Path(cfg["paths"]["outputs"]) / "h0" / "selection.csv"
    h0_parts_dir = Path(cfg["paths"]["outputs"]) / "h0" / "parts"
    h0_signals_dir = Path(cfg["paths"]["signals"]) / "hdtf"

    out_h1 = Path(cfg["paths"]["outputs"]) / "h1"
    g1_dir = out_h1 / "g1"
    encoded_dir = g1_dir / "encoded"
    parts_dir = g1_dir / "parts"
    signals_dir = g1_dir / "signals"

    encoded_dir.mkdir(parents=True, exist_ok=True)
    parts_dir.mkdir(parents=True, exist_ok=True)
    signals_dir.mkdir(parents=True, exist_ok=True)

    # Load encode spec
    spec_path = out_h1 / "encode_spec.yaml"
    if spec_path.exists():
        with open(spec_path, encoding="utf-8") as f:
            encode_spec = yaml.safe_load(f)
    else:
        encode_spec = get_default_encode_spec()
        write_encode_spec(spec_path, encode_spec)

    # Load parameters
    h0_cfg = cfg.get("h0", {})
    hdtf_qc = cfg.get("hdtf", {}).get("qc", {})

    motion_params = {
        "shoulder_band_h": hdtf_qc.get("shoulder_band_h", [1.1, 1.9]),
        "head_roi_h": h0_cfg.get("head_roi_h", [0.0, 0.5]),
        "shoulder_lateral_x_w": h0_cfg.get("shoulder_lateral_x_w", [[-0.9, -0.1], [1.1, 1.9]]),
        "shoulder_min_side_w": float(h0_cfg.get("shoulder_min_side_w", 0.4)),
        "shoulder_decode_w_max": int(h0_cfg.get("shoulder_decode_w_max", 320)),
        "flow_stride": int(h0_cfg.get("flow_stride", 2)),
        "flow_texture_q": float(h0_cfg.get("flow_texture_q", 0.75)),
        "resp_band_hz": h0_cfg.get("resp_band_hz", [0.1, 0.7]),
        "resp_rate_hz": int(h0_cfg.get("resp_rate_hz", 10)),
    }

    bp_path = Path(cfg["paths"]["outputs"]) / "h0" / "breath_params.json"
    breath_params = {}
    if bp_path.exists():
        with open(bp_path, encoding="utf-8") as f:
            breath_params = json.load(f)

    # 1. Sample 40 H0-test speakers
    sel_df = pd.read_csv(h0_sel_path)
    test_spks = sorted(sel_df[sel_df["role"] == "test"]["speaker"].unique())
    rng = np.random.default_rng(seed)
    sampled_speakers = sorted(rng.choice(test_spks, size=40, replace=False).tolist())

    sidecar = pd.read_csv(sidecar_path, dtype=object).fillna("")
    sidecar_map = {row["clip_id"]: row for _, row in sidecar.iterrows()}
    test_clips = sel_df[(sel_df["role"] == "test") & (sel_df["speaker"].isin(sampled_speakers))]
    spk_map = test_clips.set_index("clip_id")["speaker"].to_dict()

    # Find H0 parts for these 40 speakers
    h0_parts = []
    for p in glob.glob(str(h0_parts_dir / "*.json")):
        if p.endswith("_cuts.json"):
            continue
        try:
            with open(p, encoding="utf-8") as f:
                pdata = json.load(f)
            if pdata.get("status") == "ok" and pdata.get("clip_id") in spk_map:
                h0_parts.append(pdata)
        except Exception:
            pass

    h0_parts.sort(key=lambda x: (x["clip_id"], x.get("sub", 0)))

    print("\n========================================================")
    print("PLAN_03 Part A §A4 — Gate G1 (Encode Spec Survival)")
    print("========================================================")
    print(f"Sampled H0-test speakers: {len(sampled_speakers)} (seed: {seed})")
    print(f"Total H0 test units: {len(h0_parts)}")

    # Prepare unit dicts
    units = []
    root = Path(__file__).resolve().parent.parent
    for p in h0_parts:
        cid = p["clip_id"]
        sc_row = sidecar_map.get(cid)
        if sc_row is None:
            continue
        mv_path = root / sc_row["master_video"]
        ma_path = root / sc_row["master_audio"]
        native_w = int(float(sc_row.get("width") or 1280))
        native_h = int(float(sc_row.get("height") or 720))
        face_box = {
            "face_x": float(sc_row["face_x"]),
            "face_y": float(sc_row["face_y"]),
            "face_w": float(sc_row["face_w"]),
            "face_h": float(sc_row["face_h"]),
        }
        sub_id = p["sub_id"]
        sub_k = p.get("sub", 0)
        start_s = float(p["start_s"])
        end_s = float(p["end_s"])
        dur_s = end_s - start_s
        stem = sub_id.replace(":", "__")

        units.append({
            "clip_id": cid,
            "sub_id": sub_id,
            "sub_k": sub_k,
            "stem": stem,
            "speaker": spk_map[cid],
            "start_s": start_s,
            "end_s": end_s,
            "dur_s": dur_s,
            "mv_path": str(mv_path),
            "ma_path": str(ma_path),
            "native_w": native_w,
            "native_h": native_h,
            "face_box": face_box,
            "encoded_dir": str(encoded_dir),
            "parts_dir": str(parts_dir),
            "signals_dir": str(signals_dir),
            "encode_spec": encode_spec,
            "breath_params": breath_params,
            "motion_params": motion_params,
            "force": getattr(args, "force", False),
        })

    # Order units by duration, longest first
    units.sort(key=lambda x: x["dur_s"], reverse=True)
    workers = getattr(args, "workers", 4)
    print(f"Processing {len(units)} units with {workers} workers ...")

    t_start = time.perf_counter()
    results = []
    if workers > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
            future_to_unit = {executor.submit(_process_g1_unit, u): u for u in units}
            for future in concurrent.futures.as_completed(future_to_unit):
                try:
                    res = future.result()
                    results.append(res)
                    tag = " (cached)" if res.get("skipped") else ""
                    print(f"  [{len(results)}/{len(units)}] {res['sub_id']}: {res['status']}{tag}")
                except Exception as exc:
                    print(f"  [ERROR] Unit failed with exception: {exc}")
    else:
        for u in units:
            res = _process_g1_unit(u)
            results.append(res)
            tag = " (cached)" if res.get("skipped") else ""
            print(f"  [{len(results)}/{len(units)}] {res['sub_id']}: {res['status']}{tag}")

    cpu_elapsed = round(time.perf_counter() - t_start, 2)
    print(f"Re-encode & re-extraction finished in {cpu_elapsed}s.")

    # 2. Window Study on (a) Re-encoded 480p signals
    print("\nComputing Window Study on (a) Re-encoded 480p signals ...")
    sub_data_g1 = []
    for r in results:
        if r.get("status") != "ok":
            continue
        sub_id = r["sub_id"]
        spk = r["speaker"]
        sf = signals_dir / clip_file_name(sub_id)
        if not sf.exists():
            continue
        sig = load_signals(sf)
        r_sh = sig["shoulder_motion"]
        evs = r.get("events", [])
        ev_idx = [int(round(ev["onset_s"] * 10)) for ev in evs]
        ev_idx = [i for i in ev_idx if 0 <= i < len(r_sh)]
        sub_data_g1.append({
            "speaker": spk,
            "sub_id": sub_id,
            "r_shoulder": r_sh,
            "events": ev_idx,
        })

    res_g1_win = compute_window_study(
        sub_data_g1,
        windows_s=[8, 10, 15, 30],
        n_boot=2000,
        seed=seed,
        motion_key="r_shoulder",
    )

    # 3. Window Study on (b) Native H0 signals of the SAME 40 speakers
    print("Computing Window Study on (b) Native H0 signals (same 40 speakers) ...")
    sub_data_h0 = []
    for p in h0_parts:
        cid = p["clip_id"]
        sub_id = p["sub_id"]
        spk = spk_map[cid]
        sf = h0_signals_dir / clip_file_name(sub_id)
        if not sf.exists():
            continue
        sig = load_signals(sf)
        r_sh = sig["shoulder_motion"]
        sub_start = float(p["start_s"])
        evs = p.get("events", [])
        ev_idx = [int(round((ev["onset_s"] - sub_start) * 10)) for ev in evs]
        ev_idx = [i for i in ev_idx if 0 <= i < len(r_sh)]
        sub_data_h0.append({
            "speaker": spk,
            "sub_id": sub_id,
            "r_shoulder": r_sh,
            "events": ev_idx,
        })

    res_h0_win = compute_window_study(
        sub_data_h0,
        windows_s=[8, 10, 15, 30],
        n_boot=2000,
        seed=seed,
        motion_key="r_shoulder",
    )

    # 4. Check Pre-registered Rule: AUC(10s) >= 0.62 AND AUC(30s) >= 0.70
    auc_10 = res_g1_win["by_L"][10]["auc"]
    auc_30 = res_g1_win["by_L"][30]["auc"]
    gate_passed = bool(auc_10 >= 0.62 and auc_30 >= 0.70)
    verdict = "PASS" if gate_passed else "FAIL"

    # Delta table
    print("\n========================================================")
    print(f"Gate G1 Result: {verdict}")
    print("Pre-registered rule: AUC(10s) >= 0.62 AND AUC(30s) >= 0.70")
    print("========================================================")
    print(f"{'L':<6} | {'(a) Re-encoded 480p':<26} | {'(b) Native H0':<26} | {'Delta AUC':<10}")
    print("-" * 75)
    for L in [8, 10, 15, 30]:
        g1_auc = res_g1_win["by_L"][L]["auc"]
        g1_ci = (res_g1_win["by_L"][L]["auc_ci_lower"], res_g1_win["by_L"][L]["auc_ci_upper"])
        h0_auc = res_h0_win["by_L"][L]["auc"]
        h0_ci = (res_h0_win["by_L"][L]["auc_ci_lower"], res_h0_win["by_L"][L]["auc_ci_upper"])
        delta = round(g1_auc - h0_auc, 4)
        print(
            f"{L}s     | {g1_auc:.4f} [{g1_ci[0]:.4f}, {g1_ci[1]:.4f}]   | "
            f"{h0_auc:.4f} [{h0_ci[0]:.4f}, {h0_ci[1]:.4f}]   | {delta:+.4f}"
        )
    print("=" * 75)
    print(f"Decision: {verdict} (AUC(10s)={auc_10:.4f} >= 0.62, AUC(30s)={auc_30:.4f} >= 0.70)\n")

    # Save outputs/h1/g1_result.json
    g1_out_path = out_h1 / "g1_result.json"
    result_data = {
        "rule": (
            "pass iff AUC(10 s) >= 0.62 and AUC(30 s) >= 0.70 "
            "(shoulder, cross-speaker surrogate as in H0)"
        ),
        "verdict": verdict,
        "n_speakers": len(sampled_speakers),
        "sampled_speakers": sampled_speakers,
        "n_units": len(units),
        "reencoded_480p": res_g1_win,
        "native_h0": res_h0_win,
        "cpu_elapsed_s": cpu_elapsed,
        "workers": workers,
    }
    with open(g1_out_path, "w", encoding="utf-8") as f:
        json.dump(result_data, f, indent=2)
    log.info("Saved Gate G1 result to %s", g1_out_path)

    return result_data


def cmd_gate_g2(args: argparse.Namespace) -> dict[str, Any]:
    """Execute Gate G2: within-speaker audio swap study on H0 test signals (§A5)."""
    cfg = _load_cfg()
    seed = int(cfg.get("seed", 42))

    h0_sel_path = Path(cfg["paths"]["outputs"]) / "h0" / "selection.csv"
    h0_parts_dir = Path(cfg["paths"]["outputs"]) / "h0" / "parts"
    h0_signals_dir = Path(cfg["paths"]["signals"]) / "hdtf"

    out_h1 = Path(cfg["paths"]["outputs"]) / "h1"
    out_h1.mkdir(parents=True, exist_ok=True)

    sel_df = pd.read_csv(h0_sel_path)
    test_clips = sel_df[sel_df["role"] == "test"]
    spk_map = test_clips.set_index("clip_id")["speaker"].to_dict()

    # Load H0 test parts
    h0_parts = []
    for p in glob.glob(str(h0_parts_dir / "*.json")):
        if p.endswith("_cuts.json"):
            continue
        try:
            with open(p, encoding="utf-8") as f:
                pdata = json.load(f)
            if pdata.get("status") == "ok" and pdata.get("clip_id") in spk_map:
                h0_parts.append(pdata)
        except Exception:
            pass

    print("\n========================================================")
    print("PLAN_03 Part A §A5 — Gate G2 (Simulated F1 Within-Speaker Swap)")
    print("========================================================")
    print(f"H0 test parts: {len(h0_parts)} across {len(set(spk_map.values()))} speakers")

    sub_data = []
    for p in h0_parts:
        cid = p["clip_id"]
        sub_id = p["sub_id"]
        spk = spk_map[cid]
        sf = h0_signals_dir / clip_file_name(sub_id)
        if not sf.exists():
            continue
        sig = load_signals(sf)
        r_sh = sig["shoulder_motion"]
        sub_start = float(p["start_s"])
        evs = p.get("events", [])
        ev_idx = [int(round((ev["onset_s"] - sub_start) * 10)) for ev in evs]
        ev_idx = [i for i in ev_idx if 0 <= i < len(r_sh)]
        sub_data.append({
            "speaker": spk,
            "sub_id": sub_id,
            "r_shoulder": r_sh,
            "events": ev_idx,
        })

    t0 = time.perf_counter()
    res_g2 = compute_within_speaker_study(
        sub_data,
        windows_s=[8, 10, 15, 30],
        n_boot=2000,
        seed=seed,
        motion_key="r_shoulder",
    )
    elapsed = round(time.perf_counter() - t0, 2)

    print(f"\nGate G2 results computed in {elapsed}s:")
    print(f"{'L':<6} | {'AUC':<8} | {'95% CI':<24} | {'N Pairs':<8} | {'Coverage1':<10}")
    print("-" * 65)
    for L in [8, 10, 15, 30]:
        v = res_g2["by_L"][L]
        ci_str = f"[{v['auc_ci_lower']:.4f}, {v['auc_ci_upper']:.4f}]"
        print(
            f"{L}s     | {v['auc']:.4f}   | {ci_str:<24} | "
            f"{v['n_pairs']:<8} | {v['coverage1']:.4f}"
        )
    print("=" * 65)

    g2_out_path = out_h1 / "g2_within_speaker.json"
    result_data = {
        "description": (
            "Simulated F1 within-speaker audio swap study on H0 test signals "
            "(|a - b| >= 2 windows)"
        ),
        "seed": seed,
        "n_speakers": len(set(spk_map.values())),
        "n_subsegments": len(sub_data),
        "elapsed_s": elapsed,
        "by_L": res_g2["by_L"],
    }
    with open(g2_out_path, "w", encoding="utf-8") as f:
        json.dump(result_data, f, indent=2)
    log.info("Saved Gate G2 result to %s", g2_out_path)

    return result_data


def cmd_export_real(args: argparse.Namespace) -> dict[str, Any]:
    """Export W30/W15 real windows per encode spec to outputs/h1/real/ (§A6)."""
    cfg = _load_cfg()
    manifest_dir = Path(cfg["paths"]["manifests"])
    sidecar_path = manifest_dir / "hdtf_segments.csv"

    out_h1 = Path(cfg["paths"]["outputs"]) / "h1"
    windows_path = Path(args.windows) if getattr(args, "windows", None) else out_h1 / "windows.csv"
    out_dir = Path(args.out_dir) if getattr(args, "out_dir", None) else out_h1 / "real"
    encode_spec_path = out_h1 / "encode_spec.yaml"
    repo_root = Path(__file__).resolve().parent.parent

    if not windows_path.exists():
        raise FileNotFoundError(f"windows.csv not found at {windows_path}")

    df_windows = pd.read_csv(windows_path)
    log.info("Starting real windows export: %d windows -> %s", len(df_windows), out_dir)

    t0 = time.perf_counter()
    res = export_real_dataset(
        windows_df=df_windows,
        sidecar_csv_path=sidecar_path,
        out_dir=out_dir,
        encode_spec_path=encode_spec_path,
        repo_root=repo_root,
        workers=args.workers,
        force=args.force,
    )
    elapsed = round(time.perf_counter() - t0, 2)

    print("\n========================================================")
    print("PLAN_03 Part A §A6 — Real-Window Export")
    print("========================================================")
    print(f"Total windows: {res['n_total']}")
    print(f"Exported: {res['n_exported']}")
    print(f"Skipped (cached): {res['n_skipped']}")
    print(f"Failed: {res['n_failed']}")
    if res.get("failures"):
        print("\nFailure details:")
        for f in res["failures"][:20]:
            print(f"  - {f.get('window_id')}: {f.get('error')}")
    print(f"Elapsed: {elapsed}s")
    print("========================================================")
    return res


def cmd_make_jobs(args: argparse.Namespace) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Generate jobs manifest for fake generation (§A6)."""
    cfg = _load_cfg()
    seed = int(cfg.get("seed", 42))

    out_h1 = Path(cfg["paths"]["outputs"]) / "h1"
    windows_path = Path(args.windows) if getattr(args, "windows", None) else out_h1 / "windows.csv"
    if not windows_path.exists():
        raise FileNotFoundError(f"windows.csv not found at {windows_path}")

    df_windows = pd.read_csv(windows_path)

    if getattr(args, "preview", False):
        out_target_dir = out_h1 / "preview"
    else:
        out_target_dir = out_h1

    out_target_dir.mkdir(parents=True, exist_ok=True)
    out_jobs_csv = out_target_dir / "jobs.csv"
    out_summary_json = out_target_dir / "jobs_summary.json"
    tts_texts_path = out_target_dir / "tts_texts.csv"

    # Also ensure outputs/h1/tts_texts.csv exists if running in preview
    if getattr(args, "preview", False) and not (out_h1 / "tts_texts.csv").exists():
        generate_tts_texts(out_h1 / "tts_texts.csv")

    df_jobs, summary = generate_jobs(
        windows_df=df_windows,
        tts_texts_path=tts_texts_path,
        seed=seed,
    )

    write_jobs_manifest(
        jobs_df=df_jobs,
        summary=summary,
        out_jobs_csv=out_jobs_csv,
        out_summary_json=out_summary_json,
    )

    print("\n========================================================")
    mode_str = "PREVIEW " if getattr(args, "preview", False) else ""
    print(f"PLAN_03 Part A §A6 — {mode_str}Job Manifest Generation")
    print("========================================================")
    print(f"Total jobs created: {summary['total_jobs']}")
    print("\nCounts by Type x Split:")
    ct = summary["counts_by_type_and_split"]
    print(f"{'Type':<8} | {'train':<8} | {'val':<8} | {'test':<8} | {'Total':<8}")
    print("-" * 48)
    for t in ["F1", "F2", "F3", "total"]:
        print(
            f"{t:<8} | {ct[t]['train']:<8} | {ct[t]['val']:<8} | "
            f"{ct[t]['test']:<8} | {ct[t]['total']:<8}"
        )
    print("-" * 48)
    print("\nSkipped speakers:")
    print(f"  F1 (< 2 windows): {summary['speakers_skipped']['F1_less_than_2_windows']}")
    print(f"  F2 (< 2 windows): {summary['speakers_skipped']['F2_less_than_2_windows']}")
    print(
        f"  F3 (non-test split): {summary['speakers_skipped']['F3_non_test_split_count']} speakers"
    )

    gpu = summary["gpu_hours_estimate"]
    print("\nEstimated GPU Hours:")
    print(f"  F1 (MuseTalk):      {gpu['F1_hours']:.2f} h")
    print(f"  F2 (F5-TTS+Muse):   {gpu['F2_hours']:.2f} h")
    print(
        f"  F3 (InfiniteTalk):  {gpu['F3_hours_mid']:.2f} h "
        f"(range: {gpu['F3_hours_min']:.2f} - {gpu['F3_hours_max']:.2f} h)"
    )
    print(
        f"  TOTAL:              {gpu['total_hours_mid']:.2f} h "
        f"(range: {gpu['total_hours_min']:.2f} - {gpu['total_hours_max']:.2f} h)"
    )
    print(f"\nSaved jobs manifest to {out_jobs_csv}")
    print(f"Saved summary to {out_summary_json}")
    print("========================================================")

    return df_jobs, summary


def cmd_make_packs(
    args: argparse.Namespace,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Partition fakegen jobs into demo and 3 balanced packs (§PLAN_03)."""
    cfg = _load_cfg()
    repo_root = Path(__file__).resolve().parent.parent

    jobs_path = (
        Path(args.jobs) if args.jobs else repo_root / "outputs" / "h1" / "jobs.csv"
    )
    if not jobs_path.exists():
        raise FileNotFoundError(f"Jobs manifest not found at {jobs_path}")

    pricing_path = (
        Path(args.pricing)
        if args.pricing
        else repo_root / "configs" / "pack_pricing.yaml"
    )
    pricing = load_pack_pricing(pricing_path)

    mode = args.mode if args.mode else str(pricing.get("default_mode", "A"))
    seed = args.seed if args.seed is not None else int(cfg.get("seed", 42))
    out_dir = (
        Path(args.out_dir) if args.out_dir else repo_root / "outputs" / "h1" / "packs"
    )

    log.info("Loading jobs manifest from %s", jobs_path)
    df_jobs = pd.read_csv(jobs_path)

    log.info(
        "Partitioning %d jobs into packs (mode %s, seed %d)...",
        len(df_jobs),
        mode,
        seed,
    )
    separate_f3 = getattr(args, "separate_f3", False)
    packs, summary = partition_jobs_into_packs(
        df_jobs, pricing=pricing, mode=mode, seed=seed, separate_f3=separate_f3
    )

    write_packs(packs, summary, out_dir)

    print("\n==================== PACKS SUMMARY ====================")
    print(f"Mode: {summary['mode']}")
    print(f"Total jobs: {summary['total_jobs']}")
    print(
        f"Total GPU hours: {summary['summary_all_packs']['total_gpu_hours']:.3f} h"
    )
    print(f"Total USD: ${summary['summary_all_packs']['total_usd']:.4f}")
    print("-" * 56)
    for pname in packs.keys():
        pinfo = summary["packs"][pname]
        print(
            f"{pname:<10s}: {pinfo['total_jobs']:3d} jobs, "
            f"{pinfo['total_gpu_hours']:6.3f} h, "
            f"${pinfo['total_usd']:6.4f}"
        )
        for t in ["F1", "F2", "F3"]:
            tinfo = pinfo["by_type"][t]
            print(
                f"   {t}: {tinfo['jobs']:3d} jobs, "
                f"{tinfo['gpu_hours']:6.3f} h, "
                f"${tinfo['usd']:6.4f}"
            )
    print("=" * 56)
    print(f"Packs written to {out_dir}")
    return packs, summary


def cmd_pilot_p3(args: argparse.Namespace) -> dict[str, Any]:
    """Execute pilot-p3 check on InfiniteTalk F3 video vs real W15."""
    from respsync.prep import run_pilot_p3

    print("\n========================================================")
    print("PLAN_03 Part C — Pilot P3 Check (InfiniteTalk F3)")
    print("========================================================")
    print(f"Fake MP4:  {args.fake}")
    print(f"Real MP4:  {args.real}")
    print(f"Window ID: {args.window_id}")
    print(f"Geom JSON: {args.geom}")

    res = run_pilot_p3(
        fake_path=args.fake,
        real_path=args.real,
        window_id=args.window_id,
        geom_path=args.geom,
        out_json_path=getattr(args, "out", None),
        encode_geom_json_path=getattr(args, "encode_geom_json", None),
    )

    ev = res["events"]
    geom = res["geometry"]
    met = res["metrics"]

    print("\n--- Events ---")
    print(f"  Real events: {ev['n_real']}, Fake events: {ev['n_fake']}")
    print(
        f"  Matched within 0.1s: {ev['n_matched_within_0_1s']} "
        f"(fraction: {ev['match_fraction']:.1%})"
    )

    print("\n--- Geometry ---")
    print(
        f"  Real shoulder boxes: L={geom['real_boxes']['left']}, "
        f"R={geom['real_boxes']['right']}"
    )
    print(
        f"  Fake shoulder boxes: L={geom['fake_boxes']['left']}, "
        f"R={geom['fake_boxes']['right']}"
    )
    print(f"  Analytic zoom: {geom['analytic_zoom']:.4f}")
    if geom["estimated_scale"] is not None:
        print(f"  Estimated scale (frame 0): {geom['estimated_scale']:.4f}")
    else:
        print("  Estimated scale (frame 0): N/A (insufficient features)")

    print("\n--- Metrics ---")
    print(f"  Mean S (Real): {met['mean_S_real']}")
    print(f"  Mean S (Fake): {met['mean_S_fake']}")
    print(f"  Pearson r(real, fake): {met['pearson_r']:.4f}")
    print("========================================================")
    return res


def cmd_box_guard(args: argparse.Namespace) -> None:
    """Apply macroblock subtitle guard to shoulder boxes; write shoulder_boxes_480.csv."""
    cfg = _load_cfg()

    out_h1 = Path(cfg["paths"]["outputs"]) / "h1"
    windows_path = Path(getattr(args, "windows", None) or (out_h1 / "windows.csv"))
    hdtf_seg_path = Path(cfg["paths"]["manifests"]) / "hdtf_segments.csv"
    sub_chk_dir = Path(cfg["paths"]["outputs"]) / "hdtf_subtitle_check"
    subtitle_marks_path = sub_chk_dir / "subtitle_marks.csv"
    out_csv = out_h1 / "shoulder_boxes_480.csv"

    print("\n========================================================")
    print("PLAN_03 box-guard -- macroblock subtitle guard (854x480)")
    print("========================================================")

    # Load inputs
    if not windows_path.exists():
        log.error("windows.csv not found at %s", windows_path)
        sys.exit(1)
    df_win = pd.read_csv(windows_path)
    print(f"Loaded {len(df_win)} windows from {windows_path}")

    if not hdtf_seg_path.exists():
        log.error("hdtf_segments.csv not found at %s", hdtf_seg_path)
        sys.exit(1)
    df_seg = pd.read_csv(hdtf_seg_path)
    # Build clip_id -> (native_w, native_h)
    native_dims: dict[str, tuple[int, int]] = {}
    for _, row in df_seg.iterrows():
        cid = str(row["clip_id"])
        try:
            w = int(float(row["width"]))
            h = int(float(row["height"]))
            if w > 0 and h > 0:
                native_dims[cid] = (w, h)
        except (ValueError, TypeError):
            pass
    print(f"Loaded native dims for {len(native_dims)} clips")

    # Load subtitle marks (parsed by existing function)
    sub_marks = parse_subtitle_marks(subtitle_marks_path)
    print(f"Loaded {len(sub_marks)} subtitle marks")

    # Read unclipped height from subtitle_marks.csv: shoulder_box_y_bottom - shoulder_box_y_top
    unclipped_h_by_clip: dict[str, float] = {}
    if subtitle_marks_path.exists():
        df_sub_marks = pd.read_csv(subtitle_marks_path)
        for _, r in df_sub_marks.iterrows():
            cid = str(r["clip_id"]).strip()
            try:
                y_top = float(r["shoulder_box_y_top"])
                y_bot = float(r["shoulder_box_y_bottom"])
                if y_bot > y_top:
                    unclipped_h_by_clip[cid] = y_bot - y_top
            except (ValueError, TypeError):
                pass

    # Build clip_id -> subtitle_top_y from marks (only 'overlap' with a valid top_y)
    subtitle_top_by_clip: dict[str, float] = {}
    for cid, m in sub_marks.items():
        if m["verdict"] == "overlap" and m["subtitle_top_y"] is not None:
            subtitle_top_by_clip[cid] = float(m["subtitle_top_y"])

    # --- Process every window ---
    rows: list[dict] = []
    n_guarded = 0
    n_degenerate = 0
    cut_px_values: list[int] = []

    for _, win in df_win.iterrows():
        window_id = str(win["window_id"])
        clip_id = str(win["clip_id"])
        subtitle_clipped = int(win.get("subtitle_clipped", 0))

        raw_l = win.get("shoulder_box_L")
        raw_r = win.get("shoulder_box_R")
        box_l_native = str(raw_l) if pd.notna(raw_l) and str(raw_l) != "nan" else None
        box_r_native = str(raw_r) if pd.notna(raw_r) and str(raw_r) != "nan" else None

        # Look up native dims
        dims = native_dims.get(clip_id)
        if dims is None:
            log.error("Missing native dimensions for clip_id %s (window %s)", clip_id, window_id)
            sys.exit(1)
        native_w, native_h = dims
        if native_h <= 0 or native_w <= 0:
            log.error(
                "Invalid non-positive native dims (%dx%d) for clip_id %s",
                native_w,
                native_h,
                clip_id,
            )
            sys.exit(1)

        tw = int(2 * round(native_w * 480 / (native_h * 2)))
        tw = max(2, tw)

        # Map native boxes -> target_w x 480 space
        box_l_480 = map_shoulder_box_native_to_854_480(
            box_l_native, native_w, native_h, target_w=tw
        )
        box_r_480 = map_shoulder_box_native_to_854_480(
            box_r_native, native_w, native_h, target_w=tw
        )

        guard_applied = 0
        cut_px = 0

        if subtitle_clipped == 1:
            top_y = subtitle_top_by_clip.get(clip_id)
            if top_y is not None and native_h > 0:
                # Check for degenerate guard (new_h < 2)
                limit = math.floor(top_y * 480 / native_h / 16) * 16 - 4
                is_degen = False
                for b_cand in (box_l_480, box_r_480):
                    if b_cand:
                        bp = [int(p) for p in b_cand.split(":")]
                        if (bp[3] + bp[1]) > limit and (limit - bp[3]) < 2:
                            is_degen = True
                            break
                if is_degen:
                    log.warning("Degenerate guard (new_h < 2) for window %s", window_id)
                    n_degenerate += 1

                # Apply guard to left box
                if box_l_480 is not None:
                    new_l, cut_l = guard_box_480_below_subtitle(
                        box_l_480, top_y, native_h
                    )
                else:
                    new_l, cut_l = box_l_480, 0
                # Apply guard to right box
                if box_r_480 is not None:
                    new_r, cut_r = guard_box_480_below_subtitle(
                        box_r_480, top_y, native_h
                    )
                else:
                    new_r, cut_r = box_r_480, 0

                cut_px = max(cut_l, cut_r)
                if cut_px > 0:
                    guard_applied = 1
                    n_guarded += 1
                    cut_px_values.append(cut_px)

                box_l_480 = new_l
                box_r_480 = new_r

        # frac_of_full_box = guarded height / unclipped height from subtitle_marks, NaN if no mark
        h_480 = None
        if box_l_480:
            h_480 = int(box_l_480.split(":")[1])
        elif box_r_480:
            h_480 = int(box_r_480.split(":")[1])

        if clip_id in unclipped_h_by_clip and h_480 is not None and native_h > 0:
            unclipped_480 = unclipped_h_by_clip[clip_id] * (480.0 / native_h)
            if unclipped_480 > 0:
                frac_of_full_box = round(h_480 / unclipped_480, 4)
            else:
                frac_of_full_box = float("nan")
        else:
            frac_of_full_box = float("nan")

        rows.append({
            "window_id": window_id,
            "box_L_480": box_l_480 if box_l_480 is not None else "",
            "box_R_480": box_r_480 if box_r_480 is not None else "",
            "guard_applied": guard_applied,
            "cut_px": cut_px,
            "frac_of_full_box": frac_of_full_box,
        })

    df_out = pd.DataFrame(rows, columns=[
        "window_id", "box_L_480", "box_R_480", "guard_applied", "cut_px", "frac_of_full_box"
    ])
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(out_csv, index=False)
    print(f"\nWrote {len(df_out)} rows to {out_csv}")

    # --- Print summary ---
    print(f"\nn guarded: {n_guarded}")
    print(f"n degenerate: {n_degenerate}")
    if cut_px_values:
        import numpy as np

        print(f"cut_px median: {int(np.median(cut_px_values))}, max: {max(cut_px_values)}")
    else:
        print("cut_px median: N/A, max: N/A")

    # Windows with frac_of_full_box < 0.4 by split
    frac_mask = df_out["frac_of_full_box"] < 0.4
    if frac_mask.any():
        print("\nWindows with frac_of_full_box < 0.40 (by split):")
        # Join split column from df_win
        df_merged = df_out[frac_mask].merge(
            df_win[["window_id", "split"]], on="window_id", how="left"
        )
        split_counts = df_merged.groupby("split", dropna=False).size()
        for spl, cnt in split_counts.items():
            print(f"  {spl}: {cnt}")
    else:
        print("\nNo windows with frac_of_full_box < 0.40")

    print("========================================================")


def main() -> None:
    parser = argparse.ArgumentParser(description="H1 prep CLI")
    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    # select
    subparsers.add_parser("select", help="Build extended pool and windows")

    # gate-g1
    g1_parser = subparsers.add_parser("gate-g1", help="Gate G1 encode spec check (§A4)")
    g1_parser.add_argument("--workers", type=int, default=4, help="Number of worker processes")
    g1_parser.add_argument("--force", action="store_true", help="Force re-extraction")

    # gate-g2
    subparsers.add_parser("gate-g2", help="Gate G2 simulated F1 within-speaker swap (§A5)")

    # export-real
    er_parser = subparsers.add_parser("export-real", help="Export real windows per spec (§A6)")
    er_parser.add_argument("--workers", type=int, default=4, help="Number of worker processes")
    er_parser.add_argument("--force", action="store_true", help="Force re-export")
    er_parser.add_argument("--windows", type=str, default=None, help="Path to windows.csv")
    er_parser.add_argument("--out-dir", type=str, default=None, help="Output directory")

    # make-jobs
    mj_parser = subparsers.add_parser("make-jobs", help="Generate fakegen jobs manifest (§A6)")
    mj_parser.add_argument(
        "--preview", action="store_true", help="Preview mode (outputs/h1/preview)"
    )
    mj_parser.add_argument("--windows", type=str, default=None, help="Path to windows.csv")

    # make-packs
    mp_parser = subparsers.add_parser(
        "make-packs", help="Partition jobs into packs (§PLAN_03)"
    )
    mp_parser.add_argument("--jobs", type=str, default=None, help="Path to jobs.csv")
    mp_parser.add_argument(
        "--pricing", type=str, default=None, help="Path to pack_pricing.yaml"
    )
    mp_parser.add_argument(
        "--mode",
        type=str,
        choices=["A", "B"],
        default=None,
        help="GPU assignment mode (A or B)",
    )
    mp_parser.add_argument(
        "--out-dir", type=str, default=None, help="Output directory for packs"
    )
    mp_parser.add_argument("--seed", type=int, default=None, help="RNG seed")
    mp_parser.add_argument(
        "--separate-f3",
        action="store_true",
        help="Separate all F3 jobs into pack_f3.csv and partition only F1/F2 into packs 1..3",
    )

    # pilot-p3
    p3_parser = subparsers.add_parser(
        "pilot-p3", help="Run Pilot P3 check on InfiniteTalk F3 video"
    )
    p3_parser.add_argument("--fake", type=str, required=True, help="Path to fake mp4")
    p3_parser.add_argument("--real", type=str, required=True, help="Path to real w15 mp4")
    p3_parser.add_argument(
        "--window-id", type=str, required=True, help="Window ID from windows.csv"
    )
    p3_parser.add_argument(
        "--geom", type=str, required=True, help="Path to done/<job_id>.json"
    )
    p3_parser.add_argument(
        "--encode-geom-json",
        type=str,
        default=None,
        help="Optional path to JSON containing encode_geom if not present in --geom",
    )
    p3_parser.add_argument(
        "--out", type=str, default=None, help="Output JSON path (optional)"
    )

    # box-guard
    bg_parser = subparsers.add_parser(
        "box-guard",
        help="Apply macroblock subtitle guard to shoulder boxes; write shoulder_boxes_480.csv",
    )
    bg_parser.add_argument(
        "--windows",
        type=str,
        default=None,
        help="Path to windows.csv (default: outputs/h1/windows.csv)",
    )

    args = parser.parse_args()

    if args.subcommand == "select":
        cmd_select(args)
    elif args.subcommand == "gate-g1":
        cmd_gate_g1(args)
    elif args.subcommand == "gate-g2":
        cmd_gate_g2(args)
    elif args.subcommand == "export-real":
        cmd_export_real(args)
    elif args.subcommand == "make-jobs":
        cmd_make_jobs(args)
    elif args.subcommand == "make-packs":
        cmd_make_packs(args)
    elif args.subcommand == "pilot-p3":
        cmd_pilot_p3(args)
    elif args.subcommand == "box-guard":
        cmd_box_guard(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

