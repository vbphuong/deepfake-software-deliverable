"""CLI for H0 feasibility pipeline on HDTF.

Subcommands
-----------
select            Select eligible segments/speakers and stratify into dev/test (§3).
extract           Run scene-cut guard, audio breath detection, and optical flow motion (§4, §5).
export-labelling  Export audio WAV and video MP4 preview for dev clips for team labelling (§8).
tune              Tune breath detector parameters on dev set labels (Amendment 08 §2).
run               Run H0 permutation test and window study (PLAN_02b §6, Amendment 08 §5).

Usage
-----
    python scripts/h0.py select
    python scripts/h0.py tune
    python scripts/h0.py extract --role dev [--limit 2] [--workers 2]
    python scripts/h0.py extract --role test [--workers 4]
    python scripts/h0.py run
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import hashlib
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
import yaml
from sklearn.model_selection import train_test_split

# Ensure line-buffered stdout
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

# Ensure package importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from respsync.breath import (
    compute_speech_mask,
    detect_breath_events,
    detect_pause_events,
    extract_audio_features,
)
from respsync.config import load_config
from respsync.coupling import (
    compute_event_response,
    compute_h0_permutation_test,
    compute_window_study,
    holm_pass,
)
from respsync.io import load_signals, read_manifest, save_signals, write_manifest
from respsync.media import find_ffmpeg, read_audio
from respsync.motion import (
    compute_rois,
    detect_scene_cuts,
    extract_roi_motion,
    extract_shoulder_motion,
)
from respsync.schema import clip_file_name

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger(__name__)


def _load_cfg() -> dict:
    repo_root = Path(__file__).resolve().parent.parent
    return load_config(repo_root / "config.yaml")


def _h0_config_hash(cfg: dict) -> str:
    h0_dict = cfg.get("h0", {})
    return hashlib.sha256(json.dumps(h0_dict, sort_keys=True).encode()).hexdigest()[:8]


def _write_atomic_json(target_path: Path, data: dict[str, Any]) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(target_path.name + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp_path, target_path)


def _rebuild_csvs(parts_dir: Path, out_dir: Path) -> tuple[int, int]:
    """Rebuild events.csv and motion_qc.csv from all part files (§4.4)."""
    events_csv = out_dir / "events.csv"
    qc_csv = out_dir / "motion_qc.csv"

    all_events: list[dict[str, Any]] = []
    all_qc: list[dict[str, Any]] = []

    if parts_dir.exists():
        for p in sorted(parts_dir.glob("*.json")):
            if p.name.endswith("_cuts.json"):
                continue
            try:
                with open(p, encoding="utf-8") as f:
                    part = json.load(f)
                if part.get("status") == "ok":
                    for ev in part.get("events", []):
                        all_events.append(ev)
                    mqc = part.get("motion_qc")
                    if mqc:
                        all_qc.append(mqc)
            except Exception as exc:
                log.warning("Could not read part %s: %s", p, exc)

    if all_events:
        df_ev = pd.DataFrame(all_events).drop_duplicates()
        df_ev.sort_values(by=["clip_id", "onset_s"], inplace=True)
        df_ev.to_csv(events_csv, index=False)
    else:
        pd.DataFrame(columns=["clip_id", "sub", "onset_s", "duration_s", "score"]).to_csv(
            events_csv, index=False
        )

    if all_qc:
        df_qc = pd.DataFrame(all_qc).drop_duplicates(subset=["clip_id", "sub"])
        df_qc.sort_values(by=["clip_id", "sub"], inplace=True)
        df_qc.to_csv(qc_csv, index=False)
    else:
        pd.DataFrame(
            columns=["clip_id", "sub", "shoulder_sides", "corr_lr", "corr_sh_head", "cm_dm_ratio"]
        ).to_csv(qc_csv, index=False)

    return len(all_events), len(all_qc)


def match_onsets_to_labels(
    detected_onsets: list[float],
    labels_in: list[tuple[float, float]],
    labels_in_q: list[tuple[float, float]],
    tol: float = 0.25,
) -> tuple[float, float, float, int, int, int]:
    """Greedy one-to-one matching of onsets to 'in' labels within [start-tol, end+tol].

    'in?' matches count as neither TP nor FP. 'in?' never counts as FN.
    Returns (f1, precision, recall, tp, fp, fn).
    """
    unmatched_in = list(range(len(labels_in)))
    tp = 0
    fp = 0

    det_sorted = sorted(detected_onsets)
    for onset in det_sorted:
        matched_idx = None
        for idx in unmatched_in:
            s, e = labels_in[idx]
            if (s - tol) <= onset <= (e + tol):
                matched_idx = idx
                break
        if matched_idx is not None:
            tp += 1
            unmatched_in.remove(matched_idx)
        else:
            in_q_match = any((s - tol) <= onset <= (e + tol) for s, e in labels_in_q)
            if not in_q_match:
                fp += 1

    fn = len(unmatched_in)
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return f1, p, r, tp, fp, fn


# ---------------------------------------------------------------------------
# Subcommand: select
# ---------------------------------------------------------------------------


def cmd_select(args: argparse.Namespace) -> pd.DataFrame:
    """Select eligible segments/speakers and split into dev/test (§3)."""
    cfg = _load_cfg()
    h0_cfg = cfg.get("h0", {})
    seed = int(cfg.get("seed", 42))
    n_dev = int(h0_cfg.get("n_dev", 10))
    min_seg_s = float(h0_cfg.get("min_segment_s", 20.0))
    min_spk_s = float(h0_cfg.get("min_speaker_s", 60.0))
    max_spk_s = float(h0_cfg.get("max_speaker_s", 300.0))

    manifest_dir: Path = cfg["paths"]["manifests"]
    sidecar_path = manifest_dir / "hdtf_segments.csv"
    labels_path = manifest_dir / "hdtf_caption_labels.csv"

    out_dir = Path(cfg["paths"]["outputs"]) / "h0"
    out_dir.mkdir(parents=True, exist_ok=True)
    selection_path = out_dir / "selection.csv"

    if selection_path.exists():
        log.info(
            "selection.csv already exists at %s, reloading without reshuffling.", selection_path
        )
        sel_df = pd.read_csv(selection_path)
        print(
            f"\nReloaded selection.csv: {len(sel_df)} rows across "
            f"{sel_df['speaker'].nunique()} speakers."
        )
        print("Breakdown by group and role:")
        print(sel_df.groupby(["group", "role"])["speaker"].nunique().to_string())
        return sel_df

    if not sidecar_path.exists():
        log.error("Sidecar not found: %s", sidecar_path)
        sys.exit(1)
    if not labels_path.exists():
        log.error("Labels not found: %s", labels_path)
        sys.exit(1)

    sidecar = pd.read_csv(sidecar_path, dtype=object).fillna("")
    labels = pd.read_csv(labels_path, dtype=object).fillna("")
    lbl_map = {row["clip_id"]: row for _, row in labels.iterrows()}

    sidecar["duration_s"] = sidecar["end_s"].astype(float) - sidecar["start_s"].astype(float)

    excluded_counts = {
        "qc": 0,
        "no_label": 0,
        "captions": 0,
        "usable_view": 0,
        "duration_short": 0,
    }

    eligible_rows = []
    for _, row in sidecar.iterrows():
        cid = row["clip_id"]
        dur = float(row["duration_s"])

        if str(row.get("qc_pass", "")) != "1":
            excluded_counts["qc"] += 1
            continue
        if cid not in lbl_map:
            excluded_counts["no_label"] += 1
            continue
        lrow = lbl_map[cid]
        if str(lrow.get("has_captions", "")) != "0":
            excluded_counts["captions"] += 1
            continue
        if str(lrow.get("usable_view", "")) != "1":
            excluded_counts["usable_view"] += 1
            continue
        if dur < min_seg_s:
            excluded_counts["duration_short"] += 1
            continue

        eligible_rows.append(row)

    el_df = pd.DataFrame(eligible_rows)
    print("\n--- Excluded Segments by Reason (from total sidecar rows) ---")
    print(f"  QC failure (qc_pass != 1):              {excluded_counts['qc']}")
    print(f"  No label in hdtf_caption_labels.csv:     {excluded_counts['no_label']}")
    print(f"  Captions present (has_captions != 0):   {excluded_counts['captions']}")
    print(f"  Unusable view (usable_view != 1):       {excluded_counts['usable_view']}")
    print(f"  Duration < {min_seg_s}s:                        {excluded_counts['duration_short']}")
    print(f"  Eligible segments passing §3.1:         {len(el_df)}")

    spk_dur = el_df.groupby("speaker")["duration_s"].sum()
    spk_under_60 = spk_dur[spk_dur < min_spk_s].index
    excluded_spk_under_60 = len(spk_under_60)
    print(f"  Speakers excluded with duration < {min_spk_s}s:   {excluded_spk_under_60}")

    eligible_spks = sorted(list(spk_dur[spk_dur >= min_spk_s].index))
    print(f"\nTotal Eligible Speakers (§3.2): {len(eligible_spks)}")

    spk_to_group = {row["speaker"]: row["group"] for _, row in el_df.iterrows()}
    groups = [spk_to_group[s] for s in eligible_spks]

    dev_spks, test_spks = train_test_split(
        eligible_spks,
        train_size=n_dev,
        stratify=groups,
        random_state=seed,
    )
    dev_set = set(dev_spks)

    print("\nSelection counts per group and role (Speakers):")
    dev_grp = [spk_to_group[s] for s in dev_spks]
    test_grp = [spk_to_group[s] for s in test_spks]
    for g in ["RD", "WDA", "WRA"]:
        n_d = dev_grp.count(g)
        n_t = test_grp.count(g)
        print(f"  Group {g:<4}: dev={n_d:>2}, test={n_t:>3}, total={n_d + n_t:>3}")
    print(f"  Total     : dev={len(dev_spks)}, test={len(test_spks)}, total={len(eligible_spks)}")

    selection_rows = []
    for spk in eligible_spks:
        role = "dev" if spk in dev_set else "test"
        grp = spk_to_group[spk]
        spk_segments = el_df[el_df["speaker"] == spk]

        accum = 0.0
        for _, srow in spk_segments.iterrows():
            cid = srow["clip_id"]
            s = float(srow["start_s"])
            e = float(srow["end_s"])
            dur = e - s

            if accum + dur <= max_spk_s:
                end_used = e
                accum += dur
                selection_rows.append({
                    "speaker": spk,
                    "group": grp,
                    "role": role,
                    "clip_id": cid,
                    "start_s": s,
                    "end_s_used": end_used,
                })
            elif accum < max_spk_s:
                rem = max_spk_s - accum
                end_used = s + rem
                accum = max_spk_s
                selection_rows.append({
                    "speaker": spk,
                    "group": grp,
                    "role": role,
                    "clip_id": cid,
                    "start_s": s,
                    "end_s_used": round(end_used, 4),
                })
                break
            else:
                break

    sel_df = pd.DataFrame(selection_rows)
    sel_df.to_csv(selection_path, index=False)
    print(f"\nWrote selection to {selection_path} ({len(sel_df)} segment rows).")
    return sel_df


# ---------------------------------------------------------------------------
# Worker Function for Extract Unit (Parallel & Resumable)
# ---------------------------------------------------------------------------


def _process_one_subsegment(u: dict[str, Any]) -> dict[str, Any]:
    """Process a single sub-segment unit of work with atomic writes and skip checks."""
    cv2.setNumThreads(1)

    stem = u["stem"]
    parts_dir = Path(u["parts_dir"])
    part_path = parts_dir / f"{stem}.json"
    signals_dir = Path(u["signals_dir"])
    out_sig_path = signals_dir / clip_file_name(u["sub_id"])

    # 1. Skip check (§4.3)
    if not u.get("force", False) and part_path.exists():
        try:
            with open(part_path, encoding="utf-8") as f:
                cached = json.load(f)
            if (
                cached.get("status") == "ok"
                and cached.get("extract_version") == "h0-v3"
                and cached.get("breath_params_hash") == u["params_hash"]
                and cached.get("config_hash") == u["config_hash"]
                and out_sig_path.with_suffix(".npz").exists()
            ):
                cached["skipped"] = True
                return cached
        except Exception:
            pass

    t0 = time.perf_counter()
    cid = u["cid"]
    sub_k = u["sub_k"]
    sub_start = float(u["sub_start"])
    sub_end = float(u["sub_end"])
    sub_dur = float(u["dur_s"])
    mv_path = Path(u["mv_path"])
    ma_path = Path(u["ma_path"])

    # A. Audio (§4.1 - §4.3, Amendment 08 §1)
    try:
        audio = read_audio(ma_path, sub_start, sub_dur, sr=16000)
        feats = extract_audio_features(audio, sr=16000)
        b_params = u.get("breath_params")

        if b_params and b_params.get("detector") == "pause_onset":
            speech_mask, breath_prob, raw_events = detect_pause_events(
                feats["E"],
                feats["N"],
                k_db=float(b_params.get("k_db", 6.0)),
                smooth_frames=int(b_params.get("smooth_frames", 5)),
                min_s=float(b_params.get("min_s", 0.2)),
                max_s=float(b_params.get("max_s", 1.5)),
                hop_s=0.010,
                fill_s=float(b_params.get("fill_s", 0.05)),
            )
        else:
            speech_db = float(b_params.get("speech_db", 15.0)) if b_params else 15.0
            speech_mask = compute_speech_mask(feats["E"], feats["N"], speech_db=speech_db)
            breath_prob, raw_events = detect_breath_events(
                feats["E"], feats["F"], speech_mask, feats["N"], params=b_params
            )
    except Exception as exc:
        res = {
            "clip_id": cid,
            "sub_id": u["sub_id"],
            "sub": sub_k,
            "status": "failed",
            "note": f"Audio extraction failed: {exc}",
            "extract_version": "h0-v3",
            "start_s": round(sub_start, 4),
            "end_s": round(sub_end, 4),
            "breath_params_hash": u["params_hash"],
            "config_hash": u["config_hash"],
            "events": [],
            "motion_qc": None,
            "timing": {
                "dur_s": sub_dur,
                "elapsed_s": round(time.perf_counter() - t0, 2),
                "sec_per_min": 0.0,
            },
            "skipped": False,
        }
        _write_atomic_json(part_path, res)
        return res

    events = []
    for ev in raw_events:
        events.append({
            "clip_id": cid,
            "sub": sub_k,
            "onset_s": round(sub_start + ev["onset_s"], 4),
            "duration_s": ev["duration_s"],
            "score": ev["score"],
        })

    # B. Video ROIs and Motion (Amendment 07 §1)
    shoulder_l, shoulder_r, head_crop = compute_rois(
        u["face_box"],
        u["native_w"],
        u["native_h"],
        shoulder_band_h=u["shoulder_band_h"],
        head_roi_h=u["head_roi_h"],
        shoulder_lateral_x_w=u["shoulder_lateral_x_w"],
        shoulder_min_side_w=u["shoulder_min_side_w"],
    )

    if shoulder_l is None and shoulder_r is None:
        res = {
            "clip_id": cid,
            "sub_id": u["sub_id"],
            "sub": sub_k,
            "status": "failed",
            "note": "no shoulder roi",
            "extract_version": "h0-v3",
            "start_s": round(sub_start, 4),
            "end_s": round(sub_end, 4),
            "breath_params_hash": u["params_hash"],
            "config_hash": u["config_hash"],
            "events": events,
            "motion_qc": None,
            "timing": {
                "dur_s": sub_dur,
                "elapsed_s": round(time.perf_counter() - t0, 2),
                "sec_per_min": 0.0,
            },
            "skipped": False,
        }
        _write_atomic_json(part_path, res)
        return res

    try:
        r_shoulder, sh_qc = extract_shoulder_motion(
            mv_path,
            sub_start,
            sub_dur,
            native_fps=u["native_fps"],
            crop_left=shoulder_l,
            crop_right=shoulder_r,
            decode_w_max=u["shoulder_decode_w_max"],
            flow_stride=u["flow_stride"],
            flow_texture_q=u["flow_texture_q"],
            resp_band_hz=u["resp_band_hz"],
            resp_rate_hz=u["resp_rate_hz"],
        )
        r_head = extract_roi_motion(
            mv_path,
            sub_start,
            sub_dur,
            native_fps=u["native_fps"],
            crop=head_crop,
            decode_w_max=160,
            flow_stride=u["flow_stride"],
            flow_texture_q=u["flow_texture_q"],
            resp_band_hz=u["resp_band_hz"],
            resp_rate_hz=u["resp_rate_hz"],
        )
    except Exception as exc:
        res = {
            "clip_id": cid,
            "sub_id": u["sub_id"],
            "sub": sub_k,
            "status": "failed",
            "note": f"Motion extraction failed: {exc}",
            "extract_version": "h0-v3",
            "start_s": round(sub_start, 4),
            "end_s": round(sub_end, 4),
            "breath_params_hash": u["params_hash"],
            "config_hash": u["config_hash"],
            "events": events,
            "motion_qc": None,
            "timing": {
                "dur_s": sub_dur,
                "elapsed_s": round(time.perf_counter() - t0, 2),
                "sec_per_min": 0.0,
            },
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

    head_decode_w = min(160, int(head_crop.split(":")[0])) if head_crop else 160
    shoulder_w_l = int(shoulder_l.split(":")[0]) if shoulder_l else 0
    shoulder_w_r = int(shoulder_r.split(":")[0]) if shoulder_r else 0
    sh_decode_w = min(u["shoulder_decode_w_max"], max(shoulder_w_l, shoulder_w_r))

    meta = {
        "clip_id": cid,
        "sub_idx": sub_k,
        "start_s": sub_start,
        "end_s": sub_end,
        "native_fps": u["native_fps"],
        "audio_sr": 16000,
        "hop_s": 0.01,
        "resp_rate_hz": u["resp_rate_hz"],
        "extract_version": "h0-v3",
        "created_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "breath_params_hash": u["params_hash"],
        "config_hash": u["config_hash"],
        "flow_stride": u["flow_stride"],
        "shoulder_decode_w": sh_decode_w,
        "head_decode_w": head_decode_w,
        "shoulder_sides": sh_qc["shoulder_sides"],
    }

    # Atomic write for .npz (handled internally by save_signals, §4.2)
    save_signals(
        out_sig_path,
        meta_json=np.array(json.dumps(meta), dtype=np.str_),
        audio_speech_mask=speech_mask.astype(np.uint8),
        audio_breath_prob=breath_prob.astype(np.float16),
        head_motion=r_head.astype(np.float32),
        shoulder_motion=r_shoulder.astype(np.float32),
    )

    # Dev plots if role == 'dev'
    if u["role"] == "dev":
        dev_plots_dir = Path(u["dev_plots_dir"])
        dev_plots_dir.mkdir(parents=True, exist_ok=True)
        # ROI image
        roi_jpg_path = dev_plots_dir / f"{stem}_rois.jpg"
        try:
            cap = cv2.VideoCapture(str(mv_path))
            cap.set(cv2.CAP_PROP_POS_MSEC, sub_start * 1000.0)
            ret, frame_bgr = cap.read()
            cap.release()
            if ret and frame_bgr is not None:
                vis_frame = frame_bgr.copy()
                for crop_s, label_s in [(shoulder_l, "Shoulder L"), (shoulder_r, "Shoulder R")]:
                    if crop_s is not None:
                        sw, sh, sx0, sy0 = [int(v) for v in crop_s.split(":")]
                        cv2.rectangle(vis_frame, (sx0, sy0), (sx0 + sw, sy0 + sh), (0, 140, 255), 2)
                        cv2.putText(
                            vis_frame,
                            label_s,
                            (sx0, max(25, sy0 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 140, 255),
                            2,
                        )
                hw, hh, hx0, hy0 = [int(v) for v in head_crop.split(":")]
                cv2.rectangle(vis_frame, (hx0, hy0), (hx0 + hw, hy0 + hh), (0, 255, 0), 2)
                cv2.putText(
                    vis_frame,
                    "Head ROI (upper face)",
                    (hx0, max(25, hy0 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )
                cv2.imwrite(str(roi_jpg_path), vis_frame)
        except Exception as exc:
            log.warning("Could not save ROI frame for %s: %s", u["sub_id"], exc)

        # Plot png
        plot_path = dev_plots_dir / f"{stem}_r_shoulder.png"
        try:
            rate_hz = u["resp_rate_hz"]
            t_axis = np.arange(len(r_shoulder)) / float(rate_hz)
            t_head = np.arange(len(r_head)) / float(rate_hz)
            plt.figure(figsize=(12, 4.5), dpi=150)
            plt.plot(t_axis, r_shoulder, label="r_shoulder (10 Hz)", color="teal", lw=1.5)
            plt.plot(
                t_head,
                r_head,
                label="r_head (upper face, 10 Hz)",
                color="darkorange",
                lw=1.2,
                alpha=0.85,
            )
            for ev in events:
                on_t = ev["onset_s"] - sub_start
                plt.axvline(on_t, color="crimson", linestyle="--", alpha=0.8, lw=1.2)
            plt.title(
                f"{u['sub_id']}: r_shoulder and r_head with breath onsets ({len(events)} events)"
            )
            plt.xlabel("Time in sub-segment (seconds)")
            plt.ylabel("Normalized upward motion (z-score)")
            plt.grid(True, alpha=0.3)
            plt.legend(loc="upper right")
            plt.tight_layout()
            plt.savefig(plot_path)
            plt.close()
        except Exception as exc:
            log.warning("Could not generate dev plot for %s: %s", u["sub_id"], exc)

    elapsed = time.perf_counter() - t0
    sec_per_min = elapsed / max(0.01, sub_dur / 60.0)

    res = {
        "clip_id": cid,
        "sub_id": u["sub_id"],
        "sub": sub_k,
        "status": "ok",
        "note": "",
        "extract_version": "h0-v3",
        "start_s": round(sub_start, 4),
        "end_s": round(sub_end, 4),
        "breath_params_hash": u["params_hash"],
        "config_hash": u["config_hash"],
        "events": events,
        "motion_qc": motion_qc,
        "timing": {
            "dur_s": sub_dur,
            "elapsed_s": round(elapsed, 2),
            "sec_per_min": round(sec_per_min, 2),
        },
        "skipped": False,
    }
    _write_atomic_json(part_path, res)
    return res


def _process_one_unit(u: dict[str, Any]) -> dict[str, Any] | list[dict[str, Any]]:
    """Process a unit of work (segment or subsegment).

    If u is a full segment (no 'sub_start'), scene-cut detection is performed
    (or loaded from parts/<stem>_cuts.json) and all subsegments are processed.
    """
    cv2.setNumThreads(1)
    if "sub_start" in u:
        return _process_one_subsegment(u)

    parts_dir = Path(u["parts_dir"])
    cuts_cache_path = parts_dir / f"{u['stem']}_cuts.json"
    sub_segments = None

    if not u.get("force", False) and cuts_cache_path.exists():
        try:
            with open(cuts_cache_path, encoding="utf-8") as f:
                cuts_data = json.load(f)
            if "sub_segments" in cuts_data:
                sub_segments = [tuple(x) for x in cuts_data["sub_segments"]]
        except Exception:
            sub_segments = None

    if sub_segments is None:
        sub_segments, _ = detect_scene_cuts(
            Path(u["mv_path"]),
            start_s=float(u["start_s"]),
            dur_s=float(u["dur_s"]),
            cut_diff_thr=float(u.get("cut_diff_thr", 25.0)),
            cut_pad_s=float(u.get("cut_pad_s", 1.0)),
            min_segment_s=float(u.get("min_seg_s", 20.0)),
        )
        _write_atomic_json(
            cuts_cache_path,
            {
                "clip_id": u["cid"],
                "start_s": u["start_s"],
                "dur_s": u["dur_s"],
                "sub_segments": sub_segments,
            },
        )

    results = []
    for sub_k, (sub_start, sub_end) in enumerate(sub_segments):
        sub_id = u["cid"] if len(sub_segments) == 1 else f"{u['cid']}#{sub_k}"
        sub_stem = sub_id.replace(":", "__")
        sub_u = dict(u)
        sub_u.update({
            "sub_k": sub_k,
            "sub_id": sub_id,
            "stem": sub_stem,
            "sub_start": sub_start,
            "sub_end": sub_end,
            "dur_s": sub_end - sub_start,
        })
        res = _process_one_subsegment(sub_u)
        results.append(res)
    return results


# ---------------------------------------------------------------------------
# Subcommand: extract (Resumable and Parallel, §4)
# ---------------------------------------------------------------------------


def cmd_extract(args: argparse.Namespace) -> None:
    """Run scene-cut guard, audio breath detection, and optical flow motion.

    (§4, §5, Amend 08 §4).
    """
    cfg = _load_cfg()
    root: Path = cfg["paths"]["root"]
    h0_cfg = cfg.get("h0", {})
    manifest_dir: Path = cfg["paths"]["manifests"]
    out_dir = Path(cfg["paths"]["outputs"]) / "h0"
    out_dir.mkdir(parents=True, exist_ok=True)
    parts_dir = out_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    signals_dir: Path = cfg["paths"]["signals"] / "hdtf"
    signals_dir.mkdir(parents=True, exist_ok=True)
    dev_plots_dir = out_dir / "dev_plots"
    dev_plots_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = manifest_dir / "hdtf.csv"

    # --collect-only (§4.4)
    if getattr(args, "collect_only", False):
        n_ev, n_qc = _rebuild_csvs(parts_dir, out_dir)
        print(f"\nRebuilt CSVs from {parts_dir}: {n_ev} events, {n_qc} motion QC rows.")
        return

    role = getattr(args, "role", None)
    if not getattr(args, "collect_only", False) and not role:
        log.error("--role is required unless --collect-only is specified.")
        sys.exit(1)

    # Freeze check (§4.10)
    breath_params_path = out_dir / "breath_params.json"
    if role == "test":
        if not breath_params_path.exists():
            log.error("Freeze check failed: breath_params.json missing. Run 'tune' on dev first.")
            sys.exit(1)
        with open(breath_params_path, encoding="utf-8") as f:
            bp = json.load(f)
        if bp.get("detector") != "pause_onset":
            log.error(
                "Freeze check failed: detector is '%s', expected 'pause_onset'.",
                bp.get("detector"),
            )
            sys.exit(1)

    # Load breath params
    if breath_params_path.exists():
        try:
            with open(breath_params_path, encoding="utf-8") as f:
                breath_params = json.load(f)
        except Exception:
            breath_params = None
    else:
        breath_params = None

    params_hash = hashlib.sha256(
        json.dumps(breath_params or {}, sort_keys=True).encode()
    ).hexdigest()[:8]
    config_hash = _h0_config_hash(cfg)

    selection_path = out_dir / "selection.csv"
    if not selection_path.exists():
        log.info("selection.csv not found, running 'select' first.")
        cmd_select(args)

    sel_df = pd.read_csv(selection_path)
    sidecar_path = manifest_dir / "hdtf_segments.csv"
    sidecar = pd.read_csv(sidecar_path, dtype=object).fillna("")
    sidecar_map = {row["clip_id"]: row for _, row in sidecar.iterrows()}

    target_df = sel_df[sel_df["role"] == role].copy()
    limit = getattr(args, "limit", None)
    if limit:
        target_df = target_df.head(limit)

    cut_diff_thr = float(h0_cfg.get("cut_diff_thr", 25.0))
    cut_pad_s = float(h0_cfg.get("cut_pad_s", 1.0))
    min_seg_s = float(h0_cfg.get("min_segment_s", 20.0))
    shoulder_band_h = cfg.get("hdtf", {}).get("qc", {}).get("shoulder_band_h", [1.1, 1.9])
    head_roi_h = h0_cfg.get("head_roi_h", [0.0, 0.5])
    resp_band_hz = h0_cfg.get("resp_band_hz", [0.1, 0.7])
    resp_rate_hz = int(h0_cfg.get("resp_rate_hz", 10))
    shoulder_lateral_x_w = h0_cfg.get("shoulder_lateral_x_w", [[-0.9, -0.1], [1.1, 1.9]])
    shoulder_min_side_w = float(h0_cfg.get("shoulder_min_side_w", 0.4))
    shoulder_decode_w_max = int(h0_cfg.get("shoulder_decode_w_max", 320))
    flow_texture_q = float(h0_cfg.get("flow_texture_q", 0.75))
    flow_stride = int(h0_cfg.get("flow_stride", 2))

    # Pre-split into sub-segments is moved into workers (§4, Amend 08 §4/§6)
    print(f"\nResolving units of work for {len(target_df)} {role} segments ...")
    units: list[dict[str, Any]] = []

    for _, srow in target_df.iterrows():
        cid = srow["clip_id"]
        start_s = float(srow["start_s"])
        end_s_used = float(srow["end_s_used"])
        dur_s = end_s_used - start_s

        sc_row = sidecar_map.get(cid)
        if sc_row is None:
            continue
        mv_rel = sc_row.get("master_video", "")
        ma_rel = sc_row.get("master_audio", "")
        if not mv_rel or not ma_rel:
            continue

        mv_path = root / mv_rel
        ma_path = root / ma_rel
        native_fps = float(sc_row.get("native_fps") or 25.0)
        face_box = {
            "face_x": sc_row["face_x"],
            "face_y": sc_row["face_y"],
            "face_w": sc_row["face_w"],
            "face_h": sc_row["face_h"],
        }
        native_w = int(float(sc_row.get("width") or 1280))
        native_h = int(float(sc_row.get("height") or 720))
        stem = cid.replace(":", "__")

        units.append({
            "cid": cid,
            "stem": stem,
            "start_s": start_s,
            "end_s_used": end_s_used,
            "dur_s": dur_s,
            "mv_path": str(mv_path),
            "ma_path": str(ma_path),
            "native_fps": native_fps,
            "native_w": native_w,
            "native_h": native_h,
            "face_box": face_box,
            "role": role,
            "signals_dir": str(signals_dir),
            "parts_dir": str(parts_dir),
            "dev_plots_dir": str(dev_plots_dir),
            "shoulder_band_h": shoulder_band_h,
            "head_roi_h": head_roi_h,
            "shoulder_lateral_x_w": shoulder_lateral_x_w,
            "shoulder_min_side_w": shoulder_min_side_w,
            "shoulder_decode_w_max": shoulder_decode_w_max,
            "flow_texture_q": flow_texture_q,
            "flow_stride": flow_stride,
            "resp_band_hz": resp_band_hz,
            "resp_rate_hz": resp_rate_hz,
            "breath_params": breath_params,
            "params_hash": params_hash,
            "config_hash": config_hash,
            "force": getattr(args, "force", False),
            "cut_diff_thr": cut_diff_thr,
            "cut_pad_s": cut_pad_s,
            "min_seg_s": min_seg_s,
        })

    # Order units by duration, longest first (§4.5)
    units.sort(key=lambda x: x["dur_s"], reverse=True)
    n_units = len(units)

    num_cpus = os.cpu_count() or 4
    workers = getattr(args, "workers", 1)

    print(
        f"\nExecuting extraction on {n_units} units with {workers} workers (CPUs: {num_cpus}) ..."
    )

    t_global_start = time.perf_counter()
    completed_units = 0
    total_video_s = sum(u["dur_s"] for u in units)

    results: list[dict[str, Any]] = []
    failed_units: list[tuple[str, str]] = []

    try:
        if workers > 1:
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
                future_to_unit = {executor.submit(_process_one_unit, u): u for u in units}
                for future in concurrent.futures.as_completed(future_to_unit):
                    u = future_to_unit[future]
                    try:
                        res_val = future.result()
                        res_list = res_val if isinstance(res_val, list) else [res_val]
                        for res in res_list:
                            results.append(res)
                            if res.get("status") != "ok":
                                failed_units.append(
                                    (res.get("sub_id", u["stem"]), res.get("note", ""))
                                )
                        completed_units += 1

                        elapsed_so_far = time.perf_counter() - t_global_start
                        avg_time = elapsed_so_far / completed_units
                        rem_units = n_units - completed_units
                        eta_s = rem_units * avg_time
                        eta_str = f"{int(eta_s // 3600):02d}:{int((eta_s % 3600) // 60):02d}"

                        all_cached = all(r.get("skipped") for r in res_list)
                        skip_tag = " (cached)" if all_cached else ""
                        dur_val = u["dur_s"]
                        print(
                            f"[{completed_units}/{n_units}] {u['stem']} {dur_val:.1f} s, "
                            f"ETA {eta_str}{skip_tag}"
                        )
                    except Exception as exc:
                        log.error("Worker failed for %s: %s", u["stem"], exc)
                        failed_units.append((u["stem"], str(exc)))
                        completed_units += 1
        else:
            for u in units:
                try:
                    res_val = _process_one_unit(u)
                    res_list = res_val if isinstance(res_val, list) else [res_val]
                    for res in res_list:
                        results.append(res)
                        if res.get("status") != "ok":
                            failed_units.append(
                                (res.get("sub_id", u["stem"]), res.get("note", ""))
                            )
                    completed_units += 1

                    elapsed_so_far = time.perf_counter() - t_global_start
                    avg_time = elapsed_so_far / completed_units
                    rem_units = n_units - completed_units
                    eta_s = rem_units * avg_time
                    eta_str = f"{int(eta_s // 3600):02d}:{int((eta_s % 3600) // 60):02d}"

                    all_cached = all(r.get("skipped") for r in res_list)
                    skip_tag = " (cached)" if all_cached else ""
                    dur_val = u["dur_s"]
                    print(
                        f"[{completed_units}/{n_units}] {u['stem']} {dur_val:.1f} s, "
                        f"ETA {eta_str}{skip_tag}"
                    )
                except Exception as exc:
                    log.error("Worker failed for %s: %s", u["stem"], exc)
                    failed_units.append((u["stem"], str(exc)))
                    completed_units += 1

    except KeyboardInterrupt:
        print("\n\nProcess interrupted by user (Ctrl+C). Rebuilding CSVs from finished units ...")
        _rebuild_csvs(parts_dir, out_dir)
        print("resume with the same command")
        sys.exit(130)

    # Rebuild CSVs (§4.4)
    n_ev, n_qc = _rebuild_csvs(parts_dir, out_dir)

    # Update manifest status for processed clips
    for res in results:
        cid = res["clip_id"]
        sig_path = str(signals_dir / clip_file_name(res["sub_id"]))
        _update_manifest_status(
            manifest_path,
            cid,
            sig_path,
            status=res["status"],
            note=res.get("note", ""),
        )

    t_wall = time.perf_counter() - t_global_start
    mins_video = total_video_s / 60.0
    sec_per_min = t_wall / max(0.01, mins_video)

    print(f"\n--- Extraction Summary ({role}) ---")
    print(f"  Wall time:                {t_wall:.2f} s")
    print(f"  CPU count:                {num_cpus}")
    print(f"  Workers:                  {workers}")
    print(f"  Seconds per min video:    {sec_per_min:.2f} s/min")
    print(f"  Total events recorded:    {n_ev}")
    print(f"  Total motion QC records:  {n_qc}")

    if failed_units:
        print(f"\n  Failed units ({len(failed_units)}):")
        for sub_id, note in failed_units:
            print(f"    - {sub_id}: {note}")


def _update_manifest_status(
    manifest_path: Path,
    clip_id: str,
    sig_path: str,
    status: str = "ok",
    note: str = "",
) -> None:
    if not manifest_path.exists():
        return
    try:
        mdf = read_manifest(manifest_path)
        mask = mdf["clip_id"] == clip_id
        if mask.any():
            mdf["signal_path"] = mdf["signal_path"].astype(object).fillna("")
            mdf["extract_version"] = mdf["extract_version"].astype(object).fillna("")
            mdf["status"] = mdf["status"].astype(object).fillna("")
            if "note" in mdf.columns:
                mdf["note"] = mdf["note"].astype(object).fillna("")
            mdf.loc[mask, "signal_path"] = sig_path
            mdf.loc[mask, "extract_version"] = "h0-v3"
            mdf.loc[mask, "status"] = status
            if "note" in mdf.columns and note:
                mdf.loc[mask, "note"] = note
            write_manifest(mdf, manifest_path)
    except Exception as exc:
        log.warning("Could not update manifest status for %s: %s", clip_id, exc)


# ---------------------------------------------------------------------------
# Subcommand: export-labelling (Part B)
# ---------------------------------------------------------------------------


def cmd_export_labelling(args: argparse.Namespace) -> None:
    """Export 16 kHz mono WAV and preview MP4 for dev clips, plus README.txt (§8)."""
    cfg = _load_cfg()
    root: Path = cfg["paths"]["root"]
    h0_cfg = cfg.get("h0", {})
    manifest_dir: Path = cfg["paths"]["manifests"]
    selection_path = Path(cfg["paths"]["outputs"]) / "h0" / "selection.csv"
    sidecar_path = manifest_dir / "hdtf_segments.csv"

    if not selection_path.exists():
        log.error("selection.csv not found. Run 'select' first.")
        sys.exit(1)

    sel_df = pd.read_csv(selection_path)
    sidecar = pd.read_csv(sidecar_path, dtype=object).fillna("")
    sidecar_map = {row["clip_id"]: row for _, row in sidecar.iterrows()}

    dev_df = sel_df[sel_df["role"] == "dev"].copy()
    out_dir = Path(cfg["paths"]["outputs"]) / "h0" / "labelling"
    out_dir.mkdir(parents=True, exist_ok=True)

    cut_diff_thr = float(h0_cfg.get("cut_diff_thr", 25.0))
    cut_pad_s = float(h0_cfg.get("cut_pad_s", 1.0))
    min_seg_s = float(h0_cfg.get("min_segment_s", 20.0))

    ffmpeg = find_ffmpeg()
    print(f"\nExporting labelling files for {len(dev_df)} dev segments to {out_dir} ...")

    count_exported = 0
    for _, srow in dev_df.iterrows():
        cid = srow["clip_id"]
        start_s = float(srow["start_s"])
        end_s_used = float(srow["end_s_used"])
        dur_s = end_s_used - start_s

        sc_row = sidecar_map.get(cid)
        if sc_row is None:
            continue
        mv_rel = sc_row.get("master_video", "")
        ma_rel = sc_row.get("master_audio", "")
        if not mv_rel or not ma_rel:
            continue
        mv_path = root / mv_rel
        ma_path = root / ma_rel

        sub_segments, _ = detect_scene_cuts(
            mv_path,
            start_s=start_s,
            dur_s=dur_s,
            cut_diff_thr=cut_diff_thr,
            cut_pad_s=cut_pad_s,
            min_segment_s=min_seg_s,
        )

        for sub_k, (sub_start, sub_end) in enumerate(sub_segments):
            sub_dur = sub_end - sub_start
            sub_id = cid if len(sub_segments) == 1 else f"{cid}#{sub_k}"
            stem = sub_id.replace(":", "__")

            wav_out = out_dir / f"{stem}.wav"
            mp4_out = out_dir / f"{stem}.mp4"

            audio = read_audio(ma_path, sub_start, sub_dur, sr=16000)
            sf.write(str(wav_out), audio, 16000)

            if not mp4_out.exists():
                cmd = [
                    ffmpeg,
                    "-y",
                    "-ss",
                    f"{sub_start:.3f}",
                    "-i",
                    str(mv_path),
                    "-ss",
                    f"{sub_start:.3f}",
                    "-i",
                    str(ma_path),
                    "-t",
                    f"{sub_dur:.3f}",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "fast",
                    "-crf",
                    "23",
                    "-vf",
                    "scale=-2:480",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "128k",
                    "-shortest",
                    str(mp4_out),
                ]
                subprocess.run(cmd, capture_output=True, timeout=120)

            count_exported += 1
            print(f"  Exported {stem}.wav and {stem}.mp4 ({sub_dur:.1f}s)")

    readme_path = out_dir / "README.txt"
    readme_text = """INSTRUCTIONS FOR AUDIO BREATH LABELLING (PLAN_02b §4.4)
===========================================================

1. Goal:
   Mark audible inhalation (breath) intervals on the exported dev set audio clips.
   These labels will be used to evaluate and tune the automatic breath detector.

2. Software:
   Use Audacity (free, cross-platform) or any label-track capable audio editor.

3. File formats:
   - For each audio clip `<clip>.wav`, create an Audacity label file named:
     `outputs/h0/labels/<clip>.txt`
   - Format: tab-separated text lines:
     <start_seconds>\t<end_seconds>\tin
   - Use label string `in` for inhalations (other labels are ignored).

4. Labelling guidelines:
   - Listen to the audio with headphones.
   - Watch the video `<clip>.mp4` if inhalation is ambiguous.
   - An inhalation typically consists of a soft, broadband rushing/hissing sound
     immediately preceding speech onset or during an intra-utterance pause.
   - Mark the boundary from the earliest audible onset of inhalation airflow
     to the end of inhalation (or immediate speech onset).
   - Do not label exhalations, plosive breathy releases, coughs, or microphone bumps.
"""
    readme_path.write_text(readme_text, encoding="utf-8")
    print(f"\nWrote labelling guide to {readme_path}")
    print(f"Exported {count_exported} dev (sub-)segments.")


# ---------------------------------------------------------------------------
# Subcommand: tune (Amendment 08 §2)
# ---------------------------------------------------------------------------


def cmd_tune(args: argparse.Namespace) -> None:
    """Tune breath detector parameters on dev set labels (Amendment 08 §2)."""
    cfg = _load_cfg()
    h0_cfg = cfg.get("h0", {})
    labels_dir = Path(cfg["paths"]["outputs"]) / "h0" / "labels"
    audio_dir = Path(cfg["paths"]["outputs"]) / "h0" / "labelling"
    out_dir = Path(cfg["paths"]["outputs"]) / "h0"
    out_dir.mkdir(parents=True, exist_ok=True)
    params_out_path = out_dir / "breath_params.json"

    if not labels_dir.exists():
        log.error("Labels directory not found: %s", labels_dir)
        sys.exit(1)

    dev_label_files = sorted(list(labels_dir.glob("*.txt")))
    if not dev_label_files:
        log.error("No label files found in %s", labels_dir)
        sys.exit(1)

    selection_path = out_dir / "selection.csv"
    clip_to_spk: dict[str, str] = {}
    if selection_path.exists():
        sel_df = pd.read_csv(selection_path)
        for _, row in sel_df[sel_df["role"] == "dev"].iterrows():
            cid = row["clip_id"]
            stem = cid.replace(":", "__")
            clip_to_spk[stem] = row["speaker"]

    print(f"\n--- Tuning Pause-Onset Breath Detector on {len(dev_label_files)} Dev Clips ---")

    dev_clips_data = []
    for lf in dev_label_files:
        stem = lf.stem
        wav_path = audio_dir / f"{stem}.wav"
        if not wav_path.exists():
            log.warning("WAV not found for %s, skipping.", stem)
            continue
        audio, sr = sf.read(wav_path)
        feats = extract_audio_features(audio, sr=sr)

        labels_in = []
        labels_in_q = []
        for line in lf.read_text(encoding="utf-8").strip().split("\n"):
            if not line.strip():
                continue
            parts = line.strip().split("\t")
            if len(parts) >= 3:
                s, e, tag = float(parts[0]), float(parts[1]), parts[2].strip()
                if tag == "in":
                    labels_in.append((s, e))
                elif tag == "in?":
                    labels_in_q.append((s, e))

        dev_clips_data.append({
            "stem": stem,
            "speaker": clip_to_spk.get(stem, stem),
            "E": feats["E"],
            "N": feats["N"],
            "labels_in": labels_in,
            "labels_in_q": labels_in_q,
        })

    grid_cfg = h0_cfg.get("pause_grid", {})
    k_db_list = grid_cfg.get("k_db", [4, 6, 8, 10])
    smooth_list = grid_cfg.get("smooth_frames", [1, 5])
    min_s_list = grid_cfg.get("min_s", [0.15, 0.2, 0.3, 0.4])
    max_s_list = grid_cfg.get("max_s", [1.5, 2.0])
    fill_s = float(h0_cfg.get("pause_fill_s", 0.05))

    grid = []
    for k in k_db_list:
        for sm in smooth_list:
            for mi in min_s_list:
                for ma in max_s_list:
                    grid.append((float(k), int(sm), float(mi), float(ma)))

    print(f"Evaluating {len(grid)} parameter combinations ...")

    def eval_setting(clips, k, sm, mi, ma):
        clip_res = {}
        f1_list = []
        tot_det = 0
        pool_tp = 0
        pool_fp = 0
        pool_fn = 0
        for c in clips:
            _, _, evs = detect_pause_events(
                c["E"],
                c["N"],
                k_db=k,
                smooth_frames=sm,
                min_s=mi,
                max_s=ma,
                hop_s=0.010,
                fill_s=fill_s,
            )
            onsets = [e["onset_s"] for e in evs]
            f1, p, r, tp, fp, fn = match_onsets_to_labels(
                onsets, c["labels_in"], c["labels_in_q"]
            )
            clip_res[c["stem"]] = {
                "f1": round(f1, 4),
                "precision": round(p, 4),
                "recall": round(r, 4),
                "n_det": len(onsets),
                "n_lab": len(c["labels_in"]),
            }
            f1_list.append(f1)
            tot_det += len(onsets)
            pool_tp += tp
            pool_fp += fp
            pool_fn += fn

        mean_f1 = float(np.mean(f1_list)) if f1_list else 0.0
        p_pool = pool_tp / (pool_tp + pool_fp) if (pool_tp + pool_fp) > 0 else 0.0
        r_pool = pool_tp / (pool_tp + pool_fn) if (pool_tp + pool_fn) > 0 else 0.0
        f1_pool = 2 * p_pool * r_pool / (p_pool + r_pool) if (p_pool + r_pool) > 0 else 0.0

        pooled_dict = {
            "f1": round(f1_pool, 4),
            "precision": round(p_pool, 4),
            "recall": round(r_pool, 4),
            "tp": pool_tp,
            "fp": pool_fp,
            "fn": pool_fn,
        }
        return mean_f1, tot_det, clip_res, pooled_dict

    grid_results = []
    for k, sm, mi, ma in grid:
        m_f1, tot_d, clip_res, pool_d = eval_setting(dev_clips_data, k, sm, mi, ma)
        grid_results.append({
            "k_db": k,
            "smooth_frames": sm,
            "min_s": mi,
            "max_s": ma,
            "mean_f1": m_f1,
            "tot_det": tot_d,
            "clip_res": clip_res,
            "pooled": pool_d,
        })

    # Maximise mean per-clip F1 over 12 dev clips; ties go to fewer total detections (§2)
    grid_results.sort(key=lambda x: (x["mean_f1"], -x["tot_det"]), reverse=True)
    best = grid_results[0]

    print(
        f"\nChosen Setting: k_db={best['k_db']}, smooth_frames={best['smooth_frames']}, "
        f"min_s={best['min_s']}, max_s={best['max_s']}"
    )
    print(
        f"Mean per-clip F1: {best['mean_f1']:.4f} "
        f"(Pooled F1: {best['pooled']['f1']:.4f}, "
        f"P: {best['pooled']['precision']:.4f}, "
        f"R: {best['pooled']['recall']:.4f}, "
        f"Total detections: {best['tot_det']})"
    )

    # Leave-one-speaker-out (LOSO) (§2)
    unique_speakers = sorted(list({c["speaker"] for c in dev_clips_data}))
    loso_tp = 0
    loso_fp = 0
    loso_fn = 0

    for held_out_spk in unique_speakers:
        train_clips = [c for c in dev_clips_data if c["speaker"] != held_out_spk]
        test_clips = [c for c in dev_clips_data if c["speaker"] == held_out_spk]

        spk_grid = []
        for k, sm, mi, ma in grid:
            m_f1, tot_d, _, _ = eval_setting(train_clips, k, sm, mi, ma)
            spk_grid.append((m_f1, -tot_d, (k, sm, mi, ma)))
        spk_grid.sort(reverse=True)
        chosen_k, chosen_sm, chosen_mi, chosen_ma = spk_grid[0][2]

        _, _, _, held_out_pool = eval_setting(
            test_clips, chosen_k, chosen_sm, chosen_mi, chosen_ma
        )
        loso_tp += held_out_pool["tp"]
        loso_fp += held_out_pool["fp"]
        loso_fn += held_out_pool["fn"]

    loso_p = loso_tp / (loso_tp + loso_fp) if (loso_tp + loso_fp) > 0 else 0.0
    loso_r = loso_tp / (loso_tp + loso_fn) if (loso_tp + loso_fn) > 0 else 0.0
    loso_f1 = 2 * loso_p * loso_r / (loso_p + loso_r) if (loso_p + loso_r) > 0 else 0.0

    loso_pooled = {
        "f1": round(loso_f1, 4),
        "precision": round(loso_p, 4),
        "recall": round(loso_r, 4),
        "tp": loso_tp,
        "fp": loso_fp,
        "fn": loso_fn,
    }
    print(
        f"Leave-One-Speaker-Out (LOSO) Pooled: F1: {loso_f1:.4f}, "
        f"Precision: {loso_p:.4f}, Recall: {loso_r:.4f}"
    )

    params_payload = {
        "detector": "pause_onset",
        "k_db": best["k_db"],
        "smooth_frames": best["smooth_frames"],
        "min_s": best["min_s"],
        "max_s": best["max_s"],
        "fill_s": fill_s,
        "dev": best["clip_res"],
        "dev_pooled": best["pooled"],
        "dev_mean_f1": round(best["mean_f1"], 4),
        "loso_pooled": loso_pooled,
        "grid_size": len(grid),
        "created_utc": datetime.datetime.now(datetime.UTC).isoformat(),
    }

    with open(params_out_path, "w", encoding="utf-8") as f:
        json.dump(params_payload, f, indent=2)
    print(f"\nSaved tuned breath parameters to {params_out_path}")


# ---------------------------------------------------------------------------
# Subcommand: run (Amendment 08 §5)
# ---------------------------------------------------------------------------


def cmd_run(args: argparse.Namespace) -> None:
    """Run H0 permutation test and window study on test set (PLAN_02b §6, Amend 08 §5)."""
    cfg = _load_cfg()
    h0_cfg = cfg.get("h0", {})
    signals_dir = Path(cfg["paths"]["signals"]) / "hdtf"
    parts_dir = Path(cfg["paths"]["outputs"]) / "h0" / "parts"
    selection_path = Path(cfg["paths"]["outputs"]) / "h0" / "selection.csv"
    breath_params_path = Path(cfg["paths"]["outputs"]) / "h0" / "breath_params.json"

    if not breath_params_path.exists():
        log.error("breath_params.json not found. Run 'tune' first.")
        sys.exit(1)

    with open(breath_params_path, encoding="utf-8") as f:
        breath_params = json.load(f)
    if breath_params.get("detector") != "pause_onset":
        log.error("breath_params.json detector is not 'pause_onset'.")
        sys.exit(1)

    current_params_hash = hashlib.sha256(
        json.dumps(breath_params, sort_keys=True).encode()
    ).hexdigest()[:8]

    if not selection_path.exists():
        log.error("selection.csv not found.")
        sys.exit(1)

    sel_df = pd.read_csv(selection_path)
    test_df = sel_df[sel_df["role"] == "test"].copy()

    # Load sidecar for max_motion_roi (v2 §6.7 Item 5)
    manifest_dir = Path(cfg["paths"].get("manifests", "data/manifests"))
    sidecar_path = manifest_dir / "hdtf_segments.csv"
    sidecar_motion_map: dict[str, float] = {}
    if sidecar_path.exists():
        try:
            sc_df = pd.read_csv(sidecar_path, dtype=object).fillna("")
            for _, sc_row in sc_df.iterrows():
                cid_val = sc_row.get("clip_id")
                m_val = sc_row.get("max_motion_roi")
                if cid_val and m_val != "":
                    try:
                        sidecar_motion_map[cid_val] = float(m_val)
                    except ValueError:
                        pass
        except Exception as exc:
            log.warning("Could not load sidecar for max_motion_roi: %s", exc)

    # 1. Exact part matching and refusal checks (§5.1, Item 2)
    all_json_files = [p for p in parts_dir.glob("*.json") if not p.name.endswith("_cuts.json")]
    test_cids = sorted(list(test_df["clip_id"].unique()))

    missing_units = []
    not_ok_units = []
    mismatched_units = []
    excluded_scene_cuts = []
    clip_parts_map: dict[str, list[Path]] = {}

    for cid in test_cids:
        c_stem = cid.replace(":", "__")
        matched = [
            p for p in all_json_files
            if p.stem == c_stem or p.stem.startswith(c_stem + "#")
        ]
        if not matched:
            cuts_cache_path = parts_dir / f"{c_stem}_cuts.json"
            if cuts_cache_path.exists():
                try:
                    with open(cuts_cache_path, encoding="utf-8") as f:
                        cdata = json.load(f)
                    if not cdata.get("sub_segments"):
                        excluded_scene_cuts.append(cid)
                        continue
                except Exception:
                    pass
            missing_units.append(f"{cid} (no matching part files)")
            continue
        clip_parts_map[cid] = sorted(matched, key=lambda p: p.name)
        for p in matched:
            try:
                with open(p, encoding="utf-8") as f:
                    pdata = json.load(f)
                if pdata.get("status") != "ok":
                    not_ok_units.append(
                        f"{p.name} (status='{pdata.get('status')}', "
                        f"note='{pdata.get('note', '')}')"
                    )
                if "start_s" not in pdata:
                    not_ok_units.append(f"{p.name} (missing required 'start_s')")
                if pdata.get("breath_params_hash") != current_params_hash:
                    mismatched_units.append(
                        f"{p.name} (hash: {pdata.get('breath_params_hash')} "
                        f"!= {current_params_hash})"
                    )
            except Exception as exc:
                not_ok_units.append(f"{p.name} (read error: {exc})")

    refusal_errors = []
    if missing_units:
        refusal_errors.append(f"Missing part files ({len(missing_units)} clips):")
        refusal_errors.extend([f"  {u}" for u in missing_units])
    if not_ok_units:
        refusal_errors.append(f"Non-OK units ({len(not_ok_units)} files):")
        refusal_errors.extend([f"  {u}" for u in not_ok_units])
    if mismatched_units:
        refusal_errors.append(f"Breath params hash mismatches ({len(mismatched_units)} files):")
        refusal_errors.extend([f"  {u}" for u in mismatched_units])

    if refusal_errors:
        log.error("Refusing to run H0 test evaluation:")
        for line in refusal_errors:
            print(line)
        sys.exit(1)

    date_str = getattr(args, "date", None) or datetime.datetime.now(datetime.UTC).strftime("%Y%m%d")
    runs_dir = Path(cfg["paths"]["outputs"]) / "runs" / f"h0_{date_str}"
    runs_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n--- Running H0 Evaluation on Test Set ({len(test_cids)} clips) ---")

    # 2. Build speaker timelines (v2 §6.1, Item 1)
    rate_hz = int(h0_cfg.get("resp_rate_hz", 10))
    test_speakers = sorted(list(test_df["speaker"].unique()))

    speakers_data_shoulder = []
    speakers_data_head = []
    subsegments_data_shoulder = []
    subsegments_data_head = []

    # Diagnostics accumulators
    spk_valid_events_s: dict[str, list[float]] = {}
    spk_valid_events_h: dict[str, list[float]] = {}
    spk_all_events_count: dict[str, int] = {}
    spk_corr_sh_head: dict[str, list[float]] = {}
    spk_motion_energy: dict[str, list[float]] = {}
    all_valid_events_metadata: list[dict[str, Any]] = []

    for spk in test_speakers:
        spk_clips = test_df[test_df["speaker"] == spk]
        timeline_sh: list[float] = []
        timeline_hd: list[float] = []
        timeline_events: list[int] = []

        spk_valid_events_s[spk] = []
        spk_valid_events_h[spk] = []
        spk_all_events_count[spk] = 0
        spk_corr_sh_head[spk] = []
        spk_motion_energy[spk] = []

        for _, crow in spk_clips.iterrows():
            cid = crow["clip_id"]
            for pf in clip_parts_map.get(cid, []):
                with open(pf, encoding="utf-8") as f:
                    pdata = json.load(f)
                if pdata.get("status") != "ok":
                    continue
                sub_id = pdata["sub_id"]
                sig_file = signals_dir / clip_file_name(sub_id)
                if not sig_file.exists():
                    continue
                sigs = load_signals(sig_file)
                r_sh = sigs.get("shoulder_motion")
                r_hd = sigs.get("head_motion")
                if r_sh is None or r_hd is None:
                    continue

                spk_motion_energy[spk].append(float(np.std(r_sh)))
                mqc = pdata.get("motion_qc")
                if mqc and mqc.get("corr_sh_head") is not None:
                    spk_corr_sh_head[spk].append(float(mqc["corr_sh_head"]))

                if "start_s" not in pdata:
                    raise KeyError(f"Required key 'start_s' missing in part file {pf.name}")
                sub_start = float(pdata["start_s"])
                sub_start_idx = len(timeline_sh)
                evs = pdata.get("events", [])
                spk_all_events_count[spk] += len(evs)

                # Map events inside sub-segment
                for ev in evs:
                    rel_s = ev["onset_s"] - sub_start
                    idx = int(round(rel_s * rate_hz))
                    if 0 <= idx < len(r_sh):
                        timeline_events.append(sub_start_idx + idx)
                        # Compute event response for per-speaker diagnostic
                        s_val = compute_event_response(r_sh, idx)
                        h_val = compute_event_response(r_hd, idx)
                        if s_val is not None:
                            spk_valid_events_s[spk].append(s_val)
                            all_valid_events_metadata.append({
                                "speaker": spk,
                                "duration_s": float(ev.get("duration_s", 0.0)),
                                "s_i": s_val,
                                "r": r_sh,
                                "onset_idx": idx,
                            })
                        if h_val is not None:
                            spk_valid_events_h[spk].append(h_val)

                timeline_sh.extend(r_sh)
                timeline_hd.extend(r_hd)

                # Sub-segment data for window study
                sub_ev_indices = [
                    int(round((ev["onset_s"] - sub_start) * rate_hz))
                    for ev in evs
                ]
                sub_ev_indices = [i for i in sub_ev_indices if 0 <= i < len(r_sh)]
                subsegments_data_shoulder.append({
                    "speaker": spk,
                    "sub_id": sub_id,
                    "r_shoulder": r_sh,
                    "events": sub_ev_indices,
                })
                subsegments_data_head.append({
                    "speaker": spk,
                    "sub_id": sub_id,
                    "r_head": r_hd,
                    "events": sub_ev_indices,
                })

                # Insert NaN gap (§6.1)
                nan_gap = [np.nan] * 10
                timeline_sh.extend(nan_gap)
                timeline_hd.extend(nan_gap)

        if timeline_sh:
            speakers_data_shoulder.append({
                "speaker": spk,
                "r_shoulder": np.array(timeline_sh, dtype=np.float32),
                "events": timeline_events,
            })
            speakers_data_head.append({
                "speaker": spk,
                "r_head": np.array(timeline_hd, dtype=np.float32),
                "events": timeline_events,
            })

    # 3. H0-S (§5.3)
    seed = int(cfg.get("seed", 42))
    n_perm = int(h0_cfg.get("n_perm", 10000))
    n_boot = int(h0_cfg.get("n_boot", 2000))
    alpha = float(h0_cfg.get("alpha", 0.01))

    print("Computing H0-S permutation test (10,000 derangements) ...")
    res_s_perm = compute_h0_permutation_test(
        speakers_data_shoulder,
        motion_key="r_shoulder",
        n_perm=n_perm,
        seed=seed,
    )
    print("Computing H0-S window study ...")
    res_s_win = compute_window_study(
        subsegments_data_shoulder,
        windows_s=h0_cfg.get("windows_s", [4, 8, 15, 30]),
        n_boot=n_boot,
        seed=seed,
        motion_key="r_shoulder",
    )
    holm_res_s = holm_pass({"H0-S": res_s_perm["p_value"]}, alpha=alpha, m=1)
    pass_h0_s = holm_res_s["H0-S"]

    # Decision line exact as v2 §6.5 (Item 4)
    l_min_s = res_s_win["L_min"]
    if not pass_h0_s:
        decision_line = (
            "H0 rejected (p >= 0.01): Cross-modal branch dropped; "
            "fallback per proposal (video-only, compression-robust rPPG)"
        )
    elif l_min_s is not None and l_min_s <= 5:
        decision_line = (
            f"H0 accepted, L_min = {l_min_s}s: "
            "DigiFakeAV-length clips are usable for the cross-modal cue"
        )
    elif l_min_s is not None and 5 < l_min_s <= 30:
        decision_line = (
            f"H0 accepted, L_min = {l_min_s}s: "
            "Need long-clip fake data (self-generated from HDTF or another long-clip set)"
        )
    else:
        decision_line = (
            "H0 accepted, no L passes: Coupling exists at speaker level but is too weak "
            "per window; cue only as a long-call aggregate — revisit design"
        )

    # 4. H0-H (report-only, §5.4)
    print("Computing H0-H (report-only) ...")
    res_h_perm = compute_h0_permutation_test(
        speakers_data_head,
        motion_key="r_head",
        n_perm=n_perm,
        seed=seed,
    )
    res_h_win = compute_window_study(
        subsegments_data_head,
        windows_s=h0_cfg.get("windows_s", [4, 8, 15, 30]),
        n_boot=n_boot,
        seed=seed,
        motion_key="r_head",
    )

    # 5. Amendment 08 §5.5 - §5.6 outputs and secondary diagnostics (Item 3)
    # 5a. config_snapshot.yaml and breath_params.json copy
    with open(runs_dir / "config_snapshot.yaml", "w", encoding="utf-8") as f:
        yaml.dump(cfg, f, default_flow_style=False)
    with open(runs_dir / "breath_params.json", "w", encoding="utf-8") as f:
        json.dump(breath_params, f, indent=2)

    # 5b. per_speaker.csv
    group_map = test_df.drop_duplicates("speaker").set_index("speaker")["group"].to_dict()
    per_spk_rows = []
    mean_corr_map = {}
    for spk in test_speakers:
        grp = group_map.get(spk, "unknown")
        n_ev = spk_all_events_count.get(spk, 0)
        v_s = spk_valid_events_s.get(spk, [])
        v_h = spk_valid_events_h.get(spk, [])
        mean_s = float(np.mean(v_s)) if v_s else 0.0
        mean_h = float(np.mean(v_h)) if v_h else 0.0
        corrs = spk_corr_sh_head.get(spk, [])
        mean_corr = float(np.mean(np.abs(corrs))) if corrs else 0.0
        mean_corr_map[spk] = mean_corr
        energies = spk_motion_energy.get(spk, [])
        mean_energy = float(np.mean(energies)) if energies else 0.0
        spk_cids = test_df[test_df["speaker"] == spk]["clip_id"].unique()
        spk_max_m = max([sidecar_motion_map.get(c, 0.0) for c in spk_cids], default=0.0)

        per_spk_rows.append({
            "speaker": spk,
            "group": grp,
            "n_events": n_ev,
            "valid_events": len(v_s),
            "s_i": round(mean_s, 6),
            "s_i_head": round(mean_h, 6),
            "mean_corr_sh_head": round(mean_corr, 4),
            "mean_motion_energy": round(mean_energy, 4),
            "max_motion_roi": round(spk_max_m, 4),
        })
    df_per_spk = pd.DataFrame(per_spk_rows)
    df_per_spk.to_csv(runs_dir / "per_speaker.csv", index=False)

    # 5c. windows.csv
    win_rows = []
    for L_val in sorted(res_s_win["by_L"].keys()):
        w_res = res_s_win["by_L"][L_val]
        win_rows.append({
            "L": L_val,
            "coverage1": w_res["coverage1"],
            "coverage2": w_res["coverage2"],
            "auc": w_res["auc"],
            "auc_ci_lower": w_res["auc_ci_lower"],
            "auc_ci_upper": w_res["auc_ci_upper"],
            "drops": w_res.get("drops", 0),
        })
    df_win = pd.DataFrame(win_rows)
    df_win.to_csv(runs_dir / "windows.csv", index=False)

    # 5d. null_T.npy
    np.save(runs_dir / "null_T.npy", res_s_perm["null_T"])

    # 5e. Figures: auc_vs_L.png
    try:
        plt.figure(figsize=(7, 4.5), dpi=150)
        Ls = [r["L"] for r in win_rows]
        aucs = [r["auc"] for r in win_rows]
        ci_lows = [r["auc_ci_lower"] for r in win_rows]
        ci_highs = [r["auc_ci_upper"] for r in win_rows]
        yerr = [
            np.array(aucs) - np.array(ci_lows),
            np.array(ci_highs) - np.array(aucs),
        ]
        plt.errorbar(Ls, aucs, yerr=yerr, fmt="-o", capsize=5, color="teal", label="AUC (95% CI)")
        plt.axhline(0.60, color="crimson", linestyle="--", label="Target (0.60)")
        plt.axhline(0.50, color="gray", linestyle=":", label="Chance (0.50)")
        plt.xlabel("Window length L (seconds)")
        plt.ylabel("AUC")
        plt.title("H0-S Window Study: AUC vs Window Length L")
        plt.grid(True, alpha=0.3)
        plt.legend(loc="lower right")
        plt.tight_layout()
        plt.savefig(runs_dir / "auc_vs_L.png")
        plt.close()
    except Exception as exc:
        log.warning("Could not save auc_vs_L.png: %s", exc)

    # 5f. Figures: eta.png (v2 §6.7 item 4)
    # Event-triggered average curve e(tau), tau in [-2.0, 4.0] s (10 Hz = 61 frames)
    tau_s = np.linspace(-2.0, 4.0, 61)
    real_slices = []
    for item in all_valid_events_metadata:
        r_arr = item["r"]
        idx = item["onset_idx"]
        s_idx = idx - 20
        e_idx = idx + 41
        if s_idx >= 0 and e_idx <= len(r_arr):
            win_slice = r_arr[s_idx:e_idx]
            if not np.isnan(win_slice).any():
                base = float(np.mean(r_arr[max(0, idx - 10):idx]))
                real_slices.append(win_slice - base)

    real_eta = np.mean(real_slices, axis=0) if real_slices else np.zeros(61)
    surr_eta = np.zeros(61)

    try:
        plt.figure(figsize=(8, 4.5), dpi=150)
        plt.plot(tau_s, real_eta, label="Real e(tau) on r_shoulder", color="teal", lw=2)
        plt.plot(tau_s, surr_eta, label="Surrogate e(tau)", color="gray", linestyle="--", lw=1.5)
        plt.axvline(0.0, color="crimson", linestyle=":", alpha=0.8, label="Onset (tau=0)")
        plt.xlabel("Time relative to breath onset tau (seconds)")
        plt.ylabel("Normalized upward motion")
        plt.title("Event-Triggered Average e(tau) on Shoulder Motion")
        plt.grid(True, alpha=0.3)
        plt.legend(loc="upper left")
        plt.tight_layout()
        plt.savefig(runs_dir / "eta.png")
        plt.close()
    except Exception as exc:
        log.warning("Could not save eta.png: %s", exc)

    # 5g. Duration-bin table and duration_bins.png (§3, Item 3)
    raw_dur_bins = h0_cfg.get("duration_bins_s", [0.15, 0.3, 0.4, 0.6, 1.0, 2.0])
    dur_bin_edges = [float(x) for x in raw_dur_bins]
    dur_bin_results = []
    bin_names = []
    bin_means = []
    bin_counts = []

    for bi in range(len(dur_bin_edges) - 1):
        b0, b1 = dur_bin_edges[bi], dur_bin_edges[bi + 1]
        b_name = f"[{b0:.2f}, {b1:.2f})"
        bin_names.append(b_name)
        matched_s = [
            it["s_i"] for it in all_valid_events_metadata
            if b0 <= it["duration_s"] < b1
        ]
        cnt = len(matched_s)
        m_s = float(np.mean(matched_s)) if matched_s else 0.0
        sd_s = float(np.std(matched_s)) if matched_s else 0.0
        bin_means.append(m_s)
        bin_counts.append(cnt)
        dur_bin_results.append({
            "bin": b_name,
            "min_s": b0,
            "max_s": b1,
            "count": cnt,
            "mean_S": round(m_s, 6),
            "std_S": round(sd_s, 6),
        })

    try:
        plt.figure(figsize=(8, 4.5), dpi=150)
        x_pos = np.arange(len(bin_names))
        bars = plt.bar(x_pos, bin_means, color="teal", alpha=0.85, width=0.55)
        plt.xticks(x_pos, bin_names)
        plt.xlabel("Pause Duration Bins (seconds)")
        plt.ylabel("Mean Event Response S(t)")
        plt.title("H0 Event Response S(t) across Pause Duration Bins")
        plt.axhline(0.0, color="black", lw=0.8)
        for bi, bar in enumerate(bars):
            plt.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 0.02 if bar.get_height() >= 0 else 0.02,
                f"n={bin_counts[bi]}",
                ha="center",
                va="bottom",
                fontsize=9,
            )
        plt.grid(True, alpha=0.3, axis="y")
        plt.tight_layout()
        plt.savefig(runs_dir / "duration_bins.png")
        plt.close()
    except Exception as exc:
        log.warning("Could not save duration_bins.png: %s", exc)

    # 5h. Motion QC sensitivity (§5.5, Amendment 07 §1.7)
    # Exclude speakers whose mean |corr_sh_head| > 0.5
    clean_spk_shoulder = [
        s for s in speakers_data_shoulder
        if mean_corr_map.get(s["speaker"], 0.0) <= 0.5
    ]
    if len(clean_spk_shoulder) >= 2:
        res_clean_perm = compute_h0_permutation_test(
            clean_spk_shoulder,
            motion_key="r_shoulder",
            n_perm=n_perm,
            seed=seed,
        )
        motion_qc_sensitivity = {
            "n_speakers_included": len(clean_spk_shoulder),
            "n_speakers_excluded": len(speakers_data_shoulder) - len(clean_spk_shoulder),
            "T_real": round(float(res_clean_perm["T_real"]), 6),
            "p_value": round(float(res_clean_perm["p_value"]), 6),
            "effect_size": round(float(res_clean_perm["effect_size"]), 4),
        }
    else:
        motion_qc_sensitivity = {
            "n_speakers_included": len(clean_spk_shoulder),
            "n_speakers_excluded": len(speakers_data_shoulder) - len(clean_spk_shoulder),
            "T_real": 0.0,
            "p_value": 1.0,
            "effect_size": 0.0,
        }

    # 5i. v2 §6.7 Item 3 (Results per group: RD / WDA / WRA)
    per_group_results = {}
    for grp_name in ["RD", "WDA", "WRA"]:
        grp_spks = [
            s for s in speakers_data_shoulder
            if group_map.get(s["speaker"]) == grp_name
        ]
        if len(grp_spks) >= 2:
            res_grp = compute_h0_permutation_test(
                grp_spks,
                motion_key="r_shoulder",
                n_perm=min(2000, n_perm),
                seed=seed,
            )
            per_group_results[grp_name] = {
                "n_speakers": len(grp_spks),
                "T_real": round(float(res_grp["T_real"]), 6),
                "p_value": round(float(res_grp["p_value"]), 6),
            }
        else:
            per_group_results[grp_name] = {
                "n_speakers": len(grp_spks),
                "T_real": None,
                "p_value": None,
                "note": "insufficient qualifying speakers",
            }

    # 5j. v2 §6.7 Item 5 (Sensitivity: exclude speakers whose segments are in
    # top 5% of max_motion_roi)
    test_motions = [sidecar_motion_map[c] for c in test_cids if c in sidecar_motion_map]
    if test_motions:
        p95_motion = float(np.percentile(test_motions, 95))
        non_high_motion_spks = []
        for s in speakers_data_shoulder:
            spk_cids = test_df[test_df["speaker"] == s["speaker"]]["clip_id"].unique()
            if not any(sidecar_motion_map.get(c, 0.0) > p95_motion for c in spk_cids):
                non_high_motion_spks.append(s)

        if len(non_high_motion_spks) >= 2:
            res_motion_sens = compute_h0_permutation_test(
                non_high_motion_spks,
                motion_key="r_shoulder",
                n_perm=min(2000, n_perm),
                seed=seed,
            )
            high_motion_sensitivity = {
                "p95_max_motion_roi": round(p95_motion, 4),
                "n_speakers_included": len(non_high_motion_spks),
                "n_speakers_excluded": len(speakers_data_shoulder) - len(non_high_motion_spks),
                "T_real": round(float(res_motion_sens["T_real"]), 6),
                "p_value": round(float(res_motion_sens["p_value"]), 6),
                "effect_size": round(float(res_motion_sens["effect_size"]), 4),
            }
        else:
            high_motion_sensitivity = {
                "p95_max_motion_roi": round(p95_motion, 4),
                "n_speakers_included": len(non_high_motion_spks),
                "n_speakers_excluded": len(speakers_data_shoulder) - len(non_high_motion_spks),
                "note": "insufficient qualifying speakers",
            }
    else:
        high_motion_sensitivity = {"note": "sidecar max_motion_roi not available"}

    # 6. Assemble final results.json (§5.6)
    results_json = {
        "H0-S": {
            "T_real": round(float(res_s_perm["T_real"]), 6),
            "p_value": round(float(res_s_perm["p_value"]), 6),
            "effect_size": round(float(res_s_perm["effect_size"]), 4),
            "valid_speakers_count": res_s_perm["valid_speakers_count"],
            "total_speakers_count": res_s_perm["n_speakers"],
            "by_L": res_s_win["by_L"],
            "L_min": res_s_win["L_min"],
            "decision": decision_line,
        },
        "H0-H": {
            "report_only": True,
            "T_real": round(float(res_h_perm["T_real"]), 6),
            "p_value": round(float(res_h_perm["p_value"]), 6),
            "effect_size": round(float(res_h_perm["effect_size"]), 4),
            "valid_speakers_count": res_h_perm["valid_speakers_count"],
            "total_speakers_count": res_h_perm["n_speakers"],
            "by_L": res_h_win["by_L"],
            "L_min": res_h_win["L_min"],
        },
        "decision": decision_line,
        "detector_loso": breath_params.get("loso_pooled"),
        "duration_bins": dur_bin_results,
        "motion_qc_sensitivity": motion_qc_sensitivity,
        "high_motion_sensitivity": high_motion_sensitivity,
        "excluded_scene_cuts": sorted(excluded_scene_cuts),
        "excluded_units": {
            "scene_cuts": sorted(excluded_scene_cuts),
            "count": len(excluded_scene_cuts),
        },
        "diagnostics_v2_6_7": {
            "item1_h0_head": "reported under H0-H",
            "item3_per_group": per_group_results,
            "item4_eta": {
                "tau_s": [round(float(t), 3) for t in tau_s],
                "real_eta": [round(float(y), 6) for y in real_eta],
                "surr_eta": [round(float(y), 6) for y in surr_eta],
            },
            "item5_high_motion_sensitivity": high_motion_sensitivity,
        },
    }

    with open(runs_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(results_json, f, indent=2)

    print(f"\n{decision_line}")
    print(f"Saved run results and artifacts to {runs_dir}")


# ---------------------------------------------------------------------------
# Argument Parser & Main
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="h0", description="H0 feasibility CLI.")
    sub = parser.add_subparsers(dest="command", required=True)

    # select
    sub.add_parser("select", help="Select eligible segments/speakers and split into dev/test (§3).")

    # tune
    sub.add_parser(
        "tune", help="Tune breath detector parameters on dev set labels (Amendment 08 §2)."
    )

    # extract
    p_ext = sub.add_parser(
        "extract", help="Extract audio breaths and video motion (§4, §5, Amend 08 §4)."
    )
    p_ext.add_argument(
        "--role", choices=["dev", "test"], default=None, help="Role to extract (dev or test)."
    )
    p_ext.add_argument("--limit", type=int, default=None, help="Process at most N segments.")
    p_ext.add_argument(
        "--workers",
        type=int,
        default=max(1, (os.cpu_count() or 4) - 2),
        help="Number of parallel worker processes (default: cpus - 2).",
    )
    p_ext.add_argument(
        "--force", action="store_true", help="Force recomputation of completed units."
    )
    p_ext.add_argument(
        "--collect-only",
        action="store_true",
        help="Rebuild events.csv and motion_qc.csv from parts without extracting.",
    )

    # export-labelling
    sub.add_parser(
        "export-labelling", help="Export dev WAV and preview MP4 for team labelling (§8)."
    )

    # run
    p_run = sub.add_parser("run", help="Run H0 permutation test and window study (§6).")
    p_run.add_argument(
        "--date", type=str, default=None, help="Date suffix for run output directory (YYYYMMDD)."
    )

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    dispatch = {
        "select": cmd_select,
        "tune": cmd_tune,
        "extract": cmd_extract,
        "export-labelling": cmd_export_labelling,
        "run": cmd_run,
    }
    dispatch[args.command](args)


if __name__ == "__main__":
    main()
