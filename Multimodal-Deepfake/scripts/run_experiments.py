#!/usr/bin/env python3
"""Report-only experiment runner for respsync (PLAN_04 Bundle 4a extensions).

Implements stages: b1, fusion, latency, avoffset, wlen, crf.
All test access requires --final. Nothing is trained or selected on test.
Only the pre-registered H1-Fus logistic-regression fusion is fitted on val.

Usage:
    python scripts/run_experiments.py --final [options]

See --help for full argument list.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import pickle
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

# ── Path bootstrap ────────────────────────────────────────────────────────────
_REPO = Path(__file__).resolve().parent.parent
for _d in (str(_REPO / "src"), str(_REPO / "scripts")):
    if _d not in sys.path:
        sys.path.insert(0, _d)

from respsync.h1eval import (  # noqa: E402
    SCORE_COLUMNS,
    check_test_split_guard,
    validate_scores_df,
)
from respsync.sig10 import load_sig10  # noqa: E402
from respsync.sslnet import (  # noqa: E402
    SHOULDER_CHANNELS_4,
    SSLNet,
    robust_zscore_per_window,
    score_window_dzs,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("run_experiments")

# ── Constants ─────────────────────────────────────────────────────────────────
ALL_STAGES = ("b1", "fusion", "latency", "avoffset", "wlen", "crf")
WLEN_LENGTHS = (4, 6, 8, 10, 15, 20, 30)
CRF_VALUES = (28, 33)
AVOFFSET_SHIFTS = (-3, -2, -1, 1, 2, 3)
N_AUDIO_CHANNELS = 6  # audio view channels in sslnet


# ── Argument parsing ──────────────────────────────────────────────────────────


def parse_args(args_list: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Report-only experiment runner (B1, fusion, latency, avoffset, wlen, crf).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--final",
        action="store_true",
        default=False,
        help="Enable evaluation on test split (required; script refuses without it).",
    )
    parser.add_argument("--device", type=str, default="cpu", help="PyTorch device.")
    parser.add_argument("--workers", type=int, default=1, help="Worker threads for scoring.")
    parser.add_argument(
        "--out-root",
        type=str,
        default="outputs/h1/out_b4a",
        help="Root output directory.",
    )
    parser.add_argument(
        "--syncnet-dir",
        type=str,
        default=None,
        help="Path to syncnet_python repo (joonson/syncnet_python).",
    )
    parser.add_argument(
        "--b1-procs",
        type=int,
        default=2,
        help="Number of parallel processes for B1 SyncNet scoring.",
    )
    parser.add_argument(
        "--stages",
        type=str,
        default=",".join(ALL_STAGES),
        help="Comma-separated list of stages to run.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="Force recomputation, overwriting existing outputs.",
    )
    return parser.parse_args(args_list)


# ── Guard ─────────────────────────────────────────────────────────────────────


def check_final_guard(final: bool) -> None:
    """Refuse to run any test-split work without --final."""
    if not final:
        raise PermissionError(
            "This script requires --final to access the test split. "
            "Run with --final only for the one-time experiment evaluation."
        )


# ── Path helpers ──────────────────────────────────────────────────────────────


def resolve_paths(out_root: Path) -> dict[str, Path]:
    """Build the standard path map for all experiment stages."""
    h1 = _REPO / "outputs" / "h1"
    return {
        "real_dir": h1 / "real",
        "pilot_done": h1 / "pilot" / "done",
        "pilot_fakes": h1 / "pilot" / "fakes",
        "windows_csv": h1 / "windows.csv",
        "jobs_csv": h1 / "jobs.csv",
        "sig10_pose": out_root / "sig10_pose",
        "boxes_pose": out_root / "shoulder_boxes_pose.csv",
        "boxes_fakes": out_root / "shoulder_boxes_pose_fakes.csv",
        "frozen_scores": out_root / "h1val" / "final" / "scores",
        "exp": out_root / "h1val" / "exp",
        "runs_dir": out_root / "runs",
    }


def exp_dir(paths: dict[str, Path], stage: str) -> Path:
    d = paths["exp"] / stage
    d.mkdir(parents=True, exist_ok=True)
    return d


# ── Clip/manifest helpers ─────────────────────────────────────────────────────


def load_windows_and_jobs(
    paths: dict[str, Path],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    win_csv = paths["windows_csv"]
    job_csv = paths["jobs_csv"]
    if not win_csv.exists():
        raise FileNotFoundError(f"windows.csv not found: {win_csv}")
    if not job_csv.exists():
        raise FileNotFoundError(f"jobs.csv not found: {job_csv}")
    windows_df = pd.read_csv(win_csv)
    jobs_df = pd.read_csv(job_csv)
    return windows_df, jobs_df


def build_clip_list(
    windows_df: pd.DataFrame,
    jobs_df: pd.DataFrame,
    paths: dict[str, Path],
    splits: tuple[str, ...] = ("val", "test"),
    types: tuple[str, ...] = ("real", "F1", "F2", "F3"),
) -> list[dict[str, Any]]:
    """Build a flat list of clip records for the given splits and types."""
    clips: list[dict[str, Any]] = []

    # Real clips
    for _, row in windows_df.iterrows():
        split = str(row["split"])
        if split not in splits:
            continue
        wid = str(row["window_id"])
        clips.append({
            "window_id": wid,
            "type": "real",
            "split": split,
            "speaker": str(row["speaker"]),
            "dur_s": float(row.get("len_s", 30.0)),
            "video_path": str(paths["real_dir"] / f"{wid}.mp4"),
            "file_stem": wid,
        })

    # Fake clips
    for _, row in jobs_df.iterrows():
        split = str(row["split"])
        ftype = str(row["type"])
        if split not in splits or ftype not in types:
            continue
        wid = str(row["window_id"])
        jid = int(row["job_id"])
        file_stem = f"{ftype}__{wid}"
        dur_s = 15.0 if (ftype == "F3" or wid.endswith("__w15")) else float(row.get("len_s", 30.0))
        clips.append({
            "window_id": wid,
            "job_id": jid,
            "type": ftype,
            "split": split,
            "speaker": str(row["speaker"]),
            "dur_s": dur_s,
            "file_stem": file_stem,
            "video_path": _resolve_fake_video(row, paths),
        })

    return clips


def _resolve_fake_video(row: Any, paths: dict[str, Path]) -> str:
    """Try to resolve the fake video path from receipt/pilot directories."""
    # Try direct video_path column first
    if "video_path" in row and pd.notna(row["video_path"]) and str(row["video_path"]).strip():
        vp = Path(str(row["video_path"]).strip())
        if vp.exists():
            return str(vp)

    out_name = str(row.get("out_name", "")).strip() if pd.notna(row.get("out_name")) else ""
    ftype = str(row.get("type", "")).strip() if pd.notna(row.get("type")) else ""
    remote_path = (
        str(row.get("remote_path", "")).strip() if pd.notna(row.get("remote_path")) else ""
    )

    names: list[str] = []
    if out_name:
        names.append(out_name)
        if not (out_name.endswith(".mp4") or out_name.endswith(".mkv")):
            names.extend([f"{out_name}.mp4", f"{out_name}.mkv"])

    fakes_dir = paths.get("pilot_fakes")
    done_dir = paths.get("pilot_done")
    pilot_root = done_dir.parent if done_dir else None

    # Check remote_path first if available
    if remote_path and pilot_root:
        cand = pilot_root / remote_path
        if cand.exists():
            return str(cand)

    bases = [d for d in (fakes_dir, done_dir) if d is not None]
    for base in bases:
        for name in names:
            if ftype:
                cand = base / ftype / name
                if cand.exists():
                    return str(cand)
            cand = base / name
            if cand.exists():
                return str(cand)

    return ""


# ── Frozen score loader ───────────────────────────────────────────────────────


def load_frozen_scores(paths: dict[str, Path], name: str) -> pd.DataFrame:
    """Load a frozen score CSV from the final scores directory."""
    p = paths["frozen_scores"] / f"{name}.csv"
    if not p.exists():
        # Fallback 1: out_root / h1val / scores / {name}.csv
        alt1 = paths["frozen_scores"].parent.parent / "scores" / f"{name}.csv"
        # Fallback 2: outputs/h1/final_out/final_results/h1val/final/scores / {name}.csv
        alt2 = (
            _REPO
            / "outputs"
            / "h1"
            / "final_out"
            / "final_results"
            / "h1val"
            / "final"
            / "scores"
            / f"{name}.csv"
        )
        if alt1.exists():
            p = alt1
        elif alt2.exists():
            p = alt2
        else:
            raise FileNotFoundError(f"Frozen score file not found: {p}")
    df = pd.read_csv(p)
    validate_scores_df(df)
    return df


# ══════════════════════════════════════════════════════════════════════════════
# Stage B1 — SyncNet scoring
# ══════════════════════════════════════════════════════════════════════════════


def _compute_b1_conf_from_dists(
    dists: np.ndarray,
    frame_indices: np.ndarray,
    unit_start: int,
    unit_end: int,
    min_tracked_frac: float = 0.50,
) -> tuple[float, bool]:
    """Compute SyncNet conf score for a time unit.

    Parameters
    ----------
    dists : np.ndarray
        Per-frame AV distances array, shape (n_frames, n_offsets).
        Offsets cover -15..+15 (31 offsets).
    frame_indices : np.ndarray
        Global frame index for each row in dists.
    unit_start : int
        First frame index (inclusive) belonging to this unit.
    unit_end : int
        Last frame index (exclusive) belonging to this unit.
    min_tracked_frac : float
        Minimum fraction of unit frames that must be tracked.

    Returns
    -------
    tuple[float, bool]
        (conf, failed) where conf = median(mdist) - min(mdist),
        and failed=True means the unit is untracked or under-tracked.
    """
    unit_frames = (frame_indices >= unit_start) & (frame_indices < unit_end)
    n_unit = unit_end - unit_start
    n_tracked = int(np.sum(unit_frames))

    if n_unit == 0 or n_tracked < max(1, int(min_tracked_frac * n_unit)):
        return 0.0, True

    unit_dists = dists[unit_frames]  # (n_tracked, n_offsets)
    mdist = unit_dists.mean(axis=0)  # per-offset mean across unit frames
    conf = float(np.median(mdist) - np.min(mdist))
    return conf, False


def extract_longest_track_dists(
    tracks: Any,
    activesd: Any,
) -> tuple[np.ndarray, np.ndarray] | tuple[None, None]:
    """Extract longest track and corresponding dists.

    Each track in tracks has track['track']['frame'] = global frame indices.
    activesd is a list of per-track dists arrays of shape (n_frames, 31).
    Truncates to the shorter of the two lengths.
    """
    if not tracks or not activesd:
        return None, None

    best_idx = -1
    max_len = 0

    for i, tr in enumerate(tracks):
        frames = None
        if isinstance(tr, dict):
            if "track" in tr and isinstance(tr["track"], dict) and "frame" in tr["track"]:
                frames = tr["track"]["frame"]
            elif "frame" in tr:
                frames = tr["frame"]
        elif hasattr(tr, "frame"):
            frames = tr.frame

        if frames is not None and len(frames) > max_len and i < len(activesd):
            max_len = len(frames)
            best_idx = i

    if best_idx < 0 or max_len == 0:
        return None, None

    tr = tracks[best_idx]
    if (
        isinstance(tr, dict)
        and "track" in tr
        and isinstance(tr["track"], dict)
        and "frame" in tr["track"]
    ):
        frames = tr["track"]["frame"]
    elif isinstance(tr, dict) and "frame" in tr:
        frames = tr["frame"]
    else:
        frames = getattr(tr, "frame", [])

    dists_arr = np.asarray(activesd[best_idx], dtype=np.float32)
    frame_arr = np.asarray(frames, dtype=np.int32)

    min_len = min(len(frame_arr), len(dists_arr))
    if min_len == 0:
        return None, None

    return dists_arr[:min_len], frame_arr[:min_len]


def parse_syncnet_pickles(
    tracks_file: str | Path,
    activesd_file: str | Path,
) -> tuple[np.ndarray, np.ndarray] | tuple[None, None]:
    """Parse tracks.pckl and activesd.pckl from SyncNet pipeline."""
    with open(tracks_file, "rb") as f:
        tracks = pickle.load(f)
    with open(activesd_file, "rb") as f:
        activesd = pickle.load(f)
    return extract_longest_track_dists(tracks, activesd)


def _run_syncnet_on_clip(
    args: tuple[dict[str, Any], str | None, Path, Path, bool],
) -> dict[str, Any]:
    """Worker function: run official SyncNet pipeline via subprocess on a single clip.

    Always returns a result dict. If failed, dists=None and failed=True.
    """
    clip, syncnet_dir, cache_dir, tmp_base, force = args
    stem = clip["file_stem"]
    npz_path = cache_dir / f"{stem}.npz"

    # Check cache first
    if not force and npz_path.exists():
        try:
            data = np.load(npz_path)
            dists = data["dists"]
            frame_indices = data["frame_indices"]
            return {
                "clip": clip,
                "dists": dists,
                "frame_indices": frame_indices,
                "failed": False,
            }
        except Exception as exc:
            log.warning("B1: corrupted cache %s (%s), re-running", npz_path, exc)

    video_path = clip.get("video_path", "")
    if not video_path or not Path(video_path).exists():
        log.warning("B1: video not found for %s (%s)", stem, video_path)
        return {
            "clip": clip,
            "dists": None,
            "frame_indices": None,
            "failed": True,
            "error": "video not found",
        }

    if not syncnet_dir or not Path(syncnet_dir).exists():
        log.warning("B1: --syncnet-dir not provided or missing: %s", syncnet_dir)
        return {
            "clip": clip,
            "dists": None,
            "frame_indices": None,
            "failed": True,
            "error": "syncnet_dir missing",
        }

    # Per-clip temp dir under exp/b1/tmp/
    clip_tmp_dir = tmp_base / stem
    if clip_tmp_dir.exists():
        shutil.rmtree(clip_tmp_dir, ignore_errors=True)
    clip_tmp_dir.mkdir(parents=True, exist_ok=True)
    dists = None
    frame_indices = None
    failed = False
    err_msg = ""

    try:
        ref = stem
        # Step 1: run_pipeline.py --videofile V --reference REF --data_dir TMP --overwrite
        cmd_pipeline = [
            sys.executable,
            "run_pipeline.py",
            "--videofile",
            str(video_path),
            "--reference",
            ref,
            "--data_dir",
            str(clip_tmp_dir),
            "--overwrite",
        ]
        ret_p = subprocess.run(
            cmd_pipeline,
            cwd=syncnet_dir,
            capture_output=True,
            timeout=600,
            check=False,
        )
        if ret_p.returncode != 0:
            failed = True
            err_msg = (
                f"run_pipeline failed (code {ret_p.returncode}): "
                f"{ret_p.stderr.decode('utf-8', errors='replace')[:200]}"
            )
            log.warning("B1: %s for %s", err_msg, stem)

        if not failed:
            # Step 2: run_syncnet.py --videofile V --reference REF --data_dir TMP
            cmd_syncnet = [
                sys.executable,
                "run_syncnet.py",
                "--videofile",
                str(video_path),
                "--reference",
                ref,
                "--data_dir",
                str(clip_tmp_dir),
            ]
            ret_s = subprocess.run(
                cmd_syncnet,
                cwd=syncnet_dir,
                capture_output=True,
                timeout=600,
                check=False,
            )
            if ret_s.returncode != 0:
                failed = True
                err_msg = (
                    f"run_syncnet failed (code {ret_s.returncode}): "
                    f"{ret_s.stderr.decode('utf-8', errors='replace')[:200]}"
                )
                log.warning("B1: %s for %s", err_msg, stem)

        if not failed:
            tracks_file = clip_tmp_dir / "pywork" / ref / "tracks.pckl"
            activesd_file = clip_tmp_dir / "pywork" / ref / "activesd.pckl"
            if not tracks_file.exists() or not activesd_file.exists():
                failed = True
                err_msg = (
                    f"output pickle missing (tracks: {tracks_file.exists()}, "
                    f"activesd: {activesd_file.exists()})"
                )
                log.warning("B1: %s for %s", err_msg, stem)
            else:
                dists, frame_indices = parse_syncnet_pickles(tracks_file, activesd_file)
                if dists is None or len(dists) == 0:
                    failed = True
                    err_msg = "no valid tracks or empty dists"
                    log.warning("B1: %s for %s", err_msg, stem)

    except subprocess.TimeoutExpired:
        failed = True
        err_msg = "timeout 600s expired"
        log.warning("B1: timeout expired for %s", stem)
    except Exception as exc:
        failed = True
        err_msg = f"exception: {exc}"
        log.warning("B1: error for %s: %s", stem, exc)
    finally:
        shutil.rmtree(clip_tmp_dir, ignore_errors=True)

    if not failed and dists is not None and frame_indices is not None:
        npz_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            npz_path,
            dists=dists.astype(np.float32),
            frame_indices=frame_indices.astype(np.int32),
        )

    return {
        "clip": clip,
        "dists": dists,
        "frame_indices": frame_indices,
        "failed": failed,
        "error": err_msg,
    }


def compute_b1_units(
    clip: dict[str, Any],
    dists: np.ndarray | None,
    frame_indices: np.ndarray | None,
    fps: float = 25.0,
    clip_failed: bool = False,
) -> list[dict[str, Any]]:
    """Compute B1 score rows for all required time units of a clip.

    Units:
    - Real/F1/F2: L=30 (whole), L=10 (thirds), L=15 (first 15 s)
    - F3: L=15 (whole 15 s), L=10 (first 10 s)

    window_id is always the source window_id (no type prefix; F3 keeps '__w15').
    Failed units get conf = 0, score = 0, and failed = True.
    """
    dur_s = float(clip.get("dur_s", 30.0))
    ftype = clip["type"]
    win_id = clip["window_id"]  # Source window_id without type prefix
    rows: list[dict[str, Any]] = []

    def _score(start_s: float, end_s: float, L_val: int, sub_idx: int) -> dict[str, Any]:
        start_f = int(round(start_s * fps))
        end_f = int(round(end_s * fps))
        n_unit_frames = int(round((end_s - start_s) * fps))

        if clip_failed or dists is None or frame_indices is None:
            conf = 0.0
            failed = True
            n_tracked = 0
            score = 0.0
        else:
            conf, failed = _compute_b1_conf_from_dists(dists, frame_indices, start_f, end_f)
            n_tracked = int(np.sum(
                (frame_indices >= start_f) & (frame_indices < end_f)
            ))
            score = -conf if not failed else 0.0

        return {
            "window_id": win_id,
            "sub_idx": sub_idx,
            "L": L_val,
            "type": ftype,
            "split": clip["split"],
            "speaker": clip["speaker"],
            "score": score,
            "conf": conf,
            "failed": failed,
            "n_frames_unit": n_unit_frames,
            "n_frames_tracked": n_tracked,
        }

    if ftype == "F3" or dur_s <= 15.0:
        rows.append(_score(0.0, min(15.0, dur_s), 15, 0))
        rows.append(_score(0.0, min(10.0, dur_s), 10, 0))
    else:
        rows.append(_score(0.0, min(30.0, dur_s), 30, 0))
        rows.append(_score(0.0, 15.0, 15, 0))
        for i in range(3):
            rows.append(_score(i * 10.0, (i + 1) * 10.0, 10, i))

    return rows


def run_b1(
    paths: dict[str, Path],
    windows_df: pd.DataFrame,
    jobs_df: pd.DataFrame,
    syncnet_dir: str | None,
    b1_procs: int,
    force: bool,
    final: bool,
) -> pd.DataFrame:
    """Run stage b1: SyncNet per-clip scoring for val+test splits."""
    check_final_guard(final)
    stage_dir = exp_dir(paths, "b1")
    cache_dir = stage_dir / "cache"
    tmp_base = stage_dir / "tmp"
    scores_dir = stage_dir / "scores"
    scores_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp_base.mkdir(parents=True, exist_ok=True)

    out_csv = scores_dir / "b1.csv"
    meta_csv = scores_dir / "b1_meta.csv"

    if out_csv.exists() and meta_csv.exists() and not force:
        log.info("B1: loading existing scores from %s", out_csv)
        df = pd.read_csv(out_csv)
        validate_scores_df(df)
        return df

    clips = build_clip_list(
        windows_df, jobs_df, paths, splits=("val", "test"), types=("real", "F1", "F2", "F3")
    )
    n_cached = sum(
        1 for c in clips if not force and (cache_dir / f"{c['file_stem']}.npz").exists()
    )
    log.info(
        "B1: processing %d clips with %d processes (%d already cached)",
        len(clips),
        b1_procs,
        n_cached,
    )

    worker_args = [(clip, syncnet_dir, cache_dir, tmp_base, force) for clip in clips]
    results: list[dict[str, Any]] = []
    total_clips = len(worker_args)
    done_count = 0
    fail_count = 0

    if b1_procs > 1:
        with Pool(b1_procs) as pool:
            for res in pool.imap_unordered(_run_syncnet_on_clip, worker_args):
                results.append(res)
                done_count += 1
                if res.get("failed", False):
                    fail_count += 1
                if done_count % 25 == 0 or done_count == total_clips:
                    log.info(
                        "B1 progress: %d/%d clips (%.1f%%) completed (%d failed so far)",
                        done_count,
                        total_clips,
                        100.0 * done_count / total_clips,
                        fail_count,
                    )
    else:
        for a in worker_args:
            res = _run_syncnet_on_clip(a)
            results.append(res)
            done_count += 1
            if res.get("failed", False):
                fail_count += 1
            if done_count % 25 == 0 or done_count == total_clips:
                log.info(
                    "B1 progress: %d/%d clips (%.1f%%) completed (%d failed so far)",
                    done_count,
                    total_clips,
                    100.0 * done_count / total_clips,
                    fail_count,
                )

    score_rows: list[dict[str, Any]] = []
    meta_rows: list[dict[str, Any]] = []
    failure_counts: dict[tuple[str, str], int] = {}

    for res in results:
        clip = res["clip"]
        dists = res.get("dists")
        frame_indices = res.get("frame_indices")
        clip_failed = res.get("failed", False)
        sp = clip["split"]
        tp = clip["type"]

        if clip_failed:
            failure_counts[(sp, tp)] = failure_counts.get((sp, tp), 0) + 1

        unit_rows = compute_b1_units(
            clip, dists, frame_indices, clip_failed=clip_failed
        )
        n_total_frames = max(1, int(round(clip["dur_s"] * 25.0)))
        tracked_len = len(frame_indices) if frame_indices is not None else 0
        tracked_frac = tracked_len / n_total_frames if not clip_failed else 0.0

        if dists is not None and len(dists) > 0 and not clip_failed:
            clip_mdist = dists.mean(axis=0)
            clip_offset = int(np.argmin(clip_mdist)) - 15
            clip_conf = float(np.median(clip_mdist) - np.min(clip_mdist))
        else:
            clip_offset = 0
            clip_conf = 0.0

        meta_row: dict[str, Any] = {
            "file_stem": clip["file_stem"],
            "window_id": clip["window_id"],
            "type": clip["type"],
            "split": clip["split"],
            "speaker": clip["speaker"],
            "dur_s": clip["dur_s"],
            "n_frames": n_total_frames,
            "n_tracked": tracked_len,
            "tracked_frac": round(tracked_frac, 4),
            "offset": clip_offset,
            "conf": round(clip_conf, 4),
            "failed": clip_failed,
        }

        for ur in unit_rows:
            score_rows.append({k: ur[k] for k in SCORE_COLUMNS})
            meta_row[f"conf_L{ur['L']}_sub{ur['sub_idx']}"] = ur["conf"]
            meta_row[f"failed_L{ur['L']}_sub{ur['sub_idx']}"] = ur["failed"]

        meta_rows.append(meta_row)

    log.info("B1 failure counts per split and type:")
    for (sp, tp), count in sorted(failure_counts.items()):
        log.info("  Split: %s, Type: %s: %d failed clips", sp, tp, count)

    df_scores = pd.DataFrame(score_rows, columns=list(SCORE_COLUMNS))
    df_scores = df_scores.sort_values(["window_id", "sub_idx", "L"]).reset_index(drop=True)
    validate_scores_df(df_scores)
    df_scores.to_csv(out_csv, index=False)

    df_meta = pd.DataFrame(meta_rows)
    if "file_stem" in df_meta.columns:
        df_meta = df_meta.sort_values("file_stem").reset_index(drop=True)
    df_meta.to_csv(meta_csv, index=False)

    # Dev check: val AUC per fake type
    for ftype in ("F1", "F2"):
        for L_val in (10, 30):
            sub = df_scores[(df_scores["split"] == "val") & (df_scores["L"] == L_val)]
            real_mask = sub["type"] == "real"
            fake_mask = sub["type"] == ftype
            if real_mask.any() and fake_mask.any():
                try:
                    auc = roc_auc_score(
                        [0] * real_mask.sum() + [1] * fake_mask.sum(),
                        pd.concat([sub[real_mask]["score"], sub[fake_mask]["score"]]).tolist(),
                    )
                    log.info("B1 val AUC (%s, L=%d): %.4f", ftype, L_val, auc)
                except ValueError:
                    pass

    log.info("B1: wrote %d score rows to %s", len(df_scores), out_csv)
    return df_scores


# ══════════════════════════════════════════════════════════════════════════════
# Stage FUSION — H1-Fus pre-registered LR fusion
# ══════════════════════════════════════════════════════════════════════════════


def run_fusion(
    paths: dict[str, Path],
    b1_scores: pd.DataFrame,
    final: bool,
) -> dict[str, Any]:
    """Fit LR on val, apply to test. Report AUC and H1-Fus verdict."""
    check_final_guard(final)
    stage_dir = exp_dir(paths, "fusion")

    dzs_scores = load_frozen_scores(paths, "d_zs_ens")

    results: dict[str, Any] = {}
    eval_rows: list[dict[str, Any]] = []

    for L_val in (10, 30):
        # ── Fit on val (F1+F2 pooled) ─────────────────────────────────────
        merge_cols = ["window_id", "sub_idx", "L", "type", "split", "speaker"]
        val_dzs = dzs_scores[(dzs_scores["split"] == "val") & (dzs_scores["L"] == L_val)].copy()
        val_b1 = b1_scores[(b1_scores["split"] == "val") & (b1_scores["L"] == L_val)].copy()

        val_merged = pd.merge(val_dzs, val_b1, on=merge_cols, suffixes=("_dzs", "_b1"))
        val_real = val_merged[val_merged["type"] == "real"]
        val_fake = val_merged[val_merged["type"].isin(["F1", "F2"])]

        if val_real.empty or val_fake.empty:
            log.warning("Fusion L=%d: not enough val data to fit.", L_val)
            continue

        val_data = pd.concat([val_real.assign(label=0), val_fake.assign(label=1)])
        X_val = val_data[["score_dzs", "score_b1"]].to_numpy()
        y_val = val_data["label"].to_numpy()

        # Verify fit sees only val
        assert not (val_data["split"] != "val").any(), "Fusion fit saw non-val data!"

        scaler = StandardScaler()
        X_val_sc = scaler.fit_transform(X_val)
        clf = LogisticRegression(C=1.0, random_state=42, max_iter=500)
        clf.fit(X_val_sc, y_val)

        # Save model params
        model_meta = {
            "L": L_val,
            "scaler_mean": scaler.mean_.tolist(),
            "scaler_scale": scaler.scale_.tolist(),
            "coef": clf.coef_.tolist(),
            "intercept": clf.intercept_.tolist(),
        }
        with open(stage_dir / f"fusion_model_L{L_val}.json", "w") as f:
            json.dump(model_meta, f, indent=2)

        # ── Apply to test ──────────────────────────────────────────────────
        check_test_split_guard("test", final=final)

        tst_dzs = dzs_scores[(dzs_scores["split"] == "test") & (dzs_scores["L"] == L_val)].copy()
        tst_b1 = b1_scores[(b1_scores["split"] == "test") & (b1_scores["L"] == L_val)].copy()

        # For F3 at L=10/15: use the L=10 model for both
        if L_val == 10:
            f3_dzs = dzs_scores[
                (dzs_scores["split"] == "test")
                & (dzs_scores["type"] == "F3")
                & (dzs_scores["L"].isin([10, 15]))
            ].copy()
            f3_b1 = b1_scores[
                (b1_scores["split"] == "test")
                & (b1_scores["type"] == "F3")
                & (b1_scores["L"].isin([10, 15]))
            ].copy()
            extra_dzs = f3_dzs[f3_dzs["L"] != 10]
            extra_b1 = f3_b1[f3_b1["L"] != 10]
            # Include real at L=15 for F3 L=15 comparison
            real_15_dzs = dzs_scores[
                (dzs_scores["split"] == "test")
                & (dzs_scores["type"] == "real")
                & (dzs_scores["L"] == 15)
            ].copy()
            real_15_b1 = b1_scores[
                (b1_scores["split"] == "test")
                & (b1_scores["type"] == "real")
                & (b1_scores["L"] == 15)
            ].copy()
            extra_dzs = pd.concat([extra_dzs, real_15_dzs], ignore_index=True)
            extra_b1 = pd.concat([extra_b1, real_15_b1], ignore_index=True)
            tst_dzs = pd.concat([tst_dzs, extra_dzs], ignore_index=True)
            tst_b1 = pd.concat([tst_b1, extra_b1], ignore_index=True)

        tst_merged = pd.merge(tst_dzs, tst_b1, on=merge_cols, suffixes=("_dzs", "_b1"))
        if tst_merged.empty:
            log.warning("Fusion L=%d: no test data after merge.", L_val)
            continue

        # Assert that the test merge keeps 100 % of the frozen d_zs_ens rows for real/F1/F2/F3
        check_types = ("real", "F1", "F2", "F3") if L_val == 10 else ("real", "F1", "F2")
        for t in check_types:
            n_dzs = len(tst_dzs[tst_dzs["type"] == t])
            n_merged = len(tst_merged[tst_merged["type"] == t])
            assert n_merged == n_dzs and n_dzs > 0, (
                f"Fusion L={L_val}: test merge kept {n_merged}/{n_dzs} rows for type {t} "
                "(expected 100%)"
            )

        X_tst = tst_merged[["score_dzs", "score_b1"]].to_numpy()
        X_tst_sc = scaler.transform(X_tst)
        fusion_probs = clf.predict_proba(X_tst_sc)[:, 1]
        tst_merged["score_fusion"] = fusion_probs

        # Build fusion scores DataFrame
        fusion_df = tst_merged[merge_cols].copy()
        fusion_df["score"] = fusion_probs
        fusion_df.to_csv(stage_dir / f"fusion_scores_L{L_val}.csv", index=False)

        # ── Evaluate ───────────────────────────────────────────────────────
        eval_targets: list[tuple[str, int]] = [
            ("F1", L_val),
            ("F2", L_val),
            ("pooled_F1_F2", L_val),
        ]
        if L_val == 10:
            eval_targets.append(("F3", 10))
            eval_targets.append(("F3", 15))

        for ftype, eval_L in eval_targets:
            for method_name, score_col in [
                ("B1", "score_b1"),
                ("d_zs_ens", "score_dzs"),
                ("fusion", "score_fusion"),
            ]:
                sub = tst_merged[tst_merged["L"] == eval_L].copy()
                real_sub = sub[sub["type"] == "real"]
                if ftype == "pooled_F1_F2":
                    fake_sub = sub[sub["type"].isin(["F1", "F2"])]
                elif ftype == "F3":
                    fake_sub = sub[sub["type"] == "F3"]
                    real_sub = real_sub[real_sub["sub_idx"] == 0]
                else:
                    fake_sub = sub[sub["type"] == ftype]

                if real_sub.empty or fake_sub.empty:
                    continue

                eval_data = pd.concat([
                    real_sub.assign(label=0),
                    fake_sub.assign(label=1),
                ])
                y_t = eval_data["label"].to_numpy()
                y_p = eval_data[score_col].to_numpy()

                try:
                    auc = float(roc_auc_score(y_t, y_p))
                except ValueError:
                    auc = 0.5

                # Speaker bootstrap CI
                speakers = eval_data["speaker"].unique()
                rng = np.random.default_rng(42)
                boot_aucs = []
                for _ in range(2000):
                    s_sample = rng.choice(speakers, size=len(speakers), replace=True)
                    idx = np.concatenate([
                        np.where(eval_data["speaker"].to_numpy() == s)[0] for s in s_sample
                    ])
                    bt = y_t[idx]
                    bp = y_p[idx]
                    if len(np.unique(bt)) > 1:
                        try:
                            boot_aucs.append(float(roc_auc_score(bt, bp)))
                        except ValueError:
                            pass
                ci_lo = float(np.percentile(boot_aucs, 2.5)) if boot_aucs else auc
                ci_hi = float(np.percentile(boot_aucs, 97.5)) if boot_aucs else auc

                row = {
                    "method": method_name,
                    "split": "test",
                    "type": ftype,
                    "L": eval_L,
                    "auc": round(auc, 4),
                    "ci_lower": round(ci_lo, 4),
                    "ci_upper": round(ci_hi, 4),
                    "n_real": len(real_sub),
                    "n_fake": len(fake_sub),
                    "n_speakers": len(speakers),
                }
                eval_rows.append(row)
                log.info(
                    "Fusion L=%d %s vs %s AUC=%.4f [%.4f, %.4f]",
                    eval_L, method_name, ftype, auc, ci_lo, ci_hi,
                )

        # ── Paired CI fusion - B1 and fusion - d_zs_ens ───────────────────
        for ftype, eval_L in eval_targets:
            sub = tst_merged[tst_merged["L"] == eval_L].copy()
            real_sub = sub[sub["type"] == "real"].copy()
            if ftype == "pooled_F1_F2":
                fake_sub = sub[sub["type"].isin(["F1", "F2"])].copy()
            elif ftype == "F3":
                fake_sub = sub[sub["type"] == "F3"].copy()
                real_sub = real_sub[real_sub["sub_idx"] == 0]
            else:
                fake_sub = sub[sub["type"] == ftype].copy()

            if real_sub.empty or fake_sub.empty:
                continue

            all_data = pd.concat([real_sub.assign(label=0), fake_sub.assign(label=1)])
            y_t = all_data["label"].to_numpy()
            speakers = all_data["speaker"].unique()
            rng = np.random.default_rng(42)

            for (a_col, b_col, delta_label) in [
                ("score_fusion", "score_b1", "fusion_minus_B1"),
                ("score_fusion", "score_dzs", "fusion_minus_dzs"),
            ]:
                pred_a = all_data[a_col].to_numpy()
                pred_b = all_data[b_col].to_numpy()
                try:
                    delta = float(roc_auc_score(y_t, pred_a)) - float(
                        roc_auc_score(y_t, pred_b)
                    )
                except ValueError:
                    delta = 0.0

                boot_deltas = []
                for _ in range(2000):
                    s_sample = rng.choice(speakers, size=len(speakers), replace=True)
                    idx = np.concatenate([
                        np.where(all_data["speaker"].to_numpy() == s)[0] for s in s_sample
                    ])
                    bt = y_t[idx]
                    if len(np.unique(bt)) > 1:
                        try:
                            bd = float(roc_auc_score(bt, pred_a[idx])) - float(
                                roc_auc_score(bt, pred_b[idx])
                            )
                            boot_deltas.append(bd)
                        except ValueError:
                            pass

                ci_lo = float(np.percentile(boot_deltas, 2.5)) if boot_deltas else delta
                ci_hi = float(np.percentile(boot_deltas, 97.5)) if boot_deltas else delta
                ci_above_zero = bool(ci_lo > 0)

                eval_rows.append({
                    "method": delta_label,
                    "split": "test",
                    "type": ftype,
                    "L": eval_L,
                    "auc": round(delta, 4),
                    "ci_lower": round(ci_lo, 4),
                    "ci_upper": round(ci_hi, 4),
                    "ci_above_zero": ci_above_zero,
                })

                # H1-Fus verdict
                if delta_label == "fusion_minus_B1" and ftype == "pooled_F1_F2" and eval_L == 10:
                    verdict = "HOLDS" if ci_above_zero else "FAILS"
                    results["h1_fus_verdict"] = verdict
                    results["h1_fus_delta_auc"] = round(delta, 4)
                    results["h1_fus_ci_lower"] = round(ci_lo, 4)
                    results["h1_fus_ci_upper"] = round(ci_hi, 4)
                    log.info(
                        "H1-Fus verdict: %s (ΔAUC=%.4f, CI=[%.4f, %.4f])",
                        verdict, delta, ci_lo, ci_hi,
                    )

    results["eval_rows"] = eval_rows
    return results


# ══════════════════════════════════════════════════════════════════════════════
# Stage LATENCY — CPU latency profiling
# ══════════════════════════════════════════════════════════════════════════════


def load_breath_params(bp_path: Path | None = None) -> dict[str, Any]:
    """Load breath detector parameters from JSON when present, else defaults.

    Defaults match sig10.extract_sig10_channels:
    k_db=6.0, smooth_frames=5, min_s=0.2, max_s=1.5, hop_s=0.010, fill_s=0.05.
    """
    defaults = {
        "k_db": 6.0,
        "smooth_frames": 5,
        "min_s": 0.2,
        "max_s": 1.5,
        "hop_s": 0.010,
        "fill_s": 0.05,
    }
    if bp_path is None:
        for cand in [
            _REPO / "outputs/runs/h0_20261009/breath_params.json",
            Path("outputs/runs/h0_20261009/breath_params.json"),
        ]:
            if cand.exists():
                bp_path = cand
                break

    if bp_path is not None and Path(bp_path).exists():
        try:
            with open(bp_path, encoding="utf-8") as f:
                cfg = json.load(f)
            return {
                "k_db": float(cfg.get("k_db", defaults["k_db"])),
                "smooth_frames": int(cfg.get("smooth_frames", defaults["smooth_frames"])),
                "min_s": float(cfg.get("min_s", defaults["min_s"])),
                "max_s": float(cfg.get("max_s", defaults["max_s"])),
                "hop_s": float(cfg.get("hop_s", defaults["hop_s"])),
                "fill_s": float(cfg.get("fill_s", defaults["fill_s"])),
            }
        except Exception as exc:
            log.warning("Latency: error reading breath_params.json (%s), using defaults.", exc)
    return defaults


def get_cpu_model() -> str:
    """Read CPU model name from /proc/cpuinfo ('model name'), or Windows registry/platform."""
    cpuinfo_path = Path("/proc/cpuinfo")
    if cpuinfo_path.exists():
        try:
            with open(cpuinfo_path, encoding="utf-8") as f:
                for line in f:
                    if ":" in line:
                        k, v = line.split(":", 1)
                        if k.strip().lower() == "model name":
                            model = v.strip()
                            if model:
                                return model
        except Exception:
            pass

    # Windows registry / WMIC fallback
    if platform.system() == "Windows":
        try:
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            )
            reg_name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            reg_name = str(reg_name).strip()
            proc = platform.processor()
            if reg_name and proc:
                return f"{reg_name} ({proc})"
            if reg_name:
                return reg_name
        except Exception:
            pass

    return platform.processor() or platform.machine() or "unknown"


def parse_threads_arg(threads_str: str) -> list[tuple[str, int]]:
    """Parse comma-separated threads argument like '1,all' or '1,4'."""
    cpu_cores = os.cpu_count() or 1
    configs: list[tuple[str, int]] = []
    for item in str(threads_str).split(","):
        t_str = item.strip().lower()
        if not t_str:
            continue
        if t_str == "all":
            configs.append(("threads_all", cpu_cores))
        else:
            try:
                n = int(t_str)
                configs.append((f"threads_{n}", n))
            except ValueError:
                log.warning("Invalid thread spec '%s', ignoring.", item)
    if not configs:
        configs = [("threads_1", 1), ("threads_all", cpu_cores)]
    return configs


def profile_pose_latency_step(
    video_path: str | Path,
    dur_s: float = 10.0,
    cfg: dict[str, Any] | None = None,
) -> float:
    """Run and time the pose box detection step for latency profiling."""
    from respsync.posebox import detect_pose_boxes

    t0 = time.perf_counter()
    detect_pose_boxes(video_path, dur_s=dur_s, cfg=cfg)
    return time.perf_counter() - t0


def profile_audio_latency_step(
    audio_path: str | Path,
    dur_s: float = 10.0,
    breath_params: dict[str, Any] | None = None,
) -> float:
    """Run and time the audio features + pause detection step for latency profiling."""
    from respsync.breath import detect_pause_events, extract_audio_features
    from respsync.media import read_audio

    bp = breath_params if breath_params is not None else load_breath_params()
    t0 = time.perf_counter()
    audio = read_audio(audio_path, start_s=0.0, dur_s=dur_s, sr=16000)
    feats = extract_audio_features(audio, sr=16000, frame_len_s=0.025, hop_s=0.010)
    detect_pause_events(
        feats["E"],
        feats["N"],
        k_db=bp["k_db"],
        smooth_frames=bp["smooth_frames"],
        min_s=bp["min_s"],
        max_s=bp["max_s"],
        hop_s=bp["hop_s"],
        fill_s=bp["fill_s"],
    )
    return time.perf_counter() - t0


def run_latency(
    paths: dict[str, Path],
    windows_df: pd.DataFrame,
    device: str = "cpu",
    final: bool = True,
    n_clips: int = 20,
    threads: str = "1,all",
    out_filename: str | Path | None = None,
) -> dict[str, Any]:
    """Profile front-end latency on test real clips (CPU).

    Never reads cached previous results (no reading of exp_results.json or
    latency_results.json); always measures fresh.
    """
    check_final_guard(final)
    import torch

    check_test_split_guard("test", final=final)

    stage_dir = exp_dir(paths, "latency")

    test_real = windows_df[windows_df["split"] == "test"].head(n_clips)
    real_dir = paths["real_dir"]
    sig_dir = paths["sig10_pose"]
    runs_dir = paths["runs_dir"]

    # Load SSL model for d-zs encoder inference
    ckpt_path = runs_dir / "ssl_pose_sym_s42" / "best_model.pt"
    if not ckpt_path.exists():
        log.warning("Latency: SSL checkpoint not found at %s, skipping.", ckpt_path)
        return {"error": f"checkpoint not found: {ckpt_path}"}

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = SSLNet(shoulder_in_channels=4, emb_dim=64)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    audio_stats = ckpt["config"]["audio_stats"]

    # Count parameters
    n_audio = sum(p.numel() for p in model.audio_encoder.parameters())
    n_shoulder = sum(p.numel() for p in model.shoulder_encoder.parameters())
    n_temp = model.logit_scale.numel()

    from respsync.milnet import GatedAttentionMIL

    mil_head = GatedAttentionMIL(
        coupling_dim=19, hint_dim=6, value_hidden=32, attn_hidden=32
    )
    n_mil_head = sum(p.numel() for p in mil_head.parameters())

    summary: dict[str, Any] = {
        "cpu_model": get_cpu_model(),
        "n_clips": len(test_real),
        "n_audio_encoder_params": n_audio,
        "n_shoulder_encoder_params": n_shoulder,
        "n_temperature_params": n_temp,
        "n_ssl_encoder_total": n_audio + n_shoulder + n_temp,
        "n_mil_head_params": n_mil_head,
    }

    bp = load_breath_params()
    thread_configs = parse_threads_arg(threads)

    for cfg_name, n_th in thread_configs:
        torch.set_num_threads(n_th)
        step_times: dict[str, list[float]] = {
            "audio_features": [],
            "pose_box_detection": [],
            "shoulder_flow": [],
            "sig10_assembly": [],
            "dzs_encoder": [],
        }

        for _, row in test_real.iterrows():
            wid = str(row["window_id"])
            mp4 = real_dir / f"{wid}.mp4"
            npz = sig_dir / f"{wid}.npz"

            if not mp4.exists() or not npz.exists():
                continue

            # Trim to first 10 s with ffmpeg
            with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tf:
                tmp_mp4 = tf.name
            try:
                from respsync.media import find_ffmpeg

                ffmpeg_bin = find_ffmpeg()
                subprocess.run(
                    [ffmpeg_bin, "-y", "-i", str(mp4), "-t", "10", "-c", "copy", tmp_mp4],
                    capture_output=True,
                    check=False,
                )
                if not os.path.exists(tmp_mp4) or os.path.getsize(tmp_mp4) == 0:
                    subprocess.run(
                        [ffmpeg_bin, "-y", "-i", str(mp4), "-t", "10", tmp_mp4],
                        capture_output=True,
                        check=False,
                    )

                # Step: audio features + pause detector
                dt_audio = profile_audio_latency_step(tmp_mp4, dur_s=10.0, breath_params=bp)
                step_times["audio_features"].append(dt_audio)

                # Step: pose box detection (respsync.posebox.detect_pose_boxes)
                dt_pose = profile_pose_latency_step(tmp_mp4, dur_s=10.0, cfg=None)
                step_times["pose_box_detection"].append(dt_pose)

                # Step: shoulder flow extraction
                t0 = time.perf_counter()
                from respsync.motion import extract_shoulder_motion_sides

                boxes_pose = paths["boxes_pose"]
                if boxes_pose.exists():
                    bdf = pd.read_csv(boxes_pose)
                    col = "window_id" if "window_id" in bdf.columns else "out_key"
                    brow = bdf[bdf[col] == wid]
                    if not brow.empty:
                        bl = str(brow.iloc[0].get("box_L", ""))
                        br = str(brow.iloc[0].get("box_R", ""))
                        try:
                            extract_shoulder_motion_sides(
                                tmp_mp4,
                                start_s=0.0,
                                dur_s=10.0,
                                native_fps=25.0,
                                crop_left=bl or None,
                                crop_right=br or None,
                            )
                        except Exception:
                            pass
                step_times["shoulder_flow"].append(time.perf_counter() - t0)

                # Step: sig10 assembly (load from cache)
                t0 = time.perf_counter()
                sig = load_sig10(npz)
                step_times["sig10_assembly"].append(time.perf_counter() - t0)

                # Step: d-zs encoder inference
                t0 = time.perf_counter()
                p_mean = audio_stats["pause_duration_mean"]
                p_std = audio_stats["pause_duration_std"]
                raw_ef = np.stack(
                    [
                        sig["audio_energy"].astype(np.float32),
                        sig["audio_flatness"].astype(np.float32),
                    ],
                    axis=0,
                )
                norm_ef = robust_zscore_per_window(raw_ef)
                norm_p = ((sig["pause_duration"] - p_mean) / p_std).astype(np.float32)
                a_arr = np.stack(
                    [
                        norm_ef[0],
                        norm_ef[1],
                        sig["speech_mask"].astype(np.float32),
                        sig["pause_mask"].astype(np.float32),
                        sig["pause_onset"].astype(np.float32),
                        norm_p,
                    ],
                    axis=0,
                )
                raw_s = np.stack(
                    [sig[c].astype(np.float32) for c in SHOULDER_CHANNELS_4], axis=0
                )
                s_arr = robust_zscore_per_window(raw_s)
                # Score first 10 s only
                with torch.no_grad():
                    score_window_dzs(
                        model,
                        a_arr[:, :100],
                        s_arr[:, :100],
                        segment_len=40,
                        stride_s=1.0,
                        dur_s=10.0,
                        device="cpu",
                    )
                step_times["dzs_encoder"].append(time.perf_counter() - t0)

            finally:
                try:
                    os.unlink(tmp_mp4)
                except OSError:
                    pass

        total_means: list[float] = []
        cfg_summary: dict[str, Any] = {"num_threads": n_th}
        for step, times_list in step_times.items():
            if times_list:
                mean_t = float(np.mean(times_list))
                std_t = float(np.std(times_list))
                cfg_summary[f"{step}_mean_s"] = round(mean_t, 4)
                cfg_summary[f"{step}_std_s"] = round(std_t, 4)
                total_means.append(mean_t)
            else:
                cfg_summary[f"{step}_mean_s"] = None
                cfg_summary[f"{step}_std_s"] = None

        cfg_summary["total_mean_s"] = round(
            sum(t for t in total_means if t is not None), 4
        )
        cfg_summary["realtime_factor"] = round(
            cfg_summary["total_mean_s"] / 10.0, 4
        ) if cfg_summary["total_mean_s"] else None
        summary[cfg_name] = cfg_summary
        log.info(
            "Latency (%s, %d threads): total=%.3f s/clip, RTF=%.3f",
            cfg_name,
            n_th,
            cfg_summary["total_mean_s"],
            cfg_summary.get("realtime_factor") or 0.0,
        )
    # Output file: latency_results_<hostname>_<YYYYMMDD-HHMM>.json
    import re
    import socket
    from datetime import datetime

    hostname = socket.gethostname().strip() or platform.node().strip() or "localhost"
    hostname = re.sub(r"[^\w\-.]", "_", hostname)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M")
    host_json_name = f"latency_results_{hostname}_{timestamp}.json"
    host_json_path = stage_dir / host_json_name

    target_path = Path(out_filename) if out_filename else host_json_path
    target_path.parent.mkdir(parents=True, exist_ok=True)
    with open(target_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    log.info("Saved latency benchmark to %s", target_path)

    # Also update standard latency_results.json
    with open(stage_dir / "latency_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


# ══════════════════════════════════════════════════════════════════════════════
# Stage AVOFFSET — Audio-view shift robustness
# ══════════════════════════════════════════════════════════════════════════════


def _shift_audio_view(audio_arr: np.ndarray, k: int) -> np.ndarray:
    """Shift only the audio-view channels by k steps (positive = right shift).

    Uses edge padding; never touches shoulder channels.

    Parameters
    ----------
    audio_arr : np.ndarray
        Audio-view array of shape (C_audio, T).
    k : int
        Number of steps to shift. Positive shifts right, negative shifts left.

    Returns
    -------
    np.ndarray
        Shifted array of same shape, with edge replication padding.
    """
    if k == 0:
        return audio_arr.copy()
    C, T = audio_arr.shape
    out = np.empty_like(audio_arr)
    if k > 0:
        # Shift right: first k columns get edge value
        out[:, :k] = audio_arr[:, 0:1]
        out[:, k:] = audio_arr[:, :T - k]
    else:
        # Shift left: last |k| columns get edge value
        shift = -k
        out[:, :T - shift] = audio_arr[:, shift:]
        out[:, T - shift:] = audio_arr[:, -1:]
    return out


def run_avoffset(
    paths: dict[str, Path],
    windows_df: pd.DataFrame,
    jobs_df: pd.DataFrame,
    device: str,
    final: bool,
) -> dict[str, Any]:
    """Score d_zs_ens with audio-view shifts and report FPR/AUC per shift and L."""
    check_final_guard(final)
    import torch

    stage_dir = exp_dir(paths, "avoffset")
    out_json = stage_dir / "avoffset_results.json"
    if out_json.exists():
        with open(out_json) as f:
            return json.load(f)

    check_test_split_guard("test", final=final)

    runs_dir = paths["runs_dir"]
    sig_dir = paths["sig10_pose"]

    # Load frozen d_zs_ens scores (val real for τ)
    dzs_scores = load_frozen_scores(paths, "d_zs_ens")

    # Load SSL models (3 seeds)
    models: dict[int, SSLNet] = {}
    audio_stats: dict[str, float] | None = None
    for s in (42, 43, 44):
        ckpt_p = runs_dir / f"ssl_pose_sym_s{s}" / "best_model.pt"
        if not ckpt_p.exists():
            raise FileNotFoundError(f"Missing checkpoint: {ckpt_p}")
        ckpt = torch.load(ckpt_p, map_location=device, weights_only=False)
        m = SSLNet(shoulder_in_channels=4, emb_dim=64).to(device)
        m.load_state_dict(ckpt["model_state_dict"])
        m.eval()
        models[s] = m
        if audio_stats is None:
            audio_stats = ckpt["config"]["audio_stats"]

    assert audio_stats is not None
    p_mean = audio_stats["pause_duration_mean"]
    p_std = audio_stats["pause_duration_std"]

    def _prepare(npz_file: Path) -> tuple[np.ndarray, np.ndarray]:
        sig = load_sig10(npz_file)
        raw_ef = np.stack(
            [sig["audio_energy"].astype(np.float32), sig["audio_flatness"].astype(np.float32)],
            axis=0,
        )
        norm_ef = robust_zscore_per_window(raw_ef)
        norm_p = ((sig["pause_duration"] - p_mean) / p_std).astype(np.float32)
        a_arr = np.stack(
            [
                norm_ef[0],
                norm_ef[1],
                sig["speech_mask"].astype(np.float32),
                sig["pause_mask"].astype(np.float32),
                sig["pause_onset"].astype(np.float32),
                norm_p,
            ],
            axis=0,
        )
        raw_s = np.stack([sig[c].astype(np.float32) for c in SHOULDER_CHANNELS_4], axis=0)
        s_arr = robust_zscore_per_window(raw_s)
        return a_arr, s_arr

    def _score_with_shift(
        a_arr: np.ndarray, s_arr: np.ndarray, k: int, dur_s: float
    ) -> dict[int, list[dict[str, Any]]]:
        """Score shifted audio view across all seeds; return {seed: scored_list}."""
        a_shifted = _shift_audio_view(a_arr, k)
        seed_results = {}
        for s, m in models.items():
            scored = score_window_dzs(m, a_shifted, s_arr, dur_s=dur_s, device=device)
            seed_results[s] = scored
        return seed_results

    test_real_wids = windows_df[windows_df["split"] == "test"]["window_id"].tolist()

    # Compute τ from val real scores (unshifted)
    val_real_scores_by_L: dict[int, list[float]] = {10: [], 30: []}
    val_sub = dzs_scores[(dzs_scores["split"] == "val") & (dzs_scores["type"] == "real")]
    for L_val in (10, 30):
        val_real_scores_by_L[L_val] = val_sub[val_sub["L"] == L_val]["score"].tolist()

    tau_by_L = {
        L: float(np.percentile(scores, 95))
        for L, scores in val_real_scores_by_L.items()
        if scores
    }

    # Reference TPR on test F1 and F2 (unshifted)
    tpr_ref: dict[str, dict[int, float]] = {"F1": {}, "F2": {}, "pooled": {}}
    test_real_unshifted: dict[int, np.ndarray] = {}
    for L_val in (10, 30):
        tau = tau_by_L.get(L_val, 0.5)
        for ftype in ("F1", "F2"):
            f_scores = dzs_scores[
                (dzs_scores["split"] == "test")
                & (dzs_scores["type"] == ftype)
                & (dzs_scores["L"] == L_val)
            ]["score"].to_numpy()
            tpr_ref[ftype][L_val] = (
                float(np.mean(f_scores > tau)) if len(f_scores) > 0 else float("nan")
            )

        p_scores = dzs_scores[
            (dzs_scores["split"] == "test")
            & (dzs_scores["type"].isin(["F1", "F2"]))
            & (dzs_scores["L"] == L_val)
        ]["score"].to_numpy()
        tpr_ref["pooled"][L_val] = (
            float(np.mean(p_scores > tau)) if len(p_scores) > 0 else float("nan")
        )

        test_real_unshifted[L_val] = dzs_scores[
            (dzs_scores["split"] == "test")
            & (dzs_scores["type"] == "real")
            & (dzs_scores["L"] == L_val)
        ]["score"].to_numpy()

    results: dict[str, Any] = {"tau": tau_by_L, "rows": []}

    for k in AVOFFSET_SHIFTS:
        log.info("AVOffset: processing shift k=%+d", k)

        # Score test real clips with shift k
        for wid in test_real_wids:
            npz = sig_dir / f"{wid}.npz"
            if not npz.exists():
                continue
            a_arr, s_arr = _prepare(npz)
            seed_scores = _score_with_shift(a_arr, s_arr, k, dur_s=30.0)

            for L_val in (10, 30):
                # Ensemble mean
                seed_vals_by_subidx: dict[int, list[float]] = {}
                for s_scores in seed_scores.values():
                    for sc in s_scores:
                        if sc["L"] == L_val:
                            seed_vals_by_subidx.setdefault(sc["sub_idx"], []).append(sc["score"])

                for sub_idx, vals in seed_vals_by_subidx.items():
                    ens_score = float(np.mean(vals))
                    results["rows"].append({
                        "k": k,
                        "wid": wid,
                        "type": "real",
                        "split": "test",
                        "L": L_val,
                        "sub_idx": sub_idx,
                        "score": ens_score,
                    })

    # Compute summary stats
    summary_rows = []
    for k in AVOFFSET_SHIFTS:
        for L_val in (10, 30):
            tau = tau_by_L.get(L_val, 0.5)
            k_rows = [r for r in results["rows"] if r["k"] == k and r["L"] == L_val]
            scores_shifted = np.array([r["score"] for r in k_rows if r["type"] == "real"])
            fpr = (
                float(np.mean(scores_shifted > tau))
                if len(scores_shifted) > 0
                else float("nan")
            )

            unshifted = test_real_unshifted.get(L_val, np.array([]))
            if len(unshifted) > 0 and len(scores_shifted) > 0:
                y_true = np.concatenate(
                    [np.zeros(len(unshifted)), np.ones(len(scores_shifted))]
                )
                y_pred = np.concatenate([unshifted, scores_shifted])
                try:
                    auc_shift = float(roc_auc_score(y_true, y_pred))
                except ValueError:
                    auc_shift = 0.5
            else:
                auc_shift = float("nan")

            summary_rows.append({
                "k": k,
                "L": L_val,
                "fpr_real_at_tau": fpr,
                "auc_shifted_vs_unshifted": auc_shift,
                "tpr_f1_unshifted": tpr_ref["F1"].get(L_val),
                "tpr_f2_unshifted": tpr_ref["F2"].get(L_val),
                "tpr_pooled_unshifted": tpr_ref["pooled"].get(L_val),
            })
            log.info(
                "AVOffset k=%+d L=%d: FPR(real)=%.3f AUC(shift)=%.4f",
                k,
                L_val,
                fpr,
                auc_shift,
            )

    results["summary"] = summary_rows

    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)

    return results


# ══════════════════════════════════════════════════════════════════════════════
# Stage WLEN — Window length ablation
# ══════════════════════════════════════════════════════════════════════════════


def _wlen_units_for_window(
    dur_s: float, L_val: int, rate_hz: int = 10
) -> list[tuple[int, int, int]]:
    """Return (sub_idx, start_step, end_step) for non-overlapping units of length L_val.

    Units start at t=0 and extend until they no longer fit within dur_s.
    """
    total_steps = int(round(dur_s * rate_hz))
    unit_steps = L_val * rate_hz
    units = []
    sub_idx = 0
    t = 0
    while t + unit_steps <= total_steps:
        units.append((sub_idx, t, t + unit_steps))
        t += unit_steps
        sub_idx += 1
    return units


def _dzs_score_for_unit(
    model: SSLNet,
    a_arr: np.ndarray,
    s_arr: np.ndarray,
    start_step: int,
    end_step: int,
    segment_len: int = 40,
    stride_steps: int = 10,
    device: str = "cpu",
) -> float:
    """Compute d_zs score for a segment [start_step, end_step).

    Segments fully inside the unit only.
    """
    import torch

    unit_a = a_arr[:, start_step:end_step]
    unit_s = s_arr[:, start_step:end_step]
    T = unit_a.shape[1]

    if T < segment_len:
        return 0.0

    a_slices = []
    s_slices = []
    k = 0
    while k * stride_steps + segment_len <= T:
        t_k = k * stride_steps
        a_slices.append(unit_a[:, t_k : t_k + segment_len])
        s_slices.append(unit_s[:, t_k : t_k + segment_len])
        k += 1

    if not a_slices:
        return 0.0

    x_a = torch.from_numpy(np.stack(a_slices, axis=0)).float().to(device)
    x_s = torch.from_numpy(np.stack(s_slices, axis=0)).float().to(device)

    model.eval()
    with torch.no_grad():
        e_a = model.encode_audio(x_a)
        e_s = model.encode_shoulder(x_s)
        sim_0 = (e_a * e_s).sum(dim=-1).cpu().numpy()

    return -float(np.mean(sim_0))


def run_wlen(
    paths: dict[str, Path],
    windows_df: pd.DataFrame,
    jobs_df: pd.DataFrame,
    device: str,
    final: bool,
) -> dict[str, Any]:
    """Window-length ablation: d_zs_ens and B0 for L ∈ WLEN_LENGTHS."""
    check_final_guard(final)
    import torch

    stage_dir = exp_dir(paths, "wlen")
    out_json = stage_dir / "wlen_results.json"
    out_csv = stage_dir / "wlen_scores.csv"

    if out_json.exists() and out_csv.exists():
        with open(out_json) as f:
            return json.load(f)

    check_test_split_guard("test", final=final)

    sig_dir = paths["sig10_pose"]
    runs_dir = paths["runs_dir"]

    # Load SSL models
    models: dict[int, SSLNet] = {}
    audio_stats: dict[str, float] | None = None
    for s in (42, 43, 44):
        ckpt_p = runs_dir / f"ssl_pose_sym_s{s}" / "best_model.pt"
        if not ckpt_p.exists():
            raise FileNotFoundError(f"Missing checkpoint: {ckpt_p}")
        ckpt = torch.load(ckpt_p, map_location=device, weights_only=False)
        m = SSLNet(shoulder_in_channels=4, emb_dim=64).to(device)
        m.load_state_dict(ckpt["model_state_dict"])
        m.eval()
        models[s] = m
        if audio_stats is None:
            audio_stats = ckpt["config"]["audio_stats"]

    assert audio_stats is not None
    p_mean = audio_stats["pause_duration_mean"]
    p_std = audio_stats["pause_duration_std"]

    from respsync.h1eval import score_window_b0

    clips = build_clip_list(
        windows_df,
        jobs_df,
        paths,
        splits=("val", "test"),
        types=("real", "F1", "F2", "F3"),
    )

    score_rows: list[dict[str, Any]] = []

    for clip in clips:
        wid_key = clip["file_stem"]
        npz = sig_dir / f"{wid_key}.npz"
        if not npz.exists():
            continue

        sig = load_sig10(npz)
        dur_s = float(clip["dur_s"])

        # Prepare arrays for d_zs
        raw_ef = np.stack(
            [sig["audio_energy"].astype(np.float32), sig["audio_flatness"].astype(np.float32)],
            axis=0,
        )
        norm_ef = robust_zscore_per_window(raw_ef)
        norm_p = ((sig["pause_duration"] - p_mean) / p_std).astype(np.float32)
        a_arr = np.stack(
            [
                norm_ef[0],
                norm_ef[1],
                sig["speech_mask"].astype(np.float32),
                sig["pause_mask"].astype(np.float32),
                sig["pause_onset"].astype(np.float32),
                norm_p,
            ],
            axis=0,
        )
        raw_s = np.stack([sig[c].astype(np.float32) for c in SHOULDER_CHANNELS_4], axis=0)
        s_arr = robust_zscore_per_window(raw_s)

        r_shoulder = sig.get("r_shoulder", np.zeros_like(sig["audio_energy"]))
        pause_onset = sig.get("pause_onset", np.zeros_like(sig["audio_energy"]))

        # Source window_id for score contract (no type prefix; F3 keeps '__w15')
        win_id = clip["window_id"]

        for L_val in WLEN_LENGTHS:
            # F3 only for L <= 15
            if clip["type"] == "F3" and L_val > 15:
                continue

            units = _wlen_units_for_window(dur_s, L_val)
            for sub_idx, start_step, end_step in units:
                # d_zs_ens score (3-seed mean)
                seed_scores = []
                for m in models.values():
                    sc = _dzs_score_for_unit(
                        m, a_arr, s_arr, start_step, end_step, device=device
                    )
                    seed_scores.append(sc)
                dzs_score = float(np.mean(seed_scores))

                # B0 score for this unit
                unit_r = r_shoulder[start_step:end_step]
                unit_po = pause_onset[start_step:end_step]
                unit_dur = (end_step - start_step) / 10.0
                b0_raw = score_window_b0(unit_r, unit_po, dur_s=unit_dur)
                b0_score = b0_raw[0]["score"] if b0_raw else 0.0

                row_base = {
                    "window_id": win_id,
                    "sub_idx": sub_idx,
                    "L": L_val,
                    "type": clip["type"],
                    "split": clip["split"],
                    "speaker": clip["speaker"],
                }
                score_rows.append({**row_base, "method": "d_zs_ens", "score": dzs_score})
                score_rows.append({**row_base, "method": "b0", "score": b0_score})

    df_scores = pd.DataFrame(score_rows)
    df_scores.to_csv(out_csv, index=False)

    # Compute AUC per L, split, type, method
    results: dict[str, Any] = {"auc_rows": []}
    for method in ("d_zs_ens", "b0"):
        for split in ("val", "test"):
            for ftype in ("F1", "F2", "pooled", "F3"):
                for L_val in WLEN_LENGTHS:
                    sub = df_scores[
                        (df_scores["method"] == method) & (df_scores["L"] == L_val)
                    ]
                    real_sub = sub[(sub["split"] == split) & (sub["type"] == "real")]
                    if ftype == "pooled":
                        fake_sub = sub[
                            (sub["split"] == split) & (sub["type"].isin(["F1", "F2"]))
                        ]
                    elif ftype == "F3":
                        if split != "test":
                            continue
                        fake_sub = sub[(sub["split"] == split) & (sub["type"] == "F3")]
                    else:
                        fake_sub = sub[(sub["split"] == split) & (sub["type"] == ftype)]

                    if real_sub.empty or fake_sub.empty:
                        continue

                    y_t = [0] * len(real_sub) + [1] * len(fake_sub)
                    y_p = real_sub["score"].tolist() + fake_sub["score"].tolist()
                    try:
                        auc = float(roc_auc_score(y_t, y_p))
                    except ValueError:
                        auc = 0.5

                    results["auc_rows"].append({
                        "method": method,
                        "split": split,
                        "type": ftype,
                        "L": L_val,
                        "auc": round(auc, 4),
                    })

    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)

    # Plot
    _plot_wlen_auc(results["auc_rows"], stage_dir)

    return results


def _plot_wlen_auc(auc_rows: list[dict[str, Any]], stage_dir: Path) -> None:
    """Plot AUC vs L for val and test, both methods."""
    try:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        for ax, split in zip(axes, ("val", "test"), strict=True):
            for method, style in [("d_zs_ens", "-o"), ("b0", "--s")]:
                for ftype, color in [("pooled", "blue"), ("F1", "orange"), ("F2", "green")]:
                    rows = [
                        r
                        for r in auc_rows
                        if r["method"] == method and r["split"] == split and r["type"] == ftype
                    ]
                    if not rows:
                        continue
                    rows_sorted = sorted(rows, key=lambda r: r["L"])
                    xs = [r["L"] for r in rows_sorted]
                    ys = [r["auc"] for r in rows_sorted]
                    ax.plot(xs, ys, style, color=color, label=f"{method}/{ftype}", alpha=0.8)
            ax.set_xlabel("L (s)")
            ax.set_ylabel("AUC")
            ax.set_title(f"AUC vs window length — {split}")
            ax.legend(fontsize=8)
            ax.set_ylim(0.4, 1.0)

        plt.tight_layout()
        fig.savefig(str(stage_dir / "auc_vs_L.png"), dpi=120)
        plt.close(fig)
        log.info("Wlen: saved auc_vs_L.png")
    except Exception as exc:
        log.warning("Wlen: plot failed: %s", exc)


# ══════════════════════════════════════════════════════════════════════════════
# Stage CRF — Compression robustness
# ══════════════════════════════════════════════════════════════════════════════


def build_ffmpeg_crf_cmd(
    src: str,
    dst: str,
    crf: int,
    fps: float = 25.0,
    pix_fmt: str = "yuv420p",
) -> list[str]:
    """Build ffmpeg command to re-encode video at given CRF.

    Audio stream is copied. Same fps, size, pix_fmt.
    """
    return [
        "ffmpeg",
        "-y",
        "-i", src,
        "-vf", f"fps={fps}",
        "-c:v", "libx264",
        "-crf", str(crf),
        "-pix_fmt", pix_fmt,
        "-c:a", "copy",
        dst,
    ]


def load_crf_boxes(
    boxes_pose_path: Path | str,
    boxes_fakes_path: Path | str,
) -> tuple[dict[str, tuple[str, str]], dict[str, tuple[str, str]]]:
    """Load real and fake shoulder boxes.

    Real boxes: from shoulder_boxes_pose.csv, columns box_L/box_R keyed by window_id.
    Fake boxes: from shoulder_boxes_pose_fakes.csv, columns box_L/box_R keyed by out_key.
    """
    real_boxes: dict[str, tuple[str, str]] = {}
    fake_boxes: dict[str, tuple[str, str]] = {}

    p_real = Path(boxes_pose_path)
    if p_real.exists():
        df_real = pd.read_csv(p_real)
        for _, row in df_real.iterrows():
            wid = str(row["window_id"]).strip()
            bl = str(row.get("box_L", "")).strip()
            br = str(row.get("box_R", "")).strip()
            if bl and br and bl != "nan" and br != "nan":
                real_boxes[wid] = (bl, br)

    p_fake = Path(boxes_fakes_path)
    if p_fake.exists():
        df_fake = pd.read_csv(p_fake)
        for _, row in df_fake.iterrows():
            ok = str(row["out_key"]).strip()
            bl = str(row.get("box_L", "")).strip()
            br = str(row.get("box_R", "")).strip()
            if bl and br and bl != "nan" and br != "nan":
                fake_boxes[ok] = (bl, br)

    return real_boxes, fake_boxes


def get_crf_box_for_clip(
    clip: dict[str, Any],
    real_boxes: dict[str, tuple[str, str]],
    fake_boxes: dict[str, tuple[str, str]],
) -> tuple[str, str]:
    """Retrieve (box_L, box_R) for a clip. Raise ValueError if missing.

    Do not re-map the boxes: they are already in each clip's own pixel space;
    F3 uses its fake box.
    """
    ftype = clip.get("type", "real")
    wid = str(clip.get("window_id", "")).strip()

    if ftype == "real":
        if wid in real_boxes:
            return real_boxes[wid]
        raise ValueError(
            f"Real clip '{wid}' has no shoulder box in shoulder_boxes_pose.csv"
        )
    else:
        out_key = f"{ftype}__{wid}"
        if out_key in fake_boxes:
            return fake_boxes[out_key]
        raise ValueError(
            f"Fake clip '{out_key}' has no shoulder box in shoulder_boxes_pose_fakes.csv"
        )


def check_crf23_sanity(
    test_real_clips: list[dict[str, Any]],
    real_boxes: dict[str, tuple[str, str]],
    fake_boxes: dict[str, tuple[str, str]],
    sig10_pose_dir: Path,
    tolerance: float = 1e-3,
    max_clips: int = 5,
) -> None:
    """Sanity check: for 5 test real clips, re-extracting at CRF 23 from the ORIGINAL mp4
    with these boxes must reproduce the frozen sig10 shoulder channels (max abs diff < 1e-3).
    Run this check first; abort the stage (raise RuntimeError) if it fails.
    """
    from respsync.sig10 import extract_sig10_channels

    checked = 0
    for clip in test_real_clips:
        if checked >= max_clips:
            break
        v_path = Path(clip.get("video_path", ""))
        npz_path = sig10_pose_dir / f"{clip['file_stem']}.npz"
        if not v_path.exists() or not npz_path.exists():
            continue

        box_l, box_r = get_crf_box_for_clip(clip, real_boxes, fake_boxes)
        channels, _ = extract_sig10_channels(
            video_path=str(v_path),
            audio_path=str(v_path),
            box_l=box_l,
            box_r=box_r,
            dur_s=float(clip["dur_s"]),
            fps=25.0,
        )
        frozen_sig = load_sig10(npz_path)
        for ch in SHOULDER_CHANNELS_4:
            if ch in channels and ch in frozen_sig:
                diff = float(np.max(np.abs(channels[ch] - frozen_sig[ch])))
                if diff >= tolerance:
                    raise RuntimeError(
                        f"CRF-23 sanity check failed for {clip['file_stem']} channel '{ch}': "
                        f"max abs diff {diff:.6e} >= {tolerance}. Aborting stage CRF."
                    )
        checked += 1
        log.info(
            "CRF-23 sanity check passed for %s (%d/%d)",
            clip["file_stem"],
            checked,
            max_clips,
        )

    if checked == 0 and len(test_real_clips) > 0:
        log.warning(
            "CRF-23 sanity check: none of the %d candidate test real clips had both "
            "video and frozen sig10 available on disk.",
            len(test_real_clips),
        )


def run_crf(
    paths: dict[str, Path],
    windows_df: pd.DataFrame,
    jobs_df: pd.DataFrame,
    device: str,
    force: bool,
    final: bool,
) -> dict[str, Any]:
    """Re-encode test clips at CRF 28/33, extract sig10, score d_zs_ens + B0."""
    check_final_guard(final)
    import torch

    stage_dir = exp_dir(paths, "crf")
    out_json = stage_dir / "crf_results.json"

    if out_json.exists() and not force:
        with open(out_json) as f:
            return json.load(f)

    check_test_split_guard("test", final=final)

    runs_dir = paths["runs_dir"]
    boxes_pose = paths["boxes_pose"]
    boxes_fakes = paths["boxes_fakes"]

    # Load boxes
    real_boxes, fake_boxes = load_crf_boxes(boxes_pose, boxes_fakes)

    # Load SSL models
    models: dict[int, SSLNet] = {}
    audio_stats: dict[str, float] | None = None
    for s in (42, 43, 44):
        ckpt_p = runs_dir / f"ssl_pose_sym_s{s}" / "best_model.pt"
        if not ckpt_p.exists():
            raise FileNotFoundError(f"Missing checkpoint: {ckpt_p}")
        ckpt = torch.load(ckpt_p, map_location=device, weights_only=False)
        m = SSLNet(shoulder_in_channels=4, emb_dim=64).to(device)
        m.load_state_dict(ckpt["model_state_dict"])
        m.eval()
        models[s] = m
        if audio_stats is None:
            audio_stats = ckpt["config"]["audio_stats"]

    assert audio_stats is not None
    p_mean = audio_stats["pause_duration_mean"]
    p_std = audio_stats["pause_duration_std"]

    from respsync.h1eval import compute_window_auc, score_window_b0
    from respsync.sig10 import extract_sig10_channels

    clips = build_clip_list(
        windows_df,
        jobs_df,
        paths,
        splits=("test",),
        types=("real", "F1", "F2", "F3"),
    )

    # Sanity check on up to 5 test real clips FIRST
    test_real_clips = [c for c in clips if c["type"] == "real"]
    check_crf23_sanity(test_real_clips, real_boxes, fake_boxes, paths["sig10_pose"])

    # Load frozen CRF-23 reference scores
    try:
        ref_dzs = load_frozen_scores(paths, "d_zs_ens")
        ref_b0 = load_frozen_scores(paths, "b0")
    except FileNotFoundError as exc:
        log.warning("CRF: could not load frozen reference scores: %s", exc)
        ref_dzs = ref_b0 = pd.DataFrame()

    all_score_rows: list[dict[str, Any]] = []

    for crf in CRF_VALUES:
        crf_mp4_dir = stage_dir / f"mp4_crf{crf}"
        crf_sig_dir = stage_dir / f"sig10_crf{crf}"
        crf_mp4_dir.mkdir(parents=True, exist_ok=True)
        crf_sig_dir.mkdir(parents=True, exist_ok=True)

        for clip in clips:
            stem = clip["file_stem"]
            src_mp4 = clip["video_path"]
            if not src_mp4 or not Path(src_mp4).exists():
                log.warning("CRF: source video missing for %s", stem)
                continue

            dst_mp4 = crf_mp4_dir / f"{stem}.mp4"
            dst_npz = crf_sig_dir / f"{stem}.npz"

            # Box lookup: raises ValueError if clip has no box
            box_l, box_r = get_crf_box_for_clip(clip, real_boxes, fake_boxes)

            # Re-encode
            if not dst_mp4.exists() or force:
                cmd = build_ffmpeg_crf_cmd(src_mp4, str(dst_mp4), crf)
                result = subprocess.run(cmd, capture_output=True)
                if result.returncode != 0:
                    log.error("CRF %d: ffmpeg failed for %s", crf, stem)
                    continue

            # Extract sig10
            if not dst_npz.exists() or force:
                dur_s = float(clip["dur_s"])
                try:
                    channels, qc = extract_sig10_channels(
                        video_path=str(dst_mp4),
                        audio_path=str(dst_mp4),
                        box_l=box_l,
                        box_r=box_r,
                        dur_s=dur_s,
                        fps=25.0,
                    )
                    from respsync.sig10 import save_sig10

                    save_sig10(dst_npz, channels, meta={"crf": crf, "stem": stem, **qc})
                except Exception as exc:
                    log.error("CRF %d: sig10 extraction failed for %s: %s", crf, stem, exc)
                    continue

            if not dst_npz.exists():
                continue

            # Score
            sig = load_sig10(dst_npz)
            dur_s = float(clip["dur_s"])

            raw_ef = np.stack(
                [sig["audio_energy"].astype(np.float32), sig["audio_flatness"].astype(np.float32)],
                axis=0,
            )
            norm_ef = robust_zscore_per_window(raw_ef)
            norm_p = ((sig["pause_duration"] - p_mean) / p_std).astype(np.float32)
            a_arr = np.stack(
                [
                    norm_ef[0],
                    norm_ef[1],
                    sig["speech_mask"].astype(np.float32),
                    sig["pause_mask"].astype(np.float32),
                    sig["pause_onset"].astype(np.float32),
                    norm_p,
                ],
                axis=0,
            )
            raw_s = np.stack([sig[c].astype(np.float32) for c in SHOULDER_CHANNELS_4], axis=0)
            s_arr = robust_zscore_per_window(raw_s)

            # d_zs_ens
            seed_scored: list[list[dict[str, Any]]] = []
            for m in models.values():
                seed_scored.append(score_window_dzs(m, a_arr, s_arr, dur_s=dur_s, device=device))

            if seed_scored:
                for sc_idx, sc in enumerate(seed_scored[0]):
                    ens_score = float(
                        np.mean([
                            seed_scored[s_i][sc_idx]["score"]
                            for s_i in range(len(seed_scored))
                        ])
                    )
                    all_score_rows.append({
                        "crf": crf,
                        "method": "d_zs_ens",
                        "window_id": clip["window_id"],
                        "sub_idx": sc["sub_idx"],
                        "L": sc["L"],
                        "type": clip["type"],
                        "split": clip["split"],
                        "speaker": clip["speaker"],
                        "score": ens_score,
                    })

            # B0
            r_sh = sig.get("r_shoulder", np.zeros_like(sig["audio_energy"]))
            p_on = sig.get("pause_onset", np.zeros_like(sig["audio_energy"]))
            b0_rows = score_window_b0(r_sh, p_on, dur_s=dur_s)
            for sc in b0_rows:
                all_score_rows.append({
                    "crf": crf,
                    "method": "b0",
                    "window_id": clip["window_id"],
                    "sub_idx": sc["sub_idx"],
                    "L": sc["L"],
                    "type": clip["type"],
                    "split": clip["split"],
                    "speaker": clip["speaker"],
                    "score": sc["score"],
                })

    df_all = pd.DataFrame(all_score_rows)
    df_all.to_csv(stage_dir / "crf_scores.csv", index=False)

    # Compute AUC per CRF, method, type, L (including CRF 23 reference)
    auc_rows: list[dict[str, Any]] = []

    # CRF 23 reference row from frozen scores
    for method, ref_df in [("d_zs_ens", ref_dzs), ("b0", ref_b0)]:
        if ref_df.empty:
            continue
        for ftype in ("F1", "F2", "pooled", "F3"):
            for L_val in (10, 30):
                fake_arg = "pooled_F1_F2" if ftype == "pooled" else ftype
                try:
                    res = compute_window_auc(
                        ref_df,
                        split="test",
                        fake_type=fake_arg,
                        L=L_val,
                        final=final,
                    )
                    auc_rows.append({
                        "crf": 23,
                        "method": method,
                        "type": ftype,
                        "L": L_val,
                        "auc": res["auc"],
                        "ci_lower": res["auc_ci_lower"],
                        "ci_upper": res["auc_ci_upper"],
                    })
                except Exception:
                    pass

    # CRF 28 and 33
    for crf in CRF_VALUES:
        for method in ("d_zs_ens", "b0"):
            method_df = df_all[(df_all["crf"] == crf) & (df_all["method"] == method)]
            if method_df.empty:
                continue
            for ftype in ("F1", "F2", "pooled", "F3"):
                for L_val in (10, 30):
                    fake_arg = "pooled_F1_F2" if ftype == "pooled" else ftype
                    try:
                        res = compute_window_auc(
                            method_df,
                            split="test",
                            fake_type=fake_arg,
                            L=L_val,
                            final=final,
                        )
                        auc_rows.append({
                            "crf": crf,
                            "method": method,
                            "type": ftype,
                            "L": L_val,
                            "auc": res["auc"],
                            "ci_lower": res["auc_ci_lower"],
                            "ci_upper": res["auc_ci_upper"],
                        })
                    except Exception:
                        pass

    results: dict[str, Any] = {"auc_rows": auc_rows}

    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)

    return results


# ══════════════════════════════════════════════════════════════════════════════
# Report generation
# ══════════════════════════════════════════════════════════════════════════════


def write_exp_report(
    paths: dict[str, Path],
    stage_results: dict[str, Any],
) -> None:
    """Write exp_results.md and exp_results.json."""
    exp_p = paths["exp"]
    exp_p.mkdir(parents=True, exist_ok=True)

    with open(exp_p / "exp_results.json", "w") as f:
        json.dump(stage_results, f, indent=2, default=str)

    lines = ["# Experiment Results\n", "Generated: 2026-10-22\n"]

    # Fusion section
    if "fusion" in stage_results:
        fus = stage_results["fusion"]
        lines.append("\n## Fusion Results\n")
        if "h1_fus_verdict" in fus:
            lines.append(
                f"**H1-Fus verdict:** {fus['h1_fus_verdict']}  \n"
                f"ΔAUC(fusion−B1) = {fus.get('h1_fus_delta_auc', 'N/A'):.4f}  \n"
                f"95% CI = [{fus.get('h1_fus_ci_lower', 'N/A'):.4f}, "
                f"{fus.get('h1_fus_ci_upper', 'N/A'):.4f}]\n"
            )
        if fus.get("eval_rows"):
            lines.append("\n| Method | Type | L | AUC | CI lower | CI upper |\n")
            lines.append("|---|---|---|---|---|---|\n")
            for r in fus["eval_rows"]:
                if "auc" in r and "method" in r and "ci_above_zero" not in r:
                    lines.append(
                        f"| {r['method']} | {r['type']} | {r['L']} "
                        f"| {r['auc']:.4f} | {r['ci_lower']:.4f} | {r['ci_upper']:.4f} |\n"
                    )

    with open(exp_p / "exp_results.md", "w") as f:
        f.writelines(lines)

    log.info("Wrote experiment report to %s", exp_p / "exp_results.md")


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════


def main(args_list: list[str] | None = None) -> None:
    args = parse_args(args_list)

    # Strict guard: refuse without --final
    check_final_guard(args.final)

    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    out_root = _REPO / args.out_root
    paths = resolve_paths(out_root)

    log.info("Loading windows and jobs manifests...")
    windows_df, jobs_df = load_windows_and_jobs(paths)

    stage_results: dict[str, Any] = {}

    if "b1" in stages:
        log.info("=== Stage: b1 ===")
        b1_scores = run_b1(
            paths,
            windows_df,
            jobs_df,
            syncnet_dir=args.syncnet_dir,
            b1_procs=args.b1_procs,
            force=args.force,
            final=args.final,
        )
        stage_results["b1"] = {"n_rows": len(b1_scores)}
    else:
        # Try to load existing b1 scores for fusion
        b1_csv = paths["exp"] / "b1" / "scores" / "b1.csv"
        b1_scores = pd.read_csv(b1_csv) if b1_csv.exists() else pd.DataFrame()

    if "fusion" in stages:
        log.info("=== Stage: fusion ===")
        if b1_scores.empty:
            log.error("Fusion requires b1 scores. Run --stages b1,fusion.")
        else:
            stage_results["fusion"] = run_fusion(paths, b1_scores, final=args.final)

    if "latency" in stages:
        log.info("=== Stage: latency ===")
        stage_results["latency"] = run_latency(
            paths, windows_df, device=args.device, final=args.final
        )

    if "avoffset" in stages:
        log.info("=== Stage: avoffset ===")
        stage_results["avoffset"] = run_avoffset(
            paths, windows_df, jobs_df, device=args.device, final=args.final
        )

    if "wlen" in stages:
        log.info("=== Stage: wlen ===")
        stage_results["wlen"] = run_wlen(
            paths, windows_df, jobs_df, device=args.device, final=args.final
        )

    if "crf" in stages:
        log.info("=== Stage: crf ===")
        stage_results["crf"] = run_crf(
            paths,
            windows_df,
            jobs_df,
            device=args.device,
            force=args.force,
            final=args.final,
        )

    write_exp_report(paths, stage_results)
    log.info("All stages complete.")


if __name__ == "__main__":
    main()
