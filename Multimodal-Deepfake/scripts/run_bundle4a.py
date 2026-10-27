"""Driver script for Bundle 4a: shoulder-box redesign and fake ingestion pipeline.

Stages
------
pose-real       Detect pose-landmark shoulder boxes for real windows.
pose-fake       Detect pose-landmark shoulder boxes for fake windows (815 receipts).
extract-real    Extract 10 Hz signal cache for real windows using pose boxes.
extract-fake    Extract 10 Hz signal cache for fake windows using pose boxes.
surrogates      Generate signal-level surrogates in sig10_pose directory.
b0              Score B0 baseline on pose-box signals.
coupling-t      Evaluate coupling T on TRAIN split: pose vs old boxes (+20 px).
ssl             Train SSL model (sym direction, audio_norm window, seg 40, 3 seeds).
dzs             Score d-zs on val split (3 seeds + mean).
eval            Evaluate val AUC (clean vs subtitle windows; comparison with old).
bleed-qc        Caption bleed QC check (bottom 4 rows vs top 4 rows; flag > 1.5).
audit-images    Generate audit images with old box (blue), pose box (green), caption (red).

Usage
-----
    python scripts/run_bundle4a.py --stages pose-real,pose-fake --workers 4
    python scripts/run_bundle4a.py --smoke --limit 5
"""

from __future__ import annotations

import argparse
import datetime
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from respsync.config import load_config
from respsync.coupling import compute_event_response
from respsync.h1eval import compute_window_auc, score_window_b0
from respsync.posebox import (
    compute_pose_boxes_for_fakes,
    compute_pose_boxes_for_windows,
)
from respsync.sig10 import load_sig10

try:
    from scripts.h1_model import (
        cmd_extract,
        cmd_make_surrogates,
    )
except ModuleNotFoundError:
    from h1_model import (  # type: ignore[no-redef]
        cmd_extract,
        cmd_make_surrogates,
    )

repo_root = Path(__file__).resolve().parent.parent

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("run_bundle4a")

ALL_STAGES: tuple[str, ...] = (
    "pose-real",
    "pose-fake",
    "boxes-old20",
    "boxes-real-test",
    "extract-real",
    "extract-fake",
    "extract-old20",
    "surrogates",
    "b0",
    "coupling-t",
    "ssl",
    "dzs",
    "eval",
    "bleed-qc",
    "audit-images",
)


def _load_pilot_receipts(pilot_done_dir: Path) -> list[dict[str, Any]]:
    """Load all 815 pilot receipts from pilot/done/*.json."""
    if not pilot_done_dir.exists():
        return []
    receipts: list[dict[str, Any]] = []
    for p in sorted(pilot_done_dir.glob("*.json")):
        try:
            with open(p, encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                receipts.append(data)
        except Exception:
            pass
    return receipts


# ──────────────────────────────────────────────────────────────────────────────
# Stage Implementations
# ──────────────────────────────────────────────────────────────────────────────


def run_stage_pose_real(
    windows_csv: Path,
    boxes_480_csv: Path,
    subtitle_marks_csv: Path,
    real_dir: Path,
    out_boxes_csv: Path,
    cfg: dict[str, Any],
    workers: int = 1,
    limit: int | None = None,
    force: bool = False,
) -> pd.DataFrame:
    """Stage 1: Detect pose boxes for real windows."""
    from respsync.posebox import HAS_MEDIAPIPE

    if not HAS_MEDIAPIPE:
        raise RuntimeError(
            "Stage 'pose-real' requires mediapipe==0.10.14. "
            "Fallback is only allowed per window on detection failure, never for the entire stage."
        )

    if out_boxes_csv.exists() and not force:
        log.info("pose-real: %s already exists. Skipping.", out_boxes_csv)
        return pd.read_csv(out_boxes_csv)

    log.info("Running stage: pose-real -> %s", out_boxes_csv)
    win_df = pd.read_csv(windows_csv)
    old_boxes_df = pd.read_csv(boxes_480_csv) if boxes_480_csv.exists() else pd.DataFrame()
    sub_df = pd.read_csv(subtitle_marks_csv) if subtitle_marks_csv.exists() else pd.DataFrame()

    out_df = compute_pose_boxes_for_windows(
        windows_df=win_df,
        boxes_480_df=old_boxes_df,
        subtitle_marks_df=sub_df,
        real_dir=real_dir,
        cfg=cfg,
        workers=workers,
        limit=limit,
    )
    out_boxes_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_boxes_csv, index=False)
    log.info("Saved %d pose boxes to %s", len(out_df), out_boxes_csv)
    return out_df


def run_stage_pose_fake(
    pilot_done_dir: Path,
    boxes_pose_real_csv: Path,
    boxes_480_csv: Path,
    subtitle_marks_csv: Path,
    fakes_dir: Path,
    out_boxes_csv: Path,
    cfg: dict[str, Any],
    workers: int = 1,
    limit: int | None = None,
    force: bool = False,
    jobs_csv: Path | None = None,
    fakes_root: Path | None = None,
) -> pd.DataFrame:
    """Stage 2: Detect pose boxes for fake receipts."""
    from respsync.posebox import HAS_MEDIAPIPE

    if not HAS_MEDIAPIPE:
        raise RuntimeError(
            "Stage 'pose-fake' requires mediapipe==0.10.14. "
            "Fallback is only allowed per window on detection failure, never for the entire stage."
        )

    if out_boxes_csv.exists() and not force:
        log.info("pose-fake: %s already exists. Skipping.", out_boxes_csv)
        return pd.read_csv(out_boxes_csv)

    log.info("Running stage: pose-fake -> %s", out_boxes_csv)
    receipts = _load_pilot_receipts(pilot_done_dir)
    log.info("Loaded %d pilot done receipts", len(receipts))

    real_pose_df = (
        pd.read_csv(boxes_pose_real_csv) if boxes_pose_real_csv.exists() else pd.DataFrame()
    )
    old_boxes_df = pd.read_csv(boxes_480_csv) if boxes_480_csv.exists() else pd.DataFrame()
    sub_df = pd.read_csv(subtitle_marks_csv) if subtitle_marks_csv.exists() else pd.DataFrame()

    out_df = compute_pose_boxes_for_fakes(
        receipts=receipts,
        boxes_pose_real_df=real_pose_df,
        boxes_480_df=old_boxes_df,
        subtitle_marks_df=sub_df,
        fakes_dir=fakes_dir,
        cfg=cfg,
        workers=workers,
        limit=limit,
        jobs_csv=jobs_csv,
        fakes_root=fakes_root,
    )
    out_boxes_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_boxes_csv, index=False)
    log.info("Saved %d fake pose boxes to %s", len(out_df), out_boxes_csv)
    return out_df


def run_stage_boxes_old20(
    windows_csv: Path,
    boxes_480_csv: Path,
    subtitle_marks_csv: Path,
    pilot_done_dir: Path,
    jobs_csv: Path,
    out_boxes_real_csv: Path,
    out_boxes_fake_csv: Path,
    cfg: dict[str, Any],
    limit: int | None = None,
    force: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stage: Apply 20 px subtitle-gap rule to shoulder_boxes_480.csv for real + fakes."""
    log.info(
        "Running stage: boxes-old20 -> %s and %s",
        out_boxes_real_csv, out_boxes_fake_csv,
    )
    if not force and out_boxes_real_csv.exists() and out_boxes_fake_csv.exists():
        log.info("Boxes old20 outputs exist, skipping (use --force to recompute)")
        return pd.read_csv(out_boxes_real_csv), pd.read_csv(out_boxes_fake_csv)

    from respsync.posebox import (
        compute_old20_boxes_for_fakes,
        compute_old20_boxes_for_windows,
    )

    df_win = pd.read_csv(windows_csv)
    df_old = pd.read_csv(boxes_480_csv) if boxes_480_csv.exists() else pd.DataFrame()
    df_sub = pd.read_csv(subtitle_marks_csv) if subtitle_marks_csv.exists() else pd.DataFrame()
    receipts = _load_pilot_receipts(pilot_done_dir)

    gap_px = int(cfg.get("pose_box", {}).get("subtitle_gap_px", 20))

    df_real = compute_old20_boxes_for_windows(
        windows_df=df_win,
        boxes_480_df=df_old,
        subtitle_marks_df=df_sub,
        gap_px=gap_px,
        limit=limit,
    )
    out_boxes_real_csv.parent.mkdir(parents=True, exist_ok=True)
    df_real.to_csv(out_boxes_real_csv, index=False)
    log.info("Saved %d real old20 boxes to %s", len(df_real), out_boxes_real_csv)

    df_fake = compute_old20_boxes_for_fakes(
        receipts=receipts,
        boxes_480_df=df_old,
        subtitle_marks_df=df_sub,
        jobs_csv=jobs_csv,
        gap_px=gap_px,
        limit=limit,
    )
    out_boxes_fake_csv.parent.mkdir(parents=True, exist_ok=True)
    df_fake.to_csv(out_boxes_fake_csv, index=False)
    log.info("Saved %d fake old20 boxes to %s", len(df_fake), out_boxes_fake_csv)

    return df_real, df_fake


def _append_test_rows(
    csv_path: Path,
    new_df: pd.DataFrame,
    test_wids: set[str],
    force: bool,
) -> None:
    """Append test rows to an existing boxes CSV, preserving non-test byte identity."""
    if not csv_path.exists():
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        new_df.to_csv(csv_path, index=False, lineterminator="\n")
        return

    with open(csv_path, encoding="utf-8") as f:
        lines = f.readlines()

    existing_test = [line for line in lines[1:] if line.split(",")[0].strip() in test_wids]
    if existing_test:
        if not force:
            raise RuntimeError(
                f"Test rows already exist in {csv_path}; refusing without --force."
            )
        kept_lines = [lines[0]] + [
            line for line in lines[1:] if line.split(",")[0].strip() not in test_wids
        ]
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            f.writelines(kept_lines)

    # Ensure file ends with newline before appending
    with open(csv_path, "rb+") as f:
        f.seek(0, 2)
        pos = f.tell()
        if pos > 0:
            f.seek(pos - 1)
            if f.read(1) != b"\n":
                f.write(b"\n")

    with open(csv_path, "a", encoding="utf-8", newline="") as f:
        new_df.to_csv(f, header=False, index=False, lineterminator="\n")


def run_stage_boxes_real_test(
    windows_csv: Path,
    boxes_480_csv: Path,
    subtitle_marks_csv: Path,
    real_dir: Path,
    out_boxes_real_csv: Path,
    out_boxes_old20_real_csv: Path,
    cfg: dict[str, Any],
    workers: int = 1,
    limit: int | None = None,
    force: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stage: Compute pose and old20 boxes for test split and append to existing box files."""
    from respsync.posebox import (
        HAS_MEDIAPIPE,
        compute_old20_boxes_for_windows,
        compute_pose_boxes_for_windows,
    )

    if not HAS_MEDIAPIPE:
        raise RuntimeError(
            "Stage 'boxes-real-test' requires mediapipe==0.10.14. "
            "Fallback is only allowed per window on detection failure, never for the entire stage."
        )

    log.info(
        "Running stage: boxes-real-test -> appending test rows to %s and %s",
        out_boxes_real_csv,
        out_boxes_old20_real_csv,
    )

    win_df = pd.read_csv(windows_csv)
    test_wids = set(win_df[win_df["split"] == "test"]["window_id"].astype(str))

    # Pre-check both files to refuse early if any test rows exist without force
    if not force:
        for p in [out_boxes_real_csv, out_boxes_old20_real_csv]:
            if p.exists():
                with open(p, encoding="utf-8") as f:
                    for line in f:
                        if line.split(",")[0].strip() in test_wids:
                            raise RuntimeError(
                                f"Test rows already exist in {p}; refusing without --force."
                            )

    old_boxes_df = pd.read_csv(boxes_480_csv) if boxes_480_csv.exists() else pd.DataFrame()
    sub_df = pd.read_csv(subtitle_marks_csv) if subtitle_marks_csv.exists() else pd.DataFrame()

    # 1. Pose boxes for test
    pose_test_df = compute_pose_boxes_for_windows(
        windows_df=win_df,
        boxes_480_df=old_boxes_df,
        subtitle_marks_df=sub_df,
        real_dir=real_dir,
        cfg=cfg,
        workers=workers,
        limit=limit,
        splits=("test",),
    )
    _append_test_rows(out_boxes_real_csv, pose_test_df, test_wids, force=force)
    log.info("Appended %d test rows to %s", len(pose_test_df), out_boxes_real_csv)

    # 2. Old20 boxes for test
    gap_px = int(cfg.get("pose_box", {}).get("subtitle_gap_px", 20))
    old20_test_df = compute_old20_boxes_for_windows(
        windows_df=win_df,
        boxes_480_df=old_boxes_df,
        subtitle_marks_df=sub_df,
        gap_px=gap_px,
        limit=limit,
        splits=("test",),
    )
    _append_test_rows(out_boxes_old20_real_csv, old20_test_df, test_wids, force=force)
    log.info("Appended %d test rows to %s", len(old20_test_df), out_boxes_old20_real_csv)

    return pose_test_df, old20_test_df


def run_stage_extract_real(
    windows_csv: Path,
    boxes_csv: Path,
    real_dir: Path,
    sig_dir: Path,
    workers: int = 1,
    limit: int | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Stage 3: Extract 10 Hz signals for real windows."""
    log.info("Running stage: extract-real -> %s", sig_dir)
    args = argparse.Namespace(
        manifest=str(windows_csv),
        boxes=str(boxes_csv),
        real_dir=str(real_dir),
        out_dir=str(sig_dir),
        workers=workers,
        limit=limit,
        force=force,
        split=None,
    )
    return cmd_extract(args)


def run_stage_extract_fake(
    pilot_done_dir: Path,
    boxes_csv: Path,
    fakes_dir: Path,
    sig_dir: Path,
    workers: int = 1,
    limit: int | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Stage 4: Extract 10 Hz signals for fake windows."""
    log.info("Running stage: extract-fake -> %s", sig_dir)
    receipts = _load_pilot_receipts(pilot_done_dir)
    if limit is not None and limit > 0:
        receipts = receipts[:limit]

    # Write temporary fake manifest json
    tmp_manifest = sig_dir / "tmp_fake_manifest.json"
    tmp_manifest.parent.mkdir(parents=True, exist_ok=True)
    with open(tmp_manifest, "w", encoding="utf-8") as f:
        json.dump(receipts, f, indent=2)

    args = argparse.Namespace(
        manifest=str(tmp_manifest),
        boxes=str(boxes_csv),
        real_dir=str(fakes_dir),
        out_dir=str(sig_dir),
        workers=workers,
        limit=None,
        force=force,
        split=None,
    )
    res = cmd_extract(args)
    if tmp_manifest.exists():
        tmp_manifest.unlink()
    return res


def run_stage_extract_old20(
    windows_csv: Path,
    boxes_old20_real_csv: Path,
    boxes_old20_fake_csv: Path,
    real_dir: Path,
    pilot_done_dir: Path,
    fakes_dir: Path,
    sig10_old20_dir: Path,
    workers: int = 1,
    limit: int | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Stage: Extract 10 Hz signals for real and fake windows into sig10_old20."""
    log.info("Running stage: extract-old20 -> %s", sig10_old20_dir)
    res_real = run_stage_extract_real(
        windows_csv=windows_csv,
        boxes_csv=boxes_old20_real_csv,
        real_dir=real_dir,
        sig_dir=sig10_old20_dir,
        workers=workers,
        limit=limit,
        force=force,
    )
    res_fake = run_stage_extract_fake(
        pilot_done_dir=pilot_done_dir,
        boxes_csv=boxes_old20_fake_csv,
        fakes_dir=fakes_dir,
        sig_dir=sig10_old20_dir,
        workers=workers,
        limit=limit,
        force=force,
    )
    return {"real": res_real, "fake": res_fake}


def run_stage_surrogates(
    windows_csv: Path,
    sig_dir: Path,
    out_surr_csv: Path,
    force: bool = False,
) -> pd.DataFrame:
    """Stage 5: Generate surrogates for train/val in sig_dir."""
    if out_surr_csv.exists() and not force:
        log.info("surrogates: %s already exists. Skipping.", out_surr_csv)
        return pd.read_csv(out_surr_csv)

    log.info("Running stage: surrogates -> %s", out_surr_csv)
    args = argparse.Namespace(
        windows=str(windows_csv),
        sig_dir=str(sig_dir),
        out_csv=str(out_surr_csv),
        force=force,
    )
    return cmd_make_surrogates(args)


def run_stage_b0(
    windows_csv: Path,
    surrogates_csv: Path,
    sig_dir: Path,
    out_b0_csv: Path,
    force: bool = False,
) -> pd.DataFrame:
    """Stage 6: Score B0 on real windows and surrogates in sig_dir."""
    if out_b0_csv.exists() and not force:
        log.info("b0: %s already exists. Skipping.", out_b0_csv)
        return pd.read_csv(out_b0_csv)

    log.info("Running stage: b0 -> %s", out_b0_csv)
    df_win = pd.read_csv(windows_csv)
    df_win = df_win[df_win["split"].isin(["train", "val"])].copy()

    df_surr = (
        pd.read_csv(surrogates_csv)
        if surrogates_csv.exists()
        else pd.DataFrame()
    )
    if not df_surr.empty:
        df_surr = df_surr[df_surr["split"].isin(["train", "val"])].copy()

    rows: list[dict[str, Any]] = []

    # Score real
    for _, r in df_win.iterrows():
        wid = str(r["window_id"])
        split = str(r["split"])
        spk = str(r["speaker"])
        dur_s = float(r["len_s"])

        npz_p = sig_dir / f"{wid}.npz"
        if not npz_p.exists():
            continue

        data = load_sig10(npz_p)
        scored = score_window_b0(data["r_shoulder"], data["pause_onset"], dur_s=dur_s)
        for sc in scored:
            rows.append({
                "window_id": wid,
                "sub_idx": sc["sub_idx"],
                "L": sc["L"],
                "type": "real",
                "split": split,
                "speaker": spk,
                "score": sc["score"],
            })

    # Score surrogates
    if not df_surr.empty:
        for _, r in df_surr.iterrows():
            sid = str(r["surrogate_id"])
            stype = str(r["type"])
            split = str(r["split"])
            spk = str(r["speaker"])
            dur_s = float(r["dur_s"])

            npz_p = sig_dir / f"{sid}.npz"
            if not npz_p.exists():
                continue

            data = load_sig10(npz_p)
            scored = score_window_b0(data["r_shoulder"], data["pause_onset"], dur_s=dur_s)
            for sc in scored:
                rows.append({
                    "window_id": sid,
                    "sub_idx": sc["sub_idx"],
                    "L": sc["L"],
                    "type": stype,
                    "split": split,
                    "speaker": spk,
                    "score": sc["score"],
                })

    out_df = pd.DataFrame(rows)
    out_b0_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_b0_csv, index=False)
    log.info("Saved %d B0 score records to %s", len(out_df), out_b0_csv)
    return out_df


def run_stage_coupling_t(
    windows_csv: Path,
    sig10_old_dir: Path,
    sig10_pose_dir: Path,
    pose_boxes_csv: Path,
    out_json: Path,
) -> dict[str, Any]:
    """Stage 7: Coupling T on TRAIN split only (acceptance check).

    Criterion: non-fallback >= 95% AND T_pose >= 0.9 * T_old.
    """
    log.info(
        "Running stage: coupling-t (pose=%s vs old20=%s) -> %s",
        sig10_pose_dir, sig10_old_dir, out_json,
    )
    df_win = pd.read_csv(windows_csv)
    train_wins = df_win[df_win["split"] == "train"].copy()

    def _compute_t_on_dir(sig_dir: Path) -> tuple[float, int, int]:
        """Return (T, n_speakers_used, n_windows_used)."""
        by_spk: dict[str, list[float]] = {}
        n_windows = 0
        for _, r in train_wins.iterrows():
            wid = str(r["window_id"])
            spk = str(r["speaker"])
            npz_p = sig_dir / f"{wid}.npz"
            if not npz_p.exists():
                continue

            data = load_sig10(npz_p)
            r_sh = data.get("r_shoulder")
            p_onset = data.get("pause_onset")
            if r_sh is None or p_onset is None:
                continue

            event_indices = np.where(p_onset > 0.5)[0]
            s_vals = [
                compute_event_response(r_sh, int(ev), rate_hz=10)
                for ev in event_indices
            ]
            valid_s = [s for s in s_vals if s is not None]
            if valid_s:
                mean_s = float(np.mean(valid_s))
                by_spk.setdefault(spk, []).append(mean_s)
                n_windows += 1

        if not by_spk:
            return 0.0, 0, 0

        spk_means = [float(np.mean(vals)) for vals in by_spk.values() if vals]
        T = float(np.mean(spk_means)) if spk_means else 0.0
        return T, len(spk_means), n_windows

    T_pose, n_spk_pose, n_win_pose = _compute_t_on_dir(sig10_pose_dir)
    T_old, n_spk_old, n_win_old = _compute_t_on_dir(sig10_old_dir)

    ratio_t = (T_pose / T_old) if T_old > 0 else 1.0

    # Non-fallback rate on real windows
    non_fallback_rate = 1.0
    if pose_boxes_csv.exists():
        p_df = pd.read_csv(pose_boxes_csv)
        if len(p_df) > 0 and "box_source" in p_df.columns:
            non_fallback_rate = float((p_df["box_source"] == "pose").mean())

    passes_t = ratio_t >= 0.90
    passes_fallback = non_fallback_rate >= 0.95
    accepted = passes_t and passes_fallback

    result = {
        "sig_dir_pose": str(sig10_pose_dir),
        "sig_dir_old": str(sig10_old_dir),
        "sig_dir_old20": str(sig10_old_dir),
        "T_pose": round(T_pose, 4),
        "T_old": round(T_old, 4),
        "T_old20": round(T_old, 4),
        "ratio_T": round(ratio_t, 4),
        "criterion_T_ge_0_9": passes_t,
        "non_fallback_rate": round(non_fallback_rate, 4),
        "criterion_non_fallback_ge_95": passes_fallback,
        "accepted": accepted,
        "n_train_speakers_pose": n_spk_pose,
        "n_train_windows_pose": n_win_pose,
        "n_train_speakers_old": n_spk_old,
        "n_train_windows_old": n_win_old,
        "n_train_speakers_old20": n_spk_old,
        "n_train_windows_old20": n_win_old,
        "verdict": "ACCEPTED" if accepted else "REPORT_ONLY_FALLBACK_PRIMARY",
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    log.info("Coupling T result: %s", result)
    return result


def run_stage_ssl(
    windows_csv: Path,
    sig_dir: Path,
    runs_dir: Path,
    cfg: dict[str, Any],
    seeds: list[int] | None = None,
    epochs: int = 80,
    patience: int = 15,
    device: str = "cpu",
) -> list[Path]:
    """Stage 8: Train SSL models with symmetric direction across 3 seeds."""
    from respsync.sslnet import train_ssl

    if seeds is None:
        seeds = [42, 43, 44]

    log.info(
        "Running stage: ssl (seeds=%s, epochs=%d, device=%s) -> %s",
        seeds, epochs, device, runs_dir,
    )
    ckpts: list[Path] = []

    for seed in seeds:
        run_name = f"ssl_pose_sym_s{seed}"
        run_dir = runs_dir / run_name
        ckpt_file = run_dir / "best_model.pt"

        if ckpt_file.exists():
            log.info("Checkpoint %s already exists. Skipping.", ckpt_file)
            ckpts.append(ckpt_file)
            continue

        c = dict(cfg)
        c["seed"] = seed
        c.setdefault("ssl", {})
        c["ssl"]["direction"] = "sym"
        c["ssl"]["audio_norm"] = "window"
        c["ssl"]["shoulder_band"] = "all"
        c["ssl"]["segment_len"] = 40
        c["ssl"]["epochs"] = epochs
        c["ssl"]["patience"] = patience
        c["ssl"]["anchors_per_win"] = 8
        c["ssl"]["n_neg_shift"] = 4
        c["ssl"]["n_neg_other_win"] = 4
        c["ssl"]["n_neg_cross_spk"] = 0

        train_ssl(
            windows_csv=windows_csv,
            sig_dir=sig_dir,
            out_run_dir=run_dir,
            cfg=c,
            device=device,
        )
        ckpts.append(ckpt_file)

    return ckpts


def run_stage_dzs(
    windows_csv: Path,
    surrogates_csv: Path,
    sig_dir: Path,
    scores_dir: Path,
    ckpts: list[Path],
    out_json: Path,
    device: str = "cpu",
) -> dict[str, Any]:
    """Stage 9: Score d-zs and evaluate on val split."""
    import torch

    from respsync.sslnet import SSLNet, score_dataset_dzs

    log.info("Running stage: dzs (device=%s) -> %s", device, out_json)
    scores_dir.mkdir(parents=True, exist_ok=True)

    results_by_seed: list[dict[str, Any]] = []

    for ckpt_p in ckpts:
        if not ckpt_p.exists():
            continue

        stem = ckpt_p.parent.name
        score_csv = scores_dir / f"d_zs__{stem}.csv"

        ckpt = torch.load(ckpt_p, map_location=device)
        model = SSLNet(shoulder_in_channels=4, emb_dim=64).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        if not score_csv.exists():
            score_dataset_dzs(
                model=model,
                windows_csv=windows_csv,
                surrogates_csv=surrogates_csv,
                sig_dir=sig_dir,
                out_scores_csv=score_csv,
                audio_stats=ckpt.get("config", {}).get("audio_stats"),
                segment_len=40,
                stride_s=1.0,
                shoulder_band="all",
                audio_norm="window",
                checkpoint_path=ckpt_p,
                final=False,
                device=device,
            )

        df_sc = pd.read_csv(score_csv)
        seed_eval: dict[str, Any] = {"run_name": stem, "checkpoint": str(ckpt_p)}
        aucs: list[float] = []
        for L in [10, 30]:
            for ftype in ["S-within", "S-cross"]:
                res = compute_window_auc(
                    df_sc, split="val", fake_type=ftype, L=L, n_boot=2000, seed=42
                )
                seed_eval[f"{ftype}_{L}"] = res["auc"]
                aucs.append(res["auc"])

        seed_eval["mean_auc"] = round(float(np.mean(aucs)), 4) if aucs else 0.0
        results_by_seed.append(seed_eval)

    # 3-seed mean
    mean_record: dict[str, Any] = {}
    if results_by_seed:
        keys_to_avg = ["S-within_10", "S-cross_10", "S-within_30", "S-cross_30", "mean_auc"]
        for k in keys_to_avg:
            vals = [r[k] for r in results_by_seed if k in r]
            mean_record[k] = round(float(np.mean(vals)), 4) if vals else 0.0

    summary = {
        "per_seed": results_by_seed,
        "three_seed_mean": mean_record,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def run_stage_eval(
    windows_csv: Path,
    subtitle_marks_csv: Path,
    b0_scores_csv: Path,
    dzs_scores_csv: Path | None = None,
    old_summary_json: Path | None = None,
    out_json: Path = Path("outputs/h1/bundle4a/eval_results.json"),
    surrogates_csv: Path | None = None,
    dzs_scores_dir: Path | None = None,
) -> dict[str, Any]:
    """Stage 10: Validation evaluation on clean vs subtitle windows + comparison."""
    log.info("Running stage: eval -> %s", out_json)
    win_df = pd.read_csv(windows_csv)

    # Resolve surrogates_csv if not provided
    if surrogates_csv is None or not Path(surrogates_csv).exists():
        candidates = [
            b0_scores_csv.parent.parent / "surrogates_pose.csv",
            out_json.parent.parent / "surrogates_pose.csv",
            windows_csv.parent / "surrogates_pose.csv",
            windows_csv.parent / "surrogates.csv",
        ]
        for c in candidates:
            if c.exists():
                surrogates_csv = c
                break

    surr_df = (
        pd.read_csv(surrogates_csv)
        if (surrogates_csv is not None and Path(surrogates_csv).exists())
        else pd.DataFrame()
    )

    # Subtitle membership:
    # A real window uses its own windows.csv subtitle_clipped (1 = subtitle, 0 = clean)
    # A surrogate uses subtitle_clipped of its window_b (shoulder source)
    # from surrogates_pose.csv
    win_sub_map = dict(
        zip(win_df["window_id"].astype(str), win_df["subtitle_clipped"], strict=False)
    )
    surr_sub_map: dict[str, Any] = {}
    if not surr_df.empty and "surrogate_id" in surr_df.columns and "window_b" in surr_df.columns:
        for _, r in surr_df.iterrows():
            sid = str(r["surrogate_id"])
            wb = str(r["window_b"])
            surr_sub_map[sid] = win_sub_map.get(wb, 0)

    def get_sub_group(wid: Any) -> str:
        wid_str = str(wid)
        val = surr_sub_map.get(wid_str, win_sub_map.get(wid_str, 0))
        return "subtitle" if val == 1 else "clean"

    eval_out: dict[str, Any] = {}

    if b0_scores_csv.exists():
        df_b0 = pd.read_csv(b0_scores_csv)
        df_b0["sub_group"] = df_b0["window_id"].map(get_sub_group)

        # Full val
        b0_all = {}
        for L in [10, 30]:
            for ftype in ["S-within", "S-cross"]:
                r = compute_window_auc(df_b0, split="val", fake_type=ftype, L=L, n_boot=0)
                b0_all[f"{ftype}_{L}"] = r["auc"]
        eval_out["b0_val_all"] = b0_all

        # Clean only
        df_b0_clean = df_b0[df_b0["sub_group"] == "clean"]
        b0_clean = {}
        for L in [10, 30]:
            for ftype in ["S-within", "S-cross"]:
                r = compute_window_auc(df_b0_clean, split="val", fake_type=ftype, L=L, n_boot=0)
                b0_clean[f"{ftype}_{L}"] = r["auc"]
        eval_out["b0_val_clean"] = b0_clean

        # Subtitle only
        df_b0_sub = df_b0[df_b0["sub_group"] == "subtitle"]
        b0_sub = {}
        for L in [10, 30]:
            for ftype in ["S-within", "S-cross"]:
                r = compute_window_auc(df_b0_sub, split="val", fake_type=ftype, L=L, n_boot=0)
                b0_sub[f"{ftype}_{L}"] = r["auc"]
        eval_out["b0_val_subtitle"] = b0_sub

    # D-ZS evaluation: dzs_val_all, dzs_val_clean, dzs_val_subtitle
    dzs_files: list[Path] = []
    if dzs_scores_dir is not None and Path(dzs_scores_dir).exists():
        dzs_files = sorted(Path(dzs_scores_dir).glob("d_zs__*.csv"))
    if not dzs_files:
        cand_dirs = [
            out_json.parent / "scores",
            b0_scores_csv.parent,
        ]
        for cd in cand_dirs:
            if cd.exists():
                found = sorted(cd.glob("d_zs__*.csv"))
                if found:
                    dzs_files = found
                    break
    if not dzs_files and dzs_scores_csv is not None and Path(dzs_scores_csv).exists():
        dzs_files = [Path(dzs_scores_csv)]

    if dzs_files:
        log.info(
            "Found %d D-ZS score files for eval: %s",
            len(dzs_files),
            [f.name for f in dzs_files],
        )
        for grp in ["all", "clean", "subtitle"]:
            per_seed: dict[str, Any] = {}
            for f in dzs_files:
                seed_name = f.stem.replace("d_zs__", "")
                df_dzs = pd.read_csv(f)
                df_dzs["sub_group"] = df_dzs["window_id"].map(get_sub_group)
                sub_df = df_dzs if grp == "all" else df_dzs[df_dzs["sub_group"] == grp]
                res: dict[str, float] = {}
                for L in [10, 30]:
                    for ftype in ["S-within", "S-cross"]:
                        r = compute_window_auc(sub_df, split="val", fake_type=ftype, L=L, n_boot=0)
                        res[f"{ftype}_{L}"] = r["auc"]
                per_seed[seed_name] = res

            mean_rec: dict[str, float] = {}
            for k in ["S-within_10", "S-cross_10", "S-within_30", "S-cross_30"]:
                vals = [per_seed[s][k] for s in per_seed if k in per_seed[s]]
                mean_rec[k] = round(float(np.mean(vals)), 4) if vals else 0.0

            eval_out[f"dzs_val_{grp}"] = {
                **mean_rec,
                "three_seed_mean": mean_rec,
                "per_seed": per_seed,
            }

    # Add old reference if available
    if old_summary_json is not None and old_summary_json.exists():
        try:
            with open(old_summary_json, encoding="utf-8") as f:
                eval_out["reference_old_summary"] = json.load(f)
        except Exception:
            pass

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(eval_out, f, indent=2)
    return eval_out


def run_stage_bleed_qc(
    windows_csv: Path,
    subtitle_marks_csv: Path,
    shoulder_boxes_csv: Path,
    real_dir: Path,
    out_json: Path,
) -> dict[str, Any]:
    """Stage 11: Caption bleed QC check (bottom 4 rows vs top 4 rows)."""
    log.info("Running stage: bleed-qc -> %s", out_json)
    sub_df = (
        pd.read_csv(subtitle_marks_csv) if subtitle_marks_csv.exists() else pd.DataFrame()
    )
    if sub_df.empty or "verdict" not in sub_df.columns:
        result = {"status": "skipped", "reason": "No subtitle marks with verdict"}
        out_json.parent.mkdir(parents=True, exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        return result

    overlap_clips = set(
        sub_df[sub_df["verdict"].astype(str).str.lower() == "overlap"]["clip_id"]
    )
    win_df = pd.read_csv(windows_csv)
    sub_wins = win_df[
        win_df["clip_id"].isin(overlap_clips) & win_df["split"].isin(["train", "val"])
    ]

    boxes_df = (
        pd.read_csv(shoulder_boxes_csv) if shoulder_boxes_csv.exists() else pd.DataFrame()
    )
    box_map = {}
    if not boxes_df.empty:
        for _, r in boxes_df.iterrows():
            k = str(r.get("window_id", ""))
            bl = r.get("box_L") or r.get("box_L_480")
            box_map[k] = bl

    bleed_records: list[dict[str, Any]] = []

    for _, r in sub_wins.head(20).iterrows():
        wid = str(r["window_id"])
        box_str = box_map.get(wid)
        if not box_str or pd.isna(box_str):
            continue

        v_path = real_dir / f"{wid}.mp4"
        if not v_path.exists():
            continue

        try:
            parts = [int(p) for p in str(box_str).split(":")]
            bw, bh, bx, by = parts[0], parts[1], parts[2], parts[3]
            if bh < 8 or bw < 4:
                continue

            cap = cv2.VideoCapture(str(v_path))
            ret1, f1 = cap.read()
            ret2, f2 = cap.read()
            cap.release()

            if not ret1 or not ret2 or f1 is None or f2 is None:
                continue

            g1 = cv2.cvtColor(f1, cv2.COLOR_BGR2GRAY)
            g2 = cv2.cvtColor(f2, cv2.COLOR_BGR2GRAY)
            diff = np.abs(g2.astype(float) - g1.astype(float))

            crop_diff = diff[by : by + bh, bx : bx + bw]
            top_4 = crop_diff[:4, :].mean()
            bot_4 = crop_diff[-4:, :].mean()

            ratio = (bot_4 / (top_4 + 1e-4))
            flagged = bool(ratio > 1.5)

            bleed_records.append({
                "window_id": wid,
                "top_4_diff": round(float(top_4), 3),
                "bot_4_diff": round(float(bot_4), 3),
                "lift_ratio": round(float(ratio), 3),
                "flagged": flagged,
            })
        except Exception:
            pass

    n_flagged = sum(1 for r in bleed_records if r["flagged"])
    qc_summary = {
        "n_checked": len(bleed_records),
        "n_flagged": n_flagged,
        "records": bleed_records,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(qc_summary, f, indent=2)
    return qc_summary


def run_stage_audit_images(
    windows_csv: Path,
    subtitle_marks_csv: Path,
    old_boxes_csv: Path,
    pose_boxes_csv: Path,
    real_dir: Path,
    fakes_dir: Path,
    out_audit_dir: Path,
) -> int:
    """Stage 12: Generate visual audit images with old (blue), pose (green), caption (red)."""
    log.info("Running stage: audit-images -> %s", out_audit_dir)
    out_audit_dir.mkdir(parents=True, exist_ok=True)

    win_df = pd.read_csv(windows_csv)
    sub_df = (
        pd.read_csv(subtitle_marks_csv) if subtitle_marks_csv.exists() else pd.DataFrame()
    )
    old_df = pd.read_csv(old_boxes_csv) if old_boxes_csv.exists() else pd.DataFrame()
    pose_df = pd.read_csv(pose_boxes_csv) if pose_boxes_csv.exists() else pd.DataFrame()

    old_map = {}
    if not old_df.empty:
        for _, r in old_df.iterrows():
            wid = str(r["window_id"])
            old_map[wid] = (r.get("box_L_480"), r.get("box_R_480"))

    pose_map = {}
    if not pose_df.empty:
        for _, r in pose_df.iterrows():
            wid = str(r["window_id"])
            pose_map[wid] = (r.get("box_L"), r.get("box_R"))

    sub_top_map = {}
    if not sub_df.empty:
        for _, r in sub_df.iterrows():
            cid = str(r["clip_id"])
            top_y = r.get("subtitle_top_y")
            nat_h = r.get("native_h", 480)
            if pd.notna(top_y) and pd.notna(nat_h) and float(nat_h) > 0:
                sub_top_map[cid] = float(top_y) * 480.0 / float(nat_h)

    # 30 random train/val windows
    rng = np.random.default_rng(42)
    cand_wins = win_df[win_df["split"].isin(["train", "val"])]["window_id"].tolist()
    sample_size = min(30, len(cand_wins))
    sample_wids = rng.choice(cand_wins, size=sample_size, replace=False).tolist()

    n_drawn = 0

    for wid in sample_wids:
        v_path = real_dir / f"{wid}.mp4"
        if not v_path.exists():
            continue

        cap = cv2.VideoCapture(str(v_path))
        ret, frame = cap.read()
        cap.release()

        if not ret or frame is None:
            continue

        cid = wid.split("__s")[0].replace("hdtf__", "hdtf:")
        sub_y = sub_top_map.get(cid)

        # Draw old box in blue (BGR: (255, 0, 0))
        if wid in old_map:
            bl_old, br_old = old_map[wid]
            for b in [bl_old, br_old]:
                if b and pd.notna(b):
                    try:
                        w, h, x, y = [int(p) for p in str(b).split(":")]
                        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
                    except Exception:
                        pass

        # Draw pose box in green (BGR: (0, 255, 0))
        if wid in pose_map:
            bl_p, br_p = pose_map[wid]
            for b in [bl_p, br_p]:
                if b and pd.notna(b):
                    try:
                        w, h, x, y = [int(p) for p in str(b).split(":")]
                        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    except Exception:
                        pass

        # Draw subtitle line in red (BGR: (0, 0, 255))
        if sub_y is not None:
            y_int = int(round(sub_y))
            cv2.line(frame, (0, y_int), (frame.shape[1], y_int), (0, 0, 255), 2)

        out_img_p = out_audit_dir / f"{wid}.png"
        cv2.imwrite(str(out_img_p), frame)
        n_drawn += 1

    log.info("Saved %d audit images to %s", n_drawn, out_audit_dir)
    return n_drawn


# ──────────────────────────────────────────────────────────────────────────────
# Main Runner
# ──────────────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(description="Bundle 4a driver script.")
    parser.add_argument(
        "--stages",
        type=str,
        default=",".join(ALL_STAGES),
        help="Comma-separated stages to run.",
    )
    parser.add_argument("--workers", type=int, default=None, help="Worker count.")
    parser.add_argument(
        "--device", type=str, default="auto", help="Compute device (auto, cpu, cuda)."
    )
    parser.add_argument(
        "--fakes-dir", type=str, default=None, help="Path to fake videos directory."
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="Limit number of items per stage."
    )
    parser.add_argument(
        "--out-root",
        type=str,
        default=None,
        help="Root directory for outputs (overrides default outputs or smoke directory).",
    )
    parser.add_argument(
        "--out-dir", type=str, default=None, help="Output directory for bundle4a artifacts."
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run in local smoke mode (limit 5, 1 epoch SSL, temp/smoke output dirs).",
    )
    parser.add_argument(
        "--force", action="store_true", help="Force recomputation of completed stages."
    )

    args = parser.parse_args()

    # Load configuration
    cfg = load_config(repo_root / "config.yaml")

    # Device resolution helper (lazy import of torch only for ssl/dzs/eval)
    device_arg = args.device

    def resolve_torch_device() -> str:
        dev = device_arg
        if dev == "auto":
            import torch

            dev = "cuda" if torch.cuda.is_available() else "cpu"
        log.info("Resolved compute device: %s", dev)
        return dev

    # Workers
    workers = args.workers
    if workers is None or workers <= 0:
        workers = max(1, (os.cpu_count() or 4) - 2)

    # Smoke mode setup (Item 9: moved out of repo)
    if args.smoke:
        log.info("=== Running in LOCAL SMOKE MODE ===")
        if args.out_root:
            smoke_dir = Path(args.out_root)
        else:
            import tempfile

            smoke_dir = Path(tempfile.gettempdir()) / "respsync_smoke"
        smoke_dir.mkdir(parents=True, exist_ok=True)
        out_bundle = smoke_dir / "bundle4a"
        out_boxes_real = smoke_dir / "shoulder_boxes_pose.csv"
        out_boxes_fake = smoke_dir / "shoulder_boxes_pose_fakes.csv"
        out_boxes_old20_real = smoke_dir / "shoulder_boxes_old20.csv"
        out_boxes_old20_fake = smoke_dir / "shoulder_boxes_old20_fakes.csv"
        out_sig10_pose = smoke_dir / "sig10_pose"
        out_sig10_old20 = smoke_dir / "sig10_old20"
        out_surrogates = smoke_dir / "surrogates_pose.csv"
        out_b0_csv = smoke_dir / "scores/b0_pose.csv"
        out_runs_dir = smoke_dir / "runs"
        ssl_epochs = 1
        ssl_seeds = [42]
        stage_limit = args.limit if args.limit is not None else 5
    else:
        root = Path(args.out_root) if args.out_root else (repo_root / "outputs/h1")
        out_bundle = Path(args.out_dir) if args.out_dir else (root / "bundle4a")
        out_boxes_real = root / "shoulder_boxes_pose.csv"
        out_boxes_fake = root / "shoulder_boxes_pose_fakes.csv"
        out_boxes_old20_real = root / "shoulder_boxes_old20.csv"
        out_boxes_old20_fake = root / "shoulder_boxes_old20_fakes.csv"
        out_sig10_pose = root / "sig10_pose"
        out_sig10_old20 = root / "sig10_old20"
        out_surrogates = root / "surrogates_pose.csv"
        out_b0_csv = root / "scores/b0_pose.csv"
        out_runs_dir = root / "runs"
        ssl_epochs = 80
        ssl_seeds = [42, 43, 44]
        stage_limit = args.limit

    out_bundle.mkdir(parents=True, exist_ok=True)
    fakes_dir = (
        Path(args.fakes_dir)
        if args.fakes_dir
        else (repo_root / "outputs/h1/pilot/fakes")
    )

    # Standard inputs
    windows_csv = repo_root / "outputs/h1/windows.csv"
    boxes_480_csv = repo_root / "outputs/h1/shoulder_boxes_480.csv"
    subtitle_marks_csv = repo_root / "outputs/hdtf_subtitle_check/subtitle_marks.csv"
    pilot_done_dir = repo_root / "outputs/h1/pilot/done"
    real_dir = repo_root / "outputs/h1/real"
    jobs_csv = repo_root / "outputs/h1/jobs.csv"
    fakes_root = repo_root / "outputs/h1/pilot"

    selected_stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    log.info("Selected stages: %s", selected_stages)

    summary_json_p = out_bundle / "summary.json"
    summary_data: dict[str, Any] = {
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),  # noqa: UP017
        "smoke": args.smoke,
        "stages_run": [],
        "completed": False,
    }

    t0_all = time.perf_counter()

    for stage in selected_stages:
        t_stage = time.perf_counter()
        log.info(">>> Starting stage: %s <<<", stage)

        if stage == "pose-real":
            run_stage_pose_real(
                windows_csv=windows_csv,
                boxes_480_csv=boxes_480_csv,
                subtitle_marks_csv=subtitle_marks_csv,
                real_dir=real_dir,
                out_boxes_csv=out_boxes_real,
                cfg=cfg,
                workers=workers,
                limit=stage_limit,
                force=args.force,
            )
        elif stage == "pose-fake":
            run_stage_pose_fake(
                pilot_done_dir=pilot_done_dir,
                boxes_pose_real_csv=out_boxes_real,
                boxes_480_csv=boxes_480_csv,
                subtitle_marks_csv=subtitle_marks_csv,
                fakes_dir=fakes_dir,
                out_boxes_csv=out_boxes_fake,
                cfg=cfg,
                workers=workers,
                limit=stage_limit,
                force=args.force,
                jobs_csv=jobs_csv,
                fakes_root=fakes_root,
            )
        elif stage == "boxes-old20":
            run_stage_boxes_old20(
                windows_csv=windows_csv,
                boxes_480_csv=boxes_480_csv,
                subtitle_marks_csv=subtitle_marks_csv,
                pilot_done_dir=pilot_done_dir,
                jobs_csv=jobs_csv,
                out_boxes_real_csv=out_boxes_old20_real,
                out_boxes_fake_csv=out_boxes_old20_fake,
                cfg=cfg,
                limit=stage_limit,
                force=args.force,
            )
        elif stage == "boxes-real-test":
            run_stage_boxes_real_test(
                windows_csv=windows_csv,
                boxes_480_csv=boxes_480_csv,
                subtitle_marks_csv=subtitle_marks_csv,
                real_dir=real_dir,
                out_boxes_real_csv=out_boxes_real,
                out_boxes_old20_real_csv=out_boxes_old20_real,
                cfg=cfg,
                workers=workers,
                limit=stage_limit,
                force=args.force,
            )
        elif stage == "extract-real":
            run_stage_extract_real(
                windows_csv=windows_csv,
                boxes_csv=out_boxes_real,
                real_dir=real_dir,
                sig_dir=out_sig10_pose,
                workers=workers,
                limit=stage_limit,
                force=args.force,
            )
        elif stage == "extract-fake":
            run_stage_extract_fake(
                pilot_done_dir=pilot_done_dir,
                boxes_csv=out_boxes_fake,
                fakes_dir=fakes_dir,
                sig_dir=out_sig10_pose,
                workers=workers,
                limit=stage_limit,
                force=args.force,
            )
        elif stage == "extract-old20":
            run_stage_extract_old20(
                windows_csv=windows_csv,
                boxes_old20_real_csv=out_boxes_old20_real,
                boxes_old20_fake_csv=out_boxes_old20_fake,
                real_dir=real_dir,
                pilot_done_dir=pilot_done_dir,
                fakes_dir=fakes_dir,
                sig10_old20_dir=out_sig10_old20,
                workers=workers,
                limit=stage_limit,
                force=args.force,
            )
        elif stage == "surrogates":
            run_stage_surrogates(
                windows_csv=windows_csv,
                sig_dir=out_sig10_pose,
                out_surr_csv=out_surrogates,
                force=args.force,
            )
        elif stage == "b0":
            run_stage_b0(
                windows_csv=windows_csv,
                surrogates_csv=out_surrogates,
                sig_dir=out_sig10_pose,
                out_b0_csv=out_b0_csv,
                force=args.force,
            )
        elif stage == "coupling-t":
            run_stage_coupling_t(
                windows_csv=windows_csv,
                sig10_old_dir=out_sig10_old20,
                sig10_pose_dir=out_sig10_pose,
                pose_boxes_csv=out_boxes_real,
                out_json=out_bundle / "coupling_t.json",
            )
        elif stage == "ssl":
            dev = resolve_torch_device()
            run_stage_ssl(
                windows_csv=windows_csv,
                sig_dir=out_sig10_pose,
                runs_dir=out_runs_dir,
                cfg=cfg,
                seeds=ssl_seeds,
                epochs=ssl_epochs,
                device=dev,
            )
        elif stage == "dzs":
            dev = resolve_torch_device()
            ckpts = [out_runs_dir / f"ssl_pose_sym_s{s}/best_model.pt" for s in ssl_seeds]
            run_stage_dzs(
                windows_csv=windows_csv,
                surrogates_csv=out_surrogates,
                sig_dir=out_sig10_pose,
                scores_dir=out_bundle / "scores",
                ckpts=ckpts,
                out_json=out_bundle / "dzs_results.json",
                device=dev,
            )
        elif stage == "eval":
            run_stage_eval(
                windows_csv=windows_csv,
                subtitle_marks_csv=subtitle_marks_csv,
                b0_scores_csv=out_b0_csv,
                dzs_scores_csv=None,
                old_summary_json=repo_root / "outputs/h1/bundle3b_summary.json",
                out_json=out_bundle / "eval_results.json",
                surrogates_csv=out_surrogates,
                dzs_scores_dir=out_bundle / "scores",
            )
        elif stage == "bleed-qc":
            run_stage_bleed_qc(
                windows_csv=windows_csv,
                subtitle_marks_csv=subtitle_marks_csv,
                shoulder_boxes_csv=out_boxes_real,
                real_dir=real_dir,
                out_json=out_bundle / "bleed_qc.json",
            )
        elif stage == "audit-images":
            run_stage_audit_images(
                windows_csv=windows_csv,
                subtitle_marks_csv=subtitle_marks_csv,
                old_boxes_csv=boxes_480_csv,
                pose_boxes_csv=out_boxes_real,
                real_dir=real_dir,
                fakes_dir=fakes_dir,
                out_audit_dir=out_bundle / "audit",
            )
        else:
            log.warning("Unknown stage: %s. Skipping.", stage)

        elapsed_s = round(time.perf_counter() - t_stage, 2)
        summary_data["stages_run"].append({"stage": stage, "elapsed_s": elapsed_s})
        log.info("Finished stage %s in %.2f s", stage, elapsed_s)

    summary_data["completed"] = True
    summary_data["total_elapsed_s"] = round(time.perf_counter() - t0_all, 2)

    with open(summary_json_p, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2)
    log.info("Saved bundle 4a summary to %s", summary_json_p)


if __name__ == "__main__":
    main()
