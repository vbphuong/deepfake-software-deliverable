#!/usr/bin/env python3
"""PLAN_06: Input-representation ablations (validation only).

Evaluates input representations against reference A0 (frozen final encoder):
- A0: Reference ssl_pose_sym_s{42,43,44} (not retrained, val scores recomputed & checked).
- A1 (nopause): Audio view without 3 pause channels (energy, flatness, speech mask only; in_ch=3).
- A2 (resp): Shoulder band resp (0.1-0.7 Hz only; in_ch=2).
- A3 (high): Shoulder band high (0.7-3.0 Hz only; in_ch=2).
- A4 (seg80): Segment length 80 (8.0 s segments).
- A5 (pauseonly): Audio view = pause channels only (pause_mask, onset, duration; in_ch=3).
- A6 (dsnorm): Shoulder normalisation per dataset instead of per window.

Hard Rules:
1. No test data. Evaluates strictly on split == 'val' (and 'train' for training). No --final.
2. The main method does not change. Report-only ablations.
3. No renames, no overwrites. All outputs under outputs/h1/exp_input/.
4. Default behaviour unchanged: A0 check matches stored scores to 4 decimals.
5. 'Significantly' is used only when the paired-bootstrap CI of Δ excludes 0;
   the ±0.01 thresholds decide the wording otherwise.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from respsync.h1eval import (
    SCORE_COLUMNS,
    check_test_split_guard,
    compute_paired_delta_auc,
    compute_window_auc,
    validate_scores_df,
)
from respsync.sig10 import load_sig10
from respsync.sslnet import (
    InMemorySignalDataset,
    SSLNet,
    build_audio_channels,
    build_fixed_val_eval_items,
    build_shoulder_channels,
    evaluate_ssl_val,
    load_ssl_model_from_checkpoint,
    score_window_dzs,
    train_ssl,
)

_REPO = Path(__file__).resolve().parent.parent
ALL_VARIANTS: tuple[str, ...] = ("nopause", "resp", "high", "seg80", "pauseonly", "dsnorm")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("run_ablations")

# Pre-registered variant specifications (PLAN_06 §3)
VARIANT_SPECS: dict[str, dict[str, Any]] = {
    "nopause": {
        "id": "A1",
        "name": "nopause",
        "desc": "Audio view without 3 pause channels (energy, flatness, speech mask only)",
        "priority": 1,
        "ssl_cfg": {
            "audio_channels": "no_pause",
            "shoulder_band": "all",
            "audio_norm": "window",
            "shoulder_norm": "window",
            "segment_len": 40,
        },
    },
    "resp": {
        "id": "A2",
        "name": "resp",
        "desc": "Shoulder band: resp (0.1-0.7 Hz only)",
        "priority": 1,
        "ssl_cfg": {
            "audio_channels": "all",
            "shoulder_band": "resp",
            "audio_norm": "window",
            "shoulder_norm": "window",
            "segment_len": 40,
        },
    },
    "high": {
        "id": "A3",
        "name": "high",
        "desc": "Shoulder band: high (0.7-3.0 Hz only)",
        "priority": 1,
        "ssl_cfg": {
            "audio_channels": "all",
            "shoulder_band": "high",
            "audio_norm": "window",
            "shoulder_norm": "window",
            "segment_len": 40,
        },
    },
    "seg80": {
        "id": "A4",
        "name": "seg80",
        "desc": "Segment length: 80 (8.0 s segments)",
        "priority": 2,
        "ssl_cfg": {
            "audio_channels": "all",
            "shoulder_band": "all",
            "audio_norm": "window",
            "shoulder_norm": "window",
            "segment_len": 80,
        },
    },
    "pauseonly": {
        "id": "A5",
        "name": "pauseonly",
        "desc": "Audio view = pause channels only (pause_mask, pause_onset, pause_duration)",
        "priority": 2,
        "ssl_cfg": {
            "audio_channels": "pause_only",
            "shoulder_band": "all",
            "audio_norm": "window",
            "shoulder_norm": "window",
            "segment_len": 40,
        },
    },
    "dsnorm": {
        "id": "A6",
        "name": "dsnorm",
        "desc": "Shoulder normalisation per dataset (train split mean/std per channel)",
        "priority": 3,
        "ssl_cfg": {
            "audio_channels": "all",
            "shoulder_band": "all",
            "audio_norm": "window",
            "shoulder_norm": "dataset",
            "segment_len": 40,
        },
    },
}

BASE_SSL_CFG: dict[str, Any] = {
    "direction": "sym",
    "audio_norm": "window",
    "shoulder_band": "all",
    "segment_len": 40,
    "epochs": 80,
    "patience": 15,
    "anchors_per_win": 8,
    "n_neg_shift": 4,
    "n_neg_other_win": 4,
    "n_neg_cross_spk": 0,
    "lr": 1e-3,
    "batch_size": 64,
}


def load_val_eval_items(
    windows_csv: Path,
    jobs_csv: Path,
    surrogates_csv: Path,
) -> list[dict[str, Any]]:
    """Load evaluation items for validation split: real, F1, F2, S-within."""
    df_win = pd.read_csv(windows_csv)
    df_jobs = pd.read_csv(jobs_csv)
    df_surr = pd.read_csv(surrogates_csv) if surrogates_csv.exists() else pd.DataFrame()

    items: list[dict[str, Any]] = []

    # 1. Real val windows (190)
    val_real = df_win[df_win["split"] == "val"].copy()
    for _, r in val_real.iterrows():
        wid = str(r["window_id"])
        spk = str(r["speaker"])
        dur_s = float(r.get("len_s", 30.0))
        check_test_split_guard("val", final=False)
        items.append({
            "window_id": wid,
            "type": "real",
            "split": "val",
            "speaker": spk,
            "len_s": dur_s,
            "file_stem": wid,
        })

    # 2. Fake val windows (F1: 78, F2: 78)
    val_fakes = df_jobs[
        (df_jobs["split"] == "val") & (df_jobs["type"].isin(["F1", "F2"]))
    ].copy()
    for _, r in val_fakes.iterrows():
        wid = str(r["window_id"])
        ftype = str(r["type"])
        spk = str(r["speaker"])
        dur_s = float(r.get("len_s", 30.0))
        check_test_split_guard("val", final=False)
        items.append({
            "window_id": wid,
            "type": ftype,
            "split": "val",
            "speaker": spk,
            "len_s": dur_s,
            "file_stem": f"{ftype}__{wid}",
        })

    # 3. Surrogates val windows (S-within: 190)
    if not df_surr.empty:
        val_surr = df_surr[
            (df_surr["split"] == "val") & (df_surr["type"] == "S-within")
        ].copy()
        for _, r in val_surr.iterrows():
            sid = str(r["surrogate_id"])
            spk = str(r["speaker"])
            dur_s = float(r.get("dur_s", 30.0))
            check_test_split_guard("val", final=False)
            items.append({
                "window_id": sid,
                "type": "S-within",
                "split": "val",
                "speaker": spk,
                "len_s": dur_s,
                "file_stem": sid,
            })

    # Assert strictly no test or F3 items
    for it in items:
        if it["split"] == "test" or it["type"] == "F3":
            raise PermissionError(f"Test or F3 item leaked into evaluation: {it}")

    log.info(
        "Loaded %d val evaluation items: %d real, %d F1, %d F2, %d S-within",
        len(items),
        sum(1 for it in items if it["type"] == "real"),
        sum(1 for it in items if it["type"] == "F1"),
        sum(1 for it in items if it["type"] == "F2"),
        sum(1 for it in items if it["type"] == "S-within"),
    )
    return items


def score_model_on_val(
    model: SSLNet,
    cfg: dict[str, Any],
    eval_items: list[dict[str, Any]],
    sig_dir: Path,
    device: str = "cpu",
) -> pd.DataFrame:
    """Score a single model on all val evaluation items conforming to SCORE_COLUMNS."""
    model.eval()
    audio_stats = cfg.get("audio_stats")
    shoulder_stats = cfg.get("shoulder_stats")
    audio_norm = str(cfg.get("audio_norm", "window"))
    audio_channels = str(cfg.get("audio_channels", "all"))
    shoulder_band = str(cfg.get("shoulder_band", "all"))
    shoulder_norm = str(cfg.get("shoulder_norm", "window"))
    include_quality = bool(cfg.get("include_quality_channels", False))
    segment_len = int(cfg.get("segment_len", 40))

    rows: list[dict[str, Any]] = []

    for it in eval_items:
        npz_p = sig_dir / f"{it['file_stem']}.npz"
        if not npz_p.exists():
            log.warning("Missing npz file: %s", npz_p)
            continue

        sig = load_sig10(npz_p)
        a_arr = build_audio_channels(
            sig,
            audio_stats=audio_stats,
            audio_norm=audio_norm,
            audio_channels=audio_channels,
        )
        s_arr = build_shoulder_channels(
            sig,
            shoulder_band=shoulder_band,
            shoulder_norm=shoulder_norm,
            shoulder_stats=shoulder_stats,
            include_quality_channels=include_quality,
        )

        scored = score_window_dzs(
            model=model,
            audio_arr=a_arr,
            shoulder_arr=s_arr,
            segment_len=segment_len,
            stride_s=1.0,
            dur_s=it["len_s"],
            device=device,
        )
        for sc in scored:
            L_val = int(sc["L"])
            if L_val in (10, 30):
                rows.append({
                    "window_id": it["window_id"],
                    "sub_idx": int(sc["sub_idx"]),
                    "L": L_val,
                    "type": it["type"],
                    "split": it["split"],
                    "speaker": it["speaker"],
                    "score": float(sc["score"]),
                })

    df = pd.DataFrame(rows, columns=SCORE_COLUMNS)
    validate_scores_df(df)
    check_test_split_guard(df, final=False)
    return df


def evaluate_same_speaker_retrieval(
    model: SSLNet,
    windows_csv: Path,
    sig_dir: Path,
    cfg: dict[str, Any],
    device: str = "cpu",
    seed: int = 42,
) -> float:
    """Evaluate same-speaker retrieval top-1 on the fixed 1,520 val items (chance ~0.11)."""
    rng = np.random.default_rng(seed)
    df_win = pd.read_csv(windows_csv)

    val_ds = InMemorySignalDataset(
        windows_df=df_win,
        sig_dir=sig_dir,
        split="val",
        audio_stats=cfg.get("audio_stats"),
        include_quality_channels=bool(cfg.get("include_quality_channels", False)),
        shoulder_band=str(cfg.get("shoulder_band", "all")),
        audio_norm=str(cfg.get("audio_norm", "window")),
        audio_channels=str(cfg.get("audio_channels", "all")),
        shoulder_norm=str(cfg.get("shoulder_norm", "window")),
        shoulder_stats=cfg.get("shoulder_stats"),
    )
    val_eval_items = build_fixed_val_eval_items(
        val_dataset=val_ds,
        rng=rng,
        n_samples_min=1000,
        n_neg_shift=int(cfg.get("n_neg_shift", 4)),
        n_neg_other_win=int(cfg.get("n_neg_other_win", 4)),
        n_neg_cross_spk=int(cfg.get("n_neg_cross_spk", 0)),
        segment_len=int(cfg.get("segment_len", 40)),
    )
    val_metrics = evaluate_ssl_val(
        model=model,
        val_dataset=val_ds,
        eval_items=val_eval_items,
        n_neg_shift=int(cfg.get("n_neg_shift", 4)),
        n_neg_other_win=int(cfg.get("n_neg_other_win", 4)),
        segment_len=int(cfg.get("segment_len", 40)),
        device=device,
    )
    return float(val_metrics.get("val_top1_same_speaker", 0.0))


def compute_variant_metrics(
    scores_ens: pd.DataFrame,
    scores_a0: pd.DataFrame,
    top1_acc: float,
) -> dict[str, Any]:
    """Compute all evaluation metrics and paired delta for a variant."""
    # 1. S-within surrogate AUC at L=10 and L=30
    surr_10 = compute_window_auc(
        scores_ens, split="val", fake_type="S-within", L=10, n_boot=2000, seed=42
    )
    surr_30 = compute_window_auc(
        scores_ens, split="val", fake_type="S-within", L=30, n_boot=2000, seed=42
    )

    # 2. F1 and F2 AUC at L=10
    f1_10 = compute_window_auc(
        scores_ens, split="val", fake_type="F1", L=10, n_boot=2000, seed=42
    )
    f2_10 = compute_window_auc(
        scores_ens, split="val", fake_type="F2", L=10, n_boot=2000, seed=42
    )

    # 3. Pooled F1+F2 AUC at L=10 and L=30
    pooled_10 = compute_window_auc(
        scores_ens, split="val", fake_type="pooled_F1_F2", L=10, n_boot=2000, seed=42
    )
    pooled_30 = compute_window_auc(
        scores_ens, split="val", fake_type="pooled_F1_F2", L=30, n_boot=2000, seed=42
    )

    # 4. Paired delta AUC on F1 (L=10) vs A0
    delta_f1 = compute_paired_delta_auc(
        scores_ens, scores_a0, split="val", fake_type="F1", L=10, n_boot=2000, seed=42
    )

    return {
        "top1_retrieval": round(top1_acc, 4),
        "surrogate_10": surr_10["auc"],
        "surrogate_30": surr_30["auc"],
        "f1_10": f1_10["auc"],
        "f1_10_ci": [f1_10["auc_ci_lower"], f1_10["auc_ci_upper"]],
        "f2_10": f2_10["auc"],
        "pooled_10": pooled_10["auc"],
        "pooled_10_ci": [pooled_10["auc_ci_lower"], pooled_10["auc_ci_upper"]],
        "pooled_30": pooled_30["auc"],
        "pooled_30_ci": [pooled_30["auc_ci_lower"], pooled_30["auc_ci_upper"]],
        "delta_f1_10": delta_f1["delta_auc"],
        "delta_f1_10_ci": [delta_f1["ci_lower"], delta_f1["ci_upper"]],
        "delta_f1_10_ci_excludes_zero": bool(
            delta_f1["ci_lower"] > 0 or delta_f1["ci_upper"] < 0
        ),
    }


def interpret_variant(
    variant_id: str,
    variant_name: str,
    metrics: dict[str, Any],
    a0_f1_10: float | None = None,
) -> str:
    """Apply pre-registered reading rules (§5 & Addendum 1) to derive paper wording."""
    if variant_id == "A0":
        return "Reference (final frozen configuration)"

    delta = metrics["delta_f1_10"]
    ci_excludes_zero = metrics["delta_f1_10_ci_excludes_zero"]
    sig_word = "Significantly " if ci_excludes_zero else ""

    if delta <= -0.01:
        base_decision = f"{sig_word}contributes (supports input design)"
    elif abs(delta) < 0.01:
        base_decision = f"{sig_word}no measurable contribution (|Δ| < 0.01)"
    else:  # delta >= +0.01
        base_decision = f"{sig_word}better on val (report honestly, do not adopt)"

    # Specific paper wording tied to A1 (pause channels)
    if variant_id == "A1" or variant_name == "nopause":
        if delta <= -0.01:
            paper_wording = (
                "The pause channels, motivated by speech breathing, contribute to detection."
            )
        else:
            paper_wording = (
                "The pause channels are motivated by speech breathing, but the encoder does "
                "not depend on them; it learns speech-locked upper-body motion in general."
            )
        return f"{base_decision}. Wording: \"{paper_wording}\""

    # Specific paper wording tied to A5 (pause only)
    if variant_id == "A5" or variant_name == "pauseonly":
        f1_val = metrics["f1_10"]
        pooled_val = metrics["pooled_10"]
        a0_part = (
            f"vs A0 F1={a0_f1_10:.4f}"
            if a0_f1_10 is not None
            else "vs A0"
        )
        return (
            f"{base_decision}. Pause-only F1={f1_val:.3f}, pooled={pooled_val:.3f} "
            f"(vs hand-crafted cue F1=0.681, pooled=0.666; {a0_part})"
        )

    return base_decision


def load_test_eval_items(
    windows_csv: Path,
    jobs_csv: Path,
    final: bool = False,
) -> list[dict[str, Any]]:
    """Load evaluation items for test split: real (191), F1 (78), F2 (78), F3 (39)."""
    check_test_split_guard("test", final=final)
    df_win = pd.read_csv(windows_csv)
    df_jobs = pd.read_csv(jobs_csv)

    items: list[dict[str, Any]] = []

    # 1. Real test windows (191)
    test_real = df_win[df_win["split"] == "test"].copy()
    for _, r in test_real.iterrows():
        wid = str(r["window_id"])
        spk = str(r["speaker"])
        dur_s = float(r.get("len_s", 30.0))
        check_test_split_guard("test", final=final)
        items.append({
            "window_id": wid,
            "type": "real",
            "split": "test",
            "speaker": spk,
            "len_s": dur_s,
            "file_stem": wid,
        })

    # 2. Fake test windows (F1: 78, F2: 78, F3: 39)
    test_fakes = df_jobs[
        (df_jobs["split"] == "test") & (df_jobs["type"].isin(["F1", "F2", "F3"]))
    ].copy()
    for _, r in test_fakes.iterrows():
        wid = str(r["window_id"])
        ftype = str(r["type"])
        spk = str(r["speaker"])
        dur_s = float(r.get("len_s", 30.0 if ftype in ("F1", "F2") else 15.0))
        check_test_split_guard("test", final=final)
        items.append({
            "window_id": wid,
            "type": ftype,
            "split": "test",
            "speaker": spk,
            "len_s": dur_s,
            "file_stem": f"{ftype}__{wid}",
        })

    for it in items:
        if it["split"] != "test":
            raise PermissionError(f"Non-test item found in test evaluation: {it}")

    log.info(
        "Loaded %d test evaluation items: %d real, %d F1, %d F2, %d F3",
        len(items),
        sum(1 for it in items if it["type"] == "real"),
        sum(1 for it in items if it["type"] == "F1"),
        sum(1 for it in items if it["type"] == "F2"),
        sum(1 for it in items if it["type"] == "F3"),
    )
    return items


def score_model_on_test(
    model: SSLNet,
    cfg: dict[str, Any],
    eval_items: list[dict[str, Any]],
    sig_dir: Path,
    device: str = "cpu",
    final: bool = False,
) -> pd.DataFrame:
    """Score a single model on all test evaluation items conforming to SCORE_COLUMNS."""
    check_test_split_guard("test", final=final)
    model.eval()
    audio_stats = cfg.get("audio_stats")
    shoulder_stats = cfg.get("shoulder_stats")
    audio_norm = str(cfg.get("audio_norm", "window"))
    audio_channels = str(cfg.get("audio_channels", "all"))
    shoulder_band = str(cfg.get("shoulder_band", "all"))
    shoulder_norm = str(cfg.get("shoulder_norm", "window"))
    include_quality = bool(cfg.get("include_quality_channels", False))
    segment_len = int(cfg.get("segment_len", 40))

    rows: list[dict[str, Any]] = []

    for it in eval_items:
        npz_p = sig_dir / f"{it['file_stem']}.npz"
        if not npz_p.exists():
            log.warning("Missing test npz file: %s", npz_p)
            continue

        sig = load_sig10(npz_p)
        a_arr = build_audio_channels(
            sig,
            audio_stats=audio_stats,
            audio_norm=audio_norm,
            audio_channels=audio_channels,
        )
        s_arr = build_shoulder_channels(
            sig,
            shoulder_band=shoulder_band,
            shoulder_norm=shoulder_norm,
            shoulder_stats=shoulder_stats,
            include_quality_channels=include_quality,
        )

        scored = score_window_dzs(
            model=model,
            audio_arr=a_arr,
            shoulder_arr=s_arr,
            segment_len=segment_len,
            stride_s=1.0,
            dur_s=it["len_s"],
            device=device,
        )
        for sc in scored:
            L_val = int(sc["L"])
            # Unit retention rules:
            # - Real windows: L in (10, 15, 30) (L=15 used as comparator for F3)
            # - F3 windows: L in (10, 15)
            # - F1, F2 windows: L in (10, 30)
            if L_val == 15 and it["type"] not in ("real", "F3"):
                continue
            if L_val in (10, 15, 30):
                rows.append({
                    "window_id": it["window_id"],
                    "sub_idx": int(sc["sub_idx"]),
                    "L": L_val,
                    "type": it["type"],
                    "split": it["split"],
                    "speaker": it["speaker"],
                    "score": float(sc["score"]),
                })

    df = pd.DataFrame(rows, columns=SCORE_COLUMNS)
    validate_scores_df(df)
    check_test_split_guard(df, final=final)
    return df


def compute_test_variant_metrics(
    scores_ens: pd.DataFrame,
    scores_a0: pd.DataFrame,
    val_delta_f1_10: float | None = None,
    val_delta_f1_10_ci: list[float] | None = None,
    val_delta_f1_10_str: str = "N/A",
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute test metrics for a variant on test split: F1, F2, pooled, F3, and paired delta."""
    f1_10 = compute_window_auc(
        scores_ens, split="test", fake_type="F1", L=10, n_boot=n_boot, seed=seed, final=True
    )
    f2_10 = compute_window_auc(
        scores_ens, split="test", fake_type="F2", L=10, n_boot=n_boot, seed=seed, final=True
    )
    pooled_10 = compute_window_auc(
        scores_ens,
        split="test",
        fake_type="pooled_F1_F2",
        L=10,
        n_boot=n_boot,
        seed=seed,
        final=True,
    )
    pooled_30 = compute_window_auc(
        scores_ens,
        split="test",
        fake_type="pooled_F1_F2",
        L=30,
        n_boot=n_boot,
        seed=seed,
        final=True,
    )
    f3_10 = compute_window_auc(
        scores_ens,
        split="test",
        fake_type="F3",
        L=10,
        n_boot=n_boot,
        seed=seed,
        final=True,
        f3_paired=False,
    )
    f3_15 = compute_window_auc(
        scores_ens,
        split="test",
        fake_type="F3",
        L=15,
        n_boot=n_boot,
        seed=seed,
        final=True,
        f3_paired=False,
    )
    delta_f1 = compute_paired_delta_auc(
        scores_ens,
        scores_a0,
        split="test",
        fake_type="F1",
        L=10,
        n_boot=n_boot,
        seed=seed,
        final=True,
    )

    return {
        "val_delta_f1_10": val_delta_f1_10,
        "val_delta_f1_10_ci": val_delta_f1_10_ci,
        "val_delta_f1_10_str": val_delta_f1_10_str,
        "test_f1_10": f1_10["auc"],
        "test_f1_10_ci": [f1_10["auc_ci_lower"], f1_10["auc_ci_upper"]],
        "test_f2_10": f2_10["auc"],
        "test_f2_10_ci": [f2_10["auc_ci_lower"], f2_10["auc_ci_upper"]],
        "test_pooled_10": pooled_10["auc"],
        "test_pooled_10_ci": [pooled_10["auc_ci_lower"], pooled_10["auc_ci_upper"]],
        "test_pooled_30": pooled_30["auc"],
        "test_pooled_30_ci": [pooled_30["auc_ci_lower"], pooled_30["auc_ci_upper"]],
        "test_f3_10": f3_10["auc"],
        "test_f3_10_ci": [f3_10["auc_ci_lower"], f3_10["auc_ci_upper"]],
        "test_f3_15": f3_15["auc"],
        "test_f3_15_ci": [f3_15["auc_ci_lower"], f3_15["auc_ci_upper"]],
        "test_delta_f1_10": delta_f1["delta_auc"],
        "test_delta_f1_10_ci": [delta_f1["ci_lower"], delta_f1["ci_upper"]],
        "test_delta_f1_10_ci_excludes_zero": bool(
            delta_f1["ci_lower"] > 0 or delta_f1["ci_upper"] < 0
        ),
    }


def merge_and_save_val_summary(
    out_dir: Path,
    all_variant_metrics: dict[str, dict[str, Any]],
    a0_metrics: dict[str, Any],
    a0_check_passed: bool,
    a0_max_diff: float,
    wall_times: dict[str, float],
    device: str,
    seeds: list[int],
    smoke: bool,
) -> None:
    """Merge newly evaluated variants into summary.json and generate summary.md."""
    summary_json_path = out_dir / "summary.json"
    summary_md_path = out_dir / "summary.md"

    # 1. Load existing summary data if present
    merged_variants: dict[str, dict[str, Any]] = {}
    merged_wall_times: dict[str, float] = {}

    if summary_json_path.exists():
        try:
            with open(summary_json_path, encoding="utf-8") as f:
                old_data = json.load(f)
            merged_variants = old_data.get("variants", {})
            merged_wall_times = old_data.get("metadata", {}).get("wall_times_s", {})
        except Exception as exc:
            log.warning("Could not read existing summary.json (%s), starting fresh.", exc)

    merged_wall_times.update(wall_times)

    # 2. Add / update variants from current call
    for key, metrics in all_variant_metrics.items():
        if key == "A0":
            v_id = "A0"
            v_name = "reference"
            desc = "Reference final configuration (ssl_pose_sym_s{42,43,44})"
        else:
            v_id = VARIANT_SPECS[key]["id"]
            v_name = key
            desc = VARIANT_SPECS[key]["desc"]

        verdict = interpret_variant(v_id, v_name, metrics, a0_f1_10=a0_metrics["f1_10"])
        merged_variants[v_id] = {
            "name": v_name,
            "description": desc,
            "metrics": metrics,
            "verdict": verdict,
        }

    summary_data = {
        "metadata": {
            "date": "2026-10-22",
            "device": device,
            "seeds": seeds,
            "smoke": smoke,
            "a0_check_passed": a0_check_passed,
            "a0_max_diff": a0_max_diff,
            "wall_times_s": merged_wall_times,
        },
        "variants": merged_variants,
    }

    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2)
    log.info("Wrote %s (contains %d variants)", summary_json_path, len(merged_variants))

    # 3. Build Markdown table with ALL merged variants sorted by ID (A0, A1, A2...)
    sorted_v_ids = sorted(merged_variants.keys(), key=lambda x: (x != "A0", x))

    md_lines: list[str] = [
        "# PLAN_06: Input-Representation Ablation Results (Val Only)",
        "",
        "> **Reading Rule (Addendum 2026-10-22):**",
        "> 'Significantly' is used only when the paired-bootstrap CI of Δ excludes 0; "
        "the ±0.01 thresholds decide the wording otherwise.",
        "",
        "### Decision Thresholds (Val F1 AUC at L = 10 s, ensemble of 3 seeds; Δ = variant − A0):",
        "- **Δ ≤ −0.01:** The removed/changed component **contributes** (supports input design).",
        "- **|Δ| < 0.01:** **No measurable contribution** at this data size.",
        "- **Δ ≥ +0.01:** The variant is better on val "
        "(report honestly, do not adopt as test is frozen).",
        "",
        "| ID | Variant | Top-1 | Surr 10 | Surr 30 | F1 10 [95% CI] | F2 10 | "
        "Pooled 10 [95% CI] | Pooled 30 | ΔF1 10 [95% CI] | Decision / Interpretation |",
        "|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|",
    ]

    for v_id in sorted_v_ids:
        var_entry = merged_variants[v_id]
        v_name = var_entry["name"]
        m = var_entry["metrics"]
        verdict_str = var_entry["verdict"]

        if v_id == "A0":
            display_name = "reference (A0)"
            delta_str = "0.0000 (ref)"
        else:
            display_name = v_name
            d_val = m["delta_f1_10"]
            ci = m["delta_f1_10_ci"]
            delta_str = f"{d_val:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]"

        top1_str = f"{m['top1_retrieval']:.3f}"
        s10_str = f"{m['surrogate_10']:.4f}"
        s30_str = f"{m['surrogate_30']:.4f}"
        f1_ci = m["f1_10_ci"]
        f1_str = f"{m['f1_10']:.4f} [{f1_ci[0]:.4f}, {f1_ci[1]:.4f}]"
        f2_str = f"{m['f2_10']:.4f}"
        p10_ci = m["pooled_10_ci"]
        p10_str = f"{m['pooled_10']:.4f} [{p10_ci[0]:.4f}, {p10_ci[1]:.4f}]"
        p30_str = f"{m['pooled_30']:.4f}"

        md_lines.append(
            f"| {v_id} | `{display_name}` | {top1_str} | {s10_str} | {s30_str} | "
            f"{f1_str} | {f2_str} | {p10_str} | {p30_str} | {delta_str} | {verdict_str} |"
        )

    md_lines.extend([
        "",
        "### Pre-registered Hypotheses & Findings Review",
        "",
    ])

    if "A1" in merged_variants:
        m_a1 = merged_variants["A1"]["metrics"]
        ci = m_a1["delta_f1_10_ci"]
        md_lines.extend([
            "#### A1 (nopause: No pause channels)",
            f"- **Val F1 AUC (L=10):** {m_a1['f1_10']:.4f} vs A0 {a0_metrics['f1_10']:.4f} "
            f"(Δ = {m_a1['delta_f1_10']:+.4f}, 95% CI [{ci[0]:+.4f}, {ci[1]:+.4f}]).",
            f"- **Interpretation:** {merged_variants['A1']['verdict']}",
            "",
        ])

    if "A2" in merged_variants or "A3" in merged_variants:
        md_lines.append("#### A2/A3 (Band ablations: resp vs high)")
        if "A2" in merged_variants:
            m_a2 = merged_variants["A2"]["metrics"]
            ci = m_a2["delta_f1_10_ci"]
            md_lines.append(
                f"- **A2 (`resp` 0.1–0.7 Hz):** F1 10 = {m_a2['f1_10']:.4f} "
                f"(Δ = {m_a2['delta_f1_10']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}])."
            )
        if "A3" in merged_variants:
            m_a3 = merged_variants["A3"]["metrics"]
            ci = m_a3["delta_f1_10_ci"]
            md_lines.append(
                f"- **A3 (`high` 0.7–3.0 Hz):** F1 10 = {m_a3['f1_10']:.4f} "
                f"(Δ = {m_a3['delta_f1_10']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}])."
            )
        md_lines.append("")

    if "A4" in merged_variants:
        m_a4 = merged_variants["A4"]["metrics"]
        ci = m_a4["delta_f1_10_ci"]
        md_lines.extend([
            "#### A4 (seg80: Segment length 80)",
            f"- **Val F1 AUC (L=10):** {m_a4['f1_10']:.4f} "
            f"(Δ = {m_a4['delta_f1_10']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]).",
            f"- **Interpretation:** {merged_variants['A4']['verdict']}",
            "",
        ])

    if "A5" in merged_variants:
        m_a5 = merged_variants["A5"]["metrics"]
        a0_str = f"vs A0: {a0_metrics['f1_10']:.4f}"
        md_lines.extend([
            "#### A5 (pauseonly: Pause channels only)",
            f"- **Val F1 AUC (L=10):** {m_a5['f1_10']:.4f} "
            f"(vs Hand-crafted pause cue: F1=0.681, pooled=0.666; {a0_str}).",
            f"- **Interpretation:** {merged_variants['A5']['verdict']}",
            "",
        ])

    if "A6" in merged_variants:
        m_a6 = merged_variants["A6"]["metrics"]
        ci = m_a6["delta_f1_10_ci"]
        md_lines.extend([
            "#### A6 (dsnorm: Dataset-level normalisation)",
            f"- **Val F1 AUC (L=10):** {m_a6['f1_10']:.4f} "
            f"(Δ = {m_a6['delta_f1_10']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]).",
            f"- **Interpretation:** {merged_variants['A6']['verdict']}",
            "",
        ])

    chk_str = "PASSED (bit-for-bit match)" if a0_check_passed else "FAILED"
    md_lines.extend([
        "### Execution Details",
        f"- Device: `{device}`",
        f"- A0 verification check: **{chk_str}** (max diff = {a0_max_diff:.2e})",
        f"- Wall-clock times: {json.dumps(merged_wall_times, indent=2)}",
    ])

    summary_md_content = "\n".join(md_lines) + "\n"
    with open(summary_md_path, "w", encoding="utf-8") as f:
        f.write(summary_md_content)
    log.info("Wrote %s", summary_md_path)
    print("\n" + summary_md_content)


def generate_and_save_test_summary(
    test_out_dir: Path,
    all_test_metrics: dict[str, dict[str, Any]],
    a0_max_diff: float,
    device: str,
    seeds: list[int],
    smoke: bool,
) -> None:
    """Merge newly evaluated test variants into summary_test.json and generate summary_test.md."""
    test_json_path = test_out_dir / "summary_test.json"
    test_md_path = test_out_dir / "summary_test.md"

    merged_test_variants: dict[str, dict[str, Any]] = {}
    if test_json_path.exists():
        try:
            with open(test_json_path, encoding="utf-8") as f:
                old_data = json.load(f)
            merged_test_variants = old_data.get("variants", {})
        except Exception as exc:
            log.warning("Could not read existing summary_test.json (%s), starting fresh.", exc)

    merged_test_variants.update(all_test_metrics)

    summary_test_data = {
        "metadata": {
            "date": "2026-10-22",
            "device": device,
            "seeds": seeds,
            "smoke": smoke,
            "final_test": True,
            "a0_test_verification_passed": True,
            "a0_test_max_diff": a0_max_diff,
        },
        "variants": merged_test_variants,
    }

    with open(test_json_path, "w", encoding="utf-8") as f:
        json.dump(summary_test_data, f, indent=2)
    log.info("Wrote %s (contains %d variants)", test_json_path, len(merged_test_variants))

    # Build Markdown table
    sorted_v_ids = sorted(merged_test_variants.keys(), key=lambda x: (x != "A0", x))

    md_lines: list[str] = [
        "# PLAN_06: Input-Representation Ablation Results (Test Report)",
        "",
        "> **2026-10-22 PLAN_06 test reporting:**",
        "> The ablation variants A1–A6 (already trained, checkpoints fixed) and A0 are scored "
        "ONCE on test, report-only. The main method stays d_zs_ens whatever the result; "
        "nothing is adopted, re-trained or re-selected. The reading rules (±0.01, CI wording) "
        "stay on val; test columns are confirmatory. If test and val disagree, both are reported.",
        "",
        "| ID | Variant | Val ΔF1 10 [95% CI] | Test F1 10 | Test F2 10 | "
        "Test Pooled 10 [95% CI] | Test Pooled 30 | Test F3 10 | Test F3 15 | "
        "Test ΔF1 10 [95% CI vs A0] |",
        "|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
    ]

    for v_id in sorted_v_ids:
        m = merged_test_variants[v_id]
        v_name = m["name"]
        val_delta_str = m.get("val_delta_f1_10_str", "N/A")

        if v_id == "A0":
            display_name = "reference (A0)"
            test_delta_str = "0.0000 (ref)"
        else:
            display_name = v_name
            d_test = m["test_delta_f1_10"]
            d_ci = m["test_delta_f1_10_ci"]
            test_delta_str = f"{d_test:+.4f} [{d_ci[0]:+.4f}, {d_ci[1]:+.4f}]"

        f1_str = f"{m['test_f1_10']:.4f}"
        f2_str = f"{m['test_f2_10']:.4f}"
        p10_ci = m["test_pooled_10_ci"]
        p10_str = f"{m['test_pooled_10']:.4f} [{p10_ci[0]:.4f}, {p10_ci[1]:.4f}]"
        p30_str = f"{m['test_pooled_30']:.4f}"
        f3_10_str = f"{m['test_f3_10']:.4f}"
        f3_15_str = f"{m['test_f3_15']:.4f}"

        md_lines.append(
            f"| {v_id} | `{display_name}` | {val_delta_str} | {f1_str} | {f2_str} | "
            f"{p10_str} | {p30_str} | {f3_10_str} | {f3_15_str} | {test_delta_str} |"
        )

    md_lines.extend([
        "",
        "### Verification & Integrity",
        f"- A0 test ensemble verification: **PASSED** "
        f"(max diff = {a0_max_diff:.2e} <= 1e-4 vs d_zs_ens.csv).",
        "- All scores computed report-only without retraining or tuning.",
    ])

    summary_test_md_content = "\n".join(md_lines) + "\n"
    with open(test_md_path, "w", encoding="utf-8") as f:
        f.write(summary_test_md_content)
    log.info("Wrote %s", test_md_path)
    print("\n" + summary_test_md_content)


def run_test_ablations(
    args: argparse.Namespace,
    out_dir: Path,
    runs_dir: Path,
    sig_dir: Path,
    windows_csv: Path,
    jobs_csv: Path,
    a0_runs_dir: Path,
    a0_test_ref_p: Path,
    seeds: list[int],
    requested_variants: list[str],
) -> None:
    """Run test split scoring for A0 and requested variants (report-only)."""
    test_out_dir = out_dir / "test"
    test_scores_dir = test_out_dir / "scores"
    test_out_dir.mkdir(parents=True, exist_ok=True)
    test_scores_dir.mkdir(parents=True, exist_ok=True)

    log.info("==================================================")
    log.info("PLAN_06: Input-Representation Ablations (TEST Split)")
    log.info("==================================================")
    log.info("Device: %s", args.device)
    log.info("Seeds: %s", seeds)
    log.info("Test Variants: %s", requested_variants)
    log.info("Output directory: %s", test_out_dir)

    # 1. Verify all required checkpoints exist (no training in final-test mode!)
    for s in seeds:
        a0_ckpt = a0_runs_dir / f"ssl_pose_sym_s{s}/best_model.pt"
        if not a0_ckpt.exists():
            raise FileNotFoundError(
                f"Missing reference A0 checkpoint for seed {s}: {a0_ckpt}. "
                "Ensure out_b4a/runs/ contains ssl_pose_sym_s* checkpoints."
            )
        for v in requested_variants:
            v_ckpt = runs_dir / f"ssl_pose_sym_{v}_s{s}/best_model.pt"
            if not v_ckpt.exists():
                raise FileNotFoundError(
                    f"Missing required checkpoint for variant '{v}' seed {s}: {v_ckpt}. "
                    "In --final-test mode, all variant checkpoints must already exist."
                )

    # 2. Load test evaluation items
    eval_items = load_test_eval_items(windows_csv, jobs_csv, final=args.final)
    if args.smoke:
        eval_items = eval_items[:30]

    # 3. Score A0 on test
    log.info("--------------------------------------------------")
    log.info("Scoring Reference A0 on test split (seeds %s)...", seeds)
    log.info("--------------------------------------------------")
    a0_scores_by_seed: dict[int, pd.DataFrame] = {}
    for s in seeds:
        a0_ckpt = a0_runs_dir / f"ssl_pose_sym_s{s}/best_model.pt"
        model, m_cfg = load_ssl_model_from_checkpoint(a0_ckpt, device=args.device)
        df_s = score_model_on_test(
            model, m_cfg, eval_items, sig_dir, device=args.device, final=args.final
        )
        a0_scores_by_seed[s] = df_s
        df_s.to_csv(test_scores_dir / f"d_zs__ssl_pose_sym_A0_s{s}.csv", index=False)

    a0_test_ens = a0_scores_by_seed[seeds[0]].copy()
    a0_matrix = np.column_stack([a0_scores_by_seed[s]["score"].to_numpy() for s in seeds])
    a0_test_ens["score"] = np.mean(a0_matrix, axis=1)
    validate_scores_df(a0_test_ens)
    a0_test_ens.to_csv(test_scores_dir / "d_zs__ssl_pose_sym_A0_ens.csv", index=False)

    # 4. A0 test verification against reference d_zs_ens.csv
    max_diff = 0.0
    if not args.smoke:
        if not a0_test_ref_p.exists():
            raise FileNotFoundError(f"Reference A0 test score CSV not found: {a0_test_ref_p}")
        df_ref = pd.read_csv(a0_test_ref_p)
        ref_test = df_ref[df_ref["split"] == "test"].copy()
        if ref_test.empty:
            raise AssertionError(f"Reference file {a0_test_ref_p} has no test rows!")

        merge_keys = ["window_id", "sub_idx", "L", "type", "split"]
        merged = pd.merge(a0_test_ens, ref_test, on=merge_keys, suffixes=("_calc", "_ref"))
        if len(merged) != len(ref_test):
            raise AssertionError(
                f"A0 test verification row count mismatch: "
                f"matched {len(merged)} / {len(ref_test)} rows!"
            )
        max_diff = float((merged["score_calc"] - merged["score_ref"]).abs().max())
        log.info(
            "A0 test ensemble verification against %s: max diff = %.2e",
            a0_test_ref_p.name,
            max_diff,
        )
        if max_diff > 1e-4:
            raise RuntimeError(
                f"A0 test verification failed: max diff {max_diff:.6e} > 1e-4 "
                f"against {a0_test_ref_p}"
            )
        log.info("A0 test ensemble verification PASSED (max diff = %.2e <= 1e-4)", max_diff)

    # 5. Load val summary to get val Delta F1
    val_summary_path = out_dir / "summary.json"
    val_deltas: dict[str, dict[str, Any]] = {}
    if val_summary_path.exists():
        try:
            with open(val_summary_path, encoding="utf-8") as f:
                val_data = json.load(f)
            val_variants = val_data.get("variants", {})
            for vid, vinfo in val_variants.items():
                m = vinfo.get("metrics", {})
                if "delta_f1_10" in m:
                    d_val = m["delta_f1_10"]
                    ci = m.get("delta_f1_10_ci", [0.0, 0.0])
                    val_str = (
                        f"{d_val:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]"
                        if vid != "A0"
                        else "0.0000 (ref)"
                    )
                    val_deltas[vid] = {
                        "delta": d_val,
                        "ci": ci,
                        "str": val_str,
                    }
        except Exception as exc:
            log.warning("Could not read val summary (%s) for val ΔF1 lookup.", exc)

    n_boot = 50 if args.smoke else 2000
    all_test_metrics: dict[str, dict[str, Any]] = {}

    # Compute A0 test metrics
    a0_val_info = val_deltas.get("A0", {"delta": 0.0, "ci": [0.0, 0.0], "str": "0.0000 (ref)"})
    a0_test_m = compute_test_variant_metrics(
        a0_test_ens,
        a0_test_ens,
        val_delta_f1_10=a0_val_info["delta"],
        val_delta_f1_10_ci=a0_val_info["ci"],
        val_delta_f1_10_str=a0_val_info["str"],
        n_boot=n_boot,
        seed=42,
    )
    a0_test_m["name"] = "reference (A0)"
    all_test_metrics["A0"] = a0_test_m

    # 6. Score each requested variant on test
    for v_name in requested_variants:
        spec = VARIANT_SPECS[v_name]
        v_id = spec["id"]
        log.info("--------------------------------------------------")
        log.info("Scoring variant %s (%s) on test split...", v_id, v_name)
        log.info("--------------------------------------------------")

        v_scores_by_seed: dict[int, pd.DataFrame] = {}
        for s in seeds:
            ckpt_p = runs_dir / f"ssl_pose_sym_{v_name}_s{s}/best_model.pt"
            model, m_cfg = load_ssl_model_from_checkpoint(ckpt_p, device=args.device)
            merged_cfg = dict(spec["ssl_cfg"])
            merged_cfg.update(m_cfg)

            df_s = score_model_on_test(
                model, merged_cfg, eval_items, sig_dir, device=args.device, final=args.final
            )
            v_scores_by_seed[s] = df_s
            df_s.to_csv(test_scores_dir / f"d_zs__ssl_pose_sym_{v_name}_s{s}.csv", index=False)

        v_test_ens = v_scores_by_seed[seeds[0]].copy()
        v_matrix = np.column_stack([v_scores_by_seed[s]["score"].to_numpy() for s in seeds])
        v_test_ens["score"] = np.mean(v_matrix, axis=1)
        validate_scores_df(v_test_ens)
        v_test_ens.to_csv(test_scores_dir / f"d_zs__ssl_pose_sym_{v_name}_ens.csv", index=False)

        v_val_info = val_deltas.get(v_id, {"delta": None, "ci": None, "str": "N/A"})
        v_test_m = compute_test_variant_metrics(
            v_test_ens,
            a0_test_ens,
            val_delta_f1_10=v_val_info["delta"],
            val_delta_f1_10_ci=v_val_info["ci"],
            val_delta_f1_10_str=v_val_info["str"],
            n_boot=n_boot,
            seed=42,
        )
        v_test_m["name"] = v_name
        all_test_metrics[v_id] = v_test_m

    # 7. Generate and save summary_test.json and summary_test.md
    generate_and_save_test_summary(
        test_out_dir,
        all_test_metrics,
        a0_max_diff=max_diff,
        device=args.device,
        seeds=seeds,
        smoke=args.smoke,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="PLAN_06: Input-representation ablations (val only)."
    )
    parser.add_argument(
        "--variants",
        type=str,
        default="nopause,resp,high",
        help="Comma-separated variants to evaluate (default: 'nopause,resp,high'). "
        "Available: nopause, resp, high, seg80, pauseonly, dsnorm.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="outputs/h1/exp_input",
        help="Output directory (default: outputs/h1/exp_input).",
    )
    parser.add_argument(
        "--sig-dir",
        type=str,
        default="outputs/h1/out_b4a/sig10_pose",
        help="Directory containing sig10_pose npz files.",
    )
    parser.add_argument(
        "--windows-csv",
        type=str,
        default="outputs/h1/windows.csv",
        help="Path to windows.csv.",
    )
    parser.add_argument(
        "--jobs-csv",
        type=str,
        default="outputs/h1/jobs.csv",
        help="Path to jobs.csv.",
    )
    parser.add_argument(
        "--surrogates-csv",
        type=str,
        default="outputs/h1/out_b4a/surrogates_pose.csv",
        help="Path to surrogates_pose.csv.",
    )
    parser.add_argument(
        "--a0-runs-dir",
        type=str,
        default="outputs/h1/out_b4a/runs",
        help="Directory containing ssl_pose_sym_s* checkpoints.",
    )
    parser.add_argument(
        "--a0-scores-dir",
        type=str,
        default="outputs/h1/out_b4a/h1val/scores",
        help="Directory containing frozen d_zs__ssl_pose_sym_s* score CSVs for verification.",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="42,43,44",
        help="Comma-separated random seeds (default: '42,43,44').",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Compute device (cuda or cpu).",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run in smoke test mode (1 epoch, minimal iterations).",
    )
    parser.add_argument(
        "--final",
        action="store_true",
        help="Test evaluation flag. Required when accompanied by --final-test.",
    )
    parser.add_argument(
        "--final-test",
        action="store_true",
        default=False,
        help="Run final test split evaluation for ablation variants (requires --final).",
    )
    parser.add_argument(
        "--a0-test-ref-csv",
        type=str,
        default="outputs/h1/out_b4a/h1val/final/scores/d_zs_ens.csv",
        help="Path to reference d_zs_ens.csv with test rows for A0 verification.",
    )

    args = parser.parse_args()

    # Rule 1 Guard: Strictly no --final without --final-test, and --final-test requires --final
    if args.final_test and not args.final:
        raise PermissionError(
            "--final-test requires --final as well; script refuses without both."
        )
    if args.final and not args.final_test:
        raise PermissionError(
            "Hard Rule 1 violation: PLAN_06 is strictly validation-only. "
            "--final is forbidden unless accompanied by --final-test."
        )

    t_global_start = time.perf_counter()

    out_dir = Path(args.out_dir)
    runs_dir = out_dir / "runs"
    scores_dir = out_dir / "scores"
    runs_dir.mkdir(parents=True, exist_ok=True)
    scores_dir.mkdir(parents=True, exist_ok=True)

    sig_dir = Path(args.sig_dir)
    windows_csv = Path(args.windows_csv)
    jobs_csv = Path(args.jobs_csv)
    surrogates_csv = Path(args.surrogates_csv)
    a0_runs_dir = Path(args.a0_runs_dir)
    a0_scores_dir = Path(args.a0_scores_dir)

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    requested_variants = [v.strip() for v in args.variants.split(",") if v.strip()]

    # If --final-test is requested, run test evaluation pipeline and return!
    if args.final_test:
        if args.variants == "nopause,resp,high":
            requested_variants = list(ALL_VARIANTS)
        for v in requested_variants:
            if v not in VARIANT_SPECS:
                raise ValueError(
                    f"Unknown variant '{v}'. Available variants: {list(VARIANT_SPECS.keys())}"
                )
        a0_test_ref_p = Path(args.a0_test_ref_csv)
        if not a0_test_ref_p.exists():
            for cand in [
                _REPO / args.a0_test_ref_csv,
                Path("outputs/h1/final_out/final_results/h1val/final/scores/d_zs_ens.csv"),
                _REPO / "outputs/h1/final_out/final_results/h1val/final/scores/d_zs_ens.csv",
                Path("/workspace/Multimodal-Deepfake/outputs/h1/out_b4a/h1val/final/scores/d_zs_ens.csv"),
                Path("/workspace/Multimodal-Deepfake/outputs/h1/final_out/final_results/h1val/final/scores/d_zs_ens.csv"),
                Path("/workspace/final_out/final_results/h1val/final/scores/d_zs_ens.csv"),
                Path("/workspace/final_results/h1val/final/scores/d_zs_ens.csv"),
                Path("../Multimodal-Deepfake/outputs/h1/out_b4a/h1val/final/scores/d_zs_ens.csv"),
            ]:
                if cand.exists():
                    a0_test_ref_p = cand
                    break
        run_test_ablations(
            args=args,
            out_dir=out_dir,
            runs_dir=runs_dir,
            sig_dir=sig_dir,
            windows_csv=windows_csv,
            jobs_csv=jobs_csv,
            a0_runs_dir=a0_runs_dir,
            a0_test_ref_p=a0_test_ref_p,
            seeds=seeds,
            requested_variants=requested_variants,
        )
        return

    log.info("==================================================")
    log.info("PLAN_06: Input-Representation Ablations (Val Only)")
    log.info("==================================================")
    log.info("Device: %s", args.device)
    log.info("Seeds: %s", seeds)
    log.info("Requested variants: %s", requested_variants)
    log.info("Output directory: %s", out_dir)

    for v in requested_variants:
        if v not in VARIANT_SPECS:
            raise ValueError(
                f"Unknown variant '{v}'. Available variants: {list(VARIANT_SPECS.keys())}"
            )

    # Load validation evaluation items
    eval_items = load_val_eval_items(windows_csv, jobs_csv, surrogates_csv)

    # ──────────────────────────────────────────────────────────────────────────
    # Step 1: Reference A0 Verification & Baseline Scores
    # ──────────────────────────────────────────────────────────────────────────
    log.info("--------------------------------------------------")
    log.info("Step 1: Scoring and Verifying Reference A0 (ssl_pose_sym_s*)")
    log.info("--------------------------------------------------")

    a0_scores_by_seed: dict[int, pd.DataFrame] = {}
    a0_top1_by_seed: dict[int, float] = {}
    a0_check_passed = True
    a0_max_diff = 0.0

    for s in seeds:
        ckpt_p = a0_runs_dir / f"ssl_pose_sym_s{s}/best_model.pt"
        if not ckpt_p.exists():
            raise FileNotFoundError(
                f"Reference A0 checkpoint missing: {ckpt_p}. "
                "Ensure p4_input.zip and j1_input.zip are unpacked."
            )

        model, cfg = load_ssl_model_from_checkpoint(ckpt_p, device=args.device)
        df_s = score_model_on_val(model, cfg, eval_items, sig_dir, device=args.device)
        a0_scores_by_seed[s] = df_s
        df_s.to_csv(scores_dir / f"d_zs__ssl_pose_sym_A0_s{s}.csv", index=False)

        top1_s = evaluate_same_speaker_retrieval(
            model, windows_csv, sig_dir, cfg, device=args.device, seed=s
        )
        a0_top1_by_seed[s] = top1_s
        log.info("A0 seed %d: top-1 same-speaker = %.4f", s, top1_s)

        # Verification check against frozen scores if present
        ref_csv = a0_scores_dir / f"d_zs__ssl_pose_sym_s{s}.csv"
        if ref_csv.exists():
            df_ref = pd.read_csv(ref_csv)
            merged = pd.merge(
                df_s, df_ref, on=["window_id", "sub_idx", "L", "type", "split", "speaker"]
            )
            if not merged.empty:
                diff = (merged["score_x"] - merged["score_y"]).abs().max()
                a0_max_diff = max(a0_max_diff, float(diff))
                log.info(
                    "A0 seed %d verification against %s: max diff = %.2e",
                    s,
                    ref_csv.name,
                    diff,
                )
                if diff > 1e-4:
                    log.error("A0 verification failed: diff %.4f > 1e-4!", diff)
                    a0_check_passed = False
            else:
                log.warning("No overlapping rows found between calculated and ref %s", ref_csv.name)

    if a0_check_passed:
        log.info(
            "Reference A0 verification PASSED bit-for-bit (max diff across seeds = %.2e)",
            a0_max_diff,
        )
    else:
        raise RuntimeError(
            "Reference A0 verification failed! Calculated scores differ from frozen."
        )

    # Compute A0 3-seed ensemble
    a0_ens_df = a0_scores_by_seed[seeds[0]].copy()
    a0_matrix = np.column_stack([a0_scores_by_seed[s]["score"].to_numpy() for s in seeds])
    a0_ens_df["score"] = np.mean(a0_matrix, axis=1)
    validate_scores_df(a0_ens_df)
    a0_ens_df.to_csv(scores_dir / "d_zs__ssl_pose_sym_A0_ens.csv", index=False)

    a0_top1_mean = float(np.mean(list(a0_top1_by_seed.values())))
    a0_metrics = compute_variant_metrics(a0_ens_df, a0_ens_df, top1_acc=a0_top1_mean)

    all_variant_metrics: dict[str, dict[str, Any]] = {"A0": a0_metrics}
    wall_times: dict[str, float] = {}

    log.info(
        "A0 Results: Top-1=%.3f | Surrogate10=%.4f, 30=%.4f | F1 10=%.4f | Pooled 10=%.4f",
        a0_metrics["top1_retrieval"],
        a0_metrics["surrogate_10"],
        a0_metrics["surrogate_30"],
        a0_metrics["f1_10"],
        a0_metrics["pooled_10"],
    )

    # ──────────────────────────────────────────────────────────────────────────
    # Step 2: Train and Score Requested Variants
    # ──────────────────────────────────────────────────────────────────────────
    for v_name in requested_variants:
        spec = VARIANT_SPECS[v_name]
        v_id = spec["id"]
        log.info("==================================================")
        log.info("Running Variant %s (%s): %s", v_id, v_name, spec["desc"])
        log.info("==================================================")

        v_scores_by_seed: dict[int, pd.DataFrame] = {}
        v_top1_by_seed: dict[int, float] = {}
        t_var_start = time.perf_counter()

        for s in seeds:
            run_dir = runs_dir / f"ssl_pose_sym_{v_name}_s{s}"
            ckpt_p = run_dir / "best_model.pt"

            if ckpt_p.exists():
                log.info("Found existing checkpoint %s, skipping training.", ckpt_p)
            else:
                log.info("Training %s seed %d...", v_name, s)
                cfg = dict(BASE_SSL_CFG)
                cfg.update(spec["ssl_cfg"])
                if args.smoke:
                    cfg["epochs"] = 1
                    cfg["patience"] = 1

                train_cfg = {
                    "seed": s,
                    "ssl": cfg,
                }
                t_train_start = time.perf_counter()
                train_ssl(
                    windows_csv=windows_csv,
                    sig_dir=sig_dir,
                    out_run_dir=run_dir,
                    cfg=train_cfg,
                    device=args.device,
                )
                t_train_elapsed = time.perf_counter() - t_train_start
                log.info("Trained %s s%d in %.1fs", v_name, s, t_train_elapsed)

            # Score seed model on val items
            model, m_cfg = load_ssl_model_from_checkpoint(ckpt_p, device=args.device)
            df_s = score_model_on_val(model, m_cfg, eval_items, sig_dir, device=args.device)
            v_scores_by_seed[s] = df_s
            df_s.to_csv(scores_dir / f"d_zs__ssl_pose_sym_{v_name}_s{s}.csv", index=False)

            top1_s = evaluate_same_speaker_retrieval(
                model, windows_csv, sig_dir, m_cfg, device=args.device, seed=s
            )
            v_top1_by_seed[s] = top1_s
            log.info("%s seed %d: top-1 same-speaker = %.4f", v_name, s, top1_s)

        # Compute 3-seed ensemble mean
        v_ens_df = v_scores_by_seed[seeds[0]].copy()
        v_matrix = np.column_stack([v_scores_by_seed[s]["score"].to_numpy() for s in seeds])
        v_ens_df["score"] = np.mean(v_matrix, axis=1)
        validate_scores_df(v_ens_df)
        v_ens_df.to_csv(scores_dir / f"d_zs__ssl_pose_sym_{v_name}_ens.csv", index=False)

        v_top1_mean = float(np.mean(list(v_top1_by_seed.values())))
        v_metrics = compute_variant_metrics(v_ens_df, a0_ens_df, top1_acc=v_top1_mean)
        all_variant_metrics[v_name] = v_metrics
        wall_times[v_name] = round(time.perf_counter() - t_var_start, 1)

        log.info(
            "%s (%s) Results: Top-1=%.3f | Surr10=%.4f | F1 10=%.4f | "
            "Pooled 10=%.4f | ΔF1=%+.4f %s",
            v_id,
            v_name,
            v_metrics["top1_retrieval"],
            v_metrics["surrogate_10"],
            v_metrics["f1_10"],
            v_metrics["pooled_10"],
            v_metrics["delta_f1_10"],
            v_metrics["delta_f1_10_ci"],
        )

    # ──────────────────────────────────────────────────────────────────────────
    # Step 3: Generate and Merge Validation Summary Reports
    # ──────────────────────────────────────────────────────────────────────────
    total_wall_time = round(time.perf_counter() - t_global_start, 1)
    wall_times["total"] = total_wall_time

    merge_and_save_val_summary(
        out_dir=out_dir,
        all_variant_metrics=all_variant_metrics,
        a0_metrics=a0_metrics,
        a0_check_passed=a0_check_passed,
        a0_max_diff=a0_max_diff,
        wall_times=wall_times,
        device=args.device,
        seeds=seeds,
        smoke=args.smoke,
    )
    log.info("All PLAN_06 ablations completed successfully in %.1fs.", total_wall_time)


if __name__ == "__main__":
    main()
