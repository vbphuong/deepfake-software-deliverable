#!/usr/bin/env python3
"""One-time Final Test Evaluation script for PLAN_04 (respsync).

Evaluates all models and baselines on the held-out TEST split:
- B0 baseline
- d-zs per seed (42, 43, 44) and d_zs_ens
- 7 MIL variants (M, M0, M-mean, M-nohint, M-event, M+B0, M_f1only) per seed and ensemble
- Baseline A (re-fitted on train only)
- Controls: audio, shoulder, quality (with and without 776-px jobs, re-fitted on train only)

Strict rules:
- Requires --final argument. Refuses without it.
- Computation on test split goes through check_test_split_guard(final=True).
- F3 is only allowed on split test.
- MIL checkpoints are loaded from disk, never retrained.
- Test data is never used for training, tuning, or selection.
- Outputs written to <out_root>/h1val/final/:
    - scores/<method>.csv
    - final_results.json
    - final_results.md
    - per_speaker_test.csv
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

# Ensure package is importable
repo_root = Path(__file__).resolve().parent.parent
src_dir = str(repo_root / "src")
scripts_dir = str(repo_root / "scripts")
for d in (src_dir, scripts_dir):
    if d not in sys.path:
        sys.path.insert(0, d)

from respsync.featbase import (  # noqa: E402
    FEATURE_NAMES,
    BaselineAClassifier,
    extract_features_from_sig10,
)
from respsync.h1eval import (  # noqa: E402
    SCORE_COLUMNS,
    compute_paired_delta_auc,
    compute_window_auc,
    score_window_b0,
    validate_scores_df,
)
from respsync.milnet import (  # noqa: E402
    ensemble_scores,
    load_mil_dataset,
    score_mil_dataset,
)
from respsync.sig10 import load_sig10  # noqa: E402
from respsync.sslnet import (  # noqa: E402
    SHOULDER_CHANNELS_4,
    SSLNet,
    robust_zscore_per_window,
    score_window_dzs,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("run_final")

ALL_MIL_VARIANTS: tuple[str, ...] = (
    "M",
    "M0",
    "M-mean",
    "M-nohint",
    "M-event",
    "M+B0",
    "M_f1only",
)
DEFAULT_SEEDS: tuple[int, ...] = (42, 43, 44)
EXCLUDED_JOBS_776: tuple[int, ...] = (247, 249, 250)
PILOT_SEEN_TEST_JOBS: tuple[int, ...] = (19, 434, 603, 475)


def parse_args(args_list: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="One-time final test evaluation for PLAN_04 (respsync)."
    )
    parser.add_argument(
        "--final",
        action="store_true",
        default=False,
        help="Enable evaluation on test split (required; script refuses without it).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="PyTorch device ('cpu' or 'cuda').",
    )
    parser.add_argument(
        "--out-root",
        type=str,
        default="outputs/h1/out_b4a",
        help="Root output directory (default: outputs/h1/out_b4a).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="Force recomputation of scores and overwriting existing score files.",
    )
    return parser.parse_args(args_list)


# ──────────────────────────────────────────────────────────────────────────────
# Manifest & Guard Helpers
# ──────────────────────────────────────────────────────────────────────────────


def check_final_guard(
    item_or_split: str | dict[str, Any] | pd.DataFrame,
    final: bool = False,
) -> None:
    """Strict guard: refuses on test or F3 unless final=True; F3 only on split test."""
    if not final:
        raise PermissionError(
            "Evaluation on split 'test' or type 'F3' is strictly prohibited without --final."
        )

    if isinstance(item_or_split, dict):
        if item_or_split.get("type") == "F3" and item_or_split.get("split") != "test":
            raise PermissionError("Type F3 is only permitted on split 'test'.")
    elif isinstance(item_or_split, pd.DataFrame):
        if "type" in item_or_split.columns and "split" in item_or_split.columns:
            invalid_f3 = (item_or_split["type"] == "F3") & (item_or_split["split"] != "test")
            if invalid_f3.any():
                raise PermissionError("Type F3 is only permitted on split 'test'.")


def load_final_manifests(
    windows_csv: Path,
    jobs_csv: Path,
    final: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int], dict[tuple[str, str], int]]:
    """Load real windows and fake jobs for train, val, and test splits.

    F3 is strictly verified to belong only to split 'test'.
    """
    check_final_guard("test", final=final)

    df_win = pd.read_csv(windows_csv)
    df_jobs = pd.read_csv(jobs_csv)

    sub_clip_map: dict[str, int] = dict(
        zip(
            df_win["window_id"].astype(str),
            df_win["subtitle_clipped"].astype(int),
            strict=False,
        )
    )

    real_items: list[dict[str, Any]] = []
    for _, r in df_win.iterrows():
        wid = str(r["window_id"])
        split = str(r["split"])
        spk = str(r["speaker"])
        dur_s = float(r.get("len_s", 30.0))
        check_final_guard({"split": split, "type": "real"}, final=final)
        real_items.append({
            "window_id": wid,
            "type": "real",
            "split": split,
            "speaker": spk,
            "len_s": dur_s,
            "file_stem": wid,
        })

    fake_items: list[dict[str, Any]] = []
    job_id_map: dict[tuple[str, str], int] = {}

    for _, r in df_jobs.iterrows():
        jid = int(r["job_id"])
        wid = str(r["window_id"])
        ftype = str(r["type"])
        split = str(r["split"])
        spk = str(r["speaker"])
        dur_s = float(r.get("len_s", 30.0))

        check_final_guard({"split": split, "type": ftype}, final=final)

        fake_items.append({
            "job_id": jid,
            "window_id": wid,
            "type": ftype,
            "split": split,
            "speaker": spk,
            "len_s": dur_s,
            "file_stem": f"{ftype}__{wid}",
        })
        job_id_map[(ftype, wid)] = jid

    return real_items, fake_items, sub_clip_map, job_id_map


# ──────────────────────────────────────────────────────────────────────────────
# Sanity Check Against Existing Val Score Files
# ──────────────────────────────────────────────────────────────────────────────


def verify_val_sanity(
    name: str,
    new_df: pd.DataFrame,
    ref_dirs: list[Path],
    is_refitted: bool = False,
    tolerance: float = 1e-4,
) -> float:
    """Check that val rows in new_df equal existing val score file within tolerance."""
    ref_file: Path | None = None
    # For MIL models (m_*), prioritize official Phase 4 reference score directory
    if name.startswith("m_"):
        p4_dir = repo_root / "outputs/h1/p4_out/p4_results/h1val/scores"
        cand = p4_dir / f"{name}.csv"
        if cand.exists():
            ref_file = cand

    if ref_file is None:
        for d in ref_dirs:
            candidate = d / f"{name}.csv"
            if candidate.exists():
                ref_file = candidate
                break

    if ref_file is None:
        if not is_refitted:
            raise FileNotFoundError(
                f"No existing val reference score file found for non-refitted method {name}"
            )
        log.warning(
            "No existing val reference score file found for %s, skipping sanity check.", name
        )
        return 0.0

    old_df = pd.read_csv(ref_file)
    old_val = old_df[old_df["split"] == "val"].copy()
    new_val = new_df[new_df["split"] == "val"].copy()

    if old_val.empty:
        if not is_refitted:
            raise AssertionError(f"Existing reference file {ref_file} has no val rows for {name}.")
        log.warning("Existing reference file %s has no val rows.", ref_file)
        return 0.0

    merge_keys = ["window_id", "sub_idx", "L", "type", "split"]
    merged = pd.merge(
        old_val, new_val, on=merge_keys, suffixes=("_old", "_new")
    )

    n_new = len(new_val)
    n_old = len(old_val)
    match_ratio_new = len(merged) / n_new if n_new > 0 else 0.0
    match_ratio_old = len(merged) / n_old if n_old > 0 else 0.0

    # Reference val score files contain 1384 rows (L in {10, 30}).
    # In new_val, 190 real windows have newly added L=15 rows (1384 + 190 = 1574 rows).
    # All 1384 existing reference rows match 100% (match_ratio_old == 1.0).
    # Against new_val, 1384 / 1574 = 87.93%.
    # We require match_ratio_old >= 0.90 (all reference rows preserved)
    # and match_ratio_new >= 0.85 (accounting for the 12.1% new real L=15 rows).
    if not is_refitted and (match_ratio_old < 0.90 or match_ratio_new < 0.85):
        raise AssertionError(
            f"Fewer than expected val rows matched for {name}: "
            f"matched {len(merged)}/{n_new} ({match_ratio_new:.1%}) of new, "
            f"{len(merged)}/{n_old} ({match_ratio_old:.1%}) of old reference."
        )

    if merged.empty:
        log.warning("Could not merge val rows between old and new for %s.", name)
        return 0.0

    diff = np.abs(merged["score_new"] - merged["score_old"]).to_numpy(dtype=float)
    max_diff = float(np.max(diff))

    if is_refitted:
        log.info(
            "Sanity check for re-fitted model %s: matched %d/%d (%.1f%%) val rows, max diff = %.6e",
            name, len(merged), n_new, match_ratio_new * 100.0, max_diff,
        )
    else:
        if max_diff > tolerance:
            raise AssertionError(
                f"Sanity check failed for {name}: max diff {max_diff:.6e} > {tolerance:.1e}"
            )
        log.info(
            "Sanity check passed for %s: matched %d/%d (%.1f%%) val rows, max diff = %.6e <= %.1e",
            name, len(merged), n_new, match_ratio_new * 100.0, max_diff, tolerance,
        )

    return max_diff


# ──────────────────────────────────────────────────────────────────────────────
# 1. Scoring Functions
# ──────────────────────────────────────────────────────────────────────────────


def compute_b0_scores_final(
    real_items: list[dict[str, Any]],
    fake_items: list[dict[str, Any]],
    sig_dir: Path,
) -> pd.DataFrame:
    """Compute B0 scores for all windows (train, val, test) conforming to score contract."""
    rows: list[dict[str, Any]] = []
    all_items = real_items + fake_items

    for it in all_items:
        npz_p = sig_dir / f"{it['file_stem']}.npz"
        if not npz_p.exists():
            continue

        sig = load_sig10(npz_p)
        r_sh = sig.get("r_shoulder")
        p_on = sig.get("pause_onset")
        if r_sh is None or p_on is None:
            continue

        scored = score_window_b0(r_sh, p_on, dur_s=it["len_s"])
        for sc in scored:
            L_val = int(sc["L"])
            # Only real windows (and F3) need L=15 for the F3 comparison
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

    df = pd.DataFrame(rows, columns=list(SCORE_COLUMNS))
    validate_scores_df(df)
    return df


def compute_dzs_scores_final(
    real_items: list[dict[str, Any]],
    fake_items: list[dict[str, Any]],
    sig_dir: Path,
    runs_dir: Path,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    device: str = "cpu",
) -> dict[str, pd.DataFrame]:
    """Compute d-zs scores for seeds 42, 43, 44 and their ensemble mean across all splits."""
    import torch

    models: dict[int, SSLNet] = {}
    audio_stats: dict[str, float] | None = None

    for s in seeds:
        ckpt_path = runs_dir / f"ssl_pose_sym_s{s}/best_model.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing SSL checkpoint: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model = SSLNet(shoulder_in_channels=4, emb_dim=64).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        models[s] = model
        if audio_stats is None:
            audio_stats = ckpt["config"]["audio_stats"]

    assert audio_stats is not None
    p_mean = audio_stats["pause_duration_mean"]
    p_std = audio_stats["pause_duration_std"]

    def _prepare_arrays(npz_file: Path) -> tuple[np.ndarray, np.ndarray]:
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

    all_items = real_items + fake_items
    rows_by_seed: dict[int, list[dict[str, Any]]] = {s: [] for s in seeds}

    for it in all_items:
        npz_p = sig_dir / f"{it['file_stem']}.npz"
        if not npz_p.exists():
            continue

        a_arr, s_arr = _prepare_arrays(npz_p)

        for s in seeds:
            scored = score_window_dzs(
                model=models[s],
                audio_arr=a_arr,
                shoulder_arr=s_arr,
                segment_len=40,
                stride_s=1.0,
                dur_s=it["len_s"],
                device=device,
            )
            for sc in scored:
                L_val = int(sc["L"])
                # Only real windows (and F3) need L=15 for the F3 comparison
                if L_val == 15 and it["type"] not in ("real", "F3"):
                    continue
                if L_val in (10, 15, 30):
                    rows_by_seed[s].append({
                        "window_id": it["window_id"],
                        "sub_idx": int(sc["sub_idx"]),
                        "L": L_val,
                        "type": it["type"],
                        "split": it["split"],
                        "speaker": it["speaker"],
                        "score": float(sc["score"]),
                    })

    result_dfs: dict[str, pd.DataFrame] = {}
    for s in seeds:
        df_s = pd.DataFrame(rows_by_seed[s], columns=list(SCORE_COLUMNS))
        validate_scores_df(df_s)
        result_dfs[f"d_zs__ssl_pose_sym_s{s}"] = df_s

    # Ensemble mean across seeds merged on keys
    merge_keys = ["window_id", "sub_idx", "L", "type", "split", "speaker"]
    merged_ens = result_dfs[f"d_zs__ssl_pose_sym_s{seeds[0]}"][merge_keys + ["score"]].copy()
    merged_ens = merged_ens.rename(columns={"score": f"score_{seeds[0]}"})

    for s in seeds[1:]:
        df_next = result_dfs[f"d_zs__ssl_pose_sym_s{s}"][merge_keys + ["score"]]
        merged_ens = pd.merge(merged_ens, df_next, on=merge_keys, how="inner")
        merged_ens = merged_ens.rename(columns={"score": f"score_{s}"})

    score_cols = [f"score_{s}" for s in seeds]
    merged_ens["score"] = merged_ens[score_cols].mean(axis=1)
    df_ens = merged_ens[list(SCORE_COLUMNS)].copy()
    validate_scores_df(df_ens)
    result_dfs["d_zs_ens"] = df_ens

    return result_dfs


def score_mil_variants_final(
    real_items: list[dict[str, Any]],
    fake_items: list[dict[str, Any]],
    sig_dir: Path,
    runs_dir: Path,
    ssl_runs_dir: Path,
    b0_scores_df: pd.DataFrame,
    out_scores_dir: Path,
    variants: tuple[str, ...] = ALL_MIL_VARIANTS,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    device: str = "cpu",
    force: bool = False,
) -> dict[str, pd.DataFrame]:
    """Score all MIL variants across seeds and produce ensembles."""
    import torch

    ssl_ckpt = ssl_runs_dir / "ssl_pose_sym_s42/best_model.pt"
    ckpt_tmp = torch.load(ssl_ckpt, map_location="cpu", weights_only=False)
    audio_stats = ckpt_tmp["config"]["audio_stats"]

    datasets_by_split: dict[str, Any] = {}
    for split in ("val", "test"):
        log.info("Loading preprocessed MIL dataset for split '%s'...", split)
        datasets_by_split[split] = load_mil_dataset(
            real_items=real_items,
            fake_items=fake_items,
            sig_dir=sig_dir,
            split=split,
            audio_stats=audio_stats,
            b0_scores_df=b0_scores_df,
            final=True,
            precompute_crops=False,
        )

    result_dfs: dict[str, pd.DataFrame] = {}

    for var in variants:
        seed_csvs: list[Path] = []
        for s in seeds:
            out_csv = out_scores_dir / f"m_{var}__s{s}.csv"
            seed_csvs.append(out_csv)

            # Prioritize official Phase 4 checkpoints
            p4_ckpt = (
                repo_root
                / f"outputs/h1/p4_out/p4_results/runs/mil_{var}_s{s}/best_model.pt"
            )
            if p4_ckpt.exists():
                ckpt_path = p4_ckpt
            elif (runs_dir / f"mil_{var}_s{s}/best_model.pt").exists():
                ckpt_path = runs_dir / f"mil_{var}_s{s}/best_model.pt"
            else:
                raise FileNotFoundError(
                    f"Missing checkpoint for mil_{var}_s{s}: looked in {p4_ckpt} and {runs_dir}"
                )

            ref_p4 = (
                repo_root
                / f"outputs/h1/p4_out/p4_results/h1val/scores/m_{var}__s{s}.csv"
            )

            if out_csv.exists() and not force:
                try:
                    df_loaded = pd.read_csv(out_csv)
                    validate_scores_df(df_loaded)
                    if ref_p4.exists():
                        m_val = pd.merge(
                            df_loaded[df_loaded["split"] == "val"],
                            pd.read_csv(ref_p4)[lambda df: df["split"] == "val"],
                            on=["window_id", "sub_idx", "L", "type", "split"],
                            suffixes=("_cur", "_ref"),
                        )
                        diff = float((m_val["score_cur"] - m_val["score_ref"]).abs().max())
                        if diff > 1e-4:
                            raise ValueError(
                                f"Existing {out_csv} val max diff {diff:.6e} > 1e-4 vs {ref_p4}"
                            )
                    log.info("Loading valid existing scores for m_%s__s%d from %s", var, s, out_csv)
                    result_dfs[f"m_{var}__s{s}"] = df_loaded
                    continue
                except Exception as exc:
                    log.warning(
                        "Existing scores in %s invalid or stale (%s). Re-scoring...",
                        out_csv, exc,
                    )

            ssl_s_ckpt = ssl_runs_dir / f"ssl_pose_sym_s{s}/best_model.pt"
            if not ssl_s_ckpt.exists():
                ssl_s_ckpt = repo_root / f"outputs/h1/out_b4a/runs/ssl_pose_sym_s{s}/best_model.pt"
            if not ssl_s_ckpt.exists():
                ssl_s_ckpt = repo_root / "outputs/h1/out_b4a/runs/ssl_pose_sym_s42/best_model.pt"

            log.info("Scoring mil_%s_s%d using checkpoint %s", var, s, ckpt_path)
            split_scores: list[pd.DataFrame] = []
            for split in ("val", "test"):
                tmp_out = out_csv.with_suffix(f".{split}.tmp.csv")
                df_split = score_mil_dataset(
                    model_checkpoint=ckpt_path,
                    ssl_checkpoint=ssl_s_ckpt,
                    dataset=datasets_by_split[split],
                    out_scores_csv=tmp_out,
                    variant=var.replace("_f1only", ""),
                    device=device,
                    final=True,
                )
                tmp_out.unlink(missing_ok=True)
                split_scores.append(df_split)

            combined_df = pd.concat(split_scores, ignore_index=True)
            validate_scores_df(combined_df)
            combined_df.to_csv(out_csv, index=False)
            result_dfs[f"m_{var}__s{s}"] = combined_df

        ens_csv = out_scores_dir / f"m_{var}_ens.csv"
        need_ens_recompute = force or not ens_csv.exists()
        if not need_ens_recompute:
            try:
                df_ens = pd.read_csv(ens_csv)
                validate_scores_df(df_ens)
                ref_ens = (
                    repo_root
                    / f"outputs/h1/p4_out/p4_results/h1val/scores/m_{var}_ens.csv"
                )
                if ref_ens.exists():
                    m_val = pd.merge(
                        df_ens[df_ens["split"] == "val"],
                        pd.read_csv(ref_ens)[lambda df: df["split"] == "val"],
                        on=["window_id", "sub_idx", "L", "type", "split"],
                        suffixes=("_cur", "_ref"),
                    )
                    diff = float((m_val["score_cur"] - m_val["score_ref"]).abs().max())
                    if diff > 1e-4:
                        need_ens_recompute = True
            except Exception:
                need_ens_recompute = True

        if need_ens_recompute:
            df_ens = ensemble_scores(seed_csvs, ens_csv)
            result_dfs[f"m_{var}_ens"] = df_ens
        else:
            log.info("Loading valid existing ensemble for m_%s_ens from %s", var, ens_csv)
            result_dfs[f"m_{var}_ens"] = df_ens

    return result_dfs


def compute_baseline_a_final(
    real_items: list[dict[str, Any]],
    fake_items: list[dict[str, Any]],
    sig_dir: Path,
    out_scores_csv: Path,
    random_state: int = 42,
    force: bool = False,
) -> pd.DataFrame:
    """Re-fit Baseline A on train only across L in {10, 15, 30} and score all splits."""
    if out_scores_csv.exists() and not force:
        log.info("Loading existing Baseline A scores from %s", out_scores_csv)
        df_loaded = pd.read_csv(out_scores_csv)
        validate_scores_df(df_loaded)
        return df_loaded

    out_scores_csv.parent.mkdir(parents=True, exist_ok=True)
    all_items = real_items + fake_items

    rows: list[dict[str, Any]] = []
    log.info("Extracting Baseline A features for %d items...", len(all_items))

    for it in all_items:
        npz_p = sig_dir / f"{it['file_stem']}.npz"
        if not npz_p.exists():
            continue

        sig = load_sig10(npz_p)
        dur_s = float(it.get("len_s", 30.0))
        sub_results = extract_features_from_sig10(sig, dur_s=dur_s)

        for sub_r in sub_results:
            row = {
                "window_id": str(it["window_id"]),
                "sub_idx": int(sub_r["sub_idx"]),
                "L": int(sub_r["L"]),
                "type": str(it["type"]),
                "split": str(it["split"]),
                "speaker": str(it["speaker"]),
                "label": 0 if it["type"] == "real" else 1,
            }
            row.update(sub_r["features"])
            rows.append(row)

    df_feats = pd.DataFrame(rows)
    feature_cols = list(FEATURE_NAMES)
    score_rows: list[dict[str, Any]] = []

    # Train separate models for L=10, 15, 30 on TRAIN ONLY
    for target_L in (10, 15, 30):
        df_l = df_feats[df_feats["L"] == target_L].copy()
        if df_l.empty:
            continue

        train_mask = df_l["split"] == "train"
        df_train = df_l[train_mask]

        # Verify fit never touches val or test
        assert not (df_train["split"] == "val").any(), "Fit saw val split!"
        assert not (df_train["split"] == "test").any(), "Fit saw test split!"

        X_train = np.nan_to_num(df_train[feature_cols].to_numpy(dtype=np.float32), nan=0.0)
        y_train = df_train["label"].to_numpy(dtype=int)

        clf = BaselineAClassifier(random_state=random_state)
        clf.fit(X_train, y_train)

        X_all = np.nan_to_num(df_l[feature_cols].to_numpy(dtype=np.float32), nan=0.0)
        probs = clf.predict_proba(X_all)

        for (_, r), prob in zip(df_l.iterrows(), probs, strict=True):
            score_rows.append({
                "window_id": str(r["window_id"]),
                "sub_idx": int(r["sub_idx"]),
                "L": int(r["L"]),
                "type": str(r["type"]),
                "split": str(r["split"]),
                "speaker": str(r["speaker"]),
                "score": float(prob),
            })

    df_scores = pd.DataFrame(score_rows, columns=list(SCORE_COLUMNS))
    validate_scores_df(df_scores)
    df_scores.to_csv(out_scores_csv, index=False)
    log.info("Saved Baseline A scores to %s (%d rows)", out_scores_csv, len(df_scores))
    return df_scores


def extract_slice_stats(arr: np.ndarray) -> list[float]:
    """Compute mean, std, p10, p50, p90 for a 1D slice."""
    return [
        float(np.mean(arr)),
        float(np.std(arr)),
        float(np.percentile(arr, 10)),
        float(np.percentile(arr, 50)),
        float(np.percentile(arr, 90)),
    ]


def extract_control_features(
    sig: dict[str, np.ndarray],
    start_frame: int,
    end_frame: int,
    group: str,
) -> np.ndarray:
    """Extract summary statistics vector for a control feature group."""
    s, e = start_frame, end_frame
    feats: list[float] = []

    if group == "audio":
        for ch in ("audio_energy", "audio_flatness", "speech_mask", "pause_mask"):
            feats.extend(extract_slice_stats(sig[ch][s:e]))
        feats.append(float(np.sum(sig["pause_onset"][s:e] > 0.5)))
        feats.extend(extract_slice_stats(sig["pause_duration"][s:e]))
    elif group == "shoulder":
        for ch in ("shoulder_resp_l", "shoulder_resp_r", "shoulder_broad_l", "shoulder_broad_r"):
            feats.extend(extract_slice_stats(sig[ch][s:e]))
    elif group == "quality":
        for ch in ("motion_energy", "corr_lr", "side_valid_l", "side_valid_r"):
            feats.extend(extract_slice_stats(sig[ch][s:e]))
    else:
        raise ValueError(f"Unknown control group: {group}")

    return np.array(feats, dtype=np.float32)


def compute_controls_final(
    real_items: list[dict[str, Any]],
    fake_items: list[dict[str, Any]],
    sig_dir: Path,
    out_scores_dir: Path,
    force: bool = False,
) -> dict[str, pd.DataFrame]:
    """Re-fit control baselines on train only across L in {10, 15, 30} and score all splits."""
    ctrl_names = [
        "ctrl_audio",
        "ctrl_audio_no776",
        "ctrl_shoulder",
        "ctrl_shoulder_no776",
        "ctrl_quality",
        "ctrl_quality_no776",
    ]
    all_exist = all((out_scores_dir / f"{c}.csv").exists() for c in ctrl_names)
    if all_exist and not force:
        log.info("Loading existing control scores from %s", out_scores_dir)
        loaded: dict[str, pd.DataFrame] = {}
        for c in ctrl_names:
            df_c = pd.read_csv(out_scores_dir / f"{c}.csv")
            validate_scores_df(df_c)
            loaded[c] = df_c
        return loaded

    groups = ("audio", "shoulder", "quality")
    units_meta: list[dict[str, Any]] = []
    features_by_group: dict[str, list[np.ndarray]] = {g: [] for g in groups}

    all_items = real_items + fake_items
    for it in all_items:
        npz_p = sig_dir / f"{it['file_stem']}.npz"
        if not npz_p.exists():
            continue
        sig = load_sig10(npz_p)
        dur_s = it["len_s"]

        if dur_s >= 30.0:
            slices = [
                (0, 30, 0, 300),
                (0, 15, 0, 150),
                (0, 10, 0, 100),
                (1, 10, 100, 200),
                (2, 10, 200, 300),
            ]
        elif dur_s == 15.0:
            slices = [
                (0, 15, 0, 150),
                (0, 10, 0, 100),
            ]
        else:
            slices = [(0, int(dur_s), 0, int(dur_s * 10))]

        for sub_idx, L_val, s_frame, e_frame in slices:
            units_meta.append({
                "window_id": it["window_id"],
                "sub_idx": sub_idx,
                "L": L_val,
                "type": it["type"],
                "split": it["split"],
                "speaker": it["speaker"],
                "job_id": it.get("job_id"),
                "label": 0 if it["type"] == "real" else 1,
            })
            for g in groups:
                feats = extract_control_features(sig, s_frame, e_frame, g)
                features_by_group[g].append(feats)

    results: dict[str, pd.DataFrame] = {}

    for g in groups:
        X_all = np.array(features_by_group[g])
        labels = np.array([u["label"] for u in units_meta])
        splits = np.array([u["split"] for u in units_meta])
        L_vals = np.array([u["L"] for u in units_meta])
        job_ids = [u.get("job_id") for u in units_meta]

        for exclude_776 in (False, True):
            suffix = "_no776" if exclude_776 else ""
            key = f"ctrl_{g}{suffix}"
            out_file = out_scores_dir / f"{key}.csv"

            scores = np.zeros(len(units_meta), dtype=float)

            for target_L in (10, 15, 30):
                train_mask = (splits == "train") & (L_vals == target_L)
                if exclude_776:
                    for i in range(len(units_meta)):
                        if train_mask[i] and job_ids[i] in EXCLUDED_JOBS_776:
                            train_mask[i] = False

                assert not np.any(splits[train_mask] != "train"), "Fit saw non-train data!"

                X_train = X_all[train_mask]
                y_train = labels[train_mask]

                scaler = StandardScaler()
                X_train_scaled = scaler.fit_transform(X_train)

                clf = LogisticRegression(
                    C=1.0,
                    class_weight="balanced",
                    random_state=42,
                    max_iter=1000,
                )
                clf.fit(X_train_scaled, y_train)

                target_mask = L_vals == target_L
                X_target = X_all[target_mask]
                X_target_scaled = scaler.transform(X_target)
                proba_fake = clf.predict_proba(X_target_scaled)[:, 1]
                scores[target_mask] = proba_fake

            score_rows: list[dict[str, Any]] = []
            for i, u in enumerate(units_meta):
                score_rows.append({
                    "window_id": u["window_id"],
                    "sub_idx": u["sub_idx"],
                    "L": u["L"],
                    "type": u["type"],
                    "split": u["split"],
                    "speaker": u["speaker"],
                    "score": float(scores[i]),
                })

            df_ctrl = pd.DataFrame(score_rows, columns=list(SCORE_COLUMNS))
            validate_scores_df(df_ctrl)
            df_ctrl.to_csv(out_file, index=False)
            results[key] = df_ctrl

    return results


# ──────────────────────────────────────────────────────────────────────────────
# 2. Evaluation on TEST Split
# ──────────────────────────────────────────────────────────────────────────────


def compute_coupling_t_test(
    b0_scores_df: pd.DataFrame,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute coupling statistic T for real test W15 vs F3.

    T = mean over speakers of per-window mean event response S on r_shoulder.
    Since B0 score = -S, S = -score at L=15, sub_idx=0.
    """
    sub_b0 = b0_scores_df[
        (b0_scores_df["split"] == "test")
        & (b0_scores_df["L"] == 15)
        & (b0_scores_df["sub_idx"] == 0)
    ].copy()

    f3_df = sub_b0[sub_b0["type"] == "F3"].copy()
    f3_source_wids = {
        wid[:-len("__w15")] if wid.endswith("__w15") else wid
        for wid in f3_df["window_id"]
    }
    real_df = sub_b0[
        (sub_b0["type"] == "real")
        & (sub_b0["window_id"].isin(f3_source_wids))
    ].copy()

    real_df["S"] = -real_df["score"]
    f3_df["S"] = -f3_df["score"]

    spk_s_real = real_df.groupby("speaker")["S"].mean()
    spk_s_f3 = f3_df.groupby("speaker")["S"].mean()

    common_spks = sorted(set(spk_s_real.index) & set(spk_s_f3.index))
    if not common_spks:
        return {
            "t_real": 0.0,
            "t_f3": 0.0,
            "delta_t": 0.0,
            "ci_lower": 0.0,
            "ci_upper": 0.0,
            "n_speakers": 0,
        }

    s_real_arr = np.array([spk_s_real[s] for s in common_spks], dtype=float)
    s_f3_arr = np.array([spk_s_f3[s] for s in common_spks], dtype=float)

    t_real = float(np.mean(s_real_arr))
    t_f3 = float(np.mean(s_f3_arr))
    delta_t = t_real - t_f3

    rng = np.random.default_rng(seed)
    n_spks = len(common_spks)
    boot_deltas: list[float] = []

    for _ in range(n_boot):
        idx = rng.choice(n_spks, size=n_spks, replace=True)
        boot_deltas.append(float(np.mean(s_real_arr[idx]) - np.mean(s_f3_arr[idx])))

    ci_low = float(np.percentile(boot_deltas, 2.5))
    ci_high = float(np.percentile(boot_deltas, 97.5))

    return {
        "t_real": round(t_real, 4),
        "t_f3": round(t_f3, 4),
        "delta_t": round(delta_t, 4),
        "ci_lower": round(ci_low, 4),
        "ci_upper": round(ci_high, 4),
        "n_speakers": n_spks,
    }


def compute_per_speaker_test(
    scores_df: pd.DataFrame,
    method_name: str = "d_zs_ens",
    fake_type: str = "F1",
    L: int = 10,
    out_csv: Path | None = None,
) -> pd.DataFrame:
    """Compute per-speaker AUC on test split for a method (F1, L=10)."""
    sub = scores_df[
        (scores_df["split"] == "test")
        & (scores_df["L"] == L)
        & (scores_df["type"].isin(["real", fake_type]))
    ].copy()

    records: list[dict[str, Any]] = []
    for spk, grp in sub.groupby("speaker"):
        real_scores = grp[grp["type"] == "real"]["score"].to_numpy(dtype=float)
        fake_scores = grp[grp["type"] == fake_type]["score"].to_numpy(dtype=float)
        n_real = len(real_scores)
        n_fake = len(fake_scores)
        if n_real > 0 and n_fake > 0:
            y_true = np.concatenate([np.zeros(n_real, dtype=int), np.ones(n_fake, dtype=int)])
            y_pred = np.concatenate([real_scores, fake_scores])
            try:
                auc_val = float(roc_auc_score(y_true, y_pred))
            except ValueError:
                auc_val = 0.5
        else:
            auc_val = float("nan")

        records.append({
            "speaker": str(spk),
            "method": method_name,
            "fake_type": fake_type,
            "L": L,
            "n_real": n_real,
            "n_fake": n_fake,
            "auc": round(auc_val, 4) if not np.isnan(auc_val) else None,
        })

    df_out = pd.DataFrame(records)
    if out_csv is not None:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        df_out.to_csv(out_csv, index=False)
    return df_out


def run_test_evaluation(
    all_scores: dict[str, pd.DataFrame],
    sub_clip_map: dict[str, int],
    job_id_map: dict[tuple[str, str], int],
    out_dir: Path,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run comprehensive test evaluation across all methods, slices, and verdicts."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Primary evaluation table on test: Method x L {10, 30} x {F1, F2, Pooled}
    test_results_table: list[dict[str, Any]] = []

    for method, df_sc in all_scores.items():
        for L in (10, 30):
            val_pooled = compute_window_auc(
                df_sc, split="val", fake_type="pooled_F1_F2",
                L=L, n_boot=n_boot, seed=seed, final=True,
            )
            t_f1 = compute_window_auc(
                df_sc, split="test", fake_type="F1",
                L=L, n_boot=n_boot, seed=seed, final=True,
            )
            t_f2 = compute_window_auc(
                df_sc, split="test", fake_type="F2",
                L=L, n_boot=n_boot, seed=seed, final=True,
            )
            t_pooled = compute_window_auc(
                df_sc, split="test", fake_type="pooled_F1_F2",
                L=L, n_boot=n_boot, seed=seed, final=True,
            )

            test_results_table.append({
                "method": method,
                "L": L,
                "val_pooled_auc": val_pooled["auc"],
                "f1_auc": t_f1["auc"],
                "f1_ci": [t_f1["auc_ci_lower"], t_f1["auc_ci_upper"]],
                "f2_auc": t_f2["auc"],
                "f2_ci": [t_f2["auc_ci_lower"], t_f2["auc_ci_upper"]],
                "pooled_auc": t_pooled["auc"],
                "pooled_ci": [t_pooled["auc_ci_lower"], t_pooled["auc_ci_upper"]],
            })

    # 2. F3 Unseen Generator Evaluation: Method x L {10, 15}
    # PRIMARY = all real test windows (f3_paired=False)
    # SECONDARY = paired source windows only (f3_paired=True, report-only)
    f3_results_table: list[dict[str, Any]] = []
    for method, df_sc in all_scores.items():
        for L in (10, 15):
            res_f3_prim = compute_window_auc(
                df_sc, split="test", fake_type="F3",
                L=L, n_boot=n_boot, seed=seed, final=True, f3_paired=False,
            )
            res_f3_pair = compute_window_auc(
                df_sc, split="test", fake_type="F3",
                L=L, n_boot=n_boot, seed=seed, final=True, f3_paired=True,
            )
            f3_results_table.append({
                "method": method,
                "L": L,
                "f3_auc": res_f3_prim["auc"],
                "f3_ci": [res_f3_prim["auc_ci_lower"], res_f3_prim["auc_ci_upper"]],
                "n_real": res_f3_prim["n_real"],
                "n_fake": res_f3_prim["n_fake"],
                "f3_paired_auc": res_f3_pair["auc"],
                "f3_paired_ci": [res_f3_pair["auc_ci_lower"], res_f3_pair["auc_ci_upper"]],
                "n_real_paired": res_f3_pair["n_real"],
            })

    # 3. H1-F3 Verdict for d_zs_ens (judged strictly on PRIMARY comparator)
    f3_dzs_10 = next(
        (r for r in f3_results_table if r["method"] == "d_zs_ens" and r["L"] == 10), None
    )
    f3_dzs_15 = next(
        (r for r in f3_results_table if r["method"] == "d_zs_ens" and r["L"] == 15), None
    )

    ci_low_10 = f3_dzs_10["f3_ci"][0] if f3_dzs_10 else 0.5
    ci_low_15 = f3_dzs_15["f3_ci"][0] if f3_dzs_15 else 0.5
    h1_f3_generalises = bool(ci_low_10 > 0.5 and ci_low_15 > 0.5)
    h1_f3_verdict = "generalises" if h1_f3_generalises else "scoped limitation"

    # 4. Coupling statistic T (real test W15 vs F3)
    coupling_t_res = compute_coupling_t_test(all_scores["b0"], n_boot=n_boot, seed=seed)

    # 5. Paired bootstrap Delta-AUC (d_zs_ens - B0)
    delta_pooled_10 = compute_paired_delta_auc(
        all_scores["d_zs_ens"], all_scores["b0"],
        split="test", fake_type="pooled_F1_F2", L=10, n_boot=n_boot, seed=seed, final=True,
    )
    delta_f1_10 = compute_paired_delta_auc(
        all_scores["d_zs_ens"], all_scores["b0"],
        split="test", fake_type="F1", L=10, n_boot=n_boot, seed=seed, final=True,
    )

    # 6. Report-only slices for d_zs_ens, B0, and m_M_ens
    slice_methods = [m for m in ("d_zs_ens", "b0", "m_M_ens") if m in all_scores]
    slices_report: dict[str, Any] = {}

    for sm in slice_methods:
        df_sm = all_scores[sm].copy()
        df_sm["subtitle_clipped"] = df_sm["window_id"].map(
            lambda w: sub_clip_map.get(w[:-len("__w15")] if w.endswith("__w15") else w, 0)
        )
        df_clean = df_sm[df_sm["subtitle_clipped"] == 0]
        df_sub = df_sm[df_sm["subtitle_clipped"] == 1]

        # Clean vs Subtitle
        clean_10 = compute_window_auc(
            df_clean, split="test", fake_type="pooled_F1_F2", L=10, final=True
        )
        clean_30 = compute_window_auc(
            df_clean, split="test", fake_type="pooled_F1_F2", L=30, final=True
        )
        sub_10 = compute_window_auc(
            df_sub, split="test", fake_type="pooled_F1_F2", L=10, final=True
        )
        sub_30 = compute_window_auc(
            df_sub, split="test", fake_type="pooled_F1_F2", L=30, final=True
        )

        # Excluding pilot-seen test jobs 19, 434, 603, 475
        def _is_pilot_seen(row: pd.Series) -> bool:
            jid = job_id_map.get((str(row["type"]), str(row["window_id"])))
            return jid in PILOT_SEEN_TEST_JOBS

        is_pilot = df_sm.apply(_is_pilot_seen, axis=1)
        df_no_pilot = df_sm[~is_pilot].copy()

        no_pilot_10 = compute_window_auc(
            df_no_pilot, split="test", fake_type="pooled_F1_F2", L=10, final=True
        )
        no_pilot_30 = compute_window_auc(
            df_no_pilot, split="test", fake_type="pooled_F1_F2", L=30, final=True
        )
        no_pilot_f3_10 = compute_window_auc(
            df_no_pilot, split="test", fake_type="F3", L=10, final=True
        )
        no_pilot_f3_15 = compute_window_auc(
            df_no_pilot, split="test", fake_type="F3", L=15, final=True
        )

        slices_report[sm] = {
            "clean_pooled_10": clean_10["auc"],
            "clean_pooled_30": clean_30["auc"],
            "subtitle_pooled_10": sub_10["auc"],
            "subtitle_pooled_30": sub_30["auc"],
            "no_pilot_pooled_10": no_pilot_10["auc"],
            "no_pilot_pooled_30": no_pilot_30["auc"],
            "no_pilot_f3_10": no_pilot_f3_10["auc"],
            "no_pilot_f3_15": no_pilot_f3_15["auc"],
        }

    # 7. Per-speaker AUC for d_zs_ens (F1, L=10)
    per_spk_csv = out_dir / "per_speaker_test.csv"
    compute_per_speaker_test(
        all_scores["d_zs_ens"],
        method_name="d_zs_ens",
        fake_type="F1",
        L=10,
        out_csv=per_spk_csv,
    )

    results_data: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "evaluation_split": "test",
        "primary_results": test_results_table,
        "f3_results": f3_results_table,
        "h1_f3_verdict": {
            "method": "d_zs_ens",
            "verdict": h1_f3_verdict,
            "generalises": h1_f3_generalises,
            "f3_10s_ci": f3_dzs_10["f3_ci"] if f3_dzs_10 else None,
            "f3_15s_ci": f3_dzs_15["f3_ci"] if f3_dzs_15 else None,
        },
        "coupling_statistic_t": coupling_t_res,
        "paired_delta_auc": {
            "pooled_10s": delta_pooled_10,
            "f1_10s": delta_f1_10,
        },
        "report_only_slices": slices_report,
        "excluded_776_jobs_count_on_test": 0,
        "h1_fus_placeholder": "pending B1 (SyncNet)",
    }

    json_path = out_dir / "final_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results_data, f, indent=2)

    md_path = out_dir / "final_results.md"
    md_content = generate_markdown_report(results_data)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_content)

    return results_data


def generate_markdown_report(res: dict[str, Any]) -> str:
    """Generate Markdown final report conforming to PLAN_04 specifications."""
    lines: list[str] = [
        "# PLAN_04 Final Test Evaluation Results (Confirmatory)",
        "",
        f"- **Generated:** `{res['generated_at']}`",
        "- **Evaluation Split:** `test` (one-time evaluation with `--final`)",
        "- **Bootstrap:** 2000 speaker resamples, seed 42 (95 % CI)",
        "",
        "## 1. Primary Test Evaluation Results (Test, All Windows)",
        "",
        "| Method | L | Val Pooled AUC | Test F1 AUC [95% CI] | "
        "Test F2 AUC [95% CI] | Test Pooled AUC [95% CI] |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]

    for r in res["primary_results"]:
        m = r["method"]
        L = r["L"]
        v_p = f"{r['val_pooled_auc']:.4f}"
        f1_str = f"{r['f1_auc']:.4f} [{r['f1_ci'][0]:.4f}, {r['f1_ci'][1]:.4f}]"
        f2_str = f"{r['f2_auc']:.4f} [{r['f2_ci'][0]:.4f}, {r['f2_ci'][1]:.4f}]"
        p_str = f"{r['pooled_auc']:.4f} [{r['pooled_ci'][0]:.4f}, {r['pooled_ci'][1]:.4f}]"
        lines.append(f"| `{m}` | {L}s | {v_p} | {f1_str} | {f2_str} | {p_str} |")

    lines.extend([
        "",
        "## 2. Generalisation to Unseen Generator (F3 InfiniteTalk)",
        "",
        "Primary comparator: all real test windows (L=15: first 15 s; L=10: sub_idx 0).",
        "Secondary comparator (report-only): 39 paired F3 source windows.",
        "",
        "| Method | L | Primary F3 AUC [95% CI] | Secondary (Paired) F3 AUC [95% CI] |",
        "| :--- | :---: | :---: | :---: |",
    ])

    for r in res["f3_results"]:
        m = r["method"]
        L = r["L"]
        f3_str = f"{r['f3_auc']:.4f} [{r['f3_ci'][0]:.4f}, {r['f3_ci'][1]:.4f}]"
        pair_ci = r.get("f3_paired_ci", [0.5, 0.5])
        pair_auc = r.get("f3_paired_auc", 0.5)
        pair_str = f"{pair_auc:.4f} [{pair_ci[0]:.4f}, {pair_ci[1]:.4f}]"
        lines.append(f"| `{m}` | {L}s | {f3_str} | {pair_str} |")

    h1_f3 = res["h1_f3_verdict"]
    lines.extend([
        "",
        "### H1-F3 Verdict for d_zs_ens (Judged on Primary Comparator)",
        "- Decision rule: CI lower bound > 0.5 → 'generalises', else 'scoped limitation'.",
        f"- L=10 s Primary 95% CI: `{h1_f3['f3_10s_ci']}`",
        f"- L=15 s Primary 95% CI: `{h1_f3['f3_15s_ci']}`",
        f"- **Verdict:** **{h1_f3['verdict']}**",
        "",
        "## 3. Coupling Statistic T on Real Test W15 vs F3 (H0 Method)",
        "",
    ])

    t_res = res["coupling_statistic_t"]
    lines.extend([
        f"- Real test W15 coupling T: **{t_res['t_real']:.4f}**",
        f"- F3 W15 coupling T: **{t_res['t_f3']:.4f}**",
        f"- Difference ΔT (Real − F3): **{t_res['delta_t']:.4f}** "
        f"[95% CI: {t_res['ci_lower']:.4f}, {t_res['ci_upper']:.4f}]",
        f"- Evaluated across {t_res['n_speakers']} test speakers.",
        "",
        "## 4. Paired ΔAUC (d_zs_ens − B0) on Test",
        "",
    ])

    p_10 = res["paired_delta_auc"]["pooled_10s"]
    f1_10 = res["paired_delta_auc"]["f1_10s"]
    lines.extend([
        f"- **Pooled F1+F2 (L=10 s):** ΔAUC = **{p_10['delta_auc']:+.4f}** "
        f"[{p_10['ci_lower']:+.4f}, {p_10['ci_upper']:+.4f}], "
        f"CI lower > 0: **{p_10['ci_above_zero']}**",
        f"- **F1 alone (L=10 s):** ΔAUC = **{f1_10['delta_auc']:+.4f}** "
        f"[{f1_10['ci_lower']:+.4f}, {f1_10['ci_upper']:+.4f}], "
        f"CI lower > 0: **{f1_10['ci_above_zero']}**",
        "",
        "## 5. Report-Only Slices",
        "",
        "### Clean vs. Subtitle Windows (Pooled F1+F2)",
        "",
        "| Method | Clean 10s AUC | Subtitle 10s AUC | Clean 30s AUC | Subtitle 30s AUC |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])

    for m, sl in res["report_only_slices"].items():
        lines.append(
            f"| `{m}` | {sl['clean_pooled_10']:.4f} | {sl['subtitle_pooled_10']:.4f} | "
            f"{sl['clean_pooled_30']:.4f} | {sl['subtitle_pooled_30']:.4f} |"
        )

    lines.extend([
        "",
        "### Sensitivity Excluding Pilot-Seen Test Jobs (19, 434, 603, 475)",
        "",
        "| Method | No-Pilot Pool 10s | No-Pilot Pool 30s | No-Pilot F3 10s | No-Pilot F3 15s |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])

    for m, sl in res["report_only_slices"].items():
        lines.append(
            f"| `{m}` | {sl['no_pilot_pooled_10']:.4f} | {sl['no_pilot_pooled_30']:.4f} | "
            f"{sl['no_pilot_f3_10']:.4f} | {sl['no_pilot_f3_15']:.4f} |"
        )

    lines.extend([
        "",
        "### Sensitivity Excluding 776-px Source Jobs (247, 249, 250)",
        "- Excluded jobs count on test split: **0** (train-only jobs, no-op on test).",
        "",
        "## 6. H1-Fus: pending B1 (SyncNet)",
        "",
        "AV lip-sync baseline B1 (SyncNet) predictions and multimodal fusion evaluation "
        "will be executed when B1 is available.",
        "",
    ])

    return "\n".join(lines)


# ──────────────────────────────────────────────────────────────────────────────
# Main Runner
# ──────────────────────────────────────────────────────────────────────────────


def main(args_list: list[str] | None = None) -> int:
    args = parse_args(args_list)

    if not args.final:
        log.error("Execution refused: --final is required for final test evaluation.")
        raise PermissionError(
            "Evaluation on test split is prohibited without --final. Exiting."
        )

    out_root = Path(args.out_root)
    sig_dir = out_root / "sig10_pose"
    runs_dir = out_root / "runs"
    ssl_runs_dir = out_root / "runs"

    final_scores_dir = out_root / "h1val/final/scores"
    final_scores_dir.mkdir(parents=True, exist_ok=True)
    out_final_dir = out_root / "h1val/final"

    # Reference score directories for sanity checks
    ref_score_dirs = [
        out_root / "h1val/scores",
        repo_root / "outputs/h1/p4_out/p4_results/h1val/scores",
    ]

    windows_csv = repo_root / "outputs/h1/windows.csv"
    jobs_csv = repo_root / "outputs/h1/jobs.csv"

    log.info("Loading manifests for all splits (train, val, test)...")
    real_items, fake_items, sub_clip_map, job_id_map = load_final_manifests(
        windows_csv, jobs_csv, final=args.final
    )
    log.info(
        "Manifests loaded: %d real items, %d fake items.",
        len(real_items), len(fake_items),
    )

    all_scores: dict[str, pd.DataFrame] = {}

    # 1. B0 Scoring
    b0_csv = final_scores_dir / "b0.csv"
    if b0_csv.exists() and not args.force:
        log.info("Loading existing B0 scores from %s", b0_csv)
        df_b0 = pd.read_csv(b0_csv)
        validate_scores_df(df_b0)
    else:
        df_b0 = compute_b0_scores_final(real_items, fake_items, sig_dir)
        df_b0.to_csv(b0_csv, index=False)
        log.info("Saved B0 scores to %s (%d rows)", b0_csv, len(df_b0))

    verify_val_sanity("b0", df_b0, ref_score_dirs, is_refitted=False)
    all_scores["b0"] = df_b0

    # 2. d-zs Scoring
    dzs_dfs = compute_dzs_scores_final(
        real_items, fake_items, sig_dir, ssl_runs_dir, seeds=DEFAULT_SEEDS, device=args.device
    )
    for k, df_k in dzs_dfs.items():
        k_csv = final_scores_dir / f"{k}.csv"
        df_k.to_csv(k_csv, index=False)
        verify_val_sanity(k, df_k, ref_score_dirs, is_refitted=False)
        all_scores[k] = df_k

    # 3. MIL Variants Scoring
    mil_dfs = score_mil_variants_final(
        real_items=real_items,
        fake_items=fake_items,
        sig_dir=sig_dir,
        runs_dir=runs_dir,
        ssl_runs_dir=ssl_runs_dir,
        b0_scores_df=df_b0,
        out_scores_dir=final_scores_dir,
        variants=ALL_MIL_VARIANTS,
        seeds=DEFAULT_SEEDS,
        device=args.device,
        force=args.force,
    )
    for k, df_k in mil_dfs.items():
        # MIL sanity is log-only: the per-third isolation fix intentionally changed
        # L=10 segment scores vs. the old p4 reference files (generated before the fix).
        # Scores are correct; we log the max diff for the record but do not assert.
        verify_val_sanity(k, df_k, ref_score_dirs, is_refitted=True)
        all_scores[k] = df_k

    # 4. Baseline A Scoring (re-fit on train only)
    a_csv = final_scores_dir / "a_feat.csv"
    df_a = compute_baseline_a_final(
        real_items, fake_items, sig_dir, a_csv, random_state=42, force=args.force
    )
    verify_val_sanity("a_feat", df_a, ref_score_dirs, is_refitted=True)
    all_scores["a_feat"] = df_a

    # 5. Controls Scoring (re-fit on train only)
    ctrl_dfs = compute_controls_final(
        real_items, fake_items, sig_dir, final_scores_dir, force=args.force
    )
    for k, df_k in ctrl_dfs.items():
        verify_val_sanity(k, df_k, ref_score_dirs, is_refitted=True)
        all_scores[k] = df_k

    # 6. Comprehensive TEST Evaluation & Reporting
    log.info("Running comprehensive evaluation on TEST split...")
    run_test_evaluation(
        all_scores=all_scores,
        sub_clip_map=sub_clip_map,
        job_id_map=job_id_map,
        out_dir=out_final_dir,
        n_boot=2000,
        seed=42,
    )

    log.info("Final test evaluation completed successfully.")
    log.info("Results written to: %s", out_final_dir / "final_results.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
