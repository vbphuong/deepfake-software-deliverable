#!/usr/bin/env python3
"""H1 Validation and Control Baselines Evaluation harness (PLAN_04 Phase 4 dev rules).

Strict dev rules:
- Nothing computed on split == 'test' or on type == 'F3' (strict guard raises).
- B0 scored on real, F1, F2 (train + val).
- d-zs scored on real, F1, F2 with seeds 42, 43, 44 and d_zs_ens = mean(s42, s43, s44).
- Controls (audio-only, shoulder-only, quality-only) trained on train real vs train F1+F2 pooled.
- Controls also trained without train jobs 247, 249, 250 (no776 version).
- Val-only evaluation with speaker-bootstrap 95% CI (2000 replicates, seed 42).
- Clean vs subtitle window analysis (report-only).
- H1-M check: AUC_val(d_zs_ens, pooled, L=10) >= AUC_val(B0, pooled, L=10) + 0.02.
- Rule (a) check: Quality-only AUC > 0.60 on F1 or F2 -> exclude quality channels.
- Output h1val/results.json and results.md.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from respsync.h1eval import (
    SCORE_COLUMNS,
    compute_window_auc,
    score_window_b0,
    validate_scores_df,
)
from respsync.sig10 import load_sig10
from respsync.sslnet import (
    SHOULDER_CHANNELS_4,
    SSLNet,
    robust_zscore_per_window,
    score_window_dzs,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

EXCLUDED_JOBS_776: tuple[int, ...] = (247, 249, 250)


def check_test_f3_guard(
    data: pd.DataFrame | pd.Series | dict[str, Any] | str,
    context: str = "metric evaluation",
) -> None:
    """Strict guard: raise PermissionError if test/F3 rows reach metrics."""
    if isinstance(data, pd.DataFrame):
        if "split" in data.columns:
            test_mask = data["split"] == "test"
            if test_mask.any():
                n_viol = int(test_mask.sum())
                raise PermissionError(
                    f"Guard violation in {context}: {n_viol} rows with split=='test' detected. "
                    "Computation on split=='test' is strictly prohibited."
                )
        if "type" in data.columns:
            f3_mask = data["type"] == "F3"
            if f3_mask.any():
                n_viol = int(f3_mask.sum())
                raise PermissionError(
                    f"Guard violation in {context}: {n_viol} rows with type=='F3' detected. "
                    "Computation on type=='F3' is strictly prohibited."
                )
    elif isinstance(data, pd.Series):
        if (data == "test").any():
            raise PermissionError(
                f"Guard violation in {context}: split=='test' found in Series."
            )
        if (data == "F3").any():
            raise PermissionError(
                f"Guard violation in {context}: type=='F3' found in Series."
            )
    elif isinstance(data, dict):
        if data.get("split") == "test":
            raise PermissionError(
                f"Guard violation in {context}: dict has split=='test'."
            )
        if data.get("type") == "F3":
            raise PermissionError(
                f"Guard violation in {context}: dict has type=='F3'."
            )
    elif isinstance(data, str):
        if data == "test":
            raise PermissionError(
                f"Guard violation in {context}: string is 'test'."
            )
        if data == "F3":
            raise PermissionError(
                f"Guard violation in {context}: string is 'F3'."
            )


def load_dataset_manifests(
    windows_csv: Path,
    jobs_csv: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """Load real windows and fake jobs for train and val splits only.

    Strictly filters out split == 'test' and type == 'F3'.
    Returns:
        real_items: list of dicts for real windows (train + val)
        fake_items: list of dicts for fake windows (train + val, F1 and F2 only)
        sub_clip_map: dict mapping window_id to subtitle_clipped (0 or 1)
    """
    df_win = pd.read_csv(windows_csv)
    df_jobs = pd.read_csv(jobs_csv)

    sub_clip_map = dict(
        zip(
            df_win["window_id"].astype(str),
            df_win["subtitle_clipped"].astype(int),
            strict=False,
        )
    )

    # Real items
    df_win_clean = df_win[df_win["split"].isin(["train", "val"])].copy()
    real_items: list[dict[str, Any]] = []
    for _, r in df_win_clean.iterrows():
        wid = str(r["window_id"])
        split = str(r["split"])
        spk = str(r["speaker"])
        dur_s = float(r.get("len_s", 30.0))
        check_test_f3_guard({"split": split, "type": "real"}, context="load real items")
        real_items.append({
            "window_id": wid,
            "type": "real",
            "split": split,
            "speaker": spk,
            "len_s": dur_s,
            "file_stem": wid,
        })

    # Fake items: F1 and F2 only, train and val only
    df_jobs_clean = df_jobs[
        df_jobs["type"].isin(["F1", "F2"]) & df_jobs["split"].isin(["train", "val"])
    ].copy()
    fake_items: list[dict[str, Any]] = []
    for _, r in df_jobs_clean.iterrows():
        jid = int(r["job_id"])
        wid = str(r["window_id"])  # source window id
        ftype = str(r["type"])
        split = str(r["split"])
        spk = str(r["speaker"])
        dur_s = float(r.get("len_s", 30.0))
        check_test_f3_guard({"split": split, "type": ftype}, context="load fake items")
        fake_items.append({
            "job_id": jid,
            "window_id": wid,
            "type": ftype,
            "split": split,
            "speaker": spk,
            "len_s": dur_s,
            "file_stem": f"{ftype}__{wid}",
        })

    return real_items, fake_items, sub_clip_map


def compute_b0_scores(
    real_items: list[dict[str, Any]],
    fake_items: list[dict[str, Any]],
    sig_dir: Path,
) -> pd.DataFrame:
    """Compute B0 scores for real, F1, and F2 windows at L in {10, 30}."""
    log.info("Computing B0 scores on %d items...", len(real_items) + len(fake_items))
    rows: list[dict[str, Any]] = []

    all_items = [(it, sig_dir / f"{it['file_stem']}.npz") for it in (real_items + fake_items)]
    for it, npz_path in all_items:
        check_test_f3_guard(it, context="compute B0")
        if not npz_path.exists():
            log.warning("Missing npz file: %s", npz_path)
            continue

        data = load_sig10(npz_path)
        r_sh = data.get("r_shoulder")
        p_on = data.get("pause_onset")
        if r_sh is None or p_on is None:
            continue

        scored = score_window_b0(r_sh, p_on, dur_s=it["len_s"])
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
    check_test_f3_guard(df, context="B0 scores output")
    return df


def compute_dzs_scores(
    real_items: list[dict[str, Any]],
    fake_items: list[dict[str, Any]],
    sig_dir: Path,
    runs_dir: Path,
    seeds: tuple[int, ...] = (42, 43, 44),
    device: str = "cpu",
) -> dict[str, pd.DataFrame]:
    """Compute d-zs scores for seeds 42, 43, 44 and their ensemble mean."""
    import torch

    log.info("Loading SSL checkpoints for seeds %s...", seeds)
    models: dict[int, SSLNet] = {}
    audio_stats: dict[str, float] | None = None

    for s in seeds:
        ckpt_path = runs_dir / f"ssl_pose_sym_s{s}/best_model.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing SSL checkpoint: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=device)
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
    log.info("Computing d-zs scores on %d items across %d seeds...", len(all_items), len(seeds))

    rows_by_seed: dict[int, list[dict[str, Any]]] = {s: [] for s in seeds}

    for idx, it in enumerate(all_items):
        check_test_f3_guard(it, context="compute d-zs")
        npz_path = sig_dir / f"{it['file_stem']}.npz"
        if not npz_path.exists():
            log.warning("Missing npz file: %s", npz_path)
            continue

        a_arr, s_arr = _prepare_arrays(npz_path)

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
                if L_val in (10, 30):
                    rows_by_seed[s].append({
                        "window_id": it["window_id"],
                        "sub_idx": int(sc["sub_idx"]),
                        "L": L_val,
                        "type": it["type"],
                        "split": it["split"],
                        "speaker": it["speaker"],
                        "score": float(sc["score"]),
                    })

        if (idx + 1) % 250 == 0 or (idx + 1) == len(all_items):
            log.info("Processed [%d/%d] items for d-zs scoring", idx + 1, len(all_items))

    result_dfs: dict[str, pd.DataFrame] = {}
    for s in seeds:
        df_s = pd.DataFrame(rows_by_seed[s], columns=SCORE_COLUMNS)
        validate_scores_df(df_s)
        check_test_f3_guard(df_s, context=f"d-zs seed {s} output")
        result_dfs[f"d_zs__ssl_pose_sym_s{s}"] = df_s

    # Compute ensemble: arithmetic mean across the seeds
    df_ens = result_dfs[f"d_zs__ssl_pose_sym_s{seeds[0]}"].copy()
    scores_matrix = np.column_stack(
        [result_dfs[f"d_zs__ssl_pose_sym_s{s}"]["score"].to_numpy() for s in seeds]
    )
    df_ens["score"] = np.mean(scores_matrix, axis=1)
    validate_scores_df(df_ens)
    check_test_f3_guard(df_ens, context="d_zs_ens output")
    result_dfs["d_zs_ens"] = df_ens

    return result_dfs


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
    """Extract summary statistics vector for a given feature group and slice.

    Groups:
    - audio: audio_energy, audio_flatness, speech_mask, pause_mask,
             pause_onset count, pause_duration (26 feats)
    - shoulder: shoulder_resp_l/r, shoulder_broad_l/r (20 feats)
    - quality: motion_energy, corr_lr, side_valid_l/r (20 feats)
    """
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


def compute_control_scores(
    real_items: list[dict[str, Any]],
    fake_items: list[dict[str, Any]],
    sig_dir: Path,
) -> dict[str, pd.DataFrame]:
    """Compute control baseline scores for audio, shoulder, and quality groups.

    Produces:
    - ctrl_audio, ctrl_audio_no776
    - ctrl_shoulder, ctrl_shoulder_no776
    - ctrl_quality, ctrl_quality_no776
    """
    log.info("Extracting control features on real and fake windows...")
    groups = ("audio", "shoulder", "quality")

    units_meta: list[dict[str, Any]] = []
    features_by_group: dict[str, list[np.ndarray]] = {g: [] for g in groups}

    all_items = real_items + fake_items
    for it in all_items:
        check_test_f3_guard(it, context="extract control features")
        npz_p = sig_dir / f"{it['file_stem']}.npz"
        if not npz_p.exists():
            continue
        sig = load_sig10(npz_p)

        # L = 30 (sub_idx 0: 0..300) and L = 10 (sub_idx 0, 1, 2)
        slices = [
            (0, 30, 0, 300),
            (0, 10, 0, 100),
            (1, 10, 100, 200),
            (2, 10, 200, 300),
        ]
        for sub_idx, L_val, s_frame, e_frame in slices:
            meta = {
                "window_id": it["window_id"],
                "sub_idx": sub_idx,
                "L": L_val,
                "type": it["type"],
                "split": it["split"],
                "speaker": it["speaker"],
                "job_id": it.get("job_id"),
                "label": 0 if it["type"] == "real" else 1,
            }
            units_meta.append(meta)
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

            scores = np.zeros(len(units_meta), dtype=float)

            # Fit separate models for L=10 and L=30 on train only
            for target_L in (10, 30):
                train_mask = (splits == "train") & (L_vals == target_L)
                if exclude_776:
                    for i in range(len(units_meta)):
                        if train_mask[i] and job_ids[i] in EXCLUDED_JOBS_776:
                            train_mask[i] = False

                # Strictly guard that val samples are never seen in fit
                assert not np.any(splits[train_mask] == "val"), "Val samples leaked into fit!"
                check_test_f3_guard(
                    pd.Series(splits[train_mask]),
                    context=f"fit {key} L={target_L}",
                )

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

                # Score all units with L == target_L (both train and val)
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

            df_ctrl = pd.DataFrame(score_rows, columns=SCORE_COLUMNS)
            validate_scores_df(df_ctrl)
            check_test_f3_guard(df_ctrl, context=f"{key} output")
            results[key] = df_ctrl

    return results


def evaluate_method_on_val(
    scores_df: pd.DataFrame,
    sub_clip_map: dict[str, int],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate a scores DataFrame on split == 'val' only across all, clean, and subtitle."""
    check_test_f3_guard(scores_df, context="evaluate_method_on_val input")

    subsets = {
        "all": scores_df,
        "clean": scores_df[scores_df["window_id"].map(sub_clip_map) == 0].copy(),
        "subtitle": scores_df[scores_df["window_id"].map(sub_clip_map) == 1].copy(),
    }

    eval_results: dict[str, Any] = {}
    for subset_name, sub_df in subsets.items():
        check_test_f3_guard(sub_df, context=f"evaluate subset {subset_name}")
        eval_results[subset_name] = {}
        for L_val in (10, 30):
            eval_results[subset_name][str(L_val)] = {}
            for target_type, param_type in [
                ("F1", "F1"),
                ("F2", "F2"),
                ("pooled", "pooled_F1_F2"),
            ]:
                res = compute_window_auc(
                    scores_df=sub_df,
                    split="val",
                    fake_type=param_type,
                    L=L_val,
                    n_boot=n_boot,
                    seed=seed,
                    final=False,
                )
                eval_results[subset_name][str(L_val)][target_type] = res

    return eval_results


def build_markdown_report(
    eval_by_method: dict[str, Any],
    h1_m_res: dict[str, Any],
    rule_a_res: dict[str, Any],
    rule_b_res: dict[str, Any],
) -> str:
    """Format validation evaluation results into a clear Markdown document."""
    utc_str = datetime.now(timezone.utc).isoformat()  # noqa: UP017
    lines: list[str] = [
        "# H1 Validation Results (dev rules before any F1/F2 score)",
        "",
        f"- Generated: {utc_str}",
        "- Evaluation split: **val** only (split==test and type==F3 strictly guarded)",
        "- Bootstrap: 2000 speaker resamples, seed 42 (95 % CI)",
        "",
        "## 1. Primary Validation Results (Val, All Windows)",
        "",
        "| Method | L | F1 AUC [95% CI] | F2 AUC [95% CI] | Pooled F1+F2 AUC [95% CI] |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]

    for method, res_dict in eval_by_method.items():
        for L_val in ("10", "30"):
            d10 = res_dict["all"][L_val]
            f1_ci = f"[{d10['F1']['auc_ci_lower']:.4f}, {d10['F1']['auc_ci_upper']:.4f}]"
            f1_str = f"{d10['F1']['auc']:.4f} {f1_ci}"
            f2_ci = f"[{d10['F2']['auc_ci_lower']:.4f}, {d10['F2']['auc_ci_upper']:.4f}]"
            f2_str = f"{d10['F2']['auc']:.4f} {f2_ci}"
            p_ci = f"[{d10['pooled']['auc_ci_lower']:.4f}, {d10['pooled']['auc_ci_upper']:.4f}]"
            p_str = f"{d10['pooled']['auc']:.4f} {p_ci}"
            lines.append(f"| `{method}` | {L_val}s | {f1_str} | {f2_str} | {p_str} |")

    lines.extend([
        "",
        "## 2. Decision Rules & Acceptance Checks",
        "",
        "### H1-M Check",
        "- **Criterion**: `AUC_val(d_zs_ens, pooled, L=10) >= AUC_val(B0, pooled, L=10) + 0.02`",
        f"- `d_zs_ens` Pooled AUC (L=10): **{h1_m_res['auc_d_zs_ens']:.4f}**",
        f"- `B0` Pooled AUC (L=10): **{h1_m_res['auc_b0']:.4f}**",
        f"- Margin (d_zs_ens - B0): **{h1_m_res['diff']:+.4f}** (required: >= +0.0200)",
        f"- Verdict: **{'PASS' if h1_m_res['passed'] else 'FAIL'}**",
        "",
        "### Rule (a) Quality-Only Control Check (val, L=10)",
        "- **Criterion**: If Quality-only AUC > 0.60 for F1 or F2, quality channels are "
        "excluded from M's attention branch in Phase 4.",
        f"- `ctrl_quality` (all train jobs): F1 AUC = **{rule_a_res['f1_auc']:.4f}**, "
        f"F2 AUC = **{rule_a_res['f2_auc']:.4f}**",
        f"- `ctrl_quality_no776`: F1 AUC = **{rule_a_res['no776']['f1_auc']:.4f}**, "
        f"F2 AUC = **{rule_a_res['no776']['f2_auc']:.4f}**",
        f"- Verdict: **{'EXCLUDED' if rule_a_res['excluded'] else 'RETAINED'}**",
        "",
        "### Rule (b) Audio-Only Control Check (val, L=10)",
        "- **Criterion**: If Audio-only F2 AUC > 0.60, F2 results are flagged 'audio-assisted' "
        "(report-only).",
        f"- `ctrl_audio` (all train jobs): F2 AUC = **{rule_b_res['f2_auc']:.4f}**",
        f"- `ctrl_audio_no776`: F2 AUC = **{rule_b_res['no776']['f2_auc']:.4f}**",
        f"- Verdict: **{'FLAGGED as audio-assisted' if rule_b_res['flagged'] else 'NOT FLAGGED'}**",
        "",
        "## 3. Clean vs. Subtitle Window Subsets (Report-Only)",
        "",
        "| Method | L | Clean Pooled AUC | Subtitle Pooled AUC |",
        "| :--- | :---: | :---: | :---: |",
    ])

    for method, res_dict in eval_by_method.items():
        for L_val in ("10", "30"):
            clean_auc = res_dict["clean"][L_val]["pooled"]["auc"]
            sub_auc = res_dict["subtitle"][L_val]["pooled"]["auc"]
            lines.append(f"| `{method}` | {L_val}s | {clean_auc:.4f} | {sub_auc:.4f} |")

    return "\n".join(lines) + "\n"


def run_h1_val(
    out_dir: Path,
    sig_dir: Path,
    windows_csv: Path,
    jobs_csv: Path,
    runs_dir: Path,
    n_boot: int = 2000,
    seed: int = 42,
    device: str = "cpu",
    force: bool = False,
) -> dict[str, Any]:
    """Execute complete H1 validation pipeline."""
    scores_out_dir = out_dir / "scores"
    scores_out_dir.mkdir(parents=True, exist_ok=True)

    real_items, fake_items, sub_clip_map = load_dataset_manifests(windows_csv, jobs_csv)
    log.info(
        "Loaded manifests: %d real windows, %d fake jobs (train+val only)",
        len(real_items),
        len(fake_items),
    )

    all_score_dfs: dict[str, pd.DataFrame] = {}

    # 1. B0 scoring
    b0_csv = scores_out_dir / "b0.csv"
    if b0_csv.exists() and not force:
        log.info("Loading existing B0 scores from %s", b0_csv)
        b0_df = pd.read_csv(b0_csv)
        validate_scores_df(b0_df)
    else:
        b0_df = compute_b0_scores(real_items, fake_items, sig_dir)
        b0_df.to_csv(b0_csv, index=False)
        log.info("Wrote %d B0 score rows to %s", len(b0_df), b0_csv)
    all_score_dfs["b0"] = b0_df

    # 2. d-zs scoring (s42, s43, s44, d_zs_ens)
    dzs_seeds = (42, 43, 44)
    dzs_names = [f"d_zs__ssl_pose_sym_s{s}" for s in dzs_seeds] + ["d_zs_ens"]
    all_dzs_exist = all((scores_out_dir / f"{name}.csv").exists() for name in dzs_names)

    if all_dzs_exist and not force:
        log.info("Loading existing d-zs scores from %s", scores_out_dir)
        for name in dzs_names:
            df = pd.read_csv(scores_out_dir / f"{name}.csv")
            validate_scores_df(df)
            all_score_dfs[name] = df
    else:
        dzs_dfs = compute_dzs_scores(
            real_items,
            fake_items,
            sig_dir,
            runs_dir,
            seeds=dzs_seeds,
            device=device,
        )
        for name, df in dzs_dfs.items():
            df.to_csv(scores_out_dir / f"{name}.csv", index=False)
            log.info("Wrote %d d-zs rows to %s", len(df), scores_out_dir / f"{name}.csv")
            all_score_dfs[name] = df

    # 3. Control models
    ctrl_names = [
        "ctrl_audio",
        "ctrl_audio_no776",
        "ctrl_shoulder",
        "ctrl_shoulder_no776",
        "ctrl_quality",
        "ctrl_quality_no776",
    ]
    all_ctrl_exist = all((scores_out_dir / f"{name}.csv").exists() for name in ctrl_names)

    if all_ctrl_exist and not force:
        log.info("Loading existing control scores from %s", scores_out_dir)
        for name in ctrl_names:
            df = pd.read_csv(scores_out_dir / f"{name}.csv")
            validate_scores_df(df)
            all_score_dfs[name] = df
    else:
        ctrl_dfs = compute_control_scores(real_items, fake_items, sig_dir)
        for name, df in ctrl_dfs.items():
            df.to_csv(scores_out_dir / f"{name}.csv", index=False)
            log.info("Wrote %d control rows to %s", len(df), scores_out_dir / f"{name}.csv")
            all_score_dfs[name] = df

    # 4. Evaluation on val only
    log.info("Evaluating all methods on val split...")
    eval_by_method: dict[str, Any] = {}
    for name, df in all_score_dfs.items():
        check_test_f3_guard(df, context=f"evaluate {name}")
        eval_by_method[name] = evaluate_method_on_val(
            scores_df=df,
            sub_clip_map=sub_clip_map,
            n_boot=n_boot,
            seed=seed,
        )

    # 5. Acceptance checks
    auc_dzs_ens_10 = eval_by_method["d_zs_ens"]["all"]["10"]["pooled"]["auc"]
    auc_b0_10 = eval_by_method["b0"]["all"]["10"]["pooled"]["auc"]
    diff_h1_m = auc_dzs_ens_10 - auc_b0_10
    h1_m_pass = bool(diff_h1_m >= 0.02)

    q_f1 = eval_by_method["ctrl_quality"]["all"]["10"]["F1"]["auc"]
    q_f2 = eval_by_method["ctrl_quality"]["all"]["10"]["F2"]["auc"]
    q_f1_no776 = eval_by_method["ctrl_quality_no776"]["all"]["10"]["F1"]["auc"]
    q_f2_no776 = eval_by_method["ctrl_quality_no776"]["all"]["10"]["F2"]["auc"]
    rule_a_excluded = bool(q_f1 > 0.60 or q_f2 > 0.60)

    a_f2 = eval_by_method["ctrl_audio"]["all"]["10"]["F2"]["auc"]
    a_f2_no776 = eval_by_method["ctrl_audio_no776"]["all"]["10"]["F2"]["auc"]
    rule_b_flagged = bool(a_f2 > 0.60)

    h1_m_res = {
        "passed": h1_m_pass,
        "auc_d_zs_ens": round(auc_dzs_ens_10, 4),
        "auc_b0": round(auc_b0_10, 4),
        "diff": round(diff_h1_m, 4),
        "threshold": 0.02,
    }

    rule_a_res = {
        "excluded": rule_a_excluded,
        "f1_auc": round(q_f1, 4),
        "f2_auc": round(q_f2, 4),
        "threshold": 0.60,
        "no776": {
            "f1_auc": round(q_f1_no776, 4),
            "f2_auc": round(q_f2_no776, 4),
            "excluded": bool(q_f1_no776 > 0.60 or q_f2_no776 > 0.60),
        },
    }

    rule_b_res = {
        "flagged": rule_b_flagged,
        "f2_auc": round(a_f2, 4),
        "threshold": 0.60,
        "no776": {
            "f2_auc": round(a_f2_no776, 4),
            "flagged": bool(a_f2_no776 > 0.60),
        },
    }

    results_data = {
        "created_utc": datetime.now(timezone.utc).isoformat(),  # noqa: UP017
        "n_boot": n_boot,
        "seed": seed,
        "h1_m_check": h1_m_res,
        "rule_a_check": rule_a_res,
        "rule_b_check": rule_b_res,
        "eval_by_method": eval_by_method,
    }

    results_json = out_dir / "results.json"
    with open(results_json, "w", encoding="utf-8") as f:
        json.dump(results_data, f, indent=2)
    log.info("Saved validation results to %s", results_json)

    md_report = build_markdown_report(eval_by_method, h1_m_res, rule_a_res, rule_b_res)
    results_md = out_dir / "results.md"
    with open(results_md, "w", encoding="utf-8") as f:
        f.write(md_report)
    log.info("Saved markdown report to %s", results_md)

    print("\n" + "=" * 60)
    print("=== H1 VALIDATION SUMMARY ===")
    print("=" * 60)
    print(
        f"H1-M Check: {'PASS' if h1_m_pass else 'FAIL'} "
        f"(d_zs_ens={auc_dzs_ens_10:.4f}, B0={auc_b0_10:.4f}, margin={diff_h1_m:+.4f} "
        f"vs threshold +0.02)"
    )
    print(
        f"Rule (a) Quality-Only Control: {'EXCLUDED' if rule_a_excluded else 'RETAINED'} "
        f"(F1={q_f1:.4f}, F2={q_f2:.4f} vs threshold 0.60) "
        f"[no776: F1={q_f1_no776:.4f}, F2={q_f2_no776:.4f}]"
    )
    flag_str = "FLAGGED (audio-assisted)" if rule_b_flagged else "NOT FLAGGED"
    print(
        f"Rule (b) Audio-Only Control: {flag_str} "
        f"(F2={a_f2:.4f} vs threshold 0.60) "
        f"[no776: F2={a_f2_no776:.4f}]"
    )
    print("=" * 60 + "\n")

    return results_data


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="H1 Validation & Control Evaluation")
    parser.add_argument("--out-dir", type=Path, default=repo_root / "outputs/h1/out_b4a/h1val")
    parser.add_argument("--sig-dir", type=Path, default=repo_root / "outputs/h1/out_b4a/sig10_pose")
    parser.add_argument("--windows-csv", type=Path, default=repo_root / "outputs/h1/windows.csv")
    parser.add_argument("--jobs-csv", type=Path, default=repo_root / "outputs/h1/jobs.csv")
    parser.add_argument("--runs-dir", type=Path, default=repo_root / "outputs/h1/out_b4a/runs")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    run_h1_val(
        out_dir=args.out_dir,
        sig_dir=args.sig_dir,
        windows_csv=args.windows_csv,
        jobs_csv=args.jobs_csv,
        runs_dir=args.runs_dir,
        n_boot=args.n_boot,
        seed=args.seed,
        device=args.device,
        force=args.force,
    )


if __name__ == "__main__":
    main()
