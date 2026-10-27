"""H1 evaluation harness, score contract, B0 scoring, and statistical bootstrap (PLAN_04 §4).

Implements:
- Score contract validation (window_id, sub_idx, L, type, split, speaker, score)
- B0 scorer (frozen H0 response S per window and 10 s thirds, score = -S)
- Test-split guard (refuses on split == 'test' unless final=True)
- Window AUC per type x L x split with speaker-bootstrap CI (2000 resamples)
- Paired bootstrap of delta-AUC
- Logistic-regression fusion fitted on val
- Markdown table and JSON reporting
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from respsync.coupling import compute_event_response

log = logging.getLogger(__name__)

SCORE_COLUMNS: tuple[str, ...] = (
    "window_id",
    "sub_idx",
    "L",
    "type",
    "split",
    "speaker",
    "score",
)


def validate_scores_df(df: pd.DataFrame) -> None:
    """Validate that DataFrame conforms to the H1 score contract."""
    missing = set(SCORE_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Scores DataFrame missing required columns: {sorted(missing)}")


def check_test_split_guard(split_val: str | pd.Series | pd.DataFrame, final: bool = False) -> None:
    """Raise PermissionError if split is or contains 'test' when final is False."""
    if final:
        return
    if isinstance(split_val, str):
        if split_val == "test":
            raise PermissionError(
                "Evaluation on split 'test' is prohibited without --final (Phase 6 only)."
            )
    elif isinstance(split_val, pd.Series):
        if (split_val == "test").any():
            raise PermissionError(
                "Evaluation on split 'test' is prohibited without --final (Phase 6 only)."
            )
    elif isinstance(split_val, pd.DataFrame):
        if "split" in split_val.columns and (split_val["split"] == "test").any():
            raise PermissionError(
                "Evaluation on split 'test' is prohibited without --final (Phase 6 only)."
            )


def score_window_b0(
    r_shoulder: np.ndarray,
    pause_onset: np.ndarray,
    rate_hz: int = 10,
    dur_s: float = 30.0,
) -> list[dict[str, Any]]:
    """Compute B0 scores for L=30 s and L=10 s thirds from cached 10 Hz channels.

    Parameters
    ----------
    r_shoulder : np.ndarray
        Common-mode shoulder signal at rate_hz.
    pause_onset : np.ndarray
        Pause-onset impulse at rate_hz (1.0 at onset, else 0.0).
    rate_hz : int
        Sample rate in Hz (default 10).
    dur_s : float
        Window duration in seconds (default 30.0).

    Returns
    -------
    list[dict[str, Any]]
        List of score dicts: [{'sub_idx': 0, 'L': 30, 'score': ...}, ...].
        Neutral score when no valid pause events exist: S = 0.0, score = -S = 0.0.
    """
    results: list[dict[str, Any]] = []
    # Identify all onset step indices
    event_steps = np.where(pause_onset > 0.5)[0].tolist()

    # 1. Full window (L = 30 if dur_s >= 30, else dur_s)
    L_full = int(dur_s)
    full_samples = len(r_shoulder)
    pre_pad = int(1.0 * rate_hz)
    post_pad = int(2.0 * rate_hz)

    w_evs_full = [
        ev for ev in event_steps if pre_pad <= ev <= (full_samples - post_pad)
    ]
    scores_full = [compute_event_response(r_shoulder, ev, rate_hz=rate_hz) for ev in w_evs_full]
    valid_full = [s for s in scores_full if s is not None]

    if valid_full:
        s_val = float(np.mean(valid_full))
    else:
        s_val = 0.0  # Neutral score (no valid events)

    results.append({
        "sub_idx": 0,
        "L": L_full,
        "score": -s_val,  # Higher = more fake
        "n_events": len(valid_full),
    })

    # 2. 15 s first half (for dur_s >= 30)
    if dur_s >= 30.0:
        w_evs_15 = [
            ev for ev in event_steps
            if pre_pad <= ev <= (15 * rate_hz - post_pad)
        ]
        scores_15 = [
            compute_event_response(r_shoulder, ev, rate_hz=rate_hz)
            for ev in w_evs_15
        ]
        valid_15 = [s for s in scores_15 if s is not None]
        s_15 = float(np.mean(valid_15)) if valid_15 else 0.0
        results.append({
            "sub_idx": 0,
            "L": 15,
            "score": -s_15,
            "n_events": len(valid_15),
        })

    # 3. 10 s thirds (for dur_s >= 30)
    if dur_s >= 30.0:
        third_len_s = 10
        third_samples = third_len_s * rate_hz
        for sub_i in range(3):
            w_start = sub_i * third_samples
            w_end = w_start + third_samples
            w_evs_third = [
                ev for ev in event_steps
                if (w_start + pre_pad) <= ev <= (w_end - post_pad)
            ]
            scores_third = [
                compute_event_response(r_shoulder, ev, rate_hz=rate_hz)
                for ev in w_evs_third
            ]
            valid_third = [s for s in scores_third if s is not None]
            if valid_third:
                s_third = float(np.mean(valid_third))
            else:
                s_third = 0.0  # Neutral score
            results.append({
                "sub_idx": sub_i,
                "L": 10,
                "score": -s_third,
                "n_events": len(valid_third),
            })
    elif dur_s == 15.0:
        # F3 window: L=15 and L=10 (first 10s)
        w_evs_10 = [
            ev for ev in event_steps
            if pre_pad <= ev <= (10 * rate_hz - post_pad)
        ]
        scores_10 = [compute_event_response(r_shoulder, ev, rate_hz=rate_hz) for ev in w_evs_10]
        valid_10 = [s for s in scores_10 if s is not None]
        s_10 = float(np.mean(valid_10)) if valid_10 else 0.0
        results.append({
            "sub_idx": 0,
            "L": 10,
            "score": -s_10,
            "n_events": len(valid_10),
        })

    return results


def compute_window_auc(
    scores_df: pd.DataFrame,
    split: str,
    fake_type: str,
    L: int,
    n_boot: int = 2000,
    seed: int = 42,
    final: bool = False,
    f3_paired: bool = False,
) -> dict[str, Any]:
    """Compute window ROC AUC and speaker-bootstrap 95% CI.

    Parameters
    ----------
    scores_df : pd.DataFrame
        DataFrame conforming to SCORE_COLUMNS.
    split : str
        Split to evaluate ('train', 'val', or 'test').
    fake_type : str
        Fake type to evaluate ('F1', 'F2', 'F3', 'S-within', 'S-cross', or pooled).
    L : int
        Window length in seconds (10, 15, or 30).
    n_boot : int
        Number of bootstrap iterations over speakers (default 2000).
    seed : int
        RNG seed.
    final : bool
        If False, refuses to compute on split == 'test'.
    f3_paired : bool
        If True, restricts comparison real rows for F3 to the paired source windows.
        If False (default, PRIMARY), uses all real test windows at L=15 or L=10 (sub_idx 0).

    Returns
    -------
    dict[str, Any]
        Results dict with auc, auc_ci_lower, auc_ci_upper, n_real, n_fake, n_speakers.
    """
    check_test_split_guard(split, final=final)
    validate_scores_df(scores_df)

    sub = scores_df[(scores_df["split"] == split) & (scores_df["L"] == L)].copy()
    if sub.empty:
        return {
            "auc": 0.5,
            "auc_ci_lower": 0.5,
            "auc_ci_upper": 0.5,
            "n_real": 0,
            "n_fake": 0,
            "n_speakers": 0,
        }

    real_mask = sub["type"] == "real"
    if fake_type == "pooled_F1_F2":
        fake_mask = sub["type"].isin(["F1", "F2"])
    elif fake_type == "pooled_surrogates":
        fake_mask = sub["type"].isin(["S-within", "S-cross"])
    else:
        fake_mask = sub["type"] == fake_type

    real_df = sub[real_mask].copy()
    fake_df = sub[fake_mask].copy()

    # For F3 evaluation, comparison real rows must use L=15 and first-10 s (sub_idx 0)
    if fake_type == "F3":
        if L == 10:
            real_df = real_df[real_df["sub_idx"] == 0]
        if f3_paired:
            f3_source_wids = {
                wid[:-len("__w15")] if wid.endswith("__w15") else wid
                for wid in fake_df["window_id"]
            }
            if any(wid in f3_source_wids for wid in real_df["window_id"]):
                real_df = real_df[real_df["window_id"].isin(f3_source_wids)]

    if real_df.empty or fake_df.empty:
        return {
            "auc": 0.5,
            "auc_ci_lower": 0.5,
            "auc_ci_upper": 0.5,
            "n_real": len(real_df),
            "n_fake": len(fake_df),
            "n_speakers": 0,
        }

    eval_df = pd.concat([real_df.assign(label=0), fake_df.assign(label=1)], ignore_index=True)
    y_true = eval_df["label"].to_numpy(dtype=int)
    y_pred = eval_df["score"].to_numpy(dtype=float)

    try:
        point_auc = float(roc_auc_score(y_true, y_pred))
    except ValueError:
        point_auc = 0.5

    # Speaker-clustered bootstrap
    speakers = eval_df["speaker"].unique()
    n_spks = len(speakers)
    if n_spks < 2:
        return {
            "auc": round(point_auc, 4),
            "auc_ci_lower": round(point_auc, 4),
            "auc_ci_upper": round(point_auc, 4),
            "n_real": len(real_df),
            "n_fake": len(fake_df),
            "n_speakers": n_spks,
        }

    rng = np.random.default_rng(seed)
    boot_aucs: list[float] = []

    spk_series = eval_df["speaker"].to_numpy()
    spk_to_idx = {s: np.where(spk_series == s)[0] for s in speakers}

    for _ in range(n_boot):
        sample_spks = rng.choice(speakers, size=n_spks, replace=True)
        idx_list = [spk_to_idx[s] for s in sample_spks]
        b_idx = np.concatenate(idx_list) if idx_list else np.array([], dtype=int)

        b_true = y_true[b_idx]
        b_pred = y_pred[b_idx]

        if len(np.unique(b_true)) > 1:
            try:
                b_auc = roc_auc_score(b_true, b_pred)
                boot_aucs.append(float(b_auc))
            except ValueError:
                pass

    if boot_aucs:
        ci_low = float(np.percentile(boot_aucs, 2.5))
        ci_high = float(np.percentile(boot_aucs, 97.5))
    else:
        ci_low = point_auc
        ci_high = point_auc

    return {
        "auc": round(point_auc, 4),
        "auc_ci_lower": round(ci_low, 4),
        "auc_ci_upper": round(ci_high, 4),
        "n_real": len(real_df),
        "n_fake": len(fake_df),
        "n_speakers": n_spks,
    }


def compute_paired_delta_auc(
    scores_df_a: pd.DataFrame,
    scores_df_b: pd.DataFrame,
    split: str,
    fake_type: str,
    L: int,
    n_boot: int = 2000,
    seed: int = 42,
    final: bool = False,
    f3_paired: bool = False,
) -> dict[str, Any]:
    """Compute paired Delta-AUC (AUC_a - AUC_b) with speaker-bootstrap CI."""
    check_test_split_guard(split, final=final)

    merge_cols = ["window_id", "sub_idx", "L", "type", "split", "speaker"]
    merged = pd.merge(
        scores_df_a, scores_df_b, on=merge_cols, suffixes=("_a", "_b")
    )

    sub = merged[(merged["split"] == split) & (merged["L"] == L)].copy()
    if sub.empty:
        return {"delta_auc": 0.0, "ci_lower": 0.0, "ci_upper": 0.0, "ci_above_zero": False}

    real_mask = sub["type"] == "real"
    if fake_type == "pooled_F1_F2":
        fake_mask = sub["type"].isin(["F1", "F2"])
    elif fake_type == "pooled_surrogates":
        fake_mask = sub["type"].isin(["S-within", "S-cross"])
    else:
        fake_mask = sub["type"] == fake_type

    real_df = sub[real_mask].copy()
    fake_df = sub[fake_mask].copy()

    # For F3 evaluation, comparison real rows must use L=15 and first-10 s (sub_idx 0)
    if fake_type == "F3":
        if L == 10:
            real_df = real_df[real_df["sub_idx"] == 0]
        if f3_paired:
            f3_source_wids = {
                wid[:-len("__w15")] if wid.endswith("__w15") else wid
                for wid in fake_df["window_id"]
            }
            if any(wid in f3_source_wids for wid in real_df["window_id"]):
                real_df = real_df[real_df["window_id"].isin(f3_source_wids)]

    if real_df.empty or fake_df.empty:
        return {"delta_auc": 0.0, "ci_lower": 0.0, "ci_upper": 0.0, "ci_above_zero": False}

    eval_df = pd.concat([real_df.assign(label=0), fake_df.assign(label=1)], ignore_index=True)
    y_true = eval_df["label"].to_numpy(dtype=int)
    pred_a = eval_df["score_a"].to_numpy(dtype=float)
    pred_b = eval_df["score_b"].to_numpy(dtype=float)

    auc_a = float(roc_auc_score(y_true, pred_a))
    auc_b = float(roc_auc_score(y_true, pred_b))
    delta_auc = auc_a - auc_b

    speakers = eval_df["speaker"].unique()
    n_spks = len(speakers)
    rng = np.random.default_rng(seed)
    spk_series = eval_df["speaker"].to_numpy()
    spk_to_idx = {s: np.where(spk_series == s)[0] for s in speakers}

    boot_deltas: list[float] = []
    for _ in range(n_boot):
        sample_spks = rng.choice(speakers, size=n_spks, replace=True)
        idx_list = [spk_to_idx[s] for s in sample_spks]
        b_idx = np.concatenate(idx_list) if idx_list else np.array([], dtype=int)

        b_true = y_true[b_idx]
        if len(np.unique(b_true)) > 1:
            try:
                ba = float(roc_auc_score(b_true, pred_a[b_idx]))
                bb = float(roc_auc_score(b_true, pred_b[b_idx]))
                boot_deltas.append(ba - bb)
            except ValueError:
                pass

    if boot_deltas:
        ci_low = float(np.percentile(boot_deltas, 2.5))
        ci_high = float(np.percentile(boot_deltas, 97.5))
    else:
        ci_low = delta_auc
        ci_high = delta_auc

    return {
        "delta_auc": round(delta_auc, 4),
        "ci_lower": round(ci_low, 4),
        "ci_upper": round(ci_high, 4),
        "ci_above_zero": bool(ci_low > 0),
    }


def fit_predict_fusion(
    val_scores_a: pd.DataFrame,
    val_scores_b: pd.DataFrame,
    target_scores_a: pd.DataFrame,
    target_scores_b: pd.DataFrame,
    L: int = 10,
    final: bool = False,
) -> pd.DataFrame:
    """Fit logistic-regression fusion on val scores, predict on target split."""
    merge_cols = ["window_id", "sub_idx", "L", "type", "split", "speaker"]

    val_merged = pd.merge(val_scores_a, val_scores_b, on=merge_cols, suffixes=("_a", "_b"))
    val_sub = val_merged[(val_merged["split"] == "val") & (val_merged["L"] == L)].copy()

    val_sub["label"] = (val_sub["type"] != "real").astype(int)
    X_val = val_sub[["score_a", "score_b"]].to_numpy()
    y_val = val_sub["label"].to_numpy()

    clf = LogisticRegression(random_state=42)
    clf.fit(X_val, y_val)

    target_merged = pd.merge(
        target_scores_a, target_scores_b, on=merge_cols, suffixes=("_a", "_b")
    )
    target_sub = target_merged[target_merged["L"] == L].copy()
    check_test_split_guard(target_sub["split"], final=final)

    X_tgt = target_sub[["score_a", "score_b"]].to_numpy()
    probs = clf.predict_proba(X_tgt)[:, 1]

    fusion_df = target_sub[merge_cols].copy()
    fusion_df["score"] = probs
    return fusion_df


def format_markdown_table(eval_data: list[dict[str, Any]]) -> str:
    """Format evaluation results into a clean GitHub Flavored Markdown table."""
    headers = [
        "Method",
        "Split",
        "Type",
        "L (s)",
        "AUC",
        "95% CI",
        "N (Real / Fake)",
        "Speakers",
    ]
    rows = []
    for d in eval_data:
        ci_str = f"[{d.get('auc_ci_lower', 0.5):.2f}, {d.get('auc_ci_upper', 0.5):.2f}]"
        n_str = f"{d.get('n_real', 0)} / {d.get('n_fake', 0)}"
        rows.append([
            str(d.get("method", "B0")),
            str(d.get("split", "")),
            str(d.get("type", "")),
            str(d.get("L", "")),
            f"{d.get('auc', 0.5):.4f}",
            ci_str,
            n_str,
            str(d.get("n_speakers", "")),
        ])

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(r) + " |")

    return "\n".join(lines)
