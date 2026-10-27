"""Feature-based learned baseline A for respiratory consistency detection (PLAN_04 §6).

Extracts 13 physiological and coupling features per (sub)window from 10 Hz signals:
1. B0-style S at lags 0.5-2.0 s, 1.0-3.0 s, and 0.0-1.0 s
2. Cross-correlation peak and lag between audio_energy and r_shoulder within ±2 s
3. Mean coherence 0.1-0.7 Hz (scipy.signal.coherence)
4. Event-triggered mean peak and latency of r_shoulder after pause onsets
5. Event count
6. Pause-duration mean and std
7. Motion energy mean
8. Unexplained rises: count of r_shoulder upward peaks (> 1 robust SD)
   with no pause onset in the preceding 2 s

Classifier: LightGBM (fixed params: n_estimators 300, learning_rate 0.05,
num_leaves 15, min_child_samples 20, subsample 0.8, colsample_bytree 0.8, seed 42).
Fallback: LogisticRegression with StandardScaler if lightgbm is unavailable.
Trained on train only (real vs F1+F2), separate models for L=10 and L=30.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.signal
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

try:
    import lightgbm as lgb  # type: ignore[import-untyped]

    HAS_LIGHTGBM = True
except ImportError:
    lgb = None
    HAS_LIGHTGBM = False

from respsync.h1eval import SCORE_COLUMNS, check_test_split_guard, validate_scores_df
from respsync.sig10 import load_sig10

log = logging.getLogger(__name__)

FEATURE_NAMES: tuple[str, ...] = (
    "b0_s_05_20",
    "b0_s_10_30",
    "b0_s_00_10",
    "xcorr_peak",
    "xcorr_lag",
    "mean_coherence",
    "event_peak",
    "event_latency",
    "event_count",
    "pause_dur_mean",
    "pause_dur_std",
    "motion_energy_mean",
    "unexplained_rises",
)


def compute_window_features(
    audio_energy: np.ndarray,
    r_shoulder: np.ndarray,
    pause_onset: np.ndarray,
    pause_duration: np.ndarray,
    motion_energy: np.ndarray,
    rate_hz: int = 10,
) -> dict[str, float]:
    """Extract the 13 baseline features for a single (sub)window at rate_hz (10 Hz).

    Parameters
    ----------
    audio_energy : np.ndarray
        1D array of log-energy (dB relative to floor).
    r_shoulder : np.ndarray
        1D array of upward shoulder displacement (10 Hz).
    pause_onset : np.ndarray
        1D binary impulse array (1.0 at pause onset).
    pause_duration : np.ndarray
        1D array of pause durations in seconds.
    motion_energy : np.ndarray
        1D array of shoulder motion energy.
    rate_hz : int
        Sample rate in Hz (default 10).

    Returns
    -------
    dict[str, float]
        Dictionary with all 13 named features.
    """
    T = len(r_shoulder)
    if T == 0:
        return {k: 0.0 for k in FEATURE_NAMES}

    # 1. B0-style S at lags 0.5-2, 1-3, 0-1 s
    onset_indices = np.where(pause_onset > 0.5)[0].tolist()

    def _mean_event_response(pre_s: tuple[float, float], post_s: tuple[float, float]) -> float:
        pre_steps = (int(round(pre_s[0] * rate_hz)), int(round(pre_s[1] * rate_hz)))
        post_steps = (int(round(post_s[0] * rate_hz)), int(round(post_s[1] * rate_hz)))
        s_vals = []
        for ev in onset_indices:
            p_start, p_end = ev + pre_steps[0], ev + pre_steps[1]
            q_start, q_end = ev + post_steps[0], ev + post_steps[1]
            if p_start >= 0 and q_end <= T:
                pre_seg = r_shoulder[p_start:p_end]
                post_seg = r_shoulder[q_start:q_end]
                if len(pre_seg) > 0 and len(post_seg) > 0:
                    s_vals.append(float(np.mean(post_seg) - np.mean(pre_seg)))
        return float(np.mean(s_vals)) if s_vals else 0.0

    b0_s_05_20 = _mean_event_response((-1.0, 0.0), (0.5, 2.0))
    b0_s_10_30 = _mean_event_response((-1.0, 0.0), (1.0, 3.0))
    b0_s_00_10 = _mean_event_response((-1.0, 0.0), (0.0, 1.0))

    # 2. Cross-correlation peak and lag within ±2 s
    max_lag_steps = int(2.0 * rate_hz)  # 20 steps
    ae_std = float(np.std(audio_energy))
    rs_std = float(np.std(r_shoulder))
    if ae_std > 1e-6 and rs_std > 1e-6 and T > max_lag_steps:
        ae_norm = (audio_energy - np.mean(audio_energy)) / ae_std
        rs_norm = (r_shoulder - np.mean(r_shoulder)) / rs_std
        lags_range = range(-max_lag_steps, max_lag_steps + 1)
        xcorr_vals = []
        for lag in lags_range:
            if lag >= 0:
                seg_a = ae_norm[: T - lag]
                seg_r = rs_norm[lag:]
            else:
                seg_a = ae_norm[-lag:]
                seg_r = rs_norm[: T + lag]
            corr = float(np.mean(seg_a * seg_r)) if len(seg_a) > 0 else 0.0
            xcorr_vals.append(corr)

        best_idx = int(np.argmax(xcorr_vals))
        xcorr_peak = float(xcorr_vals[best_idx])
        xcorr_lag = float(list(lags_range)[best_idx]) / float(rate_hz)
    else:
        xcorr_peak = 0.0
        xcorr_lag = 0.0

    # 3. Mean coherence 0.1-0.7 Hz (scipy.signal.coherence)
    if T >= 16:
        nperseg = min(T, 64)
        try:
            freqs, c_xy = scipy.signal.coherence(
                audio_energy, r_shoulder, fs=float(rate_hz), nperseg=nperseg
            )
            band_mask = (freqs >= 0.1) & (freqs <= 0.7)
            mean_coherence = float(np.nanmean(c_xy[band_mask])) if band_mask.any() else 0.0
        except Exception:
            mean_coherence = 0.0
    else:
        mean_coherence = 0.0

    # 4. Event-triggered mean peak and latency of r_shoulder after pause onsets (within 2 s)
    post_window_len = int(2.0 * rate_hz)  # 20 steps
    peaks_after_onset = []
    lats_after_onset = []
    for ev in onset_indices:
        ev_post = r_shoulder[ev : min(T, ev + post_window_len)]
        if len(ev_post) > 0:
            rel_peak_idx = int(np.argmax(ev_post))
            peaks_after_onset.append(float(ev_post[rel_peak_idx]))
            lats_after_onset.append(float(rel_peak_idx) / float(rate_hz))

    event_peak = float(np.mean(peaks_after_onset)) if peaks_after_onset else 0.0
    event_latency = float(np.mean(lats_after_onset)) if lats_after_onset else 0.0

    # 5. Event count
    event_count = float(len(onset_indices))

    # 6. Pause-duration mean and std
    if onset_indices:
        durs = [float(pause_duration[ev]) for ev in onset_indices if ev < len(pause_duration)]
        pause_dur_mean = float(np.mean(durs)) if durs else 0.0
        pause_dur_std = float(np.std(durs)) if len(durs) > 1 else 0.0
    else:
        pause_dur_mean = 0.0
        pause_dur_std = 0.0

    # 7. Motion energy mean
    motion_energy_mean = float(np.mean(motion_energy)) if len(motion_energy) > 0 else 0.0

    # 8. Unexplained rises: r_shoulder peaks (> 1 robust SD) with no pause onset in preceding 2 s
    q75 = float(np.percentile(r_shoulder, 75))
    q25 = float(np.percentile(r_shoulder, 25))
    iqr = q75 - q25
    robust_sd = iqr / 1.349 if iqr > 1e-4 else float(np.std(r_shoulder))
    height_thr = float(np.median(r_shoulder) + max(robust_sd, 1e-4))

    unexplained_rises = 0.0
    if T >= 5:
        peaks, _ = scipy.signal.find_peaks(r_shoulder, height=height_thr)
        preceding_window = int(2.0 * rate_hz)
        for p_idx in peaks:
            w_start = max(0, p_idx - preceding_window)
            if not np.any(pause_onset[w_start:p_idx] > 0.5):
                unexplained_rises += 1.0

    return {
        "b0_s_05_20": b0_s_05_20,
        "b0_s_10_30": b0_s_10_30,
        "b0_s_00_10": b0_s_00_10,
        "xcorr_peak": xcorr_peak,
        "xcorr_lag": xcorr_lag,
        "mean_coherence": mean_coherence,
        "event_peak": event_peak,
        "event_latency": event_latency,
        "event_count": event_count,
        "pause_dur_mean": pause_dur_mean,
        "pause_dur_std": pause_dur_std,
        "motion_energy_mean": motion_energy_mean,
        "unexplained_rises": unexplained_rises,
    }


def extract_features_from_sig10(
    sig: dict[str, Any],
    dur_s: float = 30.0,
    rate_hz: int = 10,
) -> list[dict[str, Any]]:
    """Extract features for full window (L=30 or 15) and 10 s thirds.

    Returns a list of records:
    - L=30, sub_idx=0
    - L=10, sub_idx=0, 1, 2
    """
    audio_energy = sig["audio_energy"].astype(np.float32)
    r_shoulder = sig["r_shoulder"].astype(np.float32)
    pause_onset = sig["pause_onset"].astype(np.float32)
    pause_duration = sig["pause_duration"].astype(np.float32)
    motion_energy = sig["motion_energy"].astype(np.float32)

    T = len(r_shoulder)
    results: list[dict[str, Any]] = []

    # 1. Full window
    L_full = int(dur_s)
    feats_full = compute_window_features(
        audio_energy, r_shoulder, pause_onset, pause_duration, motion_energy, rate_hz=rate_hz
    )
    results.append({
        "sub_idx": 0,
        "L": L_full,
        "features": feats_full,
    })

    # 2. 10 s thirds for 30 s windows
    if dur_s >= 30.0 and T >= 300:
        for sub_i in range(3):
            t0 = sub_i * 100
            t1 = t0 + 100
            feats_third = compute_window_features(
                audio_energy[t0:t1],
                r_shoulder[t0:t1],
                pause_onset[t0:t1],
                pause_duration[t0:t1],
                motion_energy[t0:t1],
                rate_hz=rate_hz,
            )
            results.append({
                "sub_idx": sub_i,
                "L": 10,
                "features": feats_third,
            })
    if dur_s >= 30.0 and T >= 150:
        feats_15 = compute_window_features(
            audio_energy[:150],
            r_shoulder[:150],
            pause_onset[:150],
            pause_duration[:150],
            motion_energy[:150],
            rate_hz=rate_hz,
        )
        results.append({
            "sub_idx": 0,
            "L": 15,
            "features": feats_15,
        })
    elif dur_s == 15.0 and T >= 100:
        # First 10 s
        feats_10 = compute_window_features(
            audio_energy[:100],
            r_shoulder[:100],
            pause_onset[:100],
            pause_duration[:100],
            motion_energy[:100],
            rate_hz=rate_hz,
        )
        results.append({
            "sub_idx": 0,
            "L": 10,
            "features": feats_10,
        })

    return results


class BaselineAClassifier:
    """Wrapper supporting LightGBM and falling back to LogisticRegression."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.use_lightgbm = HAS_LIGHTGBM
        if self.use_lightgbm:
            self.model = lgb.LGBMClassifier(
                n_estimators=300,
                learning_rate=0.05,
                num_leaves=15,
                min_child_samples=20,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=random_state,
                verbose=-1,
            )
            self.scaler = None
        else:
            log.info("LightGBM not available; falling back to LogisticRegression.")
            self.scaler = StandardScaler()
            self.model = LogisticRegression(
                random_state=random_state,
                max_iter=1000,
                class_weight="balanced",
            )

    def fit(self, X: np.ndarray, y: np.ndarray) -> BaselineAClassifier:
        if self.scaler is not None:
            X = self.scaler.fit_transform(X)
        self.model.fit(X, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return probability of fake (class 1)."""
        if self.scaler is not None:
            X = self.scaler.transform(X)
        probs = self.model.predict_proba(X)
        return probs[:, 1]


def train_and_score_baseline_a(
    real_items: list[dict[str, Any]],
    fake_items: list[dict[str, Any]],
    sig_dir: str | Path,
    out_scores_csv: str | Path,
    random_state: int = 42,
    target_Ls: tuple[int, ...] = (10, 30),
    final: bool = False,
) -> pd.DataFrame:
    """Extract features, train separate models for target_Ls on train, score splits.

    Strict guard: test split and F3 rows are forbidden unless final=True.
    """
    sig_p = Path(sig_dir)
    out_p = Path(out_scores_csv)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    all_items = real_items + fake_items

    # 1. Feature extraction for all items
    rows: list[dict[str, Any]] = []
    log.info("Extracting Baseline A features for %d items...", len(all_items))

    for it in all_items:
        check_test_split_guard(it["split"], final=final)
        if it.get("type") == "F3" and not (final and it.get("split") == "test"):
            raise PermissionError("Type F3 is strictly guarded.")

        npz_p = sig_p / f"{it['file_stem']}.npz"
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
    if df_feats.empty:
        raise ValueError("No features extracted for Baseline A")

    feature_cols = list(FEATURE_NAMES)
    score_rows: list[dict[str, Any]] = []

    # 2. Train and score separate models for target_Ls
    for target_L in target_Ls:
        df_l = df_feats[df_feats["L"] == target_L].copy()
        if df_l.empty:
            continue

        # Train set: train real vs train fake (F1 + F2)
        train_mask = df_l["split"] == "train"
        df_train = df_l[train_mask]

        # Verify training never sees val
        assert not (df_train["split"] == "val").any(), "Fit saw val split!"
        assert not (df_train["split"] == "test").any(), "Fit saw test split!"

        X_train = df_train[feature_cols].to_numpy(dtype=np.float32)
        y_train = df_train["label"].to_numpy(dtype=int)

        # Replace any NaNs
        X_train = np.nan_to_num(X_train, nan=0.0)

        clf = BaselineAClassifier(random_state=random_state)
        clf.fit(X_train, y_train)

        # Score both train and val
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
    df_scores.to_csv(out_p, index=False)
    log.info("Saved Baseline A scores to %s (%d rows)", out_p, len(df_scores))
    return df_scores
