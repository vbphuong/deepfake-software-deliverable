"""Statistical coupling analysis and hypothesis testing for H0.

Implements PLAN_02b §6.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

log = logging.getLogger(__name__)


def compute_event_response(
    r: np.ndarray,
    onset_idx: int,
    rate_hz: int = 10,
    pre_s: tuple[float, float] = (-1.0, 0.0),
    post_s: tuple[float, float] = (0.5, 2.0),
) -> float | None:
    """Compute event response S(t) = mean r[t+0.5, t+2.0] - mean r[t-1.0, t] (§6.2).

    Parameters
    ----------
    r : np.ndarray
        Respiration signal at rate_hz.
    onset_idx : int
        Event onset index in r.
    rate_hz : int
        Sampling frequency in Hz (default 10 Hz).
    pre_s : tuple[float, float]
        Pre-window interval in seconds (default -1.0 to 0.0).
    post_s : tuple[float, float]
        Post-window interval in seconds (default 0.5 to 2.0).

    Returns
    -------
    float | None
        Event response S(t), or None if window exceeds signal bounds or contains NaN.
    """
    pre_start = onset_idx + int(round(pre_s[0] * rate_hz))
    pre_end = onset_idx + int(round(pre_s[1] * rate_hz))

    post_start = onset_idx + int(round(post_s[0] * rate_hz))
    post_end = onset_idx + int(round(post_s[1] * rate_hz))

    if pre_start < 0 or post_end > len(r):
        return None

    pre_win = r[pre_start:pre_end]
    post_win = r[post_start:post_end]

    if len(pre_win) == 0 or len(post_win) == 0:
        return None

    if np.isnan(pre_win).any() or np.isnan(post_win).any():
        return None

    return float(np.mean(post_win) - np.mean(pre_win))


def generate_derangement(n: int, rng: np.random.Generator) -> np.ndarray:
    """Generate a random derangement (permutation with no fixed points) of size n.

    Parameters
    ----------
    n : int
        Number of items.
    rng : np.random.Generator
        Random number generator.

    Returns
    -------
    np.ndarray
        Array of indices of length n where perm[i] != i for all i.
    """
    if n <= 1:
        raise ValueError(f"Cannot generate derangement for n={n}")

    # Standard rejection sampling for random derangement
    orig = np.arange(n)
    while True:
        perm = rng.permutation(n)
        if not np.any(perm == orig):
            return perm


def compute_h0_permutation_test(
    speakers_data: list[dict[str, Any]],
    motion_key: str = "r_shoulder",
    n_perm: int = 10000,
    seed: int = 42,
    signal_key: str | None = None,
) -> dict[str, Any]:
    """Speaker-level H0 permutation test against derangements (§6.3, Amendment 07 §3).

    Parameters
    ----------
    speakers_data : list[dict]
        Each dict has 'speaker', motion_key (1D float32), 'events' (list of onset indices).
    motion_key : str
        Key for motion signal (default 'r_shoulder').
    n_perm : int
        Number of random derangements (default 10,000).
    seed : int
        RNG seed.
    signal_key : str, optional
        Alias for motion_key (backwards compatibility).

    Returns
    -------
    dict
        'p_value', 'effect_size', 'T_real', 'mean_null_T', 'std_null_T',
        'n_speakers', 'valid_speakers_count', 'null_T'.
    """
    if signal_key is not None:
        motion_key = signal_key

    rng = np.random.default_rng(seed)

    # 1. Filter events: keep only events valid on speaker's own signal (Amendment 07 §3.2)
    valid_spks = []
    s_real = []

    for i, spk in enumerate(speakers_data):
        r = spk[motion_key]
        evs = spk.get("events", [])
        valid_evs = []
        real_scores = []
        for onset_idx in evs:
            s_val = compute_event_response(r, onset_idx)
            if s_val is not None:
                valid_evs.append(onset_idx)
                real_scores.append(s_val)

        if valid_evs:
            s_real.append(float(np.mean(real_scores)))
            valid_spks.append({
                "speaker": spk.get("speaker", f"spk_{i}"),
                "r": r,
                "valid_events": valid_evs,
            })

    n_valid = len(valid_spks)
    if n_valid < 2:
        return {
            "p_value": 1.0,
            "effect_size": 0.0,
            "T_real": 0.0,
            "mean_null_T": 0.0,
            "std_null_T": 1e-8,
            "n_speakers": len(speakers_data),
            "valid_speakers_count": n_valid,
            "null_T": np.zeros(0, dtype=np.float32),
        }

    T_real = float(np.mean(s_real))

    # 2. Null derangements
    null_T = np.zeros(n_perm, dtype=np.float32)

    for p in range(n_perm):
        perm_scores = []
        # If a derangement yields no valid speaker, redraw derangement (Amendment 07 §3.2)
        for _ in range(50):
            perm = generate_derangement(n_valid, rng)
            perm_scores = []

            for idx_i, idx_pi in enumerate(perm):
                orig_spk = valid_spks[idx_i]
                surr_spk = valid_spks[idx_pi]

                r_surr = surr_spk["r"]
                # Use same list of valid events as in T_real
                evs = orig_spk["valid_events"]

                surr_scores = []
                for onset_idx in evs:
                    s_val = compute_event_response(r_surr, onset_idx)
                    if s_val is not None:
                        surr_scores.append(s_val)

                if surr_scores:
                    perm_scores.append(float(np.mean(surr_scores)))

            if perm_scores:
                break

        if perm_scores:
            null_T[p] = float(np.mean(perm_scores))
        else:
            null_T[p] = 0.0

    p_val = float((1 + np.sum(null_T >= T_real)) / (1 + n_perm))
    mean_null = float(np.mean(null_T))
    std_null = float(np.std(null_T)) + 1e-8
    effect_size = float((T_real - mean_null) / std_null)

    return {
        "p_value": p_val,
        "effect_size": effect_size,
        "T_real": T_real,
        "mean_null_T": mean_null,
        "std_null_T": std_null,
        "n_speakers": len(speakers_data),
        "valid_speakers_count": n_valid,
        "null_T": null_T,
    }


def compute_window_study(
    subsegments_data: list[dict[str, Any]],
    windows_s: list[int] = (4, 8, 15, 30),
    n_boot: int = 2000,
    seed: int = 42,
    motion_key: str = "r_shoulder",
) -> dict[str, Any]:
    """Window-length study over L in windows_s (§6.4, Amendment 07 §3).

    Parameters
    ----------
    subsegments_data : list[dict]
        Each dict has 'speaker', 'sub_id', motion_key (10 Hz), 'events' (onset indices).
    windows_s : list[int]
        Window lengths to evaluate (default [4, 8, 15, 30]).
    n_boot : int
        Number of bootstrap iterations over speakers (default 2,000).
    seed : int
        RNG seed.
    motion_key : str
        Motion signal key (default 'r_shoulder').

    Returns
    -------
    dict
        Results per L: coverage1, coverage2, auc, auc_ci_lower, auc_ci_upper, and L_min.
    """
    rng = np.random.default_rng(seed)
    rate_hz = 10
    results_by_L: dict[int, dict[str, float]] = {}

    speakers = sorted(list({s["speaker"] for s in subsegments_data}))

    for L in windows_s:
        L_samples = L * rate_hz
        real_window_scores = []
        surr_window_scores = []
        window_speakers = []

        total_windows = 0
        windows_cov1 = 0
        windows_cov2 = 0
        n_drops = 0

        for seg in subsegments_data:
            spk = seg["speaker"]
            r = seg[motion_key]
            evs = set(seg.get("events", []))
            n_w = len(r) // L_samples

            for w_idx in range(n_w):
                total_windows += 1
                w_start = w_idx * L_samples
                w_end = w_start + L_samples

                # Events strictly contained in window
                w_evs = [
                    ev for ev in evs
                    if (w_start + int(1.0 * rate_hz)) <= ev <= (w_end - int(2.0 * rate_hz))
                ]
                if len(w_evs) >= 1:
                    windows_cov1 += 1
                if len(w_evs) >= 2:
                    windows_cov2 += 1

                if w_evs:
                    scores = [
                        compute_event_response(r, ev)
                        for ev in w_evs
                    ]
                    valid_scores = [s for s in scores if s is not None]
                    if valid_scores:
                        real_score = float(np.mean(valid_scores))

                        # Pick a surrogate (sub-)segment of another speaker (seed)
                        # whose length >= w_end and where at least one event is valid;
                        # try up to 20 draws; if none, drop the pair.
                        other_spks = [s for s in speakers if s != spk]
                        surrogate_found = False
                        surr_score = None

                        if other_spks:
                            for _ in range(20):
                                surr_spk_name = rng.choice(other_spks)
                                surr_segs = [
                                    s for s in subsegments_data if s["speaker"] == surr_spk_name
                                ]
                                if not surr_segs:
                                    continue
                                # Choose among all of that speaker's sub-segments
                                cand_sub = surr_segs[rng.integers(len(surr_segs))]
                                surr_r = cand_sub[motion_key]
                                if len(surr_r) >= w_end:
                                    s_surr_win = [
                                        compute_event_response(surr_r, ev)
                                        for ev in w_evs
                                    ]
                                    v_surr = [s for s in s_surr_win if s is not None]
                                    if len(v_surr) >= 1:
                                        surr_score = float(np.mean(v_surr))
                                        surrogate_found = True
                                        break

                        if surrogate_found and surr_score is not None:
                            real_window_scores.append(real_score)
                            surr_window_scores.append(surr_score)
                            window_speakers.append(spk)
                        else:
                            n_drops += 1

        cov1 = windows_cov1 / max(1, total_windows)
        cov2 = windows_cov2 / max(1, total_windows)

        if len(real_window_scores) >= 10 and len(set(real_window_scores)) > 1:
            y_true = np.array([1] * len(real_window_scores) + [0] * len(surr_window_scores))
            y_pred = np.array(real_window_scores + surr_window_scores)
            auc = float(roc_auc_score(y_true, y_pred))

            # Bootstrap over speakers
            boot_aucs = []
            spk_arr = np.array(window_speakers)
            uniq_spks = np.unique(spk_arr)

            for _ in range(n_boot):
                sampled_spks = rng.choice(uniq_spks, size=len(uniq_spks), replace=True)
                boot_idx = []
                for s in sampled_spks:
                    boot_idx.extend(np.where(spk_arr == s)[0])
                if len(boot_idx) > 5:
                    b_real = [real_window_scores[k] for k in boot_idx]
                    b_surr = [surr_window_scores[k] for k in boot_idx]
                    by_true = np.array([1] * len(b_real) + [0] * len(b_surr))
                    by_pred = np.array(b_real + b_surr)
                    try:
                        b_auc = roc_auc_score(by_true, by_pred)
                        boot_aucs.append(b_auc)
                    except ValueError:
                        pass

            ci_low = float(np.percentile(boot_aucs, 2.5)) if boot_aucs else auc
            ci_high = float(np.percentile(boot_aucs, 97.5)) if boot_aucs else auc
        else:
            auc = 0.5
            ci_low = 0.5
            ci_high = 0.5

        results_by_L[L] = {
            "coverage1": round(cov1, 4),
            "coverage2": round(cov2, 4),
            "auc": round(auc, 4),
            "auc_ci_lower": round(ci_low, 4),
            "auc_ci_upper": round(ci_high, 4),
            "drops": n_drops,
        }

    # L_min = smallest L with AUC >= 0.60, CI lower bound > 0.50, coverage1 >= 0.50
    L_min = None
    for L in sorted(windows_s):
        r = results_by_L[L]
        if r["auc"] >= 0.60 and r["auc_ci_lower"] > 0.50 and r["coverage1"] >= 0.50:
            L_min = L
            break

    return {
        "by_L": results_by_L,
        "L_min": L_min,
    }


def extract_pause_events(
    speech_mask: np.ndarray,
    breath_onsets_s: list[float] | np.ndarray,
    pause_dur_s: tuple[float, float] = (0.25, 2.0),
    hop_s: float = 0.010,
    rate_hz: int = 10,
) -> list[int]:
    """Find pause event onset indices from speech mask (Amendment 06 §2.1).

    Pause events are non-speech runs (speech_mask == 0) of duration in pause_dur_s
    that contain no detected breath candidates. Event time = run start.

    Parameters
    ----------
    speech_mask : np.ndarray
        Per-frame binary mask (1 = speech, 0 = non-speech) at hop_s.
    breath_onsets_s : list[float] or np.ndarray
        Detected breath candidate onset timestamps in seconds.
    pause_dur_s : tuple[float, float]
        Allowed pause duration range [min_s, max_s] (default (0.25, 2.0)).
    hop_s : float
        Hop size in seconds for speech mask (default 0.010 s).
    rate_hz : int
        Sample rate of motion signals in Hz (default 10 Hz).

    Returns
    -------
    list[int]
        Pause event indices at rate_hz.
    """
    n_frames = len(speech_mask)
    if n_frames == 0:
        return []

    pause_indices: list[int] = []
    in_pause = False
    start_frame = 0

    for i in range(n_frames):
        if speech_mask[i] == 0:
            if not in_pause:
                in_pause = True
                start_frame = i
        else:
            if in_pause:
                in_pause = False
                end_frame = i
                dur_s = (end_frame - start_frame) * hop_s
                if pause_dur_s[0] <= dur_s <= pause_dur_s[1]:
                    t_start = start_frame * hop_s
                    t_end = end_frame * hop_s
                    has_breath = any(t_start <= b <= t_end for b in breath_onsets_s)
                    if not has_breath:
                        pause_indices.append(int(round(t_start * rate_hz)))

    if in_pause:
        end_frame = n_frames
        dur_s = (end_frame - start_frame) * hop_s
        if pause_dur_s[0] <= dur_s <= pause_dur_s[1]:
            t_start = start_frame * hop_s
            t_end = end_frame * hop_s
            has_breath = any(t_start <= b <= t_end for b in breath_onsets_s)
            if not has_breath:
                pause_indices.append(int(round(t_start * rate_hz)))

    return pause_indices


def compute_breath_specificity_gate(
    speakers_data: list[dict[str, Any]],
    motion_key: str = "r_head",
    min_events: int = 3,
    min_speakers: int = 30,
    alpha: float = 0.05,
    n_perm: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute breath-specificity gate via sign-flip permutation (Amendment 06 §2.1).

    Parameters
    ----------
    speakers_data : list[dict]
        Each dict has 'speaker', motion_key, 'events' (breath onset indices),
        and 'pause_events' (pause onset indices).
    motion_key : str
        Motion signal key to evaluate ('r_head' or 'r_shoulder').
    min_events : int
        Minimum valid events of each type required per qualifying speaker (default 3).
    min_speakers : int
        Minimum qualifying speakers required (default 30).
    alpha : float
        One-sided significance threshold (default 0.05).
    n_perm : int
        Number of sign-flip permutations (default 10,000).
    seed : int
        RNG seed for reproducibility.

    Returns
    -------
    dict
        D, p_value, n_qualifying_speakers, gate_passed, status ("passed", "failed", "inconclusive"),
        B_mean, P_mean.
    """
    rng = np.random.default_rng(seed)

    diffs: list[float] = []
    b_means: list[float] = []
    p_means: list[float] = []

    for spk in speakers_data:
        r = spk.get(motion_key)
        if r is None:
            continue
        ev_b = spk.get("events", [])
        ev_p = spk.get("pause_events", [])

        # Valid breath responses
        s_b = [compute_event_response(r, ev) for ev in ev_b]
        v_b = [s for s in s_b if s is not None]

        # Valid pause responses
        s_p = [compute_event_response(r, ev) for ev in ev_p]
        v_p = [s for s in s_p if s is not None]

        if len(v_b) >= min_events and len(v_p) >= min_events:
            b_val = float(np.mean(v_b))
            p_val = float(np.mean(v_p))
            b_means.append(b_val)
            p_means.append(p_val)
            diffs.append(b_val - p_val)

    n_qual = len(diffs)
    b_overall = float(np.mean(b_means)) if b_means else 0.0
    p_overall = float(np.mean(p_means)) if p_means else 0.0

    if n_qual < min_speakers:
        d_val = float(np.mean(diffs)) if diffs else 0.0
        return {
            "D": round(d_val, 6),
            "p_value": 1.0,
            "n_qualifying_speakers": n_qual,
            "gate_passed": False,
            "status": "inconclusive",
            "B_mean": round(b_overall, 6),
            "P_mean": round(p_overall, 6),
        }

    diff_arr = np.array(diffs, dtype=np.float64)
    D = float(np.mean(diff_arr))

    # Sign-flip permutation test
    null_D = np.zeros(n_perm, dtype=np.float64)
    for p in range(n_perm):
        flips = rng.choice([-1.0, 1.0], size=n_qual)
        null_D[p] = float(np.mean(flips * diff_arr))

    # One-sided p-value: probability null_D >= D
    p_val = float((1 + np.sum(null_D >= D)) / (1 + n_perm))
    gate_passed = bool(D > 0 and p_val < alpha)
    status = "passed" if gate_passed else "failed"

    return {
        "D": round(D, 6),
        "p_value": round(p_val, 6),
        "n_qualifying_speakers": n_qual,
        "gate_passed": gate_passed,
        "status": status,
        "B_mean": round(b_overall, 6),
        "P_mean": round(p_overall, 6),
    }


def holm_pass(
    pvals: dict[str, float],
    alpha: float = 0.01,
    m: int = 2,
) -> dict[str, bool]:
    """Holm step-down procedure for multiple testing (Amendment 07 §2).

    Parameters
    ----------
    pvals : dict[str, float]
        Dictionary of hypothesis names to p-values, e.g. {"H0-S": p_s, "H0-H": p_h}.
    alpha : float
        Family-wise error rate (default 0.01).
    m : int
        Number of tests in family (default 2).

    Returns
    -------
    dict[str, bool]
        Mapping from hypothesis name to pass/fail boolean.
    """
    # Sort hypotheses by p-value ascending; tie-break: H0-S first
    sorted_hyps = sorted(
        pvals.keys(),
        key=lambda k: (pvals[k], 0 if k == "H0-S" else 1),
    )

    results = {k: False for k in pvals}
    family_m = max(m, len(sorted_hyps))

    for j, hyp in enumerate(sorted_hyps, start=1):
        thr = alpha / float(family_m - j + 1)
        if pvals[hyp] < thr:
            results[hyp] = True
        else:
            break

    return results


def compute_within_speaker_study(
    subsegments_data: list[dict[str, Any]],
    windows_s: list[int] = (8, 10, 15, 30),
    n_boot: int = 2000,
    seed: int = 42,
    motion_key: str = "r_shoulder",
) -> dict[str, Any]:
    """Window study with within-speaker audio swap (PLAN_03 §A5, Gate G2).

    Events of window a are scored on the video of window b of the SAME speaker,
    with |a - b| >= 2 windows apart.

    Parameters
    ----------
    subsegments_data : list[dict]
        Each dict has 'speaker', 'sub_id', motion_key (10 Hz), 'events' (onset indices).
    windows_s : list[int]
        Window lengths in seconds to evaluate (default [8, 10, 15, 30]).
    n_boot : int
        Number of bootstrap iterations over speakers (default 2,000).
    seed : int
        RNG seed.
    motion_key : str
        Motion signal key (default 'r_shoulder').

    Returns
    -------
    dict
        Results per L: coverage1, coverage2, auc, auc_ci_lower, auc_ci_upper, n_pairs, drops.
    """
    rng = np.random.default_rng(seed)
    rate_hz = 10
    results_by_L: dict[int, dict[str, Any]] = {}

    # Group subsegments by speaker
    by_spk: dict[str, list[dict[str, Any]]] = {}
    for s in subsegments_data:
        by_spk.setdefault(s["speaker"], []).append(s)

    for L in windows_s:
        L_samples = L * rate_hz
        real_window_scores: list[float] = []
        surr_window_scores: list[float] = []
        window_speakers: list[str] = []

        total_windows = 0
        windows_cov1 = 0
        windows_cov2 = 0
        n_drops = 0

        for spk, segs in by_spk.items():
            # Gather all windows for this speaker across subsegments
            spk_windows = []
            for seg in segs:
                r = seg[motion_key]
                evs = set(seg.get("events", []))
                n_w = len(r) // L_samples

                for w_idx in range(n_w):
                    total_windows += 1
                    w_start = w_idx * L_samples
                    w_end = w_start + L_samples

                    w_evs = [
                        ev for ev in evs
                        if (w_start + int(1.0 * rate_hz)) <= ev <= (w_end - int(2.0 * rate_hz))
                    ]
                    if len(w_evs) >= 1:
                        windows_cov1 += 1
                    if len(w_evs) >= 2:
                        windows_cov2 += 1

                    spk_windows.append({
                        "r": r,
                        "w_start": w_start,
                        "w_end": w_end,
                        "w_evs": w_evs,
                    })

            K = len(spk_windows)
            if K < 3:
                # Cannot pick b with |a - b| >= 2
                continue

            for a_idx, wa in enumerate(spk_windows):
                if not wa["w_evs"]:
                    continue

                scores = [compute_event_response(wa["r"], ev) for ev in wa["w_evs"]]
                valid_scores = [s for s in scores if s is not None]
                if not valid_scores:
                    continue

                real_score = float(np.mean(valid_scores))

                # Candidate surrogate windows b from SAME speaker with |a - b| >= 2
                cand_b = [b for b in range(K) if abs(a_idx - b) >= 2]
                if not cand_b:
                    n_drops += 1
                    continue

                surrogate_found = False
                surr_score = None

                for _ in range(20):
                    b_idx = int(rng.choice(cand_b))
                    wb = spk_windows[b_idx]

                    s_surr_win = []
                    for ev in wa["w_evs"]:
                        tau = ev - wa["w_start"]
                        ev_b = wb["w_start"] + tau
                        s_val = compute_event_response(wb["r"], ev_b)
                        if s_val is not None:
                            s_surr_win.append(s_val)

                    if s_surr_win:
                        surr_score = float(np.mean(s_surr_win))
                        surrogate_found = True
                        break

                if surrogate_found and surr_score is not None:
                    real_window_scores.append(real_score)
                    surr_window_scores.append(surr_score)
                    window_speakers.append(spk)
                else:
                    n_drops += 1

        cov1 = windows_cov1 / max(1, total_windows)
        cov2 = windows_cov2 / max(1, total_windows)

        if len(real_window_scores) >= 10 and len(set(real_window_scores)) > 1:
            y_true = np.array([1] * len(real_window_scores) + [0] * len(surr_window_scores))
            y_pred = np.array(real_window_scores + surr_window_scores)
            auc = float(roc_auc_score(y_true, y_pred))

            # Bootstrap over speakers
            boot_aucs = []
            spk_arr = np.array(window_speakers)
            uniq_spks = np.unique(spk_arr)

            for _ in range(n_boot):
                sampled_spks = rng.choice(uniq_spks, size=len(uniq_spks), replace=True)
                boot_idx = []
                for s in sampled_spks:
                    boot_idx.extend(np.where(spk_arr == s)[0])
                if len(boot_idx) > 5:
                    b_real = [real_window_scores[k] for k in boot_idx]
                    b_surr = [surr_window_scores[k] for k in boot_idx]
                    by_true = np.array([1] * len(b_real) + [0] * len(b_surr))
                    by_pred = np.array(b_real + b_surr)
                    try:
                        b_auc = roc_auc_score(by_true, by_pred)
                        boot_aucs.append(b_auc)
                    except ValueError:
                        pass

            ci_low = float(np.percentile(boot_aucs, 2.5)) if boot_aucs else auc
            ci_high = float(np.percentile(boot_aucs, 97.5)) if boot_aucs else auc
        else:
            auc = 0.5
            ci_low = 0.5
            ci_high = 0.5

        results_by_L[int(L)] = {
            "coverage1": round(cov1, 4),
            "coverage2": round(cov2, 4),
            "auc": round(auc, 4),
            "auc_ci_lower": round(ci_low, 4),
            "auc_ci_upper": round(ci_high, 4),
            "n_pairs": len(real_window_scores),
            "drops": n_drops,
        }

    return {"by_L": results_by_L}

