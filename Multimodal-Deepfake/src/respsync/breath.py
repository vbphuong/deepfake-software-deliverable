"""Audio breath detection: speech mask, energy, spectral features, and breath events.

Implements PLAN_02b §4.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d


def extract_audio_features(
    audio: np.ndarray,
    sr: int = 16000,
    frame_len_s: float = 0.025,
    hop_s: float = 0.010,
) -> dict[str, np.ndarray]:
    """Compute per-frame acoustic features for breath detection (§4.1).

    Parameters
    ----------
    audio : np.ndarray
        Mono 16 kHz audio samples (float32).
    sr : int
        Audio sampling rate (default 16000 Hz).
    frame_len_s : float
        Frame length in seconds (default 25 ms).
    hop_s : float
        Hop size in seconds (default 10 ms).

    Returns
    -------
    dict[str, np.ndarray]
        Features: 'E' (log energy dB), 'F' (spectral flatness), 'C' (spectral centroid Hz),
        'N' (noise floor scalar), 'hop_s', 'n_frames'.
    """
    frame_len = int(round(frame_len_s * sr))
    hop_len = int(round(hop_s * sr))

    if len(audio) < frame_len:
        # Pad to at least one frame
        audio = np.pad(audio, (0, frame_len - len(audio)))

    n_frames = 1 + (len(audio) - frame_len) // hop_len

    # Window function
    window = np.hanning(frame_len).astype(np.float32)

    E = np.zeros(n_frames, dtype=np.float32)
    F = np.zeros(n_frames, dtype=np.float32)
    C = np.zeros(n_frames, dtype=np.float32)

    # Frequency bins for centroid
    freqs = np.fft.rfftfreq(frame_len, d=1.0 / sr)

    eps = 1e-12

    for i in range(n_frames):
        start = i * hop_len
        frame = audio[start : start + frame_len] * window

        # Energy in dB: 10 * log10(mean(frame^2) + eps)
        mean_sq = np.mean(frame**2) + eps
        E[i] = 10.0 * np.log10(mean_sq)

        # FFT power spectrum
        fft_mag = np.abs(np.fft.rfft(frame))
        power = fft_mag**2 + eps

        # Spectral flatness: geometric mean / arithmetic mean
        log_power = np.log(power)
        geom_mean = np.exp(np.mean(log_power))
        arith_mean = np.mean(power)
        F[i] = geom_mean / (arith_mean + eps)

        # Spectral centroid: sum(freq * power) / sum(power)
        C[i] = np.sum(freqs * power) / (np.sum(power) + eps)

    # Noise floor N: 10th percentile of E over the segment
    N = float(np.percentile(E, 10))

    return {
        "E": E,
        "F": F,
        "C": C,
        "N": N,
        "hop_s": hop_s,
        "n_frames": n_frames,
    }


def compute_speech_mask(
    E: np.ndarray,
    N: float,
    speech_db: float = 15.0,
    hop_s: float = 0.010,
) -> np.ndarray:
    """Compute speech mask using energy hysteresis, gap-filling, and run-pruning (§4.2).

    Parameters
    ----------
    E : np.ndarray
        Per-frame log energy (dB).
    N : float
        Noise floor (dB).
    speech_db : float
        Threshold above noise floor for speech ON (dB).
    hop_s : float
        Hop size in seconds.

    Returns
    -------
    np.ndarray
        uint8 mask where 1 = speech, 0 = non-speech.
    """
    on_thr = N + speech_db
    off_thr = N + (speech_db - 3.0)

    n_frames = len(E)
    mask = np.zeros(n_frames, dtype=np.uint8)

    # Hysteresis
    in_speech = False
    for i in range(n_frames):
        if not in_speech:
            if E[i] >= on_thr:
                in_speech = True
                mask[i] = 1
        else:
            if E[i] >= off_thr:
                mask[i] = 1
            else:
                in_speech = False
                mask[i] = 0

    # Fill non-speech gaps < 0.1 s
    max_gap_frames = int(round(0.1 / hop_s))
    i = 0
    while i < n_frames:
        if mask[i] == 0:
            start = i
            while i < n_frames and mask[i] == 0:
                i += 1
            end = i
            gap_len = end - start
            # If gap is bounded by speech on both sides and shorter than threshold
            if start > 0 and end < n_frames and gap_len < max_gap_frames:
                mask[start:end] = 1
        else:
            i += 1

    # Drop speech runs < 0.15 s
    min_speech_frames = int(round(0.15 / hop_s))
    i = 0
    while i < n_frames:
        if mask[i] == 1:
            start = i
            while i < n_frames and mask[i] == 1:
                i += 1
            end = i
            run_len = end - start
            if run_len < min_speech_frames:
                mask[start:end] = 0
        else:
            i += 1

    return mask


def detect_breath_events(
    E: np.ndarray,
    F: np.ndarray,
    speech_mask: np.ndarray,
    N: float,
    params: dict[str, float] | None = None,
    hop_s: float = 0.010,
) -> tuple[np.ndarray, list[dict]]:
    """Detect breath event candidates and compute per-frame breath prob (§4.3).

    Parameters
    ----------
    E : np.ndarray
        Per-frame log energy (dB).
    F : np.ndarray
        Per-frame spectral flatness.
    speech_mask : np.ndarray
        uint8 speech mask (1 = speech, 0 = non-speech).
    N : float
        Noise floor (dB).
    params : dict | None
        Detector parameters: speech_db, low_db, flat_thr, min_dur, max_dur.
    hop_s : float
        Hop size in seconds.

    Returns
    -------
    tuple[np.ndarray, list[dict]]
        - audio_breath_prob: float16 array of shape (T,)
        - events: list of dicts with keys 'onset_s', 'duration_s', 'score'
    """
    if params is None:
        params = {
            "speech_db": 15.0,
            "low_db": 6.0,
            "flat_thr": 0.3,
            "min_dur": 0.15,
            "max_dur": 0.8,
        }

    speech_db = float(params.get("speech_db", 15.0))
    low_db = float(params.get("low_db", 6.0))
    flat_thr = float(params.get("flat_thr", 0.3))
    min_dur = float(params.get("min_dur", 0.15))
    max_dur = float(params.get("max_dur", 0.8))

    min_frames = max(1, int(round(min_dur / hop_s)))
    max_frames = int(round(max_dur / hop_s))

    n_frames = len(E)
    breath_prob = np.zeros(n_frames, dtype=np.float32)
    events: list[dict] = []

    # Find consecutive frames matching candidate conditions:
    # non-speech AND N + low_db < E < N + speech_db AND F > flat_thr
    qualifying = (
        (speech_mask == 0)
        & (E > (N + low_db))
        & (E < (N + speech_db))
        & (F > flat_thr)
    )

    i = 0
    while i < n_frames:
        if qualifying[i]:
            start = i
            while i < n_frames and qualifying[i]:
                i += 1
            end = i
            dur_frames = end - start

            if min_frames <= dur_frames <= max_frames:
                # Inside candidate: linear combination of normalised E and F
                cand_E = E[start:end]
                cand_F = F[start:end]

                e_range = max(1e-6, speech_db - low_db)
                norm_E = np.clip((cand_E - (N + low_db)) / e_range, 0.0, 1.0)

                f_range = max(1e-6, 1.0 - flat_thr)
                norm_F = np.clip((cand_F - flat_thr) / f_range, 0.0, 1.0)

                score = np.clip(0.5 * norm_E + 0.5 * norm_F, 0.0, 1.0)
                breath_prob[start:end] = score

                mean_score = float(np.mean(score))
                onset_s = round(start * hop_s, 4)
                duration_s = round(dur_frames * hop_s, 4)

                events.append({
                    "onset_s": onset_s,
                    "duration_s": duration_s,
                    "score": round(mean_score, 4),
                })
        else:
            i += 1

    return breath_prob.astype(np.float16), events


def detect_pause_events(
    E: np.ndarray,
    N: float,
    k_db: float,
    smooth_frames: int,
    min_s: float,
    max_s: float,
    hop_s: float = 0.010,
    fill_s: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Detect breath events as pause onsets (PLAN_02b Amendment 08 §1).

    Parameters
    ----------
    E : np.ndarray
        Per-frame log energy (dB).
    N : float
        Noise floor in dB (10th percentile of E).
    k_db : float
        Threshold above noise floor for quiet frames: quiet = E_s < N + k_db.
    smooth_frames : int
        Centred moving average window size (1 = none).
    min_s : float
        Minimum pause duration in seconds.
    max_s : float
        Maximum pause duration in seconds.
    hop_s : float
        Hop size in seconds (default 0.010 s).
    fill_s : float
        Speech runs shorter than fill_s bounded by quiet are set to quiet (default 0.05 s).

    Returns
    -------
    tuple[np.ndarray, np.ndarray, list[dict]]
        - audio_speech_mask: uint8 array (1 = speech, 0 = quiet).
        - audio_breath_prob: float16 array (1.0 inside accepted pause runs, else 0).
        - events: list of dicts with keys 'onset_s', 'duration_s', 'score'.
    """
    n_frames = len(E)
    if n_frames == 0:
        return (
            np.zeros(0, dtype=np.uint8),
            np.zeros(0, dtype=np.float16),
            [],
        )

    # 1. Centred moving average of E over smooth_frames (edge-replicating)
    if smooth_frames <= 1:
        E_s = E.astype(np.float32)
    else:
        E_s = uniform_filter1d(E.astype(np.float32), size=smooth_frames, mode="nearest")

    # 2. Quiet frames: quiet = E_s < N + k_db
    quiet = (E_s < (N + k_db)).copy()

    # 3. Speech runs shorter than fill_s that lie between quiet frames are set to quiet
    fill_frames = int(round(fill_s / hop_s))
    if fill_frames > 0:
        i = 0
        while i < n_frames:
            if not quiet[i]:
                start = i
                while i < n_frames and not quiet[i]:
                    i += 1
                end = i
                # Speech run must lie strictly between quiet frames
                if start > 0 and end < n_frames and (end - start) < fill_frames:
                    quiet[start:end] = True
            else:
                i += 1

    # Storage arrays
    speech_mask = (1 - quiet.astype(np.uint8)).astype(np.uint8)
    breath_prob = np.zeros(n_frames, dtype=np.float16)
    events: list[dict] = []

    # 4. Event = start of a quiet run with duration in [min_s, max_s] that touches neither clip edge
    i = 0
    while i < n_frames:
        if quiet[i]:
            start = i
            while i < n_frames and quiet[i]:
                i += 1
            end = i

            # Touches neither clip edge
            if start > 0 and end < n_frames:
                dur_s = (end - start) * hop_s
                if min_s <= dur_s <= max_s:
                    breath_prob[start:end] = np.float16(1.0)
                    onset_s = round(start * hop_s, 4)
                    duration_s = round(dur_s, 4)
                    events.append({
                        "onset_s": onset_s,
                        "duration_s": duration_s,
                        "score": duration_s,
                    })
        else:
            i += 1

    return speech_mask, breath_prob, events

