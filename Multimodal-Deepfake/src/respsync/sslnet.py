"""Self-supervised learning (SSL) model and d-zs zero-lag scorer (PLAN_04 §5, Bundle 2b).

Key updates in Bundle 2b:
1. Normalisation:
   - Shoulder view robust z-score per window (median / IQR) before slicing.
   - Audio energy, flatness, and pause_duration standardised with train-split mean / std.
   - Masks and onsets left as binary 0 / 1.
2. Encoder inputs:
   - Audio view: 6 audio + hint channels.
   - Shoulder view: 4 shoulder channels only (resp_l, resp_r, broad_l, broad_r).
   - motion_energy / corr_lr behind `include_quality_channels` flag (default False).
   - side_valid_l / side_valid_r removed (constant flags).
3. Augmentations:
   - Applied identically and independently to ALL K shoulder candidates (positive and negatives).
   - Side dropout: randomly zeros left or right side's shoulder channels.
   - Audio anchor augmented with noise, scaling, and hint dropout.
4. Negative sampling:
   - Configurable: default same-speaker only (n_neg_shift=4, n_neg_other_win=4, n_neg_cross_spk=0).
5. Training schedule:
   - Segment length configurable (e.g. 40 or 80 steps, stride 1 s).
   - 8 anchors per window per epoch, up to 40 epochs.
   - Early stopping on val same-speaker top-1 with fixed >= 1000 val samples across epochs.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError as e:
    raise ImportError(
        "PyTorch is required for respsync.sslnet. Install with `pip install .[model]`."
    ) from e

from respsync.h1eval import SCORE_COLUMNS, check_test_split_guard, validate_scores_df
from respsync.sig10 import load_sig10

log = logging.getLogger(__name__)

# Channel definitions
AUDIO_CHANNELS = [
    "audio_energy",
    "audio_flatness",
    "speech_mask",
    "pause_mask",
    "pause_onset",
    "pause_duration",
]
AUDIO_CHANNELS_NO_PAUSE = [
    "audio_energy",
    "audio_flatness",
    "speech_mask",
]
AUDIO_CHANNELS_PAUSE_ONLY = [
    "pause_mask",
    "pause_onset",
    "pause_duration",
]


def get_audio_channel_names(audio_channels: str = "all") -> list[str]:
    """Return list of audio channel names based on audio_channels mode."""
    if audio_channels == "all":
        return list(AUDIO_CHANNELS)
    if audio_channels == "no_pause":
        return list(AUDIO_CHANNELS_NO_PAUSE)
    if audio_channels == "pause_only":
        return list(AUDIO_CHANNELS_PAUSE_ONLY)
    raise ValueError(f"Unknown audio_channels mode: {audio_channels!r}")


# Standardized audio channels (masks/onsets remain binary 0/1)
AUDIO_STANDARDIZE_CHANNELS = ["audio_energy", "audio_flatness", "pause_duration"]

# 4 core shoulder channels (default)
SHOULDER_CHANNELS_4 = [
    "shoulder_resp_l",
    "shoulder_resp_r",
    "shoulder_broad_l",
    "shoulder_broad_r",
]
SHOULDER_CHANNELS = SHOULDER_CHANNELS_4
SHOULDER_CHANNELS_RESP = ["shoulder_resp_l", "shoulder_resp_r"]
SHOULDER_CHANNELS_BROAD = ["shoulder_broad_l", "shoulder_broad_r"]
SHOULDER_CHANNELS_QUALITY = ["motion_energy", "corr_lr"]


def get_shoulder_channel_names(
    shoulder_band: str = "all", include_quality_channels: bool = False
) -> list[str]:
    """Return list of shoulder channel names based on shoulder_band."""
    if shoulder_band == "resp":
        cols = list(SHOULDER_CHANNELS_RESP)
    elif shoulder_band == "broad":
        cols = list(SHOULDER_CHANNELS_BROAD)
    elif shoulder_band == "high":
        cols = ["shoulder_high_l", "shoulder_high_r"]
    else:
        cols = list(SHOULDER_CHANNELS_4)
    if include_quality_channels:
        cols.extend(SHOULDER_CHANNELS_QUALITY)
    return cols

# Lag grid: -1.0 s to +2.0 s in 0.2 s steps (16 lags) at 10 Hz
LAG_STEPS = [-10, -8, -6, -4, -2, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20]
LAGS_S = [s / 10.0 for s in LAG_STEPS]


def robust_zscore_per_window(arr: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Robust z-score per channel along time axis: (x - median) / (IQR + eps).

    Parameters
    ----------
    arr : np.ndarray
        Array of shape (C, T).
    eps : float
        Numerical epsilon.

    Returns
    -------
    np.ndarray
        Normalized array of shape (C, T) as float32.
    """
    med = np.median(arr, axis=1, keepdims=True)
    q75 = np.percentile(arr, 75, axis=1, keepdims=True)
    q25 = np.percentile(arr, 25, axis=1, keepdims=True)
    iqr = q75 - q25
    std = np.std(arr, axis=1, keepdims=True)
    scale = np.where(iqr > eps, iqr, np.where(std > eps, std, 1.0))
    return ((arr - med) / scale).astype(np.float32)


def compute_train_audio_stats(
    sig_dir: str | Path, train_wids: list[str]
) -> dict[str, float]:
    """Compute mean and std of continuous audio channels across train split."""
    sig_p = Path(sig_dir)
    energies: list[np.ndarray] = []
    flatnesses: list[np.ndarray] = []
    pause_durs: list[np.ndarray] = []

    for wid in train_wids:
        npz_p = sig_p / f"{wid}.npz"
        if not npz_p.exists():
            continue
        sig = load_sig10(npz_p)
        energies.append(sig["audio_energy"])
        flatnesses.append(sig["audio_flatness"])
        pause_durs.append(sig["pause_duration"])

    if not energies:
        return {
            "audio_energy_mean": 0.0,
            "audio_energy_std": 1.0,
            "audio_flatness_mean": 0.0,
            "audio_flatness_std": 1.0,
            "pause_duration_mean": 0.0,
            "pause_duration_std": 1.0,
        }

    cat_e = np.concatenate(energies)
    cat_f = np.concatenate(flatnesses)
    cat_p = np.concatenate(pause_durs)

    return {
        "audio_energy_mean": float(np.mean(cat_e)),
        "audio_energy_std": float(max(np.std(cat_e), 1e-6)),
        "audio_flatness_mean": float(np.mean(cat_f)),
        "audio_flatness_std": float(max(np.std(cat_f), 1e-6)),
        "pause_duration_mean": float(np.mean(cat_p)),
        "pause_duration_std": float(max(np.std(cat_p), 1e-6)),
    }


def build_audio_channels(
    sig: dict[str, np.ndarray],
    audio_stats: dict[str, float] | None = None,
    audio_norm: str = "dataset",
    audio_channels: str = "all",
) -> np.ndarray:
    """Build standardized/normalized 2D audio array (C_audio, T)."""
    p_mean = audio_stats.get("pause_duration_mean", 0.0) if audio_stats else 0.0
    p_std = audio_stats.get("pause_duration_std", 1.0) if audio_stats else 1.0

    if audio_norm == "window":
        raw_ef = np.stack(
            [
                sig["audio_energy"].astype(np.float32),
                sig["audio_flatness"].astype(np.float32),
            ],
            axis=0,
        )
        norm_ef = robust_zscore_per_window(raw_ef)
        norm_energy = norm_ef[0]
        norm_flatness = norm_ef[1]
        norm_pause_dur = ((sig["pause_duration"] - p_mean) / p_std).astype(np.float32)
    else:
        e_mean = audio_stats.get("audio_energy_mean", 0.0) if audio_stats else 0.0
        e_std = audio_stats.get("audio_energy_std", 1.0) if audio_stats else 1.0
        f_mean = audio_stats.get("audio_flatness_mean", 0.0) if audio_stats else 0.0
        f_std = audio_stats.get("audio_flatness_std", 1.0) if audio_stats else 1.0
        norm_energy = ((sig["audio_energy"] - e_mean) / e_std).astype(np.float32)
        norm_flatness = ((sig["audio_flatness"] - f_mean) / f_std).astype(np.float32)
        norm_pause_dur = ((sig["pause_duration"] - p_mean) / p_std).astype(np.float32)

    speech_mask = sig["speech_mask"].astype(np.float32)
    pause_mask = sig["pause_mask"].astype(np.float32)
    pause_onset = sig["pause_onset"].astype(np.float32)

    if audio_channels == "no_pause":
        return np.stack([norm_energy, norm_flatness, speech_mask], axis=0)
    elif audio_channels == "pause_only":
        return np.stack([pause_mask, pause_onset, norm_pause_dur], axis=0)
    else:  # "all"
        return np.stack(
            [
                norm_energy,
                norm_flatness,
                speech_mask,
                pause_mask,
                pause_onset,
                norm_pause_dur,
            ],
            axis=0,
        )


def compute_train_shoulder_stats(
    sig_dir: str | Path,
    train_wids: list[str],
    shoulder_band: str = "all",
    include_quality_channels: bool = False,
) -> dict[str, float]:
    """Compute mean and std of continuous shoulder channels across train split."""
    sig_p = Path(sig_dir)
    cols = get_shoulder_channel_names(shoulder_band, include_quality_channels)
    data_by_col: dict[str, list[np.ndarray]] = {c: [] for c in cols}

    for wid in train_wids:
        npz_p = sig_p / f"{wid}.npz"
        if not npz_p.exists():
            continue
        sig = load_sig10(npz_p)
        if shoulder_band == "high":
            high_l = (sig["shoulder_broad_l"] - sig["shoulder_resp_l"]).astype(np.float32)
            high_r = (sig["shoulder_broad_r"] - sig["shoulder_resp_r"]).astype(np.float32)
            data_by_col["shoulder_high_l"].append(high_l)
            data_by_col["shoulder_high_r"].append(high_r)
        else:
            for c in cols:
                data_by_col[c].append(sig[c].astype(np.float32))

    stats: dict[str, float] = {}
    for c in cols:
        if data_by_col[c]:
            cat = np.concatenate(data_by_col[c])
            stats[f"{c}_mean"] = float(np.mean(cat))
            stats[f"{c}_std"] = float(max(np.std(cat), 1e-6))
        else:
            stats[f"{c}_mean"] = 0.0
            stats[f"{c}_std"] = 1.0
    return stats


def build_shoulder_channels(
    sig: dict[str, np.ndarray],
    shoulder_band: str = "all",
    shoulder_norm: str = "window",
    shoulder_stats: dict[str, float] | None = None,
    include_quality_channels: bool = False,
) -> np.ndarray:
    """Build normalized 2D shoulder array (C_shoulder, T)."""
    cols = get_shoulder_channel_names(shoulder_band, include_quality_channels)
    if shoulder_band == "high":
        high_l = (sig["shoulder_broad_l"] - sig["shoulder_resp_l"]).astype(np.float32)
        high_r = (sig["shoulder_broad_r"] - sig["shoulder_resp_r"]).astype(np.float32)
        raw_s = np.stack([high_l, high_r], axis=0)
    else:
        raw_s = np.stack([sig[c].astype(np.float32) for c in cols], axis=0)

    if shoulder_norm == "dataset":
        if shoulder_stats is None:
            return robust_zscore_per_window(raw_s)
        normed = []
        for idx, c in enumerate(cols):
            mean = shoulder_stats.get(f"{c}_mean", 0.0)
            std = shoulder_stats.get(f"{c}_std", 1.0)
            normed.append(((raw_s[idx] - mean) / std).astype(np.float32))
        return np.stack(normed, axis=0)

    # Default: window robust z-score
    return robust_zscore_per_window(raw_s)


class ConvBlock1d(nn.Module):
    """1D Convolution block with BatchNorm and GELU."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 5,
        stride: int = 1,
        padding: int = 2,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv1d(
            in_ch, out_ch, kernel_size=kernel_size, stride=stride, padding=padding, bias=False
        )
        self.bn = nn.BatchNorm1d(out_ch)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class AudioEncoder(nn.Module):
    """1D-CNN encoder mapping 6-channel 10 Hz audio segments to 64-d embedding."""

    def __init__(self, in_channels: int = 6, emb_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            ConvBlock1d(in_channels, 32, kernel_size=5, stride=1, padding=2),
            ConvBlock1d(32, 48, kernel_size=5, stride=2, padding=2),
            ConvBlock1d(48, 64, kernel_size=3, stride=2, padding=1),
            ConvBlock1d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(64, emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.net(x)
        return F.normalize(emb, p=2, dim=-1)


class ShoulderEncoder(nn.Module):
    """1D-CNN encoder mapping shoulder segments (4 or 6 channels) to 64-d embedding."""

    def __init__(self, in_channels: int = 4, emb_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            ConvBlock1d(in_channels, 32, kernel_size=5, stride=1, padding=2),
            ConvBlock1d(32, 48, kernel_size=5, stride=2, padding=2),
            ConvBlock1d(48, 64, kernel_size=3, stride=2, padding=1),
            ConvBlock1d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(64, emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.net(x)
        return F.normalize(emb, p=2, dim=-1)


class SSLNet(nn.Module):
    """Two-stream SSL network for respiration-speech synchrony pretraining."""

    def __init__(
        self,
        shoulder_in_channels: int = 4,
        audio_in_channels: int = 6,
        emb_dim: int = 64,
        initial_temperature: float = 0.07,
    ) -> None:
        super().__init__()
        self.audio_encoder = AudioEncoder(in_channels=audio_in_channels, emb_dim=emb_dim)
        self.shoulder_encoder = ShoulderEncoder(
            in_channels=shoulder_in_channels, emb_dim=emb_dim
        )
        self.logit_scale = nn.Parameter(
            torch.tensor(float(np.log(1.0 / max(initial_temperature, 1e-4))))
        )

    def encode_audio(self, x_audio: torch.Tensor) -> torch.Tensor:
        return self.audio_encoder(x_audio)

    def encode_shoulder(self, x_shoulder: torch.Tensor) -> torch.Tensor:
        return self.shoulder_encoder(x_shoulder)

    def compute_similarity(self, x_audio: torch.Tensor, x_shoulder: torch.Tensor) -> torch.Tensor:
        """Compute cosine similarity between audio and shoulder views."""
        e_a = self.encode_audio(x_audio)
        e_s = self.encode_shoulder(x_shoulder)
        return (e_a * e_s).sum(dim=-1)


def extract_slice_with_boundary_pad(
    arr: np.ndarray, t_start: int, length: int = 40
) -> np.ndarray:
    """Extract a 2D slice arr[:, t_start : t_start + length] with boundary edge replication."""
    C, T = arr.shape
    t_end = t_start + length

    if t_start >= 0 and t_end <= T:
        return arr[:, t_start:t_end].copy()

    out = np.zeros((C, length), dtype=arr.dtype)
    src_start = max(0, t_start)
    src_end = min(T, t_end)
    dst_start = max(0, -t_start)
    dst_end = dst_start + (src_end - src_start)

    if src_end > src_start:
        out[:, dst_start:dst_end] = arr[:, src_start:src_end]

    # Replicate edges if padded
    if dst_start > 0:
        out[:, :dst_start] = arr[:, 0:1]
    if dst_end < length:
        out[:, dst_end:] = arr[:, -1:]

    return out


class InMemorySignalDataset:
    """Fast in-memory signal cache with robust shoulder z-scoring and audio standardisation."""

    def __init__(
        self,
        windows_df: pd.DataFrame,
        sig_dir: str | Path,
        split: str = "train",
        audio_stats: dict[str, float] | None = None,
        include_quality_channels: bool = False,
        shoulder_band: str = "all",
        audio_norm: str = "dataset",
        audio_channels: str = "all",
        shoulder_norm: str = "window",
        shoulder_stats: dict[str, float] | None = None,
    ) -> None:
        self.split = split
        self.sig_dir = Path(sig_dir)
        self.include_quality_channels = include_quality_channels
        self.shoulder_band = shoulder_band
        self.audio_norm = audio_norm
        self.audio_channels = audio_channels
        self.shoulder_norm = shoulder_norm
        self.shoulder_stats = shoulder_stats

        self.audio_channel_names = get_audio_channel_names(audio_channels)
        self.audio_in_channels = len(self.audio_channel_names)
        self.shoulder_channel_names = get_shoulder_channel_names(
            shoulder_band, include_quality_channels
        )

        df_sub = windows_df[windows_df["split"] == split].copy()
        self.window_ids = df_sub["window_id"].tolist()
        self.speakers = df_sub["speaker"].tolist()

        # Compute audio stats from train if not provided
        if audio_stats is None:
            train_wids = windows_df[windows_df["split"] == "train"]["window_id"].tolist()
            self.audio_stats = compute_train_audio_stats(sig_dir, train_wids)
        else:
            self.audio_stats = audio_stats

        # Compute shoulder stats from train if shoulder_norm == 'dataset' and not provided
        if self.shoulder_norm == "dataset" and self.shoulder_stats is None:
            train_wids = windows_df[windows_df["split"] == "train"]["window_id"].tolist()
            self.shoulder_stats = compute_train_shoulder_stats(
                sig_dir,
                train_wids,
                shoulder_band=shoulder_band,
                include_quality_channels=include_quality_channels,
            )

        self.audio_cache: dict[str, np.ndarray] = {}
        self.shoulder_cache: dict[str, np.ndarray] = {}
        self.pause_onset_cache: dict[str, np.ndarray] = {}
        self.speaker_to_windows: dict[str, list[str]] = {}
        self.window_to_speaker: dict[str, str] = {}
        self.window_lengths: dict[str, int] = {}

        for wid, spk in zip(self.window_ids, self.speakers, strict=True):
            npz_p = self.sig_dir / f"{wid}.npz"
            if not npz_p.exists():
                continue
            sig = load_sig10(npz_p)

            audio_arr = build_audio_channels(
                sig,
                audio_stats=self.audio_stats,
                audio_norm=self.audio_norm,
                audio_channels=self.audio_channels,
            )
            norm_shoulder = build_shoulder_channels(
                sig,
                shoulder_band=self.shoulder_band,
                shoulder_norm=self.shoulder_norm,
                shoulder_stats=self.shoulder_stats,
                include_quality_channels=self.include_quality_channels,
            )

            self.audio_cache[wid] = audio_arr
            self.shoulder_cache[wid] = norm_shoulder
            self.pause_onset_cache[wid] = sig["pause_onset"].astype(np.float32)
            self.window_lengths[wid] = audio_arr.shape[1]
            self.window_to_speaker[wid] = spk
            self.speaker_to_windows.setdefault(spk, []).append(wid)

        self.loaded_window_ids = [w for w in self.window_ids if w in self.audio_cache]
        self.unique_speakers = sorted(self.speaker_to_windows.keys())
        log.info(
            "Loaded InMemorySignalDataset split='%s': %d windows, %d speakers "
            "(shoulder_ch=%d, audio_ch=%d)",
            split,
            len(self.loaded_window_ids),
            len(self.unique_speakers),
            len(self.shoulder_channel_names),
            self.audio_in_channels,
        )

    def sample_anchor(
        self,
        wid: str,
        rng: np.random.Generator,
        pause_ratio: float = 0.5,
        segment_len: int = 40,
    ) -> tuple[int, bool]:
        """Sample anchor time index (pause_ratio % pause-anchored, remainder uniform)."""
        T = self.window_lengths[wid]
        max_start = max(0, T - segment_len)
        if max_start == 0:
            return 0, False

        use_pause = rng.uniform() < pause_ratio
        if use_pause:
            onset_indices = np.where(self.pause_onset_cache[wid] > 0.5)[0]
            valid_onsets = [
                idx for idx in onset_indices if 10 <= idx <= (T - segment_len + 10)
            ]
            if valid_onsets:
                ev = int(rng.choice(valid_onsets))
                jitter = int(rng.integers(-5, 6))
                t_anchor = int(np.clip(ev - (segment_len // 2) + jitter, 0, max_start))
                return t_anchor, True

        t_anchor = int(rng.integers(0, max_start + 1))
        return t_anchor, False

    def sample_negatives(
        self,
        anchor_wid: str,
        t_anchor: int,
        rng: np.random.Generator,
        n_shift: int = 4,
        n_other_win: int = 4,
        n_cross_spk: int = 0,
        segment_len: int = 40,
    ) -> list[tuple[str, int]]:
        """Sample negative (window_id, t_start) tuples.

        Guarantees:
        - Shift negatives have |t - t_anchor| >= 30 steps (>= 3.0 s).
        - Other window negatives come from another window of the same speaker.
        - Cross speaker negatives come from another speaker.
        - NEVER returns the positive (anchor_wid, t_anchor).
        """
        negatives: list[tuple[str, int]] = []
        spk = self.window_to_speaker[anchor_wid]
        T = self.window_lengths[anchor_wid]
        max_start = max(0, T - segment_len)

        # 1. Shift negatives (same speaker, same window, shifted >= 3 s)
        if n_shift > 0:
            valid_shift_steps = [
                t for t in range(max_start + 1) if abs(t - t_anchor) >= 30
            ]
            if valid_shift_steps:
                chosen_steps = rng.choice(
                    valid_shift_steps,
                    size=n_shift,
                    replace=(len(valid_shift_steps) < n_shift),
                )
                for t_neg in chosen_steps:
                    negatives.append((anchor_wid, int(t_neg)))
            else:
                for _ in range(n_shift):
                    t_neg = (t_anchor + 30) % (max_start + 1) if max_start > 0 else 0
                    negatives.append((anchor_wid, int(t_neg)))

        # 2. Same-speaker other-window negatives
        if n_other_win > 0:
            spk_windows = [w for w in self.speaker_to_windows[spk] if w != anchor_wid]
            if spk_windows:
                chosen_wins = rng.choice(
                    spk_windows,
                    size=n_other_win,
                    replace=(len(spk_windows) < n_other_win),
                )
                for other_w in chosen_wins:
                    other_max = max(0, self.window_lengths[other_w] - segment_len)
                    t_neg = int(rng.integers(0, other_max + 1)) if other_max > 0 else 0
                    negatives.append((str(other_w), t_neg))
            else:
                for _ in range(n_other_win):
                    t_neg = int(rng.integers(0, max_start + 1)) if max_start > 0 else 0
                    if abs(t_neg - t_anchor) < 30 and max_start >= 30:
                        t_neg = (t_anchor + 30) % (max_start + 1)
                    negatives.append((anchor_wid, t_neg))

        # 3. Cross-speaker negatives
        if n_cross_spk > 0:
            other_spks = [s for s in self.unique_speakers if s != spk]
            if other_spks:
                chosen_spks = rng.choice(
                    other_spks,
                    size=n_cross_spk,
                    replace=(len(other_spks) < n_cross_spk),
                )
                for o_spk in chosen_spks:
                    cand_wins = self.speaker_to_windows[o_spk]
                    o_wid = str(rng.choice(cand_wins))
                    o_max = max(0, self.window_lengths[o_wid] - segment_len)
                    t_neg = int(rng.integers(0, o_max + 1)) if o_max > 0 else 0
                    negatives.append((o_wid, t_neg))
            else:
                for _ in range(n_cross_spk):
                    t_neg = (t_anchor + 35) % (max_start + 1) if max_start > 0 else 0
                    negatives.append((anchor_wid, int(t_neg)))

        return negatives


def apply_augmentations_audio(
    x_audio: torch.Tensor,
    hint_dropout: float = 0.3,
    noise_std: float = 0.02,
    scale_range: tuple[float, float] = (0.8, 1.2),
    audio_channels: str = "all",
) -> torch.Tensor:
    """Apply data augmentations to audio anchors (noise, scaling, hint dropout)."""
    B = x_audio.size(0)

    # 1. Gaussian noise
    if noise_std > 0:
        x_audio = x_audio + torch.randn_like(x_audio) * noise_std

    # 2. Amplitude scale
    scale_a = torch.empty(B, 1, 1, device=x_audio.device).uniform_(*scale_range)
    x_audio = x_audio * scale_a

    # 3. Hint dropout (only when all channels are present; no-op for no_pause and pause_only)
    if hint_dropout > 0 and audio_channels == "all":
        # Channels 3, 4, 5: pause_mask, pause_onset, pause_duration
        mask_hint = (
            (torch.rand(B, device=x_audio.device) > hint_dropout)
            .float()
            .view(B, 1, 1)
        )
        x_audio[:, 3:6, :] = x_audio[:, 3:6, :] * mask_hint

    return x_audio


def apply_augmentations_shoulder(
    x_shoulder: torch.Tensor,
    side_dropout: float = 0.2,
    noise_std: float = 0.02,
    scale_range: tuple[float, float] = (0.8, 1.2),
) -> torch.Tensor:
    """Apply data augmentations to shoulder views (noise, scaling, side dropout).

    Applied identically and independently to ALL K shoulder candidates.
    Channels: 0, 2 = left side (resp_l, broad_l); 1, 3 = right side (resp_r, broad_r).
    """
    N = x_shoulder.size(0)

    # 1. Gaussian noise
    if noise_std > 0:
        x_shoulder = x_shoulder + torch.randn_like(x_shoulder) * noise_std

    # 2. Amplitude scale
    scale_s = torch.empty(N, 1, 1, device=x_shoulder.device).uniform_(*scale_range)
    x_shoulder = x_shoulder * scale_s

    # 3. Side dropout: independently per sample, randomly zero left or right side
    if side_dropout > 0:
        C = x_shoulder.size(1)
        left_cols = [0] if C == 2 else [0, 2]
        right_cols = [1] if C == 2 else [1, 3]
        r = torch.rand(N, device=x_shoulder.device)
        p_half = side_dropout / 2.0
        left_mask = (r < p_half).view(N, 1, 1)
        x_shoulder[:, left_cols, :] = torch.where(
            left_mask,
            torch.zeros_like(x_shoulder[:, left_cols, :]),
            x_shoulder[:, left_cols, :],
        )
        # Drop right side
        right_mask = ((r >= p_half) & (r < side_dropout)).view(N, 1, 1)
        x_shoulder[:, right_cols, :] = torch.where(
            right_mask,
            torch.zeros_like(x_shoulder[:, right_cols, :]),
            x_shoulder[:, right_cols, :],
        )

    return x_shoulder


def compute_lag_profile(
    model: SSLNet,
    audio_seg: torch.Tensor,
    shoulder_full: np.ndarray,
    t_anchor: int,
    segment_len: int = 40,
    device: torch.device | str = "cpu",
) -> np.ndarray:
    """Compute lag profile over LAG_STEPS (-1.0 s .. +2.0 s) for a single anchor."""
    model.eval()
    with torch.no_grad():
        e_a = model.encode_audio(audio_seg.to(device))  # (1, 64)

        shoulder_slices = []
        for step in LAG_STEPS:
            s_slice = extract_slice_with_boundary_pad(
                shoulder_full, t_anchor + step, length=segment_len
            )
            shoulder_slices.append(s_slice)

        x_s = torch.from_numpy(np.stack(shoulder_slices, axis=0)).float().to(device)
        e_s = model.encode_shoulder(x_s)  # (16, 64)
        sims = (e_a * e_s).sum(dim=-1).cpu().numpy()  # (16,)
        return sims


def build_fixed_val_eval_items(
    val_dataset: InMemorySignalDataset,
    rng: np.random.Generator,
    n_samples_min: int = 1000,
    n_neg_shift: int = 4,
    n_neg_other_win: int = 4,
    n_neg_cross_spk: int = 0,
    segment_len: int = 40,
) -> list[dict[str, Any]]:
    """Build a fixed, reproducible validation evaluation item set (>= 1000 items)."""
    val_wids = val_dataset.loaded_window_ids
    if not val_wids:
        return []

    # 8 anchors per window ensures 190 * 8 = 1520 samples >= 1000
    anchors_per_win = max(8, int(np.ceil(n_samples_min / len(val_wids))))
    items: list[dict[str, Any]] = []

    for wid in val_wids:
        for a_i in range(anchors_per_win):
            is_pause = (a_i % 2 == 0)
            t_anchor, actual_pause = val_dataset.sample_anchor(
                wid, rng, pause_ratio=(1.0 if is_pause else 0.0), segment_len=segment_len
            )
            negs = val_dataset.sample_negatives(
                wid,
                t_anchor,
                rng,
                n_shift=n_neg_shift,
                n_other_win=n_neg_other_win,
                n_cross_spk=n_neg_cross_spk,
                segment_len=segment_len,
            )
            items.append({
                "wid": wid,
                "t_anchor": t_anchor,
                "actual_pause": actual_pause,
                "negs": negs,
            })

    return items


def precompute_val_eval_tensors(
    val_dataset: InMemorySignalDataset,
    eval_items: list[dict[str, Any]],
    segment_len: int = 40,
) -> dict[str, Any]:
    """Precompute evaluation slices into tensors for fast batched evaluation."""
    all_a_list = []
    all_s_list = []
    actual_pauses = []
    lag_items = []
    for idx, it in enumerate(eval_items):
        wid = it["wid"]
        t_anchor = it["t_anchor"]
        actual_pauses.append(bool(it["actual_pause"]))
        negs = it["negs"]

        pos_a = extract_slice_with_boundary_pad(
            val_dataset.audio_cache[wid], t_anchor, length=segment_len
        )
        pos_s = extract_slice_with_boundary_pad(
            val_dataset.shoulder_cache[wid], t_anchor, length=segment_len
        )
        neg_s_slices = [
            extract_slice_with_boundary_pad(
                val_dataset.shoulder_cache[n_wid], n_t, length=segment_len
            )
            for n_wid, n_t in negs
        ]
        neg_a_slices = [
            extract_slice_with_boundary_pad(
                val_dataset.audio_cache[n_wid], n_t, length=segment_len
            )
            for n_wid, n_t in negs
        ]
        all_a_list.append(np.stack([pos_a] + neg_a_slices, axis=0))
        all_s_list.append(np.stack([pos_s] + neg_s_slices, axis=0))
        if idx < 50:
            lag_items.append((wid, t_anchor))

    tensor_a = torch.from_numpy(np.stack(all_a_list, axis=0)).float()  # (N, K, C_a, T)
    tensor_s = torch.from_numpy(np.stack(all_s_list, axis=0)).float()  # (N, K, C_s, T)
    return {
        "tensor_a": tensor_a,
        "tensor_s": tensor_s,
        "actual_pauses": actual_pauses,
        "lag_items": lag_items,
    }


def evaluate_ssl_val(
    model: SSLNet,
    val_dataset: InMemorySignalDataset,
    eval_items: list[dict[str, Any]],
    n_neg_shift: int = 4,
    n_neg_other_win: int = 4,
    segment_len: int = 40,
    device: torch.device | str = "cpu",
    batch_size: int = 64,
    cached_tensors: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate SSL model on fixed validation items for STOP V3 metrics."""
    model.eval()
    if not eval_items or not val_dataset.loaded_window_ids:
        return {}

    if cached_tensors is None:
        cached_tensors = precompute_val_eval_tensors(val_dataset, eval_items, segment_len)

    tensor_a = cached_tensors["tensor_a"]
    tensor_s = cached_tensors["tensor_s"]
    actual_pauses = cached_tensors["actual_pauses"]
    lag_items = cached_tensors["lag_items"]

    N, K, C_a, T = tensor_a.shape
    C_s = tensor_s.shape[2]
    k_same = 1 + n_neg_shift + n_neg_other_win

    top1_a2v_list: list[float] = []
    top1_v2a_list: list[float] = []
    pause_sims: list[float] = []
    random_sims: list[float] = []

    with torch.no_grad():
        for i in range(0, N, batch_size):
            b_a = tensor_a[i : i + batch_size].to(device)
            b_s = tensor_s[i : i + batch_size].to(device)
            B_cur = b_a.size(0)

            e_a = model.encode_audio(b_a.view(-1, C_a, T)).view(B_cur, K, -1)
            e_s = model.encode_shoulder(b_s.view(-1, C_s, T)).view(B_cur, K, -1)

            sims_a2v = (e_a[:, 0:1, :] * e_s).sum(dim=-1)
            preds_a2v = sims_a2v[:, :k_same].argmax(dim=-1)
            top1_a2v_list.extend((preds_a2v == 0).float().cpu().tolist())

            sims_v2a = (e_s[:, 0:1, :] * e_a).sum(dim=-1)
            preds_v2a = sims_v2a[:, :k_same].argmax(dim=-1)
            top1_v2a_list.extend((preds_v2a == 0).float().cpu().tolist())

            zero_sims = (e_a[:, 0, :] * e_s[:, 0, :]).sum(dim=-1).cpu().tolist()
            for b_idx, z_val in enumerate(zero_sims):
                if actual_pauses[i + b_idx]:
                    pause_sims.append(z_val)
                else:
                    random_sims.append(z_val)

        # Lag profile on first 50 items
        lag_profiles: list[np.ndarray] = []
        for l_idx, (wid, t_anchor) in enumerate(lag_items):
            x_a_single = tensor_a[l_idx, 0:1].to(device)
            l_prof = compute_lag_profile(
                model,
                x_a_single,
                val_dataset.shoulder_cache[wid],
                t_anchor,
                segment_len=segment_len,
                device=device,
            )
            lag_profiles.append(l_prof)

    avg_profile = np.mean(lag_profiles, axis=0) if lag_profiles else np.zeros(16)
    peak_lag_idx = int(np.argmax(avg_profile))
    peak_lag_s = LAGS_S[peak_lag_idx]

    t1_a2v = float(np.mean(top1_a2v_list)) if top1_a2v_list else 0.0
    t1_v2a = float(np.mean(top1_v2a_list)) if top1_v2a_list else 0.0
    t1_mean = float(0.5 * (t1_a2v + t1_v2a))

    return {
        "val_top1_a2v": t1_a2v,
        "val_top1_v2a": t1_v2a,
        "val_top1_mean": t1_mean,
        "val_top1_overall": t1_a2v,
        "val_top1_same_speaker": t1_a2v,
        "mean_pause_anchored_sim": float(np.mean(pause_sims)) if pause_sims else 0.0,
        "mean_random_anchored_sim": float(np.mean(random_sims)) if random_sims else 0.0,
        "pause_vs_random_diff": float(np.mean(pause_sims) - np.mean(random_sims))
        if pause_sims and random_sims
        else 0.0,
        "peak_lag_s": peak_lag_s,
        "zero_lag_sim": float(avg_profile[LAG_STEPS.index(0)]),
        "lag_profile": avg_profile.tolist(),
        "lag_profile_steps": LAG_STEPS,
        "lag_profile_seconds": LAGS_S,
        "n_val_eval_items": len(eval_items),
    }


def train_ssl(
    windows_csv: str | Path,
    sig_dir: str | Path,
    out_run_dir: str | Path,
    cfg: dict[str, Any] | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    """Train SSL pretraining model on train split with early stopping on val split."""
    if cfg is None:
        cfg = {}

    ssl_cfg = cfg.get("ssl", {})
    seed = int(cfg.get("seed", 42))
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Config options
    emb_dim = int(ssl_cfg.get("emb_dim", 64))
    lr = float(ssl_cfg.get("lr", 1e-3))
    batch_size = int(ssl_cfg.get("batch_size", 64))
    epochs = int(ssl_cfg.get("epochs", 40))
    patience = int(ssl_cfg.get("patience", 10))
    hint_dropout = float(ssl_cfg.get("hint_dropout", 0.3))
    side_dropout = float(ssl_cfg.get("side_dropout", 0.2))
    noise_std = float(ssl_cfg.get("noise_std", 0.02))
    segment_len = int(ssl_cfg.get("segment_len", 40))
    anchors_per_win = int(ssl_cfg.get("anchors_per_win", 8))
    include_quality = bool(ssl_cfg.get("include_quality_channels", False))

    # Negatives: default same-speaker only (n_shift=4, n_other=4, n_cross=0)
    n_neg_shift = int(ssl_cfg.get("n_neg_shift", 4))
    n_neg_other_win = int(ssl_cfg.get("n_neg_other_win", 4))
    n_neg_cross_spk = int(ssl_cfg.get("n_neg_cross_spk", 0))
    K = 1 + n_neg_shift + n_neg_other_win + n_neg_cross_spk
    direction = str(ssl_cfg.get("direction", "a2v"))
    audio_norm = str(ssl_cfg.get("audio_norm", "dataset"))
    audio_channels = str(ssl_cfg.get("audio_channels", "all"))
    shoulder_band = str(ssl_cfg.get("shoulder_band", "all"))
    shoulder_norm = str(ssl_cfg.get("shoulder_norm", "window"))

    df_win = pd.read_csv(windows_csv)

    # Compute audio standardization stats on train split
    train_wids = df_win[df_win["split"] == "train"]["window_id"].tolist()
    audio_stats = compute_train_audio_stats(sig_dir, train_wids)

    # Compute shoulder dataset stats on train split if requested
    shoulder_stats: dict[str, float] | None = None
    if shoulder_norm == "dataset":
        shoulder_stats = compute_train_shoulder_stats(
            sig_dir,
            train_wids,
            shoulder_band=shoulder_band,
            include_quality_channels=include_quality,
        )

    train_ds = InMemorySignalDataset(
        df_win,
        sig_dir,
        split="train",
        audio_stats=audio_stats,
        include_quality_channels=include_quality,
        shoulder_band=shoulder_band,
        audio_norm=audio_norm,
        audio_channels=audio_channels,
        shoulder_norm=shoulder_norm,
        shoulder_stats=shoulder_stats,
    )
    val_ds = InMemorySignalDataset(
        df_win,
        sig_dir,
        split="val",
        audio_stats=audio_stats,
        include_quality_channels=include_quality,
        shoulder_band=shoulder_band,
        audio_norm=audio_norm,
        audio_channels=audio_channels,
        shoulder_norm=shoulder_norm,
        shoulder_stats=shoulder_stats,
    )
    if not val_ds.loaded_window_ids and train_ds.loaded_window_ids:
        log.warning(
            "No val windows loaded in sig_dir; falling back to train windows for val in smoke mode"
        )
        val_ds = train_ds

    # Pre-build fixed validation evaluation set (>= 1000 items)
    val_eval_items = build_fixed_val_eval_items(
        val_ds,
        rng,
        n_samples_min=1000,
        n_neg_shift=n_neg_shift,
        n_neg_other_win=n_neg_other_win,
        n_neg_cross_spk=n_neg_cross_spk,
        segment_len=segment_len,
    )
    log.info("Built fixed validation set with %d items", len(val_eval_items))
    val_cached_tensors = precompute_val_eval_tensors(
        val_ds, val_eval_items, segment_len=segment_len
    )

    run_dir = Path(out_run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    shoulder_in_ch = len(train_ds.shoulder_channel_names)
    audio_in_ch = train_ds.audio_in_channels
    config_snapshot = {
        "seed": seed,
        "ssl_cfg": ssl_cfg,
        "direction": direction,
        "audio_norm": audio_norm,
        "audio_channels": audio_channels,
        "audio_in_channels": audio_in_ch,
        "shoulder_norm": shoulder_norm,
        "shoulder_stats": shoulder_stats,
        "segment_len": segment_len,
        "segment_len_s": segment_len / 10.0,
        "anchors_per_win": anchors_per_win,
        "K_candidates": K,
        "n_neg_shift": n_neg_shift,
        "n_neg_other_win": n_neg_other_win,
        "n_neg_cross_spk": n_neg_cross_spk,
        "emb_dim": emb_dim,
        "lr": lr,
        "batch_size": batch_size,
        "epochs": epochs,
        "patience": patience,
        "shoulder_in_channels": shoulder_in_ch,
        "shoulder_band": shoulder_band,
        "include_quality_channels": include_quality,
        "audio_stats": audio_stats,
        "n_train_windows": len(train_ds.loaded_window_ids),
        "n_val_windows": len(val_ds.loaded_window_ids),
        "n_val_eval_items": len(val_eval_items),
    }
    with open(run_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config_snapshot, f, indent=2)

    model = SSLNet(
        shoulder_in_channels=shoulder_in_ch,
        audio_in_channels=audio_in_ch,
        emb_dim=emb_dim,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history: list[dict[str, Any]] = []
    best_val_top1 = -1.0
    best_epoch = -1
    no_improve = 0

    log.info(
        "Starting SSL training: direction=%s, audio_norm=%s, epochs=%d, "
        "seg_len=%d (%.1fs), K=%d, anchors/win=%d",
        direction,
        audio_norm,
        epochs,
        segment_len,
        segment_len / 10.0,
        K,
        anchors_per_win,
    )
    import time

    t_start = time.perf_counter()

    train_wids = train_ds.loaded_window_ids
    n_train_samples = len(train_wids) * anchors_per_win  # 540 * 8 = 4320
    n_batches = int(np.ceil(n_train_samples / batch_size))

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        train_top1s = []

        epoch_wids = rng.choice(train_wids, size=n_train_samples, replace=True)

        for b_idx in range(n_batches):
            b_wids = epoch_wids[b_idx * batch_size : (b_idx + 1) * batch_size]
            if len(b_wids) == 0:
                continue

            a_slices = []
            s_slices = []

            for w_idx, wid in enumerate(b_wids):
                use_p = (w_idx % 2 == 0)
                t_anchor, _ = train_ds.sample_anchor(
                    wid, rng, pause_ratio=(1.0 if use_p else 0.0), segment_len=segment_len
                )
                pos_a = extract_slice_with_boundary_pad(
                    train_ds.audio_cache[wid], t_anchor, length=segment_len
                )
                pos_s = extract_slice_with_boundary_pad(
                    train_ds.shoulder_cache[wid], t_anchor, length=segment_len
                )

                negs = train_ds.sample_negatives(
                    wid,
                    t_anchor,
                    rng,
                    n_shift=n_neg_shift,
                    n_other_win=n_neg_other_win,
                    n_cross_spk=n_neg_cross_spk,
                    segment_len=segment_len,
                )
                neg_s_slices = [
                    extract_slice_with_boundary_pad(
                        train_ds.shoulder_cache[n_wid], n_t, length=segment_len
                    )
                    for n_wid, n_t in negs
                ]
                neg_a_slices = [
                    extract_slice_with_boundary_pad(
                        train_ds.audio_cache[n_wid], n_t, length=segment_len
                    )
                    for n_wid, n_t in negs
                ]

                a_slices.append(np.stack([pos_a] + neg_a_slices, axis=0))
                s_slices.append(np.stack([pos_s] + neg_s_slices, axis=0))

            stacked_a = np.stack(a_slices, axis=0)  # (B, K, C_a, T)
            stacked_s = np.stack(s_slices, axis=0)  # (B, K, C_s, T)
            x_a_all = torch.from_numpy(stacked_a).float().to(device)
            x_s_all = torch.from_numpy(stacked_s).float().to(device)

            B_cur = x_a_all.size(0)

            # Apply augmentations: ALL K candidates independently of either modality
            x_a_flat = x_a_all.view(B_cur * K, audio_in_ch, segment_len)
            aug_a_flat = apply_augmentations_audio(
                x_a_flat,
                hint_dropout=hint_dropout,
                noise_std=noise_std,
                audio_channels=audio_channels,
            )

            x_s_flat = x_s_all.view(B_cur * K, shoulder_in_ch, segment_len)
            aug_s_flat = apply_augmentations_shoulder(
                x_s_flat,
                side_dropout=side_dropout,
                noise_std=noise_std,
            )

            optimizer.zero_grad()
            e_a = model.encode_audio(aug_a_flat).view(B_cur, K, emb_dim)
            e_s = model.encode_shoulder(aug_s_flat).view(B_cur, K, emb_dim)

            scale = torch.clamp(model.logit_scale.exp(), max=100.0)
            targets = torch.zeros(B_cur, dtype=torch.long, device=device)

            logits_a2v = (e_a[:, 0, :].unsqueeze(1) * e_s).sum(dim=-1) * scale
            logits_v2a = (e_s[:, 0, :].unsqueeze(1) * e_a).sum(dim=-1) * scale

            loss_a2v = F.cross_entropy(logits_a2v, targets)
            loss_v2a = F.cross_entropy(logits_v2a, targets)

            if direction == "v2a":
                loss = loss_v2a
                b_top1 = (logits_v2a.argmax(dim=-1) == 0).float().mean().item()
            elif direction == "sym":
                loss = 0.5 * (loss_a2v + loss_v2a)
                t1_a = (logits_a2v.argmax(dim=-1) == 0).float().mean().item()
                t1_v = (logits_v2a.argmax(dim=-1) == 0).float().mean().item()
                b_top1 = 0.5 * (t1_a + t1_v)
            else:  # "a2v" default
                loss = loss_a2v
                b_top1 = (logits_a2v.argmax(dim=-1) == 0).float().mean().item()

            loss.backward()
            optimizer.step()

            train_losses.append(loss.item())
            train_top1s.append(b_top1)

        scheduler.step()
        epoch_loss = float(np.mean(train_losses))
        epoch_top1 = float(np.mean(train_top1s))

        # Evaluate on fixed validation set
        val_metrics = evaluate_ssl_val(
            model,
            val_ds,
            val_eval_items,
            n_neg_shift=n_neg_shift,
            n_neg_other_win=n_neg_other_win,
            segment_len=segment_len,
            device=device,
            cached_tensors=val_cached_tensors,
        )

        val_top1_a2v = val_metrics.get("val_top1_a2v", 0.0)
        val_top1_v2a = val_metrics.get("val_top1_v2a", 0.0)
        val_top1_mean = val_metrics.get("val_top1_mean", 0.0)

        ep_stat = {
            "epoch": epoch,
            "train_loss": round(epoch_loss, 4),
            "train_top1": round(epoch_top1, 4),
            "val_top1_a2v": round(val_top1_a2v, 4),
            "val_top1_v2a": round(val_top1_v2a, 4),
            "val_top1_mean": round(val_top1_mean, 4),
            "val_top1": round(val_top1_a2v, 4),
            "val_top1_same_speaker": round(val_top1_a2v, 4),
            "mean_pause_sim": round(val_metrics.get("mean_pause_anchored_sim", 0.0), 4),
            "mean_random_sim": round(val_metrics.get("mean_random_anchored_sim", 0.0), 4),
            "peak_lag_s": val_metrics.get("peak_lag_s", 0.0),
        }
        history.append(ep_stat)

        log.info(
            "Epoch [%02d/%02d] - Loss: %.4f | Train Top-1: %.3f | "
            "Val Mean: %.3f (A2V: %.3f, V2A: %.3f)",
            epoch,
            epochs,
            epoch_loss,
            epoch_top1,
            val_top1_mean,
            val_top1_a2v,
            val_top1_v2a,
        )

        # Early stopping for all arms on mean(val top-1 a2v, val top-1 v2a)
        if val_top1_mean > best_val_top1:
            best_val_top1 = val_top1_mean
            best_epoch = epoch
            no_improve = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "config": config_snapshot,
                    "val_metrics": val_metrics,
                },
                run_dir / "best_model.pt",
            )
            with open(run_dir / "val_metrics.json", "w", encoding="utf-8") as f:
                json.dump(val_metrics, f, indent=2)
        else:
            no_improve += 1
            if no_improve >= patience:
                log.info(
                    "Early stopping at epoch %d (patience=%d). "
                    "Best was epoch %d (val Mean Top-1=%.4f).",
                    epoch,
                    patience,
                    best_epoch,
                    best_val_top1,
                )
                break

    total_time_s = time.perf_counter() - t_start
    log.info("SSL training finished in %.2f s. Best epoch: %d", total_time_s, best_epoch)

    _plot_training_curves(history, run_dir / "loss_curves.png", chance_top1=(1.0 / K))

    return {
        "run_dir": str(run_dir),
        "total_time_s": round(total_time_s, 2),
        "best_epoch": best_epoch,
        "best_val_top1": round(best_val_top1, 4),
        "history": history,
    }


def _plot_training_curves(
    history: list[dict[str, Any]], out_png: Path, chance_top1: float = 0.1111
) -> None:
    """Plot training loss and validation top-1 curves to PNG."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        epochs = [h["epoch"] for h in history]
        train_loss = [h["train_loss"] for h in history]
        train_top1 = [h["train_top1"] for h in history]
        val_top1 = [h["val_top1"] for h in history]
        val_same = [h["val_top1_same_speaker"] for h in history]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

        ax1.plot(epochs, train_loss, "b-o", label="Train InfoNCE Loss", linewidth=2)
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss")
        ax1.set_title("Training Contrastive Loss")
        ax1.grid(True, alpha=0.3)
        ax1.legend()

        ax2.plot(epochs, train_top1, "g--", label="Train Top-1", linewidth=1.5)
        ax2.plot(epochs, val_top1, "r-s", label="Val Top-1 (Overall)", linewidth=2)
        ax2.plot(epochs, val_same, "m-^", label="Val Top-1 (Same Speaker)", linewidth=1.5)
        ax2.axhline(chance_top1, color="gray", linestyle=":", label=f"Chance ({chance_top1:.3f})")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Top-1 Retrieval Accuracy")
        ax2.set_title("Retrieval Accuracy over Epochs")
        ax2.grid(True, alpha=0.3)
        ax2.legend()

        fig.tight_layout()
        fig.savefig(out_png, dpi=150)
        plt.close(fig)
        log.info("Saved loss curves to %s", out_png)
    except Exception as e:
        log.warning("Could not plot loss curves: %s", e)


def load_ssl_model_from_checkpoint(
    ckpt_path: str | Path,
    device: torch.device | str = "cpu",
) -> tuple[SSLNet, dict[str, Any]]:
    """Load SSLNet model and its configuration snapshot from checkpoint.

    Dynamically infers shoulder and audio input channels from state dict or config.
    """
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    sd = ckpt["model_state_dict"]

    shoulder_in_ch = cfg.get("shoulder_in_channels")
    if shoulder_in_ch is None:
        if "shoulder_encoder.net.0.conv.weight" in sd:
            shoulder_in_ch = sd["shoulder_encoder.net.0.conv.weight"].shape[1]
        else:
            shoulder_in_ch = 4

    audio_in_ch = cfg.get("audio_in_channels")
    if audio_in_ch is None:
        if "audio_encoder.net.0.conv.weight" in sd:
            audio_in_ch = sd["audio_encoder.net.0.conv.weight"].shape[1]
        else:
            audio_in_ch = 6

    emb_dim = int(cfg.get("emb_dim", 64))
    model = SSLNet(
        shoulder_in_channels=shoulder_in_ch,
        audio_in_channels=audio_in_ch,
        emb_dim=emb_dim,
    ).to(device)
    model.load_state_dict(sd)
    model.eval()
    return model, cfg


def score_window_dzs(
    model: SSLNet,
    audio_arr: np.ndarray,
    shoulder_arr: np.ndarray,
    segment_len: int = 40,
    stride_s: float = 1.0,
    dur_s: float = 30.0,
    rate_hz: int = 10,
    device: torch.device | str = "cpu",
) -> list[dict[str, Any]]:
    """Compute dense zero-lag similarity scores for a single window.

    Window score = -mean(sim_0) over dense segments of length segment_len (stride 1 s).
    Higher score = lower sync = more fake.
    """
    model.eval()
    T = audio_arr.shape[1]
    stride_steps = int(round(stride_s * rate_hz))  # 10 steps

    if T < segment_len:
        return [{"sub_idx": 0, "L": int(dur_s), "score": 0.0}]

    n_segs = max(1, (T - segment_len) // stride_steps + 1)
    a_slices = []
    s_slices = []

    for k in range(n_segs):
        t_k = k * stride_steps
        a_slices.append(audio_arr[:, t_k : t_k + segment_len])
        s_slices.append(shoulder_arr[:, t_k : t_k + segment_len])

    try:
        dev = next(model.parameters()).device
    except (StopIteration, AttributeError):
        dev = torch.device(device)

    x_a = torch.from_numpy(np.stack(a_slices, axis=0)).float().to(dev)
    x_s = torch.from_numpy(np.stack(s_slices, axis=0)).float().to(dev)

    with torch.no_grad():
        e_a = model.encode_audio(x_a)
        e_s = model.encode_shoulder(x_s)
        sim_0 = (e_a * e_s).sum(dim=-1).cpu().numpy()  # (n_segs,)

    results: list[dict[str, Any]] = []

    # 1. Full window
    L_full = int(dur_s)
    results.append({
        "sub_idx": 0,
        "L": L_full,
        "score": -float(np.mean(sim_0)),
    })

    # 2. First 15 s (for dur_s >= 30)
    if dur_s >= 30.0:
        segs_15 = [k for k in range(n_segs) if (k * stride_steps + segment_len) <= 150]
        s_15 = float(np.mean(sim_0[segs_15])) if segs_15 else float(np.mean(sim_0))
        results.append({
            "sub_idx": 0,
            "L": 15,
            "score": -s_15,
        })

    # 3. 10 s thirds (for dur_s >= 30)
    if dur_s >= 30.0:
        for sub_i in range(3):
            w_start = sub_i * 100
            w_end = w_start + 100
            segs_third = [
                k
                for k in range(n_segs)
                if (k * stride_steps) >= w_start and (k * stride_steps + segment_len) <= w_end
            ]
            s_third = float(np.mean(sim_0[segs_third])) if segs_third else -float(np.mean(sim_0))
            results.append({
                "sub_idx": sub_i,
                "L": 10,
                "score": -s_third,
            })
    elif dur_s == 15.0:
        segs_10 = [
            k for k in range(n_segs) if (k * stride_steps + segment_len) <= 100
        ]
        s_10 = float(np.mean(sim_0[segs_10])) if segs_10 else -float(np.mean(sim_0))
        results.append({
            "sub_idx": 0,
            "L": 10,
            "score": -s_10,
        })

    return results


def score_dataset_dzs(
    model: SSLNet,
    windows_csv: str | Path,
    surrogates_csv: str | Path,
    sig_dir: str | Path,
    out_scores_csv: str | Path,
    audio_stats: dict[str, float] | None = None,
    segment_len: int = 40,
    stride_s: float = 1.0,
    include_quality_channels: bool = False,
    shoulder_band: str = "all",
    audio_norm: str = "dataset",
    audio_channels: str = "all",
    shoulder_norm: str = "window",
    shoulder_stats: dict[str, float] | None = None,
    checkpoint_path: str | Path | None = None,
    final: bool = False,
    device: torch.device | str = "cpu",
) -> pd.DataFrame:
    """Compute dense zero-lag similarity scores for real windows and surrogates on train/val.

    Strictly refuses to compute on split == 'test' unless final=True.
    Emits outputs conforming to SCORE_COLUMNS.
    """
    check_test_split_guard("train", final=final)
    sig_p = Path(sig_dir)
    out_csv = Path(out_scores_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    df_win = pd.read_csv(windows_csv)
    df_surr = pd.read_csv(surrogates_csv) if Path(surrogates_csv).exists() else pd.DataFrame()

    if audio_stats is None:
        train_wids = df_win[df_win["split"] == "train"]["window_id"].tolist()
        audio_stats = compute_train_audio_stats(sig_dir, train_wids)

    if shoulder_norm == "dataset" and shoulder_stats is None:
        train_wids = df_win[df_win["split"] == "train"]["window_id"].tolist()
        shoulder_stats = compute_train_shoulder_stats(
            sig_dir,
            train_wids,
            shoulder_band=shoulder_band,
            include_quality_channels=include_quality_channels,
        )

    def _load_and_norm_sig(npz_file: Path) -> tuple[np.ndarray, np.ndarray]:
        sig = load_sig10(npz_file)
        a_arr = build_audio_channels(
            sig, audio_stats=audio_stats, audio_norm=audio_norm, audio_channels=audio_channels
        )
        s_arr = build_shoulder_channels(
            sig,
            shoulder_band=shoulder_band,
            shoulder_norm=shoulder_norm,
            shoulder_stats=shoulder_stats,
            include_quality_channels=include_quality_channels,
        )
        return a_arr, s_arr

    rows: list[dict[str, Any]] = []

    # 1. Real windows (train + val)
    real_targets = df_win[df_win["split"].isin(["train", "val"])].copy()
    log.info("Computing d-zs scores on %d real windows...", len(real_targets))

    for _, r in real_targets.iterrows():
        wid = str(r["window_id"])
        split = str(r["split"])
        spk = str(r["speaker"])
        dur_s = float(r.get("len_s", 30.0))

        check_test_split_guard(split, final=final)
        npz_p = sig_p / f"{wid}.npz"
        if not npz_p.exists():
            continue

        a_arr, s_arr = _load_and_norm_sig(npz_p)
        scores = score_window_dzs(
            model,
            a_arr,
            s_arr,
            segment_len=segment_len,
            stride_s=stride_s,
            dur_s=dur_s,
            device=device,
        )
        for s_dict in scores:
            rows.append({
                "window_id": wid,
                "sub_idx": s_dict["sub_idx"],
                "L": s_dict["L"],
                "type": "real",
                "split": split,
                "speaker": spk,
                "score": s_dict["score"],
            })

    # 2. Surrogates (train + val)
    if not df_surr.empty:
        surr_targets = df_surr[df_surr["split"].isin(["train", "val"])].copy()
        log.info("Computing d-zs scores on %d surrogates...", len(surr_targets))

        for _, r in surr_targets.iterrows():
            sid = str(r["surrogate_id"])
            split = str(r["split"])
            spk = str(r["speaker"])
            stype = str(r["type"])
            dur_s = float(r.get("dur_s", 30.0))

            check_test_split_guard(split, final=final)
            npz_p = sig_p / f"{sid}.npz"
            if not npz_p.exists():
                continue

            a_arr, s_arr = _load_and_norm_sig(npz_p)
            scores = score_window_dzs(
                model,
                a_arr,
                s_arr,
                segment_len=segment_len,
                stride_s=stride_s,
                dur_s=dur_s,
                device=device,
            )
            for s_dict in scores:
                rows.append({
                    "window_id": sid,
                    "sub_idx": s_dict["sub_idx"],
                    "L": s_dict["L"],
                    "type": stype,
                    "split": split,
                    "speaker": spk,
                    "score": s_dict["score"],
                })

    scores_df = pd.DataFrame(rows, columns=SCORE_COLUMNS)
    validate_scores_df(scores_df)
    scores_df.to_csv(out_csv, index=False)
    log.info("Wrote %d d-zs score rows to %s", len(scores_df), out_csv)

    if checkpoint_path is not None:
        meta_json = out_csv.with_suffix(".meta.json")
        with open(meta_json, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "checkpoint": str(checkpoint_path),
                    "segment_len": segment_len,
                    "stride_s": stride_s,
                    "shoulder_band": shoulder_band,
                    "audio_channels": audio_channels,
                    "shoulder_norm": shoulder_norm,
                },
                f,
                indent=2,
            )
        log.info("Wrote score metadata to %s", meta_json)

    return scores_df


def compute_shift_sensitivity(
    model: SSLNet,
    windows_csv: str | Path,
    sig_dir: str | Path,
    shifts_s: list[float] | None = None,
    audio_stats: dict[str, float] | None = None,
    segment_len: int = 40,
    stride_s: float = 1.0,
    shoulder_band: str = "all",
    audio_norm: str = "dataset",
    audio_channels: str = "all",
    shoulder_norm: str = "window",
    shoulder_stats: dict[str, float] | None = None,
    include_quality_channels: bool = False,
    split: str = "val",
    final: bool = False,
    device: torch.device | str = "cpu",
) -> list[dict[str, Any]]:
    """Compute AUC(real vs circular-shifted audio) across shift delays for split real windows.

    Guard: refuses to compute on split == 'test' unless final=True.
    """
    check_test_split_guard(split, final=final)
    if shifts_s is None:
        shifts_s = [0.5, 1.0, 2.0, 4.0]

    sig_p = Path(sig_dir)
    df_win = pd.read_csv(windows_csv)
    df_sub = df_win[df_win["split"] == split].copy()

    if audio_stats is None:
        train_wids = df_win[df_win["split"] == "train"]["window_id"].tolist()
        audio_stats = compute_train_audio_stats(sig_dir, train_wids)

    if shoulder_norm == "dataset" and shoulder_stats is None:
        train_wids = df_win[df_win["split"] == "train"]["window_id"].tolist()
        shoulder_stats = compute_train_shoulder_stats(
            sig_dir,
            train_wids,
            shoulder_band=shoulder_band,
            include_quality_channels=include_quality_channels,
        )

    def _load_and_norm(wid: str) -> tuple[np.ndarray, np.ndarray, float]:
        sig = load_sig10(sig_p / f"{wid}.npz")
        a_arr = build_audio_channels(
            sig, audio_stats=audio_stats, audio_norm=audio_norm, audio_channels=audio_channels
        )
        s_arr = build_shoulder_channels(
            sig,
            shoulder_band=shoulder_band,
            shoulder_norm=shoulder_norm,
            shoulder_stats=shoulder_stats,
            include_quality_channels=include_quality_channels,
        )
        return a_arr, s_arr, float(sig["meta"].get("len_s", 30.0))

    window_data = []
    for wid in df_sub["window_id"].tolist():
        npz_f = sig_p / f"{wid}.npz"
        if npz_f.exists():
            a_arr, s_arr, dur_s = _load_and_norm(wid)
            window_data.append((wid, a_arr, s_arr, dur_s))

    shift_results: list[dict[str, Any]] = []

    for shift_s in shifts_s:
        shift_steps = int(round(shift_s * 10))

        for target_L in [10, 30]:
            real_scores: list[float] = []
            shifted_scores: list[float] = []

            for _wid, a_arr, s_arr, dur_s in window_data:
                sc_real = score_window_dzs(
                    model,
                    a_arr,
                    s_arr,
                    segment_len=segment_len,
                    stride_s=stride_s,
                    dur_s=dur_s,
                    device=device,
                )
                shifted_a = np.roll(a_arr, shift_steps, axis=-1)
                sc_shift = score_window_dzs(
                    model,
                    shifted_a,
                    s_arr,
                    segment_len=segment_len,
                    stride_s=stride_s,
                    dur_s=dur_s,
                    device=device,
                )

                for item in sc_real:
                    if item["L"] == target_L:
                        real_scores.append(item["score"])
                for item in sc_shift:
                    if item["L"] == target_L:
                        shifted_scores.append(item["score"])

            y_true = np.concatenate([np.zeros(len(real_scores)), np.ones(len(shifted_scores))])
            y_pred = np.concatenate([real_scores, shifted_scores])
            auc = float(roc_auc_score(y_true, y_pred))

            rng = np.random.default_rng(42)
            n_boot = 1000
            n_r = len(real_scores)
            n_s = len(shifted_scores)
            boot_aucs = []
            for _ in range(n_boot):
                r_idx = rng.integers(0, n_r, size=n_r)
                s_idx = rng.integers(0, n_s, size=n_s)
                b_true = np.concatenate([np.zeros(n_r), np.ones(n_s)])
                b_pred = np.concatenate(
                    [np.array(real_scores)[r_idx], np.array(shifted_scores)[s_idx]]
                )
                boot_aucs.append(float(roc_auc_score(b_true, b_pred)))
            ci_low = float(np.percentile(boot_aucs, 2.5))
            ci_high = float(np.percentile(boot_aucs, 97.5))

            shift_results.append({
                "shift_s": shift_s,
                "L": target_L,
                "auc": round(auc, 4),
                "auc_ci_lower": round(ci_low, 4),
                "auc_ci_upper": round(ci_high, 4),
                "n_real": len(real_scores),
                "n_shifted": len(shifted_scores),
            })

    return shift_results


def compute_pause_split(
    model: SSLNet,
    windows_csv: str | Path,
    surrogates_csv: str | Path,
    sig_dir: str | Path,
    audio_stats: dict[str, float] | None = None,
    segment_len: int = 40,
    stride_s: float = 1.0,
    shoulder_band: str = "all",
    audio_norm: str = "dataset",
    audio_channels: str = "all",
    shoulder_norm: str = "window",
    shoulder_stats: dict[str, float] | None = None,
    include_quality_channels: bool = False,
    split: str = "val",
    final: bool = False,
    device: torch.device | str = "cpu",
) -> list[dict[str, Any]]:
    """Compute AUC(Real vs S-within) restricted to pause segments vs non-pause segments.

    Segments with >= 1 pause onset vs 0 pause onsets.
    Guard: refuses to compute on split == 'test' unless final=True.
    """
    check_test_split_guard(split, final=final)
    sig_p = Path(sig_dir)
    df_win = pd.read_csv(windows_csv)
    df_surr = pd.read_csv(surrogates_csv)

    if audio_stats is None:
        train_wids = df_win[df_win["split"] == "train"]["window_id"].tolist()
        audio_stats = compute_train_audio_stats(sig_dir, train_wids)

    if shoulder_norm == "dataset" and shoulder_stats is None:
        train_wids = df_win[df_win["split"] == "train"]["window_id"].tolist()
        shoulder_stats = compute_train_shoulder_stats(
            sig_dir,
            train_wids,
            shoulder_band=shoulder_band,
            include_quality_channels=include_quality_channels,
        )

    pause_onset_idx = (
        4 if audio_channels == "all" else (1 if audio_channels == "pause_only" else -1)
    )

    def _load_and_norm_sig(npz_file: Path) -> tuple[np.ndarray, np.ndarray]:
        sig = load_sig10(npz_file)
        a_arr = build_audio_channels(
            sig, audio_stats=audio_stats, audio_norm=audio_norm, audio_channels=audio_channels
        )
        s_arr = build_shoulder_channels(
            sig,
            shoulder_band=shoulder_band,
            shoulder_norm=shoulder_norm,
            shoulder_stats=shoulder_stats,
            include_quality_channels=include_quality_channels,
        )
        return a_arr, s_arr

    def _score_segments_pause_split(
        a_arr: np.ndarray, s_arr: np.ndarray
    ) -> dict[str, Any]:
        """Compute pause and non-pause mean similarity scores for L=30 and L=10."""
        model.eval()
        T = a_arr.shape[1]
        stride_steps = int(round(stride_s * 10))
        n_segs = max(1, (T - segment_len) // stride_steps + 1)
        a_slices = []
        s_slices = []
        has_pause_list = []

        for k in range(n_segs):
            t_k = k * stride_steps
            a_slices.append(a_arr[:, t_k : t_k + segment_len])
            s_slices.append(s_arr[:, t_k : t_k + segment_len])
            if pause_onset_idx >= 0 and pause_onset_idx < a_arr.shape[0]:
                has_pause = (
                    np.sum(a_arr[pause_onset_idx, t_k : t_k + segment_len] > 0.5) >= 1
                )
                has_pause_list.append(has_pause)
            else:
                has_pause_list.append(False)

        x_a = torch.from_numpy(np.stack(a_slices, axis=0)).float().to(device)
        x_s = torch.from_numpy(np.stack(s_slices, axis=0)).float().to(device)

        with torch.no_grad():
            e_a = model.encode_audio(x_a)
            e_s = model.encode_shoulder(x_s)
            sims = (e_a * e_s).sum(dim=-1).cpu().numpy()

        has_p = np.array(has_pause_list, dtype=bool)

        p_30 = -float(np.mean(sims[has_p])) if np.any(has_p) else np.nan
        np_30 = -float(np.mean(sims[~has_p])) if np.any(~has_p) else np.nan

        p_10 = []
        np_10 = []
        for sub_i in range(3):
            w_start = sub_i * 100
            w_end = w_start + 100
            segs_third = [
                k
                for k in range(n_segs)
                if (k * stride_steps) >= w_start and (k * stride_steps + segment_len) <= w_end
            ]
            sub_has_p = has_p[segs_third]
            sub_sims = sims[segs_third]

            p_val = -float(np.mean(sub_sims[sub_has_p])) if np.any(sub_has_p) else np.nan
            np_val = -float(np.mean(sub_sims[~sub_has_p])) if np.any(~sub_has_p) else np.nan
            p_10.append(p_val)
            np_10.append(np_val)

        return {
            "p_30": p_30,
            "np_30": np_30,
            "p_10": p_10,
            "np_10": np_10,
        }

    val_wins = df_win[df_win["split"] == split].copy()
    val_surrs = df_surr[(df_surr["split"] == split) & (df_surr["type"] == "S-within")].copy()

    real_dict = {}
    for wid in val_wins["window_id"].tolist():
        npz_f = sig_p / f"{wid}.npz"
        if npz_f.exists():
            a_arr, s_arr = _load_and_norm_sig(npz_f)
            real_dict[wid] = _score_segments_pause_split(a_arr, s_arr)

    surr_dict = {}
    for _, row in val_surrs.iterrows():
        sid = str(row["surrogate_id"])
        npz_f = sig_p / f"{sid}.npz"
        if npz_f.exists():
            a_arr, s_arr = _load_and_norm_sig(npz_f)
            surr_dict[sid] = _score_segments_pause_split(a_arr, s_arr)

    results: list[dict[str, Any]] = []

    for target_L in [10, 30]:
        for subset in ["pause", "non_pause"]:
            r_scores = []
            f_scores = []

            if target_L == 30:
                key = "p_30" if subset == "pause" else "np_30"
                for r_it in real_dict.values():
                    v = r_it[key]
                    if not np.isnan(v):
                        r_scores.append(v)
                for f_it in surr_dict.values():
                    v = f_it[key]
                    if not np.isnan(v):
                        f_scores.append(v)
            else:
                key = "p_10" if subset == "pause" else "np_10"
                for r_it in real_dict.values():
                    for v in r_it[key]:
                        if not np.isnan(v):
                            r_scores.append(v)
                for f_it in surr_dict.values():
                    for v in f_it[key]:
                        if not np.isnan(v):
                            f_scores.append(v)

            y_true = np.concatenate([np.zeros(len(r_scores)), np.ones(len(f_scores))])
            y_pred = np.concatenate([r_scores, f_scores])
            auc = float(roc_auc_score(y_true, y_pred))

            rng = np.random.default_rng(42)
            n_boot = 1000
            n_r = len(r_scores)
            n_f = len(f_scores)
            boot_aucs = []
            for _ in range(n_boot):
                r_idx = rng.integers(0, n_r, size=n_r)
                f_idx = rng.integers(0, n_f, size=n_f)
                b_true = np.concatenate([np.zeros(n_r), np.ones(n_f)])
                b_pred = np.concatenate(
                    [np.array(r_scores)[r_idx], np.array(f_scores)[f_idx]]
                )
                boot_aucs.append(float(roc_auc_score(b_true, b_pred)))
            ci_low = float(np.percentile(boot_aucs, 2.5))
            ci_high = float(np.percentile(boot_aucs, 97.5))

            results.append({
                "subset": subset,
                "L": target_L,
                "auc": round(auc, 4),
                "auc_ci_lower": round(ci_low, 4),
                "auc_ci_upper": round(ci_high, 4),
                "n_real": len(r_scores),
                "n_fake": len(f_scores),
            })

    return results


def compute_segment_pause_split(
    model: SSLNet,
    windows_csv: str | Path,
    surrogates_csv: str | Path,
    sig_dir: str | Path,
    audio_stats: dict[str, float] | None = None,
    segment_len: int = 40,
    stride_s: float = 1.0,
    shoulder_band: str = "all",
    audio_norm: str = "dataset",
    audio_channels: str = "all",
    shoulder_norm: str = "window",
    shoulder_stats: dict[str, float] | None = None,
    include_quality_channels: bool = False,
    split: str = "val",
    n_repeats: int = 20,
    seed: int = 42,
    final: bool = False,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Compute per-segment AUC(real vs S-within) for pause-containing vs non-pause segments.

    Equal segment counts are enforced via random subsampling (n_repeats, default 20).
    Guard: refuses to compute on split == 'test' unless final=True.
    """
    check_test_split_guard(split, final=final)
    sig_p = Path(sig_dir)
    df_win = pd.read_csv(windows_csv)
    df_surr = pd.read_csv(surrogates_csv)

    if audio_stats is None:
        train_wids = df_win[df_win["split"] == "train"]["window_id"].tolist()
        audio_stats = compute_train_audio_stats(sig_dir, train_wids)

    if shoulder_norm == "dataset" and shoulder_stats is None:
        train_wids = df_win[df_win["split"] == "train"]["window_id"].tolist()
        shoulder_stats = compute_train_shoulder_stats(
            sig_dir,
            train_wids,
            shoulder_band=shoulder_band,
            include_quality_channels=include_quality_channels,
        )

    pause_onset_idx = (
        4 if audio_channels == "all" else (1 if audio_channels == "pause_only" else -1)
    )

    def _load_and_norm_sig(npz_file: Path) -> tuple[np.ndarray, np.ndarray]:
        sig = load_sig10(npz_file)
        a_arr = build_audio_channels(
            sig, audio_stats=audio_stats, audio_norm=audio_norm, audio_channels=audio_channels
        )
        s_arr = build_shoulder_channels(
            sig,
            shoulder_band=shoulder_band,
            shoulder_norm=shoulder_norm,
            shoulder_stats=shoulder_stats,
            include_quality_channels=include_quality_channels,
        )
        return a_arr, s_arr

    def _collect_segments(npz_file: Path) -> list[tuple[float, bool]]:
        """Return list of (score, has_pause) per segment."""
        a_arr, s_arr = _load_and_norm_sig(npz_file)
        T = a_arr.shape[1]
        stride_steps = int(round(stride_s * 10))
        n_segs = max(1, (T - segment_len) // stride_steps + 1)
        a_slices = []
        s_slices = []
        has_pause_list = []

        for k in range(n_segs):
            t_k = k * stride_steps
            a_slices.append(a_arr[:, t_k : t_k + segment_len])
            s_slices.append(s_arr[:, t_k : t_k + segment_len])
            if pause_onset_idx >= 0 and pause_onset_idx < a_arr.shape[0]:
                has_pause = bool(
                    np.sum(a_arr[pause_onset_idx, t_k : t_k + segment_len] > 0.5) >= 1
                )
                has_pause_list.append(has_pause)
            else:
                has_pause_list.append(False)

        x_a = torch.from_numpy(np.stack(a_slices, axis=0)).float().to(device)
        x_s = torch.from_numpy(np.stack(s_slices, axis=0)).float().to(device)

        with torch.no_grad():
            e_a = model.encode_audio(x_a)
            e_s = model.encode_shoulder(x_s)
            sims = (e_a * e_s).sum(dim=-1).cpu().numpy()

        # Score = -sim_0 (higher = more fake)
        return [(-float(sims[k]), has_pause_list[k]) for k in range(n_segs)]

    val_wins = df_win[df_win["split"] == split].copy()
    val_surrs = df_surr[(df_surr["split"] == split) & (df_surr["type"] == "S-within")].copy()

    real_p_scores: list[float] = []
    real_np_scores: list[float] = []
    fake_p_scores: list[float] = []
    fake_np_scores: list[float] = []

    model.eval()
    for wid in val_wins["window_id"].tolist():
        npz_f = sig_p / f"{wid}.npz"
        if npz_f.exists():
            for sc, hp in _collect_segments(npz_f):
                if hp:
                    real_p_scores.append(sc)
                else:
                    real_np_scores.append(sc)

    for _, row in val_surrs.iterrows():
        sid = str(row["surrogate_id"])
        npz_f = sig_p / f"{sid}.npz"
        if npz_f.exists():
            for sc, hp in _collect_segments(npz_f):
                if hp:
                    fake_p_scores.append(sc)
                else:
                    fake_np_scores.append(sc)

    n_rp, n_rnp = len(real_p_scores), len(real_np_scores)
    n_fp, n_fnp = len(fake_p_scores), len(fake_np_scores)
    M = min(n_rp, n_fp, n_rnp, n_fnp)

    rng = np.random.default_rng(seed)
    p_aucs = []
    np_aucs = []
    diff_aucs = []

    r_p_arr = np.array(real_p_scores)
    f_p_arr = np.array(fake_p_scores)
    r_np_arr = np.array(real_np_scores)
    f_np_arr = np.array(fake_np_scores)

    for _ in range(n_repeats):
        idx_rp = rng.choice(n_rp, size=M, replace=False)
        idx_fp = rng.choice(n_fp, size=M, replace=False)
        y_p = np.concatenate([np.zeros(M), np.ones(M)])
        pred_p = np.concatenate([r_p_arr[idx_rp], f_p_arr[idx_fp]])
        auc_p = float(roc_auc_score(y_p, pred_p))

        idx_rnp = rng.choice(n_rnp, size=M, replace=False)
        idx_fnp = rng.choice(n_fnp, size=M, replace=False)
        y_np = np.concatenate([np.zeros(M), np.ones(M)])
        pred_np = np.concatenate([r_np_arr[idx_rnp], f_np_arr[idx_fnp]])
        auc_np = float(roc_auc_score(y_np, pred_np))

        p_aucs.append(auc_p)
        np_aucs.append(auc_np)
        diff_aucs.append(auc_p - auc_np)

    return {
        "n_repeats": n_repeats,
        "seed": seed,
        "subsample_count_per_class": M,
        "counts": {
            "real_pause": n_rp,
            "real_non_pause": n_rnp,
            "fake_pause": n_fp,
            "fake_non_pause": n_fnp,
        },
        "pause_auc_mean": float(np.mean(p_aucs)),
        "pause_auc_sd": float(np.std(p_aucs, ddof=1)),
        "non_pause_auc_mean": float(np.mean(np_aucs)),
        "non_pause_auc_sd": float(np.std(np_aucs, ddof=1)),
        "diff_auc_mean": float(np.mean(diff_aucs)),
        "diff_auc_sd": float(np.std(diff_aucs, ddof=1)),
    }
