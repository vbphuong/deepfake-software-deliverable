"""Gated-attention MIL model for respiratory-consistency deepfake detection (PLAN_04 §6).

Architecture:
  window (10 s / 30 s)
   └─ Dense 4 s segments, stride 1 s (10 s -> 7 segments; 30 s -> 27)
   └─ Per segment: lag profile (16) + max, argmax, zero-lag (3) → 19-d coupling feature
   └─ Value MLP: 19 → 32 → 32
   └─ Attention input: value + hint summary (3) + quality summary (3)
   └─ Gated attention (Ilse et al. 2018), hidden 32
   └─ Head MLP: 32 → 16 → 1 (or 33 → 16 → 1 for M+B0)

Variants (config switches):
  M        — full model (pretrained SSL init, gated attention, hints + quality)
  M0       — random encoder init, same schedule
  M-mean   — mean pooling instead of gated attention
  M-nohint — attention input = value input only (no hints/quality)
  M-event  — only segments containing a pause onset (fallback to all if none)
  M+B0     — B0 score concatenated to head input
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

try:
    import torch
    import torch.nn as nn
except ImportError as e:
    raise ImportError(
        "PyTorch is required for respsync.milnet. Install with `pip install .[model]`."
    ) from e

from respsync.h1eval import SCORE_COLUMNS, check_test_split_guard, validate_scores_df
from respsync.sig10 import load_sig10
from respsync.sslnet import (
    LAG_STEPS,
    LAGS_S,
    SHOULDER_CHANNELS_4,
    SSLNet,
    extract_slice_with_boundary_pad,
    robust_zscore_per_window,
)

log = logging.getLogger(__name__)

# Segment parameters
SEGMENT_LEN = 40  # 4 s at 10 Hz
SEGMENT_STRIDE = 10  # 1 s at 10 Hz

VARIANT_DEFAULTS: dict[str, dict[str, Any]] = {
    "M": {
        "random_init": False,
        "use_attention": True,
        "use_hints": True,
        "event_only": False,
        "use_b0": False,
    },
    "M0": {
        "random_init": True,
        "use_attention": True,
        "use_hints": True,
        "event_only": False,
        "use_b0": False,
    },
    "M-mean": {
        "random_init": False,
        "use_attention": False,
        "use_hints": True,
        "event_only": False,
        "use_b0": False,
    },
    "M-nohint": {
        "random_init": False,
        "use_attention": True,
        "use_hints": False,
        "event_only": False,
        "use_b0": False,
    },
    "M-event": {
        "random_init": False,
        "use_attention": True,
        "use_hints": True,
        "event_only": True,
        "use_b0": False,
    },
    "M+B0": {
        "random_init": False,
        "use_attention": True,
        "use_hints": True,
        "event_only": False,
        "use_b0": True,
    },
}


# ──────────────────────────────────────────────────────────────────────────────
# Model Architecture
# ──────────────────────────────────────────────────────────────────────────────


class GatedAttentionMIL(nn.Module):
    """Gated-attention MIL pooling and classification head (Ilse et al. 2018)."""

    def __init__(
        self,
        coupling_dim: int = 19,
        hint_dim: int = 6,
        value_hidden: int = 32,
        attn_hidden: int = 32,
        use_attention: bool = True,
        use_hints: bool = True,
        use_b0: bool = False,
    ) -> None:
        super().__init__()
        self.use_attention = use_attention
        self.use_hints = use_hints
        self.use_b0 = use_b0

        # Value MLP: 19 -> 32 -> 32
        self.value_mlp = nn.Sequential(
            nn.Linear(coupling_dim, value_hidden),
            nn.GELU(),
            nn.Linear(value_hidden, value_hidden),
        )

        if use_attention:
            attn_in_dim = value_hidden + (hint_dim if use_hints else 0)
            self.attn_V = nn.Sequential(
                nn.Linear(attn_in_dim, attn_hidden),
                nn.Tanh(),
            )
            self.attn_U = nn.Sequential(
                nn.Linear(attn_in_dim, attn_hidden),
                nn.Sigmoid(),
            )
            self.attn_w = nn.Linear(attn_hidden, 1)

        head_in_dim = value_hidden + (1 if use_b0 else 0)
        self.head = nn.Sequential(
            nn.Linear(head_in_dim, 16),
            nn.GELU(),
            nn.Linear(16, 1),
        )

    def forward(
        self,
        coupling_feats: torch.Tensor,
        hint_feats: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        b0_score: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Forward pass through MIL head.

        Parameters
        ----------
        coupling_feats : torch.Tensor
            Shape (B, S, 19).
        hint_feats : torch.Tensor | None
            Shape (B, S, 6).
        mask : torch.Tensor | None
            Shape (B, S), bool. True = valid.
        b0_score : torch.Tensor | None
            Shape (B, 1), float.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor | None]
            - logits: shape (B, 1)
            - attention_weights: shape (B, S) or None
        """
        # Value representation: (B, S, 32)
        v = self.value_mlp(coupling_feats)

        if self.use_attention:
            if self.use_hints and hint_feats is not None:
                attn_in = torch.cat([v, hint_feats], dim=-1)
            else:
                attn_in = v

            h_V = self.attn_V(attn_in)
            h_U = self.attn_U(attn_in)
            a_logits = self.attn_w(h_V * h_U).squeeze(-1)  # (B, S)

            if mask is not None:
                a_logits = a_logits.masked_fill(~mask, -1e9)

            a_weights = torch.softmax(a_logits, dim=-1)

            # Handle case where all segments in a window are masked
            nan_mask = torch.isnan(a_weights)
            if nan_mask.any():
                a_weights = a_weights.masked_fill(nan_mask, 0.0)

            window_vec = (a_weights.unsqueeze(-1) * v).sum(dim=1)  # (B, 32)
        else:
            if mask is not None:
                mask_f = mask.float().unsqueeze(-1)  # (B, S, 1)
                count = mask_f.sum(dim=1).clamp(min=1.0)
                window_vec = (v * mask_f).sum(dim=1) / count  # (B, 32)
            else:
                window_vec = v.mean(dim=1)
            a_weights = None

        if self.use_b0 and b0_score is not None:
            window_vec = torch.cat([window_vec, b0_score], dim=-1)

        logits = self.head(window_vec)  # (B, 1)
        return logits, a_weights


class MILNet(nn.Module):
    """End-to-end model coupling the SSL 1D-CNN encoders and GatedAttentionMIL head."""

    def __init__(
        self,
        encoder: SSLNet,
        mil_head: GatedAttentionMIL,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.mil_head = mil_head
        # Register lags tensor
        self.register_buffer(
            "lags_s",
            torch.tensor(LAGS_S, dtype=torch.float32),
            persistent=False,
        )

    def extract_coupling_features(
        self,
        x_audio: torch.Tensor,
        x_shoulder: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the 19-d coupling features from raw segment slices.

        Parameters
        ----------
        x_audio : torch.Tensor
            Shape (B, S, 6, 40).
        x_shoulder : torch.Tensor
            Shape (B, S, 16, 4, 40).

        Returns
        -------
        torch.Tensor
            Shape (B, S, 19).
        """
        B, S, C_a, L_a = x_audio.shape
        _, _, N_lags, C_s, L_s = x_shoulder.shape

        # Encode audio segments: (B*S, 64)
        audio_flat = x_audio.reshape(B * S, C_a, L_a)
        e_a = self.encoder.encode_audio(audio_flat)

        # Encode shoulder lagged segments: (B*S*16, 64) -> (B*S, 16, 64)
        shoulder_flat = x_shoulder.reshape(B * S * N_lags, C_s, L_s)
        e_s = self.encoder.encode_shoulder(shoulder_flat).reshape(B * S, N_lags, 64)

        # Lag profile: cosine similarity across the 16 shifts -> (B*S, 16)
        lag_sims = (e_a.unsqueeze(1) * e_s).sum(dim=-1)

        # Max similarity, argmax lag, zero-lag similarity
        max_sim = lag_sims.max(dim=-1, keepdim=True).values  # (B*S, 1)
        argmax_idx = lag_sims.argmax(dim=-1)  # (B*S,)
        argmax_lag = self.lags_s[argmax_idx].unsqueeze(-1)  # (B*S, 1)
        zero_lag_sim = lag_sims[:, 5:6]  # LAG_STEPS[5] == 0  # (B*S, 1)

        coupling_flat = torch.cat([lag_sims, max_sim, argmax_lag, zero_lag_sim], dim=-1)
        return coupling_flat.reshape(B, S, 19)

    def forward(
        self,
        x_audio: torch.Tensor,
        x_shoulder: torch.Tensor,
        hint_feats: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        b0_score: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        coupling_feats = self.extract_coupling_features(x_audio, x_shoulder)
        return self.mil_head(coupling_feats, hint_feats, mask, b0_score)


# ──────────────────────────────────────────────────────────────────────────────
# Data Handling & Segment Pre-Extraction
# ──────────────────────────────────────────────────────────────────────────────


@dataclass
class WindowSegmentData:
    """Pre-extracted segment slices for a single window."""

    window_id: str
    type: str
    split: str
    speaker: str
    label: int
    n_segments: int
    audio_segments: np.ndarray  # (n_seg, 6, 40) float32
    shoulder_segments: np.ndarray  # (n_seg, 16, 4, 40) float32
    hint_feats: np.ndarray  # (n_seg, 6) float32
    valid_mask: np.ndarray  # (n_seg,) bool
    has_onset: np.ndarray  # (n_seg,) bool
    b0_full: float = 0.0
    b0_15: float = 0.0
    b0_thirds: tuple[float, float, float] = (0.0, 0.0, 0.0)
    # Per-third segment data (Requirement 1: no context leak across thirds)
    third_segments: list[WindowSegmentData] | None = None
    third_audio: np.ndarray | None = None  # (3, 7, 6, 40) float32
    third_shoulder: np.ndarray | None = None  # (3, 7, 16, 4, 40) float32
    third_hints: np.ndarray | None = None  # (3, 7, 6) float32
    third_valid_mask: np.ndarray | None = None  # (3, 7) bool
    third_has_onset: np.ndarray | None = None  # (3, 7) bool
    # 15 s segment unit (Requirement 2: strictly steps [0, 150))
    w15_segment: WindowSegmentData | None = None
    # Precomputed training crops: 21 crop starts (0..20 s, 1 s step) for train windows
    crop_segments: list[WindowSegmentData] | None = None


def slice_sig_dict(sig: dict[str, Any], start_step: int, end_step: int) -> dict[str, Any]:
    """Slice 1D/2D arrays in sig dictionary to [start_step:end_step] along last axis."""
    sliced: dict[str, Any] = {}
    for k, v in sig.items():
        if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[-1] >= end_step:
            sliced[k] = v[..., start_step:end_step]
        else:
            sliced[k] = v
    return sliced


def preextract_window_segments(
    audio_arr: np.ndarray,
    shoulder_arr: np.ndarray,
    sig: dict[str, Any],
    window_id: str,
    wtype: str,
    split: str,
    speaker: str,
    label: int,
    b0_full: float = 0.0,
    b0_thirds: tuple[float, float, float] = (0.0, 0.0, 0.0),
    b0_15: float = 0.0,
) -> WindowSegmentData:
    """Pre-extract all 4 s dense segment slices at stride 1 s for a window."""
    T = audio_arr.shape[1]
    n_seg = max(1, (T - SEGMENT_LEN) // SEGMENT_STRIDE + 1)

    audio_slices = []
    shoulder_slices = []
    hint_rows = []
    valid_mask = []
    has_onset = []

    pause_mask = sig["pause_mask"].astype(np.float32)
    pause_onset = sig["pause_onset"].astype(np.float32)
    pause_dur = sig["pause_duration"].astype(np.float32)
    motion_energy = sig["motion_energy"].astype(np.float32)
    corr_lr = np.nan_to_num(sig["corr_lr"].astype(np.float32), nan=0.0)
    side_valid_l = sig["side_valid_l"].astype(np.float32)
    side_valid_r = sig["side_valid_r"].astype(np.float32)

    for k in range(n_seg):
        t_k = k * SEGMENT_STRIDE
        seg_end = min(t_k + SEGMENT_LEN, T)

        # Audio segment (6, 40)
        a_seg = extract_slice_with_boundary_pad(audio_arr, t_k, length=SEGMENT_LEN)
        audio_slices.append(a_seg)

        # Shoulder lagged slices (16, 4, 40)
        lag_slices = []
        for step in LAG_STEPS:
            s_slice = extract_slice_with_boundary_pad(
                shoulder_arr, t_k + step, length=SEGMENT_LEN
            )
            lag_slices.append(s_slice)
        shoulder_slices.append(np.stack(lag_slices, axis=0))

        # Hint & Quality summary (6,)
        p_mask_mean = float(np.mean(pause_mask[t_k:seg_end]))
        onsets_count = float(np.sum(pause_onset[t_k:seg_end] > 0.5))
        p_dur_mean = float(np.mean(pause_dur[t_k:seg_end]))
        m_energy_mean = float(np.mean(motion_energy[t_k:seg_end]))
        c_lr_mean = float(np.mean(corr_lr[t_k:seg_end]))
        sv_mean = 0.5 * (float(np.mean(side_valid_l[t_k:seg_end])) +
                         float(np.mean(side_valid_r[t_k:seg_end])))

        hint_rows.append([
            p_mask_mean, onsets_count, p_dur_mean,
            m_energy_mean, c_lr_mean, sv_mean,
        ])

        # Valid mask: True if at least one side is valid
        is_val = (float(np.mean(side_valid_l[t_k:seg_end])) > 0.01 or
                  float(np.mean(side_valid_r[t_k:seg_end])) > 0.01)
        valid_mask.append(is_val)

        # Has onset
        has_on = onsets_count > 0.5
        has_onset.append(has_on)

    return WindowSegmentData(
        window_id=window_id,
        type=wtype,
        split=split,
        speaker=speaker,
        label=label,
        n_segments=n_seg,
        audio_segments=np.stack(audio_slices, axis=0).astype(np.float32),
        shoulder_segments=np.stack(shoulder_slices, axis=0).astype(np.float32),
        hint_feats=np.array(hint_rows, dtype=np.float32),
        valid_mask=np.array(valid_mask, dtype=bool),
        has_onset=np.array(has_onset, dtype=bool),
        b0_full=b0_full,
        b0_15=b0_15,
        b0_thirds=b0_thirds,
    )


class PreprocessedMILDataset:
    """In-memory dataset holding pre-extracted segment tensors."""

    def __init__(
        self,
        windows: list[WindowSegmentData],
        split: str,
    ) -> None:
        self.split = split
        self.windows = windows
        self.real_windows = [w for w in windows if w.label == 0]
        self.fake_windows = [w for w in windows if w.label == 1]

        # Speaker index
        self.speaker_to_windows: dict[str, list[WindowSegmentData]] = {}
        for w in windows:
            self.speaker_to_windows.setdefault(w.speaker, []).append(w)
        self.unique_speakers = sorted(self.speaker_to_windows.keys())

        log.info(
            "Dataset split='%s': %d total (%d real, %d fake), %d speakers",
            split, len(windows), len(self.real_windows), len(self.fake_windows),
            len(self.unique_speakers),
        )


def load_mil_dataset(
    real_items: list[dict[str, Any]],
    fake_items: list[dict[str, Any]],
    sig_dir: str | Path,
    split: str,
    audio_stats: dict[str, float],
    b0_scores_df: pd.DataFrame | None = None,
    final: bool = False,
    precompute_crops: bool = True,
) -> PreprocessedMILDataset:
    """Load signals, robust normalise matching SSL, and pre-extract all segments."""
    check_test_split_guard(split, final=final)
    sig_p = Path(sig_dir)

    # Audio normalization parameters
    p_mean = audio_stats.get("pause_duration_mean", 0.1)
    p_std = audio_stats.get("pause_duration_std", 0.25)

    # Build B0 lookup map if provided
    b0_map_full: dict[tuple[str, str], float] = {}
    b0_map_15: dict[tuple[str, str], float] = {}
    b0_map_thirds: dict[tuple[str, str], tuple[float, float, float]] = {}
    if b0_scores_df is not None:
        for (wid, wtype), grp in b0_scores_df.groupby(["window_id", "type"]):
            sub30 = grp[grp["L"] == 30]
            if not sub30.empty:
                val30 = float(sub30["score"].iloc[0])
            else:
                sub15_tmp = grp[grp["L"] == 15]
                val30 = float(sub15_tmp["score"].iloc[0]) if not sub15_tmp.empty else 0.0
            b0_map_full[(str(wid), str(wtype))] = val30

            sub15 = grp[grp["L"] == 15]
            val15 = float(sub15["score"].iloc[0]) if not sub15.empty else val30
            b0_map_15[(str(wid), str(wtype))] = val15

            sub10 = grp[grp["L"] == 10].sort_values("sub_idx")
            if len(sub10) >= 3:
                vals = (
                    float(sub10["score"].iloc[0]),
                    float(sub10["score"].iloc[1]),
                    float(sub10["score"].iloc[2]),
                )
            elif len(sub10) == 1:
                vals = (float(sub10["score"].iloc[0]), 0.0, 0.0)
            else:
                vals = (0.0, 0.0, 0.0)
            b0_map_thirds[(str(wid), str(wtype))] = vals

    items = [it for it in (real_items + fake_items) if it["split"] == split]
    window_data_list: list[WindowSegmentData] = []

    for it in items:
        wid = str(it["window_id"])
        wtype = str(it["type"])
        spk = str(it["speaker"])
        fstem = str(it["file_stem"])
        label = 0 if wtype == "real" else 1

        npz_p = sig_p / f"{fstem}.npz"
        if not npz_p.exists():
            continue

        sig = load_sig10(npz_p)

        # 1. Audio normalization: window robust-z for energy & flatness
        raw_ef = np.stack([
            sig["audio_energy"].astype(np.float32),
            sig["audio_flatness"].astype(np.float32),
        ], axis=0)
        norm_ef = robust_zscore_per_window(raw_ef)
        norm_pdur = ((sig["pause_duration"] - p_mean) / p_std).astype(np.float32)

        audio_arr = np.stack([
            norm_ef[0],
            norm_ef[1],
            sig["speech_mask"].astype(np.float32),
            sig["pause_mask"].astype(np.float32),
            sig["pause_onset"].astype(np.float32),
            norm_pdur,
        ], axis=0)

        # 2. Shoulder normalization: window robust-z across 4 channels
        raw_shoulder = np.stack(
            [sig[c].astype(np.float32) for c in SHOULDER_CHANNELS_4], axis=0
        )
        norm_shoulder = robust_zscore_per_window(raw_shoulder)

        b0_f = b0_map_full.get((wid, wtype), 0.0)
        b0_15_val = b0_map_15.get((wid, wtype), b0_f)
        b0_t = b0_map_thirds.get((wid, wtype), (0.0, 0.0, 0.0))

        wdata = preextract_window_segments(
            audio_arr, norm_shoulder, sig,
            window_id=wid, wtype=wtype, split=split, speaker=spk, label=label,
            b0_full=b0_f, b0_thirds=b0_t, b0_15=b0_15_val,
        )

        T_steps = audio_arr.shape[1]

        # Extract 10 s thirds from 100-step slice only (Requirement 1: no context leak)
        third_segments_list: list[WindowSegmentData] = []
        n_thirds = min(3, max(1, T_steps // 100))
        for k in range(n_thirds):
            s_step = k * 100
            e_step = s_step + 100
            if e_step <= T_steps:
                a_slice = audio_arr[:, s_step:e_step]
                s_slice = norm_shoulder[:, s_step:e_step]
                sig_slice = slice_sig_dict(sig, s_step, e_step)
            else:
                a_slice = audio_arr[:, s_step:]
                s_slice = norm_shoulder[:, s_step:]
                sig_slice = slice_sig_dict(sig, s_step, T_steps)
            b0_k = b0_t[k] if k < len(b0_t) else b0_f
            sub_w = preextract_window_segments(
                a_slice, s_slice, sig_slice,
                window_id=wid, wtype=wtype, split=split, speaker=spk, label=label,
                b0_full=b0_k, b0_thirds=(b0_k, 0.0, 0.0),
            )
            third_segments_list.append(sub_w)

        wdata.third_segments = third_segments_list
        if third_segments_list:
            wdata.third_audio = np.stack(
                [sw.audio_segments for sw in third_segments_list], axis=0
            )
            wdata.third_shoulder = np.stack(
                [sw.shoulder_segments for sw in third_segments_list], axis=0
            )
            wdata.third_hints = np.stack(
                [sw.hint_feats for sw in third_segments_list], axis=0
            )
            wdata.third_valid_mask = np.stack(
                [sw.valid_mask for sw in third_segments_list], axis=0
            )
            wdata.third_has_onset = np.stack(
                [sw.has_onset for sw in third_segments_list], axis=0
            )

        # Extract 15 s unit from [0, 150) slice (Requirement 2: strictly steps [0, 150))
        if T_steps >= 150:
            a_15 = audio_arr[:, :150]
            s_15 = norm_shoulder[:, :150]
            sig_15 = slice_sig_dict(sig, 0, 150)
            wdata.w15_segment = preextract_window_segments(
                a_15, s_15, sig_15,
                window_id=wid, wtype=wtype, split=split, speaker=spk, label=label,
                b0_full=b0_15_val, b0_thirds=(b0_15_val, 0.0, 0.0), b0_15=b0_15_val,
            )

        # Precompute all 21 possible crop starts (0..20 s, 1 s step) for train windows
        if split == "train" and precompute_crops:
            crop_segments_list: list[WindowSegmentData] = []
            max_start_sec = max(0, (T_steps - 100) // 10)
            n_crops = min(21, max_start_sec + 1)
            for s_sec in range(n_crops):
                s_step = s_sec * 10
                e_step = s_step + 100
                a_crop = audio_arr[:, s_step:e_step]
                s_crop = norm_shoulder[:, s_step:e_step]
                sig_crop = slice_sig_dict(sig, s_step, e_step)
                # B0 score of third nearest to crop: round(start_s / 10), clipped 0..2
                third_idx = min(2, max(0, int(round(s_sec / 10.0))))
                b0_crop = b0_t[third_idx] if third_idx < len(b0_t) else b0_f
                crop_w = preextract_window_segments(
                    a_crop, s_crop, sig_crop,
                    window_id=wid, wtype=wtype, split=split, speaker=spk, label=label,
                    b0_full=b0_crop, b0_thirds=(b0_crop, 0.0, 0.0),
                )
                crop_segments_list.append(crop_w)
            wdata.crop_segments = crop_segments_list

        window_data_list.append(wdata)

    return PreprocessedMILDataset(window_data_list, split=split)


# ──────────────────────────────────────────────────────────────────────────────
# Training
# ──────────────────────────────────────────────────────────────────────────────


def train_mil(
    ssl_checkpoint: str | Path,
    train_dataset: PreprocessedMILDataset,
    val_dataset: PreprocessedMILDataset,
    run_dir: str | Path,
    variant: str = "M",
    seed: int = 42,
    max_epochs: int = 40,
    frozen_epochs: int = 10,
    lr_head: float = 1e-3,
    lr_encoder: float = 1e-4,
    weight_decay: float = 1e-4,
    batch_size: int = 32,
    crops_per_window: int = 3,
    patience: int = 8,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Train the MIL model end-to-end with the scheduled unfreezing."""
    # Assert fit never sees val or test
    for w in train_dataset.windows:
        assert w.split == "train", f"Fit saw non-train window {w.window_id} ({w.split})!"

    run_p = Path(run_dir)
    run_p.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    vcfg = VARIANT_DEFAULTS.get(variant, VARIANT_DEFAULTS["M"])

    # 1. Initialize SSL encoder
    encoder = SSLNet(shoulder_in_channels=4, emb_dim=64)
    if not vcfg["random_init"]:
        ckpt = torch.load(ssl_checkpoint, map_location="cpu", weights_only=False)
        encoder.load_state_dict(ckpt["model_state_dict"])
    encoder = encoder.to(device)

    # 2. Initialize GatedAttentionMIL head
    mil_head = GatedAttentionMIL(
        coupling_dim=19,
        hint_dim=6,
        value_hidden=32,
        attn_hidden=32,
        use_attention=vcfg["use_attention"],
        use_hints=vcfg["use_hints"],
        use_b0=vcfg["use_b0"],
    ).to(device)

    model = MILNet(encoder, mil_head).to(device)

    # Loss with class weighting
    n_real = len(train_dataset.real_windows)
    n_fake = len(train_dataset.fake_windows)
    pos_weight = torch.tensor([n_real / max(n_fake, 1)], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_val_auc = -1.0
    best_epoch = 0
    train_losses: list[float] = []
    val_aucs: list[float] = []
    no_improve = 0

    t0_train = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        is_frozen = epoch <= frozen_epochs

        # Freeze/unfreeze encoder
        for p in model.encoder.parameters():
            p.requires_grad = not is_frozen
        if is_frozen:
            model.encoder.eval()
        else:
            model.encoder.train()
        model.mil_head.train()

        # Build optimizer with appropriate lr
        if epoch == 1 or epoch == frozen_epochs + 1:
            if is_frozen:
                optim_params = [{"params": model.mil_head.parameters(), "lr": lr_head}]
            else:
                optim_params = [
                    {"params": model.mil_head.parameters(), "lr": lr_head},
                    {"params": model.encoder.parameters(), "lr": lr_encoder},
                ]
            optimiser = torch.optim.AdamW(optim_params, weight_decay=weight_decay)

        # Speaker-balanced sampling of windows (Requirement 6)
        spk_counts = [
            len(train_dataset.speaker_to_windows[s]) for s in train_dataset.unique_speakers
        ]
        W = max(1, int(np.median(spk_counts))) if spk_counts else 1

        spks = list(train_dataset.unique_speakers)
        rng.shuffle(spks)

        # Draw W windows per speaker with replacement
        sampled_windows: list[WindowSegmentData] = []
        for spk in spks:
            spk_wins = train_dataset.speaker_to_windows[spk]
            chosen_idxs = rng.choice(len(spk_wins), size=W, replace=True)
            for idx in chosen_idxs:
                sampled_windows.append(spk_wins[idx])
        rng.shuffle(sampled_windows)

        epoch_loss = 0.0
        n_batches = 0

        # Process in batches
        for batch_start in range(0, len(sampled_windows), batch_size):
            batch_wins = sampled_windows[batch_start : batch_start + batch_size]
            if not batch_wins:
                continue

            # For each window, draw crops_per_window 10 s crops (7 segments each)
            batch_audio = []
            batch_shoulder = []
            batch_hints = []
            batch_mask = []
            batch_b0 = []
            batch_labels = []

            for wdata in batch_wins:
                has_crops = bool(wdata.crop_segments)
                if has_crops and wdata.crop_segments:
                    n_crops_avail = len(wdata.crop_segments)
                else:
                    n_crops_avail = max(1, wdata.n_segments - 6)

                for _ in range(crops_per_window):
                    if has_crops and wdata.crop_segments:
                        crop_idx = int(rng.integers(0, n_crops_avail))
                        crop_w = wdata.crop_segments[crop_idx]
                        a_crop = crop_w.audio_segments  # (7, 6, 40)
                        s_crop = crop_w.shoulder_segments  # (7, 16, 4, 40)
                        h_crop = crop_w.hint_feats  # (7, 6)
                        m_crop = crop_w.valid_mask.copy()  # (7,)
                        on_crop = crop_w.has_onset  # (7,)
                        # B0 score of third nearest to crop: round(start_s / 10), clipped 0..2
                        start_s = crop_idx  # 0..20 seconds
                        third_idx = min(2, max(0, int(round(start_s / 10.0))))
                        if third_idx < len(wdata.b0_thirds):
                            b0_crop = wdata.b0_thirds[third_idx]
                        else:
                            b0_crop = wdata.b0_full
                    else:
                        n_seg = wdata.n_segments
                        max_start_seg = max(0, n_seg - 7)
                        s_idx = int(rng.integers(0, max_start_seg + 1)) if max_start_seg > 0 else 0
                        e_idx = s_idx + 7
                        a_crop = wdata.audio_segments[s_idx:e_idx]
                        s_crop = wdata.shoulder_segments[s_idx:e_idx]
                        h_crop = wdata.hint_feats[s_idx:e_idx]
                        m_crop = wdata.valid_mask[s_idx:e_idx].copy()
                        on_crop = wdata.has_onset[s_idx:e_idx]
                        third_idx = min(2, max(0, int(round(s_idx / 10.0))))
                        if third_idx < len(wdata.b0_thirds):
                            b0_crop = wdata.b0_thirds[third_idx]
                        else:
                            b0_crop = wdata.b0_full

                    if vcfg["event_only"]:
                        if np.any(on_crop):
                            m_crop = m_crop & on_crop

                    batch_audio.append(a_crop)
                    batch_shoulder.append(s_crop)
                    batch_hints.append(h_crop)
                    batch_mask.append(m_crop)
                    batch_b0.append([b0_crop])
                    batch_labels.append(float(wdata.label))

            x_a_t = torch.from_numpy(np.stack(batch_audio, axis=0)).to(device)
            x_s_t = torch.from_numpy(np.stack(batch_shoulder, axis=0)).to(device)
            h_t = torch.from_numpy(np.stack(batch_hints, axis=0)).to(device)
            m_t = torch.from_numpy(np.stack(batch_mask, axis=0)).to(device)
            b0_t = torch.tensor(batch_b0, dtype=torch.float32, device=device)
            y_t = torch.tensor(batch_labels, dtype=torch.float32, device=device).unsqueeze(-1)

            optimiser.zero_grad()
            logits, _ = model(x_a_t, x_s_t, h_t, m_t, b0_t)
            loss = criterion(logits, y_t)
            loss.backward()
            optimiser.step()

            epoch_loss += loss.item()
            n_batches += 1

        avg_loss = epoch_loss / max(n_batches, 1)
        train_losses.append(avg_loss)

        # Validation on fixed 10 s thirds
        val_auc = evaluate_mil_val(model, val_dataset, vcfg, device=device)
        val_aucs.append(val_auc)

        log.info(
            "[%s seed %d] Epoch %02d/%02d  loss=%.4f  val_auc=%.4f  frozen=%s",
            variant, seed, epoch, max_epochs, avg_loss, val_auc, is_frozen,
        )

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_epoch = epoch
            no_improve = 0
            # Save checkpoint
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_auc": val_auc,
                    "variant": variant,
                    "seed": seed,
                },
                run_p / "best_model.pt",
            )
        else:
            no_improve += 1
            if no_improve >= patience:
                log.info("Early stopping at epoch %d (patience %d)", epoch, patience)
                break

    wall_time = time.perf_counter() - t0_train

    # Save summary files
    summary = {
        "variant": variant,
        "seed": seed,
        "max_epochs": max_epochs,
        "frozen_epochs": frozen_epochs,
        "best_epoch": best_epoch,
        "best_val_auc": round(best_val_auc, 4),
        "wall_time_s": round(wall_time, 1),
        "n_train_real": n_real,
        "n_train_fake": n_fake,
        "variant_config": vcfg,
    }
    with open(run_p / "config.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    val_metrics = {
        "best_epoch": best_epoch,
        "best_val_auc": round(best_val_auc, 4),
        "wall_time_s": round(wall_time, 1),
    }
    with open(run_p / "val_metrics.json", "w", encoding="utf-8") as f:
        json.dump(val_metrics, f, indent=2)

    _save_loss_curves(train_losses, val_aucs, run_p / "loss_curves.png")

    # Write done.json only after training finishes (Requirement 3: resume)
    done_payload = {
        "status": "completed",
        "variant": variant,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_auc": round(best_val_auc, 4),
        "wall_time_s": round(wall_time, 1),
    }
    with open(run_p / "done.json", "w", encoding="utf-8") as f:
        json.dump(done_payload, f, indent=2)

    return summary


def evaluate_mil_val(
    model: MILNet,
    val_dataset: PreprocessedMILDataset,
    vcfg: dict[str, Any],
    device: torch.device | str = "cpu",
) -> float:
    """Evaluate pooled AUC on val at L=10 using fixed thirds."""
    model.eval()
    scores: list[float] = []
    labels: list[int] = []

    with torch.no_grad():
        for wdata in val_dataset.windows:
            label = wdata.label
            if wdata.third_segments:
                for sub_i, sub_w in enumerate(wdata.third_segments):
                    a_seg = sub_w.audio_segments[np.newaxis]
                    s_seg = sub_w.shoulder_segments[np.newaxis]
                    h_seg = sub_w.hint_feats[np.newaxis]
                    m_seg = sub_w.valid_mask.copy()[np.newaxis]
                    on_seg = sub_w.has_onset
                    if vcfg["event_only"]:
                        if np.any(on_seg):
                            m_seg[0] = m_seg[0] & on_seg

                    b0_val = (
                        wdata.b0_thirds[sub_i]
                        if sub_i < len(wdata.b0_thirds)
                        else wdata.b0_full
                    )
                    x_a = torch.from_numpy(a_seg).to(device)
                    x_s = torch.from_numpy(s_seg).to(device)
                    h_t = torch.from_numpy(h_seg).to(device)
                    m_t = torch.from_numpy(m_seg).to(device)
                    b0_t = torch.tensor([[b0_val]], dtype=torch.float32, device=device)

                    logit, _ = model(x_a, x_s, h_t, m_t, b0_t)
                    prob = torch.sigmoid(logit).item()
                    scores.append(prob)
                    labels.append(label)
            else:
                n_seg = wdata.n_segments
                if n_seg >= 27:
                    third_slices = [(0, 7), (10, 17), (20, 27)]
                    third_b0s = [wdata.b0_thirds[0], wdata.b0_thirds[1], wdata.b0_thirds[2]]
                elif n_seg >= 7:
                    third_slices = [(0, 7)]
                    third_b0s = [wdata.b0_full]
                else:
                    third_slices = [(0, n_seg)]
                    third_b0s = [wdata.b0_full]

                for (s_idx, e_idx), b0_val in zip(third_slices, third_b0s, strict=False):
                    a_seg = wdata.audio_segments[s_idx:e_idx][np.newaxis]
                    s_seg = wdata.shoulder_segments[s_idx:e_idx][np.newaxis]
                    h_seg = wdata.hint_feats[s_idx:e_idx][np.newaxis]
                    m_seg = wdata.valid_mask[s_idx:e_idx].copy()[np.newaxis]
                    on_seg = wdata.has_onset[s_idx:e_idx]

                    if vcfg["event_only"]:
                        if np.any(on_seg):
                            m_seg[0] = m_seg[0] & on_seg

                    x_a = torch.from_numpy(a_seg).to(device)
                    x_s = torch.from_numpy(s_seg).to(device)
                    h_t = torch.from_numpy(h_seg).to(device)
                    m_t = torch.from_numpy(m_seg).to(device)
                    b0_t = torch.tensor([[b0_val]], dtype=torch.float32, device=device)

                    logit, _ = model(x_a, x_s, h_t, m_t, b0_t)
                    prob = torch.sigmoid(logit).item()
                    scores.append(prob)
                    labels.append(label)

    if len(np.unique(labels)) < 2:
        return 0.5
    try:
        return float(roc_auc_score(labels, scores))
    except ValueError:
        return 0.5


# ──────────────────────────────────────────────────────────────────────────────
# Scoring & Attention Export
# ──────────────────────────────────────────────────────────────────────────────


def score_mil_dataset(
    model_checkpoint: str | Path,
    ssl_checkpoint: str | Path,
    dataset: PreprocessedMILDataset,
    out_scores_csv: str | Path,
    variant: str = "M",
    device: torch.device | str = "cpu",
    attention_csv: str | Path | None = None,
    final: bool = False,
) -> pd.DataFrame:
    """Score all windows in dataset for L=30 and L=10 (thirds) conforming to SCORE_COLUMNS."""
    check_test_split_guard(dataset.split, final=final)
    vcfg = VARIANT_DEFAULTS.get(variant, VARIANT_DEFAULTS["M"])

    encoder = SSLNet(shoulder_in_channels=4, emb_dim=64)
    mil_head = GatedAttentionMIL(
        coupling_dim=19, hint_dim=6, value_hidden=32, attn_hidden=32,
        use_attention=vcfg["use_attention"],
        use_hints=vcfg["use_hints"],
        use_b0=vcfg["use_b0"],
    )
    model = MILNet(encoder, mil_head).to(device)

    ckpt = torch.load(model_checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    score_records: list[dict[str, Any]] = []
    attn_records: list[dict[str, Any]] = []

    with torch.no_grad():
        for wdata in dataset.windows:
            wid = wdata.window_id
            wtype = wdata.type
            split = wdata.split
            spk = wdata.speaker
            n_seg = wdata.n_segments

            # 1. Full window (L=30 or 15)
            L_full = 30 if n_seg >= 27 else (15 if n_seg >= 12 else 10)
            a_full = wdata.audio_segments[np.newaxis]
            s_full = wdata.shoulder_segments[np.newaxis]
            h_full = wdata.hint_feats[np.newaxis]
            m_full = wdata.valid_mask.copy()[np.newaxis]
            on_full = wdata.has_onset

            if vcfg["event_only"]:
                if np.any(on_full):
                    m_full[0] = m_full[0] & on_full

            x_a = torch.from_numpy(a_full).to(device)
            x_s = torch.from_numpy(s_full).to(device)
            h_t = torch.from_numpy(h_full).to(device)
            m_t = torch.from_numpy(m_full).to(device)
            b0_t = torch.tensor([[wdata.b0_full]], dtype=torch.float32, device=device)

            logit_full, aw_full = model(x_a, x_s, h_t, m_t, b0_t)
            score_full = torch.sigmoid(logit_full).item()

            score_records.append({
                "window_id": wid,
                "sub_idx": 0,
                "L": L_full,
                "type": wtype,
                "split": split,
                "speaker": spk,
                "score": float(score_full),
            })

            # Record attention for full window
            if attention_csv is not None and aw_full is not None:
                weights = aw_full[0].cpu().numpy()
                for k in range(n_seg):
                    attn_records.append({
                        "window_id": wid,
                        "sub_idx": 0,
                        "L": L_full,
                        "type": wtype,
                        "segment_start_s": round(k * 1.0, 1),
                        "attention": round(float(weights[k]), 6),
                    })

            # 2. 10 s thirds for 30 s windows
            if wdata.third_segments:
                for sub_i, sub_w in enumerate(wdata.third_segments):
                    b0_val = (
                        wdata.b0_thirds[sub_i]
                        if sub_i < len(wdata.b0_thirds)
                        else wdata.b0_full
                    )
                    a_third = sub_w.audio_segments[np.newaxis]
                    s_third = sub_w.shoulder_segments[np.newaxis]
                    h_third = sub_w.hint_feats[np.newaxis]
                    m_third = sub_w.valid_mask.copy()[np.newaxis]
                    on_third = sub_w.has_onset

                    if vcfg["event_only"]:
                        if np.any(on_third):
                            m_third[0] = m_third[0] & on_third

                    x_a_3 = torch.from_numpy(a_third).to(device)
                    x_s_3 = torch.from_numpy(s_third).to(device)
                    h_t_3 = torch.from_numpy(h_third).to(device)
                    m_t_3 = torch.from_numpy(m_third).to(device)
                    b0_t_3 = torch.tensor([[b0_val]], dtype=torch.float32, device=device)

                    logit_3, aw_3 = model(x_a_3, x_s_3, h_t_3, m_t_3, b0_t_3)
                    score_3 = torch.sigmoid(logit_3).item()

                    score_records.append({
                        "window_id": wid,
                        "sub_idx": sub_i,
                        "L": 10,
                        "type": wtype,
                        "split": split,
                        "speaker": spk,
                        "score": float(score_3),
                    })

                    if attention_csv is not None and aw_3 is not None:
                        weights_3 = aw_3[0].cpu().numpy()
                        for seg_i in range(len(weights_3)):
                            t_sec = (sub_i * 10 + seg_i) * 1.0
                            attn_records.append({
                                "window_id": wid,
                                "sub_idx": sub_i,
                                "L": 10,
                                "type": wtype,
                                "segment_start_s": round(t_sec, 1),
                                "attention": round(float(weights_3[seg_i]), 6),
                            })
            elif n_seg >= 27:
                third_slices = [(0, 7), (10, 17), (20, 27)]
                for sub_i, ((s_idx, e_idx), b0_val) in enumerate(
                    zip(third_slices, wdata.b0_thirds, strict=False)
                ):
                    a_third = wdata.audio_segments[s_idx:e_idx][np.newaxis]
                    s_third = wdata.shoulder_segments[s_idx:e_idx][np.newaxis]
                    h_third = wdata.hint_feats[s_idx:e_idx][np.newaxis]
                    m_third = wdata.valid_mask[s_idx:e_idx].copy()[np.newaxis]
                    on_third = wdata.has_onset[s_idx:e_idx]

                    if vcfg["event_only"]:
                        if np.any(on_third):
                            m_third[0] = m_third[0] & on_third

                    x_a_3 = torch.from_numpy(a_third).to(device)
                    x_s_3 = torch.from_numpy(s_third).to(device)
                    h_t_3 = torch.from_numpy(h_third).to(device)
                    m_t_3 = torch.from_numpy(m_third).to(device)
                    b0_t_3 = torch.tensor([[b0_val]], dtype=torch.float32, device=device)

                    logit_3, aw_3 = model(x_a_3, x_s_3, h_t_3, m_t_3, b0_t_3)
                    score_3 = torch.sigmoid(logit_3).item()

                    score_records.append({
                        "window_id": wid,
                        "sub_idx": sub_i,
                        "L": 10,
                        "type": wtype,
                        "split": split,
                        "speaker": spk,
                        "score": float(score_3),
                    })

                    if attention_csv is not None and aw_3 is not None:
                        weights_3 = aw_3[0].cpu().numpy()
                        for seg_i in range(7):
                            t_sec = (s_idx + seg_i) * 1.0
                            attn_records.append({
                                "window_id": wid,
                                "sub_idx": sub_i,
                                "L": 10,
                                "type": wtype,
                                "segment_start_s": round(t_sec, 1),
                                "attention": round(float(weights_3[seg_i]), 6),
                            })
            elif n_seg >= 7:
                # 10 s window or first 10 s of 15 s window
                a_10 = wdata.audio_segments[:7][np.newaxis]
                s_10 = wdata.shoulder_segments[:7][np.newaxis]
                h_10 = wdata.hint_feats[:7][np.newaxis]
                m_10 = wdata.valid_mask[:7].copy()[np.newaxis]
                on_10 = wdata.has_onset[:7]

                if vcfg["event_only"]:
                    if np.any(on_10):
                        m_10[0] = m_10[0] & on_10

                x_a_10 = torch.from_numpy(a_10).to(device)
                x_s_10 = torch.from_numpy(s_10).to(device)
                h_t_10 = torch.from_numpy(h_10).to(device)
                m_t_10 = torch.from_numpy(m_10).to(device)
                b0_t_10 = torch.tensor([[wdata.b0_full]], dtype=torch.float32, device=device)

                logit_10, _ = model(x_a_10, x_s_10, h_t_10, m_t_10, b0_t_10)
                score_10 = torch.sigmoid(logit_10).item()

                score_records.append({
                    "window_id": wid,
                    "sub_idx": 0,
                    "L": 10,
                    "type": wtype,
                    "split": split,
                    "speaker": spk,
                    "score": float(score_10),
                })

            # 3. First 15 s for 30 s windows (matching F3 evaluation comparison)
            if L_full == 30 and wtype == "real":
                if wdata.w15_segment is not None:
                    sub_15 = wdata.w15_segment
                    a_15 = sub_15.audio_segments[np.newaxis]
                    s_15 = sub_15.shoulder_segments[np.newaxis]
                    h_15 = sub_15.hint_feats[np.newaxis]
                    m_15 = sub_15.valid_mask.copy()[np.newaxis]
                    on_15 = sub_15.has_onset
                    b0_val_15 = getattr(sub_15, "b0_15", getattr(wdata, "b0_15", wdata.b0_full))
                elif n_seg >= 12:
                    a_15 = wdata.audio_segments[:12][np.newaxis]
                    s_15 = wdata.shoulder_segments[:12][np.newaxis]
                    h_15 = wdata.hint_feats[:12][np.newaxis]
                    m_15 = wdata.valid_mask[:12].copy()[np.newaxis]
                    on_15 = wdata.has_onset[:12]
                    b0_val_15 = getattr(wdata, "b0_15", wdata.b0_full)
                else:
                    a_15 = None

                if a_15 is not None:
                    if vcfg["event_only"]:
                        if np.any(on_15):
                            m_15[0] = m_15[0] & on_15

                    x_a_15 = torch.from_numpy(a_15).to(device)
                    x_s_15 = torch.from_numpy(s_15).to(device)
                    h_t_15 = torch.from_numpy(h_15).to(device)
                    m_t_15 = torch.from_numpy(m_15).to(device)
                    b0_t_15 = torch.tensor([[b0_val_15]], dtype=torch.float32, device=device)

                    logit_15, _ = model(x_a_15, x_s_15, h_t_15, m_t_15, b0_t_15)
                    score_15 = torch.sigmoid(logit_15).item()

                    score_records.append({
                        "window_id": wid,
                        "sub_idx": 0,
                        "L": 15,
                        "type": wtype,
                        "split": split,
                        "speaker": spk,
                        "score": float(score_15),
                    })

    df_out = pd.DataFrame(score_records, columns=list(SCORE_COLUMNS))
    validate_scores_df(df_out)
    out_p = Path(out_scores_csv)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(out_p, index=False)

    if attention_csv is not None and attn_records:
        attn_df = pd.DataFrame(attn_records)
        attn_p = Path(attention_csv)
        attn_p.parent.mkdir(parents=True, exist_ok=True)
        attn_df.to_csv(attn_p, index=False)

    return df_out


def ensemble_scores(
    score_files: list[str | Path],
    out_csv: str | Path,
) -> pd.DataFrame:
    """Ensemble scores across seeds by merging on keys and taking the arithmetic mean.

    Merges on [window_id, sub_idx, L, type, split, speaker] and asserts:
    1. No duplicate keys in any seed file.
    2. Identical key sets across all seed files.
    """
    if not score_files:
        raise ValueError("score_files must not be empty")

    dfs = []
    merge_cols = ["window_id", "sub_idx", "L", "type", "split", "speaker"]

    for f in score_files:
        p = Path(f)
        if not p.exists():
            raise FileNotFoundError(f"Score file {p} not found")
        df = pd.read_csv(p)
        validate_scores_df(df)
        dups = df.duplicated(subset=merge_cols)
        assert not dups.any(), (
            f"Duplicate keys found in score file {p}: {df[dups][merge_cols].head()}"
        )
        dfs.append(df)

    # Check identical key sets across all seed files (Requirement 4)
    base_keys = set(zip(*(dfs[0][col] for col in merge_cols), strict=False))
    for i, df in enumerate(dfs[1:], start=1):
        other_keys = set(zip(*(df[col] for col in merge_cols), strict=False))
        assert base_keys == other_keys, (
            f"Key sets do not match between {score_files[0]} ({len(base_keys)} keys) "
            f"and {score_files[i]} ({len(other_keys)} keys)"
        )

    # Explicit merge on merge_cols to be immune to row order differences
    merged = dfs[0][merge_cols + ["score"]].rename(columns={"score": "score_0"})
    for i, df in enumerate(dfs[1:], start=1):
        merged = merged.merge(
            df[merge_cols + ["score"]].rename(columns={"score": f"score_{i}"}),
            on=merge_cols,
            how="inner",
        )

    score_cols = [f"score_{i}" for i in range(len(dfs))]
    merged["score"] = merged[score_cols].mean(axis=1)
    res = merged[list(SCORE_COLUMNS)]

    out_p = Path(out_csv)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out_p, index=False)
    return res


def ensemble_attention_weights(
    attn_files_with_seeds: list[tuple[str | Path, int]],
    out_csv: str | Path,
) -> pd.DataFrame:
    """Combine per-seed attention weight files into a single CSV with a seed column."""
    dfs = []
    for fpath, seed in attn_files_with_seeds:
        p = Path(fpath)
        if p.exists():
            df = pd.read_csv(p)
            df["seed"] = seed
            dfs.append(df)

    if not dfs:
        return pd.DataFrame()

    combined = pd.concat(dfs, ignore_index=True)
    out_p = Path(out_csv)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out_p, index=False)
    return combined


def _save_loss_curves(train_losses: list[float], val_aucs: list[float], out_png: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
        ax1.plot(train_losses, marker=".", label="Train BCE")
        ax1.set_title("Training Loss")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss")
        ax1.grid(True, alpha=0.3)

        ax2.plot(val_aucs, marker=".", color="green", label="Val AUC (10s)")
        ax2.set_title("Validation AUC (L=10)")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("AUC")
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(out_png, dpi=100)
        plt.close()
    except Exception:
        log.warning("Could not save training curves to %s", out_png)
