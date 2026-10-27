#!/usr/bin/env python3
"""
inference.py
------------
Full inference pipeline for respiratory-speech synchrony deepfake detection.

Models are loaded once at module import time via load_models(), which should
be called during FastAPI lifespan startup.
"""

import logging
import os
import sys
from typing import Any, Dict, Optional

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Make respsync importable
# ---------------------------------------------------------------------------
_RESPSYNC_SRC = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "Multimodal-Deepfake", "src")
)
if _RESPSYNC_SRC not in sys.path:
    sys.path.insert(0, _RESPSYNC_SRC)

# Fallback: hardcoded absolute path
_RESPSYNC_ABS = (
    "/Users/macos/Documents/Swinburne/COS40006/deepfake-detection"
    "/Multimodal-Deepfake/src"
)
if _RESPSYNC_ABS not in sys.path:
    sys.path.insert(0, _RESPSYNC_ABS)

# ---------------------------------------------------------------------------
# Checkpoint paths
# ---------------------------------------------------------------------------
_BASE = "/Users/macos/Documents/Swinburne/COS40006/deepfake-detection"
_SSL_CKPT = os.path.join(_BASE, "checkpoint", "ssl_pose_sym", "best_model.pt")
_MIL_CKPT = os.path.join(_BASE, "checkpoint", "mil_M-mean", "best_model.pt")

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Module-level model cache
# ---------------------------------------------------------------------------
_MODEL: Optional[Any] = None
_DEVICE: torch.device = torch.device("cpu")


def load_models() -> None:
    """
    Load SSLNet + MILNet (M-mean variant) checkpoints into module-level cache.
    Call once during application startup.
    """
    global _MODEL, _DEVICE

    try:
        from respsync.sslnet import SSLNet                      # noqa: PLC0415
        from respsync.milnet import GatedAttentionMIL, MILNet   # noqa: PLC0415
    except ImportError as exc:
        logger.error(
            "Cannot import respsync. Ensure Multimodal-Deepfake/src is on "
            "sys.path. Error: %s", exc,
        )
        raise

    _DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Loading models on device: %s", _DEVICE)

    # Build SSLNet encoder from ssl_pose_sym checkpoint
    encoder = SSLNet(shoulder_in_channels=4, emb_dim=64)
    ssl_ckpt = torch.load(_SSL_CKPT, map_location="cpu", weights_only=False)
    encoder.load_state_dict(ssl_ckpt["model_state_dict"])

    # Build GatedAttentionMIL head — M-mean variant:
    #   use_attention=False, use_hints=True, use_b0=False
    mil_head = GatedAttentionMIL(
        coupling_dim=19,
        hint_dim=6,
        value_hidden=32,
        attn_hidden=32,
        use_attention=False,
        use_hints=True,
        use_b0=False,
    )

    # Combine into MILNet and load mil_M-mean weights
    model = MILNet(encoder=encoder, mil_head=mil_head)
    mil_ckpt = torch.load(_MIL_CKPT, map_location="cpu", weights_only=False)
    model.load_state_dict(mil_ckpt["model_state_dict"])
    model = model.to(_DEVICE)
    model.eval()

    _MODEL = model
    logger.info("Models loaded successfully.")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def detect_video(
    video_path: str,
    audio_path: str,
    dur_s: float,
    box_l: str,
    box_r: str,
) -> Dict[str, Any]:
    """
    Run the full deepfake detection pipeline on a video.

    Parameters
    ----------
    video_path : str   Path to the input video file.
    audio_path : str   Path to the extracted 16 kHz mono WAV file.
    dur_s      : float Duration in seconds to analyse (capped at 30 s).
    box_l      : str   Left-shoulder box "w:h:x:y" in 480p space.
    box_r      : str   Right-shoulder box "w:h:x:y" in 480p space.

    Returns
    -------
    dict: score, label, confidence, segments_analyzed, warning
    """
    if _MODEL is None:
        raise RuntimeError("Models are not loaded. Call load_models() first.")

    warning: Optional[str] = None
    if dur_s < 10.0:
        warning = "Video is shorter than 10 s. Results may be less accurate."

    # ------------------------------------------------------------------
    # 1. Extract 10 Hz multi-channel signals
    #    extract_sig10_channels returns (channels_dict, qc_dict)
    #    channels_dict keys: audio_energy, audio_flatness, speech_mask,
    #      pause_mask, pause_onset, pause_duration, shoulder_resp_l,
    #      shoulder_resp_r, shoulder_broad_l, shoulder_broad_r,
    #      motion_energy, corr_lr, side_valid_l, side_valid_r,
    #      head_motion, r_shoulder
    # ------------------------------------------------------------------
    try:
        from respsync.sig10 import extract_sig10_channels      # noqa: PLC0415
    except ImportError as exc:
        raise RuntimeError(f"Cannot import respsync.sig10: {exc}") from exc

    try:
        channels, _qc = extract_sig10_channels(
            video_path=video_path,
            audio_path=audio_path,
            box_l=box_l,
            box_r=box_r,
            dur_s=dur_s,
        )
    except Exception as exc:                                    # noqa: BLE001
        raise RuntimeError(f"Signal extraction failed: {exc}") from exc

    # ------------------------------------------------------------------
    # 2. Normalise audio & shoulder arrays (matching milnet.load_mil_dataset)
    # ------------------------------------------------------------------
    try:
        from respsync.sslnet import robust_zscore_per_window   # noqa: PLC0415
        from respsync.milnet import (                          # noqa: PLC0415
            SHOULDER_CHANNELS_4,
            preextract_window_segments,
        )
    except ImportError as exc:
        raise RuntimeError(f"Cannot import respsync modules: {exc}") from exc

    # Audio: window robust-z for energy & flatness
    raw_ef = np.stack(
        [channels["audio_energy"].astype(np.float32),
         channels["audio_flatness"].astype(np.float32)],
        axis=0,
    )
    norm_ef = robust_zscore_per_window(raw_ef)      # (2, T)

    # Pause duration: standardise with training stats from ssl_pose_sym config
    # audio_stats.pause_duration_mean = 0.10022, pause_duration_std = 0.25478
    p_mean = 0.10022475570440292
    p_std  = 0.25478270649909973
    norm_pdur = (
        (channels["pause_duration"].astype(np.float32) - p_mean) / p_std
    )

    audio_arr = np.stack(
        [
            norm_ef[0],
            norm_ef[1],
            channels["speech_mask"].astype(np.float32),
            channels["pause_mask"].astype(np.float32),
            channels["pause_onset"].astype(np.float32),
            norm_pdur,
        ],
        axis=0,
    ).astype(np.float32)                            # (6, T)

    # Shoulder: window robust-z across 4 channels
    raw_shoulder = np.stack(
        [channels[c].astype(np.float32) for c in SHOULDER_CHANNELS_4], axis=0
    )                                               # (4, T)
    norm_shoulder = robust_zscore_per_window(raw_shoulder)

    # ------------------------------------------------------------------
    # 3. Pre-extract dense 4-s segments at stride 1 s
    # ------------------------------------------------------------------
    wdata = preextract_window_segments(
        audio_arr,
        norm_shoulder,
        channels,
        window_id="upload",
        wtype="unknown",
        split="val",
        speaker="user",
        label=0,
    )

    n_valid_seg = int(wdata.valid_mask.sum()) if wdata.valid_mask is not None else 0

    # ------------------------------------------------------------------
    # 4. Score with MILNet (M-mean variant)
    # ------------------------------------------------------------------
    _MODEL.eval()
    with torch.no_grad():
        a_t = torch.from_numpy(wdata.audio_segments[np.newaxis]).to(_DEVICE)
        s_t = torch.from_numpy(wdata.shoulder_segments[np.newaxis]).to(_DEVICE)
        h_t = torch.from_numpy(wdata.hint_feats[np.newaxis]).to(_DEVICE)
        m_t = torch.from_numpy(wdata.valid_mask[np.newaxis]).to(_DEVICE)
        b0_t = torch.zeros(1, 1, device=_DEVICE)

        logit, _ = _MODEL(a_t, s_t, h_t, m_t, b0_t)
        score = float(torch.sigmoid(logit).item())

    label = "DEEPFAKE" if score >= 0.5 else "REAL"
    confidence = score if label == "DEEPFAKE" else (1.0 - score)

    return {
        "score": round(score, 4),
        "label": label,
        "confidence": round(confidence, 4),
        "segments_analyzed": n_valid_seg,
        "warning": warning,
    }
