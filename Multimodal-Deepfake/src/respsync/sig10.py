"""10 Hz multi-channel signal cache extraction and I/O (PLAN_04 §3).

Extracts and caches synchronous 10 Hz continuous signals for multimodal
deepfake detection across 5 channel groups:
- audio: log-energy (E - N), spectral flatness, speech-mask fraction per 100 ms
- hint: pause mask, pause-onset impulse, pause duration
- shoulder: vertical velocity left & right in respiratory band (0.1-0.7 Hz) and broad band (<= 3 Hz)
- quality: per-step motion energy, rolling 4 s L/R correlation, side-valid flags
- diagnostics: head motion, common-mode r_shoulder
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from respsync.breath import detect_pause_events, extract_audio_features
from respsync.media import read_audio
from respsync.motion import (
    compute_rois,
    extract_roi_motion,
    extract_shoulder_motion_sides,
)
from respsync.prep import scale_face_box_to_target

log = logging.getLogger(__name__)

EXTRACT_VERSION: str = "sig10-v1"

AUDIO_CHANNELS: tuple[str, ...] = (
    "audio_energy",
    "audio_flatness",
    "speech_mask",
)

HINT_CHANNELS: tuple[str, ...] = (
    "pause_mask",
    "pause_onset",
    "pause_duration",
)

SHOULDER_CHANNELS: tuple[str, ...] = (
    "shoulder_resp_l",
    "shoulder_resp_r",
    "shoulder_broad_l",
    "shoulder_broad_r",
)

QUALITY_CHANNELS: tuple[str, ...] = (
    "motion_energy",
    "corr_lr",
    "side_valid_l",
    "side_valid_r",
)

DIAG_CHANNELS: tuple[str, ...] = (
    "head_motion",
    "r_shoulder",
)

ALL_CHANNELS: tuple[str, ...] = (
    AUDIO_CHANNELS + HINT_CHANNELS + SHOULDER_CHANNELS + QUALITY_CHANNELS + DIAG_CHANNELS
)


def compute_hash_of_file(path: str | Path) -> str:
    """Compute sha256 hex digest (truncated to 8 characters) of a file."""
    p = Path(path)
    if not p.exists():
        return "missing"
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()[:8]


def compute_hash_of_dict(d: dict[str, Any]) -> str:
    """Compute sha256 hex digest (truncated to 8 characters) of a dict."""
    payload = json.dumps(d, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:8]


def extract_sig10_channels(
    video_path: str | Path,
    audio_path: str | Path,
    box_l: str | None,
    box_r: str | None,
    head_crop: str | None = None,
    dur_s: float = 30.0,
    fps: float = 25.0,
    flow_stride: int = 2,
    flow_texture_q: float = 0.75,
    shoulder_decode_w_max: int = 320,
    resp_band_hz: tuple[float, float] = (0.1, 0.7),
    broad_band_hz: tuple[float, float] = (0.1, 3.0),
    resp_rate_hz: int = 10,
    breath_params: dict[str, Any] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Extract all 10 Hz channels and QC metadata for a window.

    Parameters
    ----------
    video_path : str | Path
        Path to spec-encoded video (MP4).
    audio_path : str | Path
        Path to 16 kHz audio (WAV).
    box_l : str | None
        Left shoulder box crop 'w:h:x:y' in 480p space.
    box_r : str | None
        Right shoulder box crop 'w:h:x:y' in 480p space.
    head_crop : str | None
        Upper face/head crop 'w:h:x:y' in 480p space.
    dur_s : float
        Window duration in seconds (default 30.0).
    fps : float
        Video frame rate (default 25.0).
    flow_stride : int
        Frame stride for optical flow (default 2).
    flow_texture_q : float
        Quantile threshold for texture masking (default 0.75).
    shoulder_decode_w_max : int
        Max decode width for shoulder ROI (default 320).
    resp_band_hz : tuple[float, float]
        Respiratory passband in Hz (default (0.1, 0.7)).
    broad_band_hz : tuple[float, float]
        Broadband passband in Hz (default (0.1, 3.0)).
    resp_rate_hz : int
        Output sample rate in Hz (default 10).
    breath_params : dict | None
        Detector parameters for detect_pause_events.

    Returns
    -------
    tuple[dict[str, np.ndarray], dict[str, Any]]
        - channels: mapping from channel name to 1D float32 array of shape (T,).
        - qc: metadata including QC metrics and detector event stats.
    """
    if breath_params is None:
        breath_params = {
            "detector": "pause_onset",
            "k_db": 6.0,
            "smooth_frames": 5,
            "min_s": 0.2,
            "max_s": 1.5,
            "fill_s": 0.05,
        }

    target_steps = int(round(dur_s * resp_rate_hz))

    # 1. Audio and Hint extraction
    audio = read_audio(audio_path, start_s=0.0, dur_s=dur_s, sr=16000)
    feats = extract_audio_features(audio, sr=16000, frame_len_s=0.025, hop_s=0.010)

    k_db = float(breath_params.get("k_db", 6.0))
    smooth_frames = int(breath_params.get("smooth_frames", 5))
    min_s = float(breath_params.get("min_s", 0.2))
    max_s = float(breath_params.get("max_s", 1.5))
    fill_s = float(breath_params.get("fill_s", 0.05))

    speech_mask_raw, breath_prob_raw, raw_events = detect_pause_events(
        feats["E"],
        feats["N"],
        k_db=k_db,
        smooth_frames=smooth_frames,
        min_s=min_s,
        max_s=max_s,
        hop_s=0.010,
        fill_s=fill_s,
    )

    # Downsample audio features from 100 Hz (hop 0.01s) to 10 Hz (step 0.1s)
    audio_energy = np.zeros(target_steps, dtype=np.float32)
    audio_flatness = np.zeros(target_steps, dtype=np.float32)
    speech_mask = np.zeros(target_steps, dtype=np.float32)

    n_audio_frames = len(feats["E"])
    frames_per_step = 10  # 100 Hz / 10 Hz

    for k in range(target_steps):
        s_idx = k * frames_per_step
        e_idx = min(n_audio_frames, s_idx + frames_per_step)
        if s_idx < n_audio_frames:
            sub_e = feats["E"][s_idx:e_idx]
            sub_f = feats["F"][s_idx:e_idx]
            sub_m = speech_mask_raw[s_idx:e_idx]
            audio_energy[k] = float(np.mean(sub_e)) - feats["N"]
            audio_flatness[k] = float(np.mean(sub_f))
            speech_mask[k] = float(np.mean(sub_m))
        else:
            audio_energy[k] = 0.0
            audio_flatness[k] = 0.0
            speech_mask[k] = 0.0

    # Hint channels from pause events
    pause_mask = np.zeros(target_steps, dtype=np.float32)
    pause_onset = np.zeros(target_steps, dtype=np.float32)
    pause_duration = np.zeros(target_steps, dtype=np.float32)

    for ev in raw_events:
        onset_s = float(ev["onset_s"])
        duration_s = float(ev["duration_s"])
        start_step = int(round(onset_s * resp_rate_hz))
        end_step = int(round((onset_s + duration_s) * resp_rate_hz))
        start_step = min(target_steps - 1, max(0, start_step))
        end_step = min(target_steps, max(start_step + 1, end_step))

        pause_onset[start_step] = 1.0
        pause_mask[start_step:end_step] = 1.0
        pause_duration[start_step:end_step] = float(duration_s)

    # 2. Shoulder and Quality extraction
    r_shoulder, side_signals, sh_qc = extract_shoulder_motion_sides(
        video_path,
        start_s=0.0,
        dur_s=dur_s,
        native_fps=fps,
        crop_left=box_l,
        crop_right=box_r,
        decode_w_max=shoulder_decode_w_max,
        flow_stride=flow_stride,
        flow_texture_q=flow_texture_q,
        resp_band_hz=resp_band_hz,
        broad_band_hz=broad_band_hz,
        resp_rate_hz=resp_rate_hz,
    )

    # 3. Head motion extraction (diagnostics)
    if head_crop is not None:
        try:
            head_motion = extract_roi_motion(
                video_path,
                start_s=0.0,
                dur_s=dur_s,
                native_fps=fps,
                crop=head_crop,
                decode_w_max=160,
                flow_stride=flow_stride,
                flow_texture_q=flow_texture_q,
                resp_band_hz=resp_band_hz,
                resp_rate_hz=resp_rate_hz,
            )
        except Exception as exc:
            log.warning("head_motion extraction failed for %s: %s", video_path, exc)
            head_motion = np.zeros(target_steps, dtype=np.float32)
    else:
        head_motion = np.zeros(target_steps, dtype=np.float32)

    channels: dict[str, np.ndarray] = {
        "audio_energy": audio_energy.astype(np.float32),
        "audio_flatness": audio_flatness.astype(np.float32),
        "speech_mask": speech_mask.astype(np.float32),
        "pause_mask": pause_mask.astype(np.float32),
        "pause_onset": pause_onset.astype(np.float32),
        "pause_duration": pause_duration.astype(np.float32),
        "shoulder_resp_l": side_signals["resp_l"].astype(np.float32),
        "shoulder_resp_r": side_signals["resp_r"].astype(np.float32),
        "shoulder_broad_l": side_signals["broad_l"].astype(np.float32),
        "shoulder_broad_r": side_signals["broad_r"].astype(np.float32),
        "motion_energy": side_signals["motion_energy"].astype(np.float32),
        "corr_lr": side_signals["corr_lr"].astype(np.float32),
        "side_valid_l": side_signals["side_valid_l"].astype(np.float32),
        "side_valid_r": side_signals["side_valid_r"].astype(np.float32),
        "head_motion": head_motion.astype(np.float32),
        "r_shoulder": r_shoulder.astype(np.float32),
    }

    # Pause rate per minute
    n_events = len(raw_events)
    pause_rate_per_min = (n_events / dur_s) * 60.0 if dur_s > 0 else 0.0

    qc: dict[str, Any] = {
        "shoulder_sides": sh_qc["shoulder_sides"],
        "corr_lr": sh_qc["corr_lr"],
        "cm_dm_ratio": sh_qc["cm_dm_ratio"],
        "n_events": n_events,
        "pause_rate_per_min": round(pause_rate_per_min, 2),
        "noise_floor_db": round(float(feats["N"]), 2),
    }

    return channels, qc


def save_sig10(
    npz_path: str | Path,
    channels: dict[str, np.ndarray],
    meta: dict[str, Any],
) -> None:
    """Save 10 Hz channels and metadata atomically to .npz and sidecar .json.

    Parameters
    ----------
    npz_path : str | Path
        Destination .npz file path.
    channels : dict[str, np.ndarray]
        Channel arrays keyed by name.
    meta : dict[str, Any]
        Metadata dict to be saved as sidecar JSON and meta_json in .npz.
    """
    out_npz = Path(npz_path)
    out_npz.parent.mkdir(parents=True, exist_ok=True)

    meta_str = json.dumps(meta, indent=2)
    save_dict = {k: v for k, v in channels.items()}
    save_dict["meta_json"] = np.array(meta_str)

    # Atomic write for .npz
    tmp_npz = out_npz.with_name(f"{out_npz.stem}.tmp.npz")
    np.savez_compressed(tmp_npz, **save_dict)
    tmp_npz.replace(out_npz)

    # Atomic write for sidecar .json
    out_json = out_npz.with_suffix(".json")
    tmp_json = out_npz.with_name(f"{out_npz.stem}.tmp.json")
    with open(tmp_json, "w", encoding="utf-8") as f:
        f.write(meta_str)
    tmp_json.replace(out_json)


def load_sig10(npz_path: str | Path) -> dict[str, Any]:
    """Load a 10 Hz signal file (.npz) and return channels and metadata.

    Parameters
    ----------
    npz_path : str | Path
        Path to the .npz file.

    Returns
    -------
    dict[str, Any]
        Dictionary containing channel arrays and 'meta' dict.
    """
    p = Path(npz_path)
    with np.load(p, allow_pickle=False) as data:
        res: dict[str, Any] = {}
        meta_json_str = None
        for k in data.files:
            if k == "meta_json":
                meta_json_str = str(data[k])
            else:
                res[k] = data[k]

    if meta_json_str:
        try:
            res["meta"] = json.loads(meta_json_str)
        except Exception:
            res["meta"] = {}
    else:
        sidecar_json = p.with_suffix(".json")
        if sidecar_json.exists():
            with open(sidecar_json, encoding="utf-8") as f:
                res["meta"] = json.load(f)
        else:
            res["meta"] = {}

    return res


def resolve_manifest_items(
    manifest_path: str | Path,
    boxes_path: str | Path,
    real_dir: str | Path,
    hdtf_segments_path: str | Path | None = None,
    jobs_csv_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Resolve manifest rows into extraction work items.

    Supports both real windows manifest (outputs/h1/windows.csv) and
    fake receipt manifests (CSV or JSON lists with video_path, encode_geom, etc.).

    Parameters
    ----------
    manifest_path : str | Path
        Path to manifest CSV or JSON.
    boxes_path : str | Path
        Path to outputs/h1/shoulder_boxes_480.csv.
    real_dir : str | Path
        Path to outputs/h1/real directory containing spec-encoded clips.
    hdtf_segments_path : str | Path, optional
        Path to data/manifests/hdtf_segments.csv for face box lookups.
    jobs_csv_path : str | Path, optional
        Path to outputs/h1/jobs.csv for fake metadata lookups.

    Returns
    -------
    list[dict[str, Any]]
        List of extraction items.
    """
    repo_root = Path(__file__).resolve().parent.parent.parent
    m_path = Path(manifest_path)
    b_path = Path(boxes_path)
    r_dir = Path(real_dir)

    # Load jobs.csv for fake metadata lookups
    if jobs_csv_path is None:
        jobs_csv_path = repo_root / "outputs/h1/jobs.csv"
    jobs_p = Path(jobs_csv_path)
    jobs_map: dict[int, dict[str, Any]] = {}
    if jobs_p.exists():
        jobs_df = pd.read_csv(jobs_p)
        for _, jr in jobs_df.iterrows():
            jobs_map[int(jr["job_id"])] = jr.to_dict()

    # Load boxes
    boxes_df = pd.DataFrame()
    if b_path.exists() and b_path.stat().st_size > 0:
        try:
            boxes_df = pd.read_csv(b_path)
        except Exception:
            boxes_df = pd.DataFrame()
    boxes_map: dict[str, tuple[str | None, str | None]] = {}
    box_source_map: dict[str, str] = {}
    if not boxes_df.empty:
        for _, row in boxes_df.iterrows():
            k = str(row.get("out_key", row.get("window_id", ""))).strip()
            bl_val = row.get("box_L_480") if pd.notna(row.get("box_L_480")) else row.get("box_L")
            br_val = row.get("box_R_480") if pd.notna(row.get("box_R_480")) else row.get("box_R")
            bl = str(bl_val).strip() if pd.notna(bl_val) else None
            br = str(br_val).strip() if pd.notna(br_val) else None
            bl = None if bl in ("nan", "None", "") else bl
            br = None if br in ("nan", "None", "") else br
            boxes_map[k] = (bl, br)
            if "box_source" in row and pd.notna(row["box_source"]):
                box_source_map[k] = str(row["box_source"]).strip()

    # Load face boxes for head crop calculation
    face_map: dict[str, dict[str, float]] = {}
    if hdtf_segments_path:
        seg_p = Path(hdtf_segments_path)
        if seg_p.exists():
            seg_df = pd.read_csv(seg_p)
            for _, r in seg_df.iterrows():
                cid = str(r["clip_id"]).strip()
                if pd.notna(r.get("face_x")) and pd.notna(r.get("face_y")):
                    try:
                        face_map[cid] = {
                            "face_x": float(r["face_x"]),
                            "face_y": float(r["face_y"]),
                            "face_w": float(r["face_w"]),
                            "face_h": float(r["face_h"]),
                            "native_w": int(float(r["width"])),
                            "native_h": int(float(r["height"])),
                        }
                    except (ValueError, TypeError):
                        pass

    items: list[dict[str, Any]] = []

    # Check if manifest is CSV or JSON
    if m_path.suffix.lower() == ".json":
        with open(m_path, encoding="utf-8") as f:
            raw_data = json.load(f)
        if isinstance(raw_data, dict):
            raw_records = [raw_data]
        else:
            raw_records = raw_data
        df = pd.DataFrame(raw_records)
    else:
        df = pd.read_csv(m_path)

    for _, row in df.iterrows():
        wid = str(row.get("window_id", "")).strip()
        speaker = str(row.get("speaker", "")).strip()
        split = str(row.get("split", "")).strip()
        cid = str(row.get("clip_id", "")).strip()
        dur_s = float(row.get("len_s", 30.0))
        item_type = str(row.get("type", "real")).strip()

        # Determine output key and source window id
        if item_type == "real":
            out_key = wid
            source_wid = wid
            if "video_path" in row and pd.notna(row["video_path"]):
                v_path = Path(str(row["video_path"]))
            else:
                v_path = r_dir / f"{wid}.mp4"

            if "audio_path" in row and pd.notna(row["audio_path"]):
                a_path = Path(str(row["audio_path"]))
            else:
                a_path = r_dir / f"{wid}.wav"
        else:
            # Non-real items (e.g. F1, F2, F3)
            jid = row.get("job_id")
            if jid is not None and pd.notna(jid):
                try:
                    jid_int = int(jid)
                except (ValueError, TypeError):
                    raise ValueError(f"Receipt invalid job_id {jid!r}") from None

                if jid_int not in jobs_map:
                    raise ValueError(
                        f"Receipt job_id {jid_int} not found in jobs.csv "
                        f"(row: {row.get('out_name', '')})"
                    )
                job_row = jobs_map[jid_int]
                split = str(job_row.get("split", split)).strip()
                speaker = str(job_row.get("speaker", speaker)).strip()
                job_wid = str(job_row.get("window_id", wid)).strip()
                job_len_s = float(job_row.get("len_s", dur_s))

                # F3 source window: strip __w15 (Item 3)
                if item_type == "F3" or job_wid.endswith("__w15"):
                    source_wid = (
                        job_wid[:-len("__w15")] if job_wid.endswith("__w15") else job_wid
                    )
                    dur_s = 15.0
                else:
                    source_wid = job_wid
                    dur_s = float(row.get("duration_s") or job_len_s)

                out_key = f"{item_type}__{job_wid}"
            else:
                # Receipt has no job_id (e.g. custom test manifest)
                if "remote_path" in row:
                    raise ValueError(
                        f"Receipt missing job_id (row: {row.get('out_name', '')})"
                    )
                out_name_val = row.get("out_name")
                out_name = str(out_name_val).strip() if pd.notna(out_name_val) else ""
                if out_name:
                    out_key = Path(out_name).stem
                elif wid.startswith(f"{item_type}__"):
                    out_key = wid
                else:
                    out_key = f"{item_type}__{wid}"

                source_wid = str(row.get("source_window_id", "")).strip() or wid
                if item_type == "F3" or source_wid.endswith("__w15"):
                    source_wid = (
                        source_wid[:-len("__w15")] if source_wid.endswith("__w15") else source_wid
                    )
                    dur_s = 15.0
                elif source_wid.startswith(f"{item_type}__"):
                    source_wid = source_wid.split("__", 1)[1]

            # Video path resolution
            has_direct_v = (
                "video_path" in row
                and pd.notna(row["video_path"])
                and bool(str(row["video_path"]).strip())
            )
            if has_direct_v:
                v_path = Path(str(row["video_path"]))
            else:
                from respsync.prep import resolve_fake_video_path

                v_path = resolve_fake_video_path(
                    row.to_dict(),
                    fakes_root=repo_root / "outputs/h1/pilot",
                    fakes_dir=r_dir,
                )

            # Audio path resolution (Item 1: fake video itself unless explicitly given)
            has_direct_a = (
                "audio_path" in row
                and pd.notna(row["audio_path"])
                and bool(str(row["audio_path"]).strip())
            )
            if has_direct_a:
                a_path = Path(str(row["audio_path"]))
            else:
                a_path = v_path

            # Never fall back to real/<window_id>.wav for type != real
            real_fallback = (r_dir / f"{source_wid}.wav").resolve()
            if a_path.resolve() == real_fallback:
                raise ValueError(
                    f"Non-real item {out_key} audio fell back to real audio {real_fallback}"
                )

        # Determine boxes using out_key first (if fake-specific boxes given), else source_wid
        if out_key in boxes_map:
            box_l, box_r = boxes_map[out_key]
            box_source = box_source_map.get(out_key, "pose")
            already_fake_space = True
        else:
            box_l, box_r = boxes_map.get(source_wid, (None, None))
            box_source = box_source_map.get(source_wid, "old")
            already_fake_space = False

        encode_geom = row.get("encode_geom")

        # If not already in fake space, map for fake if needed
        if not already_fake_space and item_type != "real":
            if item_type == "F3" or (encode_geom is not None and pd.notna(encode_geom)):
                if isinstance(encode_geom, str):
                    try:
                        encode_geom = json.loads(encode_geom)
                    except Exception:
                        encode_geom = None
                from respsync.prep import map_shoulder_box_for_fake

                backend = row.get("backend")
                box_l = map_shoulder_box_for_fake(
                    box_l, encode_geom=encode_geom, backend=backend, fake_type=item_type
                )
                box_r = map_shoulder_box_for_fake(
                    box_r, encode_geom=encode_geom, backend=backend, fake_type=item_type
                )

        # Head crop
        head_crop = None
        if cid in face_map:
            fb = face_map[cid]
            scaled_fb, tw, th = scale_face_box_to_target(
                fb, native_w=fb["native_w"], native_h=fb["native_h"], target_h=480
            )
            _, _, head_crop = compute_rois(
                face_box=scaled_fb,
                native_w=tw,
                native_h=th,
                shoulder_band_h=[1.1, 1.9],
                head_roi_h=[0.0, 0.5],
            )

        # Read spec_hash from receipt or real json
        spec_hash = row.get("spec_hash")
        if spec_hash is None or pd.isna(spec_hash) or not str(spec_hash).strip():
            real_json_p = r_dir / f"{source_wid}.json"
            if real_json_p.exists():
                try:
                    with open(real_json_p, encoding="utf-8") as f:
                        real_data = json.load(f)
                    spec_hash = real_data.get("spec_hash")
                except Exception:
                    pass
        if not spec_hash or pd.isna(spec_hash):
            spec_hash = "b166fe81"
        spec_hash = str(spec_hash).strip()

        items.append({
            "window_id": out_key,
            "source_window_id": source_wid,
            "speaker": speaker,
            "split": split,
            "clip_id": cid,
            "dur_s": dur_s,
            "type": item_type,
            "video_path": str(v_path),
            "audio_path": str(a_path),
            "box_l": box_l,
            "box_r": box_r,
            "box_source": box_source,
            "boxes_file": str(b_path.name),
            "head_crop": head_crop,
            "encode_geom": encode_geom,
            "spec_hash": spec_hash,
        })

    return items
