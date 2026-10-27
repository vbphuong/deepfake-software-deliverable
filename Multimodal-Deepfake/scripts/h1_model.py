"""CLI for H1 learned model pipeline, 10 Hz signal extraction, and evaluation (PLAN_04).

Subcommands
-----------
extract         Extract 10 Hz multi-channel signal cache (.npz) for real windows or fake receipts.
make-surrogates Generate deterministic S-within and S-cross signal-level surrogates on train/val.
score-b0        Compute B0 scores on cached signals (real and surrogates) for L=10 and L=30.
eval            Evaluate scores on val split (S-within, S-cross) with bootstrap CI and report.

Usage
-----
    python scripts/h1_model.py extract [--workers N] [--limit N] [--force]
    python scripts/h1_model.py make-surrogates
    python scripts/h1_model.py score-b0
    python scripts/h1_model.py eval
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

# Line-buffered output
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

# Package path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from respsync.config import load_config
from respsync.h1eval import (
    SCORE_COLUMNS,
    check_test_split_guard,
    compute_window_auc,
    format_markdown_table,
    score_window_b0,
    validate_scores_df,
)
from respsync.sig10 import (
    EXTRACT_VERSION,
    compute_hash_of_dict,
    compute_hash_of_file,
    extract_sig10_channels,
    load_sig10,
    resolve_manifest_items,
    save_sig10,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


def _load_cfg() -> dict[str, Any]:
    repo_root = Path(__file__).resolve().parent.parent
    return load_config(repo_root / "config.yaml")


def _worker_extract_unit(item: dict[str, Any]) -> dict[str, Any]:
    """Worker task extracting 10 Hz channels for one window item."""
    cv2.setNumThreads(1)
    wid = item["window_id"]
    out_dir = Path(item["out_dir"])
    npz_path = out_dir / f"{wid}.npz"
    json_path = out_dir / f"{wid}.json"

    # Skip check if not force
    if not item.get("force", False) and npz_path.exists() and json_path.exists():
        try:
            with open(json_path, encoding="utf-8") as f:
                cached_meta = json.load(f)
            if (
                cached_meta.get("status") == "ok"
                and cached_meta.get("extract_version") == EXTRACT_VERSION
                and cached_meta.get("breath_params_hash") == item["breath_params_hash"]
                and cached_meta.get("encode_spec_hash") == item["encode_spec_hash"]
                and cached_meta.get("box_l") == item["box_l"]
                and cached_meta.get("box_r") == item["box_r"]
                and (
                    not item.get("boxes_file")
                    or cached_meta.get("boxes_file") == item.get("boxes_file")
                )
            ):
                return {
                    "window_id": wid,
                    "status": "ok",
                    "skipped": True,
                    "elapsed_s": 0.0,
                    "pause_rate": cached_meta.get("qc", {}).get("pause_rate_per_min", 0.0),
                }
        except Exception:
            pass

    t0 = time.perf_counter()
    v_path = item["video_path"]
    a_path = item["audio_path"]

    # Non-real items must never fall back to real/<source_window_id>.wav
    if item.get("type", "real") != "real":
        source_wid = item.get("source_window_id", wid)
        is_real_name = Path(a_path).name == f"{source_wid}.wav"
        is_real_dir = "real" in [p.name for p in Path(a_path).parents]
        if is_real_name and is_real_dir:
            return {
                "window_id": wid,
                "status": "failed",
                "error": f"Audio for fake item {wid} cannot fall back to real audio {a_path}",
                "skipped": False,
                "elapsed_s": 0.0,
            }

    if not Path(v_path).exists() or not Path(a_path).exists():
        v_ok = Path(v_path).exists()
        a_ok = Path(a_path).exists()
        err_msg = f"Missing media file: video_exists={v_ok}, audio_exists={a_ok}"
        return {
            "window_id": wid,
            "status": "failed",
            "error": err_msg,
            "skipped": False,
            "elapsed_s": time.perf_counter() - t0,
        }

    try:
        channels, qc = extract_sig10_channels(
            video_path=v_path,
            audio_path=a_path,
            box_l=item["box_l"],
            box_r=item["box_r"],
            head_crop=item["head_crop"],
            dur_s=item["dur_s"],
            fps=item.get("fps", 25.0),
            flow_stride=item.get("flow_stride", 2),
            flow_texture_q=item.get("flow_texture_q", 0.75),
            shoulder_decode_w_max=item.get("shoulder_decode_w_max", 320),
            resp_band_hz=item.get("resp_band_hz", (0.1, 0.7)),
            broad_band_hz=item.get("broad_band_hz", (0.1, 3.0)),
            resp_rate_hz=item.get("resp_rate_hz", 10),
            breath_params=item.get("breath_params"),
        )

        meta = {
            "window_id": wid,
            "source_window_id": item.get("source_window_id", wid),
            "speaker": item.get("speaker", ""),
            "split": item.get("split", ""),
            "type": item.get("type", "real"),
            "clip_id": item.get("clip_id", ""),
            "dur_s": item["dur_s"],
            "fps": item.get("fps", 25.0),
            "status": "ok",
            "extract_version": EXTRACT_VERSION,
            "breath_params_hash": item["breath_params_hash"],
            "encode_spec_hash": item["encode_spec_hash"],
            "spec_hash": item.get("spec_hash", item["encode_spec_hash"]),
            "box_l": item["box_l"],
            "box_r": item["box_r"],
            "box_source": item.get("box_source", "old"),
            "boxes_file": item.get("boxes_file", ""),
            "head_crop": item["head_crop"],
            "qc": qc,
            "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),  # noqa: UP017
        }

        save_sig10(npz_path, channels, meta)
        elapsed = time.perf_counter() - t0

        return {
            "window_id": wid,
            "status": "ok",
            "skipped": False,
            "elapsed_s": elapsed,
            "pause_rate": qc.get("pause_rate_per_min", 0.0),
        }
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        log.warning("Extraction failed for window %s: %s", wid, exc)
        return {
            "window_id": wid,
            "status": "failed",
            "error": str(exc),
            "skipped": False,
            "elapsed_s": elapsed,
        }


def cmd_extract(args: argparse.Namespace) -> dict[str, Any]:
    """Execute extract subcommand: process manifest into 10 Hz signal cache."""
    cfg = _load_cfg()
    h0_cfg = cfg.get("h0", {})

    repo_root = Path(__file__).resolve().parent.parent
    manifest_path = Path(getattr(args, "manifest", None) or (repo_root / "outputs/h1/windows.csv"))
    boxes_path = Path(
        getattr(args, "boxes", None) or (repo_root / "outputs/h1/shoulder_boxes_480.csv")
    )
    real_dir = Path(getattr(args, "real_dir", None) or (repo_root / "outputs/h1/real"))
    out_dir = Path(getattr(args, "out_dir", None) or (repo_root / "outputs/h1/sig10"))
    out_dir.mkdir(parents=True, exist_ok=True)

    hdtf_segments_path = repo_root / "data/manifests/hdtf_segments.csv"
    spec_path = repo_root / "outputs/h1/encode_spec.yaml"
    bp_path = repo_root / "outputs/runs/h0_20261009/breath_params.json"
    if not bp_path.exists():
        bp_path = repo_root / "outputs/h0/breath_params.json"

    # Load frozen breath parameters
    if bp_path.exists():
        with open(bp_path, encoding="utf-8") as f:
            breath_params = json.load(f)
        bp_hash = compute_hash_of_file(bp_path)
    else:
        breath_params = {
            "detector": "pause_onset",
            "k_db": 6.0,
            "smooth_frames": 5,
            "min_s": 0.2,
            "max_s": 1.5,
            "fill_s": 0.05,
        }
        bp_hash = compute_hash_of_dict(breath_params)

    spec_hash = compute_hash_of_file(spec_path) if spec_path.exists() else "b166fe81"

    items = resolve_manifest_items(
        manifest_path=manifest_path,
        boxes_path=boxes_path,
        real_dir=real_dir,
        hdtf_segments_path=hdtf_segments_path,
    )

    if getattr(args, "split", None):
        items = [it for it in items if it["split"] == args.split]

    if getattr(args, "limit", None) and args.limit > 0:
        items = items[: args.limit]

    n_total = len(items)
    log.info("Resolved %d work items for 10 Hz extraction to %s", n_total, out_dir)

    # Order units by duration descending
    items.sort(key=lambda it: it["dur_s"], reverse=True)

    # Attach common params to items
    for it in items:
        it["out_dir"] = str(out_dir)
        it["breath_params"] = breath_params
        it["breath_params_hash"] = bp_hash
        it["encode_spec_hash"] = spec_hash
        it["force"] = getattr(args, "force", False)
        it["flow_stride"] = int(h0_cfg.get("flow_stride", 2))
        it["flow_texture_q"] = float(h0_cfg.get("flow_texture_q", 0.75))
        it["shoulder_decode_w_max"] = int(h0_cfg.get("shoulder_decode_w_max", 320))
        it["resp_band_hz"] = tuple(h0_cfg.get("resp_band_hz", [0.1, 0.7]))
        it["broad_band_hz"] = (0.1, 3.0)
        it["resp_rate_hz"] = int(h0_cfg.get("resp_rate_hz", 10))

    workers = getattr(args, "workers", None)
    if workers is None or workers <= 0:
        workers = max(1, (os.cpu_count() or 4) - 2)

    log.info("Starting extraction with %d workers...", workers)
    t_start = time.perf_counter()

    results: list[dict[str, Any]] = []
    n_done = 0
    n_skipped = 0
    n_failed = 0

    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(_worker_extract_unit, item): item for item in items}
        try:
            for fut in concurrent.futures.as_completed(futures):
                res = fut.result()
                results.append(res)
                n_done += 1
                if res["skipped"]:
                    n_skipped += 1
                elif res["status"] == "failed":
                    n_failed += 1

                elapsed = time.perf_counter() - t_start
                rate = n_done / elapsed if elapsed > 0 else 0
                remaining = (n_total - n_done) / rate if rate > 0 else 0
                eta_m, eta_s = divmod(int(remaining), 60)

                log.info(
                    "[%d/%d] %s (%s, %.2f s) - ETA %02d:%02d",
                    n_done,
                    n_total,
                    res["window_id"],
                    "skipped" if res["skipped"] else res["status"],
                    res["elapsed_s"],
                    eta_m,
                    eta_s,
                )
        except KeyboardInterrupt:
            log.warning("Interrupted by user. Shutting down worker pool...")
            executor.shutdown(wait=False, cancel_futures=True)

    total_wall_s = time.perf_counter() - t_start
    log.info(
        "Extraction finished in %.2f s: total=%d, new_extracted=%d, skipped=%d, failed=%d",
        total_wall_s,
        n_total,
        n_done - n_skipped - n_failed,
        n_skipped,
        n_failed,
    )

    return {
        "total": n_total,
        "done": n_done,
        "skipped": n_skipped,
        "failed": n_failed,
        "wall_time_s": round(total_wall_s, 2),
        "workers": workers,
    }


def cmd_make_surrogates(args: argparse.Namespace) -> pd.DataFrame:
    """Generate deterministic signal-level surrogates (S-within, S-cross) on train/val."""
    cfg = _load_cfg()
    repo_root = Path(__file__).resolve().parent.parent
    seed = int(cfg.get("seed", 42))
    rng = np.random.default_rng(seed)

    windows_csv = Path(getattr(args, "windows", None) or (repo_root / "outputs/h1/windows.csv"))
    sig_dir = Path(getattr(args, "sig_dir", None) or (repo_root / "outputs/h1/sig10"))
    out_surr_csv = Path(getattr(args, "out_csv", None) or (repo_root / "outputs/h1/surrogates.csv"))

    if not windows_csv.exists():
        log.error("windows.csv not found at %s", windows_csv)
        sys.exit(1)

    df_win = pd.read_csv(windows_csv)

    # Never create or compute on test split!
    splits_to_process = ["train", "val"]
    surrogate_records: list[dict[str, Any]] = []

    for split in splits_to_process:
        split_df = df_win[df_win["split"] == split].copy()
        speakers = sorted(split_df["speaker"].unique().tolist())
        log.info(
            "Creating surrogates for split %s: %d speakers, %d windows",
            split,
            len(speakers),
            len(split_df),
        )

        by_spk: dict[str, list[dict[str, Any]]] = {}
        for _, r in split_df.iterrows():
            by_spk.setdefault(str(r["speaker"]), []).append(r.to_dict())

        # 1. S-within (same speaker, window b != a, prefer |a - b| >= 2)
        for spk, w_list in by_spk.items():
            K = len(w_list)
            if K < 2:
                continue

            for a_idx, wa in enumerate(w_list):
                # Prefer |a - b| >= 2 if possible, else any b != a
                cand_b = [b for b in range(K) if abs(a_idx - b) >= 2]
                if not cand_b:
                    cand_b = [b for b in range(K) if b != a_idx]

                b_idx = int(rng.choice(cand_b))
                wb = w_list[b_idx]

                wid_a = wa["window_id"]
                wid_b = wb["window_id"]
                surr_id = f"S-within__{wid_a}__{wid_b}"

                surrogate_records.append({
                    "surrogate_id": surr_id,
                    "type": "S-within",
                    "split": split,
                    "speaker": spk,
                    "window_a": wid_a,
                    "window_b": wid_b,
                    "dur_s": wa["len_s"],
                })

        # 2. S-cross (different speaker from same split)
        for spk, w_list in by_spk.items():
            other_spks = [s for s in speakers if s != spk]
            if not other_spks:
                continue

            for wa in w_list:
                spk_other = rng.choice(other_spks)
                cand_b_list = by_spk[spk_other]
                wb = cand_b_list[rng.integers(len(cand_b_list))]

                wid_a = wa["window_id"]
                wid_b = wb["window_id"]
                surr_id = f"S-cross__{wid_a}__{wid_b}"

                surrogate_records.append({
                    "surrogate_id": surr_id,
                    "type": "S-cross",
                    "split": split,
                    "speaker": spk,
                    "window_a": wid_a,
                    "window_b": wid_b,
                    "dur_s": wa["len_s"],
                })

    df_surr = pd.DataFrame(surrogate_records)
    df_surr.to_csv(out_surr_csv, index=False)
    log.info("Wrote %d surrogate records to %s", len(df_surr), out_surr_csv)

    # Materialize surrogate .npz in outputs/h1/sig10/
    log.info("Materializing surrogate .npz files into %s...", sig_dir)
    n_written = 0
    for _, row in df_surr.iterrows():
        sid = row["surrogate_id"]
        npz_out = sig_dir / f"{sid}.npz"
        if npz_out.exists() and not getattr(args, "force", False):
            continue

        npz_a = sig_dir / f"{row['window_a']}.npz"
        npz_b = sig_dir / f"{row['window_b']}.npz"

        if not npz_a.exists() or not npz_b.exists():
            continue

        sig_a = load_sig10(npz_a)
        sig_b = load_sig10(npz_b)

        # audio + hints from window a; shoulder + quality + diagnostics from window b
        comb_channels: dict[str, np.ndarray] = {
            "audio_energy": sig_a["audio_energy"],
            "audio_flatness": sig_a["audio_flatness"],
            "speech_mask": sig_a["speech_mask"],
            "pause_mask": sig_a["pause_mask"],
            "pause_onset": sig_a["pause_onset"],
            "pause_duration": sig_a["pause_duration"],
            "shoulder_resp_l": sig_b["shoulder_resp_l"],
            "shoulder_resp_r": sig_b["shoulder_resp_r"],
            "shoulder_broad_l": sig_b["shoulder_broad_l"],
            "shoulder_broad_r": sig_b["shoulder_broad_r"],
            "motion_energy": sig_b["motion_energy"],
            "corr_lr": sig_b["corr_lr"],
            "side_valid_l": sig_b["side_valid_l"],
            "side_valid_r": sig_b["side_valid_r"],
            "head_motion": sig_b["head_motion"],
            "r_shoulder": sig_b["r_shoulder"],
        }

        surr_meta = {
            "surrogate_id": sid,
            "type": row["type"],
            "split": row["split"],
            "speaker": row["speaker"],
            "window_a": row["window_a"],
            "window_b": row["window_b"],
            "dur_s": row["dur_s"],
            "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),  # noqa: UP017
        }

        save_sig10(npz_out, comb_channels, surr_meta)
        n_written += 1

    log.info("Materialized %d new surrogate files (total=%d)", n_written, len(df_surr))
    return df_surr


def cmd_score_b0(args: argparse.Namespace) -> pd.DataFrame:
    """Compute B0 scores on cached signals (real and surrogates) on train/val."""
    repo_root = Path(__file__).resolve().parent.parent
    sig_dir = repo_root / "outputs/h1/sig10"
    scores_dir = repo_root / "outputs/h1/scores"
    scores_dir.mkdir(parents=True, exist_ok=True)
    out_b0_csv = scores_dir / "b0.csv"

    windows_csv = repo_root / "outputs/h1/windows.csv"
    surr_csv = repo_root / "outputs/h1/surrogates.csv"

    df_win = pd.read_csv(windows_csv)
    # Refuse test split unless --final is passed
    if not getattr(args, "final", False):
        df_win = df_win[df_win["split"].isin(["train", "val"])].copy()

    df_surr = (
        pd.read_csv(surr_csv)
        if surr_csv.exists()
        else pd.DataFrame(columns=["surrogate_id", "type", "split", "speaker", "dur_s"])
    )
    if not getattr(args, "final", False):
        df_surr = df_surr[df_surr["split"].isin(["train", "val"])].copy()

    log.info(
        "Scoring B0 on %d real windows and %d surrogates...", len(df_win), len(df_surr)
    )

    rows: list[dict[str, Any]] = []

    # 1. Score real windows
    for _, r in df_win.iterrows():
        wid = str(r["window_id"])
        split = str(r["split"])
        spk = str(r["speaker"])
        dur_s = float(r["len_s"])

        npz_p = sig_dir / f"{wid}.npz"
        if not npz_p.exists():
            continue

        sig = load_sig10(npz_p)
        scores_list = score_window_b0(
            r_shoulder=sig["r_shoulder"],
            pause_onset=sig["pause_onset"],
            rate_hz=10,
            dur_s=dur_s,
        )

        for sc in scores_list:
            rows.append({
                "window_id": wid,
                "sub_idx": sc["sub_idx"],
                "L": sc["L"],
                "type": "real",
                "split": split,
                "speaker": spk,
                "score": sc["score"],
            })

    # 2. Score surrogates
    for _, r in df_surr.iterrows():
        sid = str(r["surrogate_id"])
        stype = str(r["type"])
        split = str(r["split"])
        spk = str(r["speaker"])
        dur_s = float(r["dur_s"])

        npz_p = sig_dir / f"{sid}.npz"
        if not npz_p.exists():
            continue

        sig = load_sig10(npz_p)
        scores_list = score_window_b0(
            r_shoulder=sig["r_shoulder"],
            pause_onset=sig["pause_onset"],
            rate_hz=10,
            dur_s=dur_s,
        )

        for sc in scores_list:
            rows.append({
                "window_id": sid,
                "sub_idx": sc["sub_idx"],
                "L": sc["L"],
                "type": stype,
                "split": split,
                "speaker": spk,
                "score": sc["score"],
            })

    scores_df = pd.DataFrame(rows, columns=SCORE_COLUMNS)
    validate_scores_df(scores_df)
    scores_df.to_csv(out_b0_csv, index=False)
    log.info("Wrote %d B0 score entries to %s", len(scores_df), out_b0_csv)
    return scores_df


def cmd_eval(args: argparse.Namespace) -> dict[str, Any]:
    """Evaluate scores on val split (S-within, S-cross) per PLAN_04 §4 and STOP V2."""
    repo_root = Path(__file__).resolve().parent.parent
    scores_csv = Path(
        getattr(args, "scores", None) or (repo_root / "outputs/h1/scores/b0.csv")
    )
    final = getattr(args, "final", False)

    if not scores_csv.exists():
        log.error("Scores file not found at %s. Run score-b0 first.", scores_csv)
        sys.exit(1)

    scores_df = pd.read_csv(scores_csv)
    validate_scores_df(scores_df)

    # Check test-split guard
    eval_split = getattr(args, "split", "val")
    check_test_split_guard(eval_split, final=final)

    eval_results: list[dict[str, Any]] = []

    # Evaluate available Ls (e.g. 10, 15, 30) for S-within and S-cross on val
    method_name = scores_csv.stem.replace("_", "-").upper()
    available_Ls = [l_val for l_val in [10, 15, 30] if l_val in scores_df["L"].values]

    # Look up checkpoint if available
    ckpt_path = getattr(args, "checkpoint", None)
    if not ckpt_path:
        meta_file = scores_csv.with_suffix(".meta.json")
        if meta_file.exists():
            try:
                with open(meta_file, encoding="utf-8") as f:
                    ckpt_path = json.load(f).get("checkpoint")
            except Exception:
                pass
    if not ckpt_path:
        runs_dir = repo_root / "outputs/h1/runs"
        if runs_dir.exists():
            for r_dir in sorted(runs_dir.glob("*"), reverse=True):
                if r_dir.is_dir() and r_dir.name in scores_csv.stem:
                    cand = r_dir / "best_model.pt"
                    if cand.exists():
                        ckpt_path = str(cand)
                        break

    for L in available_Ls:
        for ftype in ["S-within", "S-cross", "pooled_surrogates"]:
            res = compute_window_auc(
                scores_df,
                split=eval_split,
                fake_type=ftype,
                L=L,
                n_boot=2000,
                seed=42,
                final=final,
            )
            res["method"] = method_name
            res["split"] = eval_split
            res["type"] = ftype
            res["L"] = L
            if ckpt_path:
                res["checkpoint"] = str(ckpt_path)
            eval_results.append(res)

    md_table = format_markdown_table(eval_results)
    print("\n" + md_table + "\n")

    out_json = repo_root / f"outputs/h1/eval_{scores_csv.stem}.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(eval_results, f, indent=2)
    log.info("Wrote evaluation JSON to %s", out_json)

    return {"results": eval_results, "markdown_table": md_table}


def cmd_ssl_train(args: argparse.Namespace) -> dict[str, Any]:
    """Train SSL pretraining model on train split with early stopping on val split."""
    from respsync.sslnet import train_ssl
    repo_root = Path(__file__).resolve().parent.parent
    cfg = _load_cfg()

    windows_csv = repo_root / "outputs/h1/windows.csv"
    sig_dir = repo_root / "outputs/h1/sig10"

    now_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    default_run_dir = repo_root / f"outputs/h1/runs/ssl_{now_str}"
    out_run_dir = Path(getattr(args, "run_dir", None) or default_run_dir)

    ssl_overrides = [
        ("epochs", getattr(args, "epochs", None)),
        ("lr", getattr(args, "lr", None)),
        ("batch_size", getattr(args, "batch_size", None)),
        ("patience", getattr(args, "patience", None)),
        ("segment_len", getattr(args, "segment_len", None)),
        ("anchors_per_win", getattr(args, "anchors_per_win", None)),
        ("n_neg_shift", getattr(args, "n_neg_shift", None)),
        ("n_neg_other_win", getattr(args, "n_neg_other_win", None)),
        ("n_neg_cross_spk", getattr(args, "n_neg_cross_spk", None)),
        ("shoulder_band", getattr(args, "shoulder_band", None)),
        ("direction", getattr(args, "direction", None)),
        ("audio_norm", getattr(args, "audio_norm", None)),
    ]
    for key, val in ssl_overrides:
        if val is not None:
            cfg.setdefault("ssl", {})[key] = val

    if getattr(args, "seed", None) is not None:
        cfg["seed"] = args.seed

    if getattr(args, "include_quality_channels", False):
        cfg.setdefault("ssl", {})["include_quality_channels"] = True

    return train_ssl(windows_csv, sig_dir, out_run_dir, cfg=cfg)


def cmd_ssl_eval(args: argparse.Namespace) -> dict[str, Any]:
    """Evaluate trained SSL model on val split for STOP V3 metrics."""
    import torch

    from respsync.sslnet import (
        InMemorySignalDataset,
        SSLNet,
        build_fixed_val_eval_items,
        evaluate_ssl_val,
    )
    repo_root = Path(__file__).resolve().parent.parent
    cfg = _load_cfg()

    ckpt_path = getattr(args, "checkpoint", None)
    if ckpt_path:
        ckpt_file = Path(ckpt_path)
    else:
        runs_dir = repo_root / "outputs/h1/runs"
        all_runs = sorted(runs_dir.glob("ssl_*"))
        if not all_runs:
            log.error("No SSL runs found in %s", runs_dir)
            sys.exit(1)
        ckpt_file = all_runs[-1] / "best_model.pt"

    log.info("Loading checkpoint from %s...", ckpt_file)
    ckpt = torch.load(ckpt_file, map_location="cpu")
    ckpt_cfg = ckpt.get("config", {})
    emb_dim = ckpt_cfg.get("emb_dim", 64)
    shoulder_in_ch = ckpt_cfg.get("shoulder_in_channels", 4)
    segment_len = ckpt_cfg.get("segment_len", 40)
    audio_stats = ckpt_cfg.get("audio_stats")
    audio_norm = ckpt_cfg.get("audio_norm", "dataset")
    shoulder_band = ckpt_cfg.get("shoulder_band", "all")
    include_quality = ckpt_cfg.get("include_quality_channels", False)
    n_shift = ckpt_cfg.get("n_neg_shift", 4)
    n_other = ckpt_cfg.get("n_neg_other_win", 4)
    n_cross = ckpt_cfg.get("n_neg_cross_spk", 0)
    K = ckpt_cfg.get("K_candidates", 1 + n_shift + n_other + n_cross)

    model = SSLNet(shoulder_in_channels=shoulder_in_ch, emb_dim=emb_dim)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    windows_csv = repo_root / "outputs/h1/windows.csv"
    sig_dir = repo_root / "outputs/h1/sig10"
    df_win = pd.read_csv(windows_csv)
    val_ds = InMemorySignalDataset(
        df_win,
        sig_dir,
        split="val",
        audio_stats=audio_stats,
        include_quality_channels=include_quality,
        shoulder_band=shoulder_band,
        audio_norm=audio_norm,
    )

    seed = int(cfg.get("seed", 42))
    rng = np.random.default_rng(seed)
    val_eval_items = build_fixed_val_eval_items(
        val_ds,
        rng,
        n_samples_min=1000,
        n_neg_shift=n_shift,
        n_neg_other_win=n_other,
        n_neg_cross_spk=n_cross,
        segment_len=segment_len,
    )

    metrics = evaluate_ssl_val(
        model,
        val_ds,
        val_eval_items,
        n_neg_shift=n_shift,
        n_neg_other_win=n_other,
        segment_len=segment_len,
    )

    chance_overall = 1.0 / K
    chance_same = 1.0 / (1 + n_shift + n_other)

    print("\n=== STOP V3 Validation Metrics ===")
    top1_all = metrics.get('val_top1_overall', 0.0)
    top1_same = metrics.get('val_top1_same_speaker', 0.0)
    top1_a2v = metrics.get('val_top1_a2v', top1_all)
    top1_v2a = metrics.get('val_top1_v2a', 0.0)
    top1_mean = metrics.get('val_top1_mean', top1_all)
    p_sim = metrics.get('mean_pause_anchored_sim', 0.0)
    r_sim = metrics.get('mean_random_anchored_sim', 0.0)
    d_sim = metrics.get('pause_vs_random_diff', 0.0)
    peak_l = metrics.get('peak_lag_s', 0.0)
    z_sim = metrics.get('zero_lag_sim', 0.0)
    top1_overall_str = f"Val Retrieval Top-1 (Overall, K={K})"
    print(f"{top1_overall_str:<39}: {top1_all:.4f} (chance: {chance_overall:.4f})")
    print(f"Val Retrieval Top-1 (Same Speaker)       : {top1_same:.4f} (chance: {chance_same:.4f})")
    print(f"Val Retrieval Top-1 (A2V)                : {top1_a2v:.4f}")
    print(f"Val Retrieval Top-1 (V2A)                : {top1_v2a:.4f}")
    print(f"Val Retrieval Top-1 (Mean A2V+V2A)       : {top1_mean:.4f}")
    print(f"Pause-anchored Zero-lag Similarity       : {p_sim:.4f}")
    print(f"Random-anchored Zero-lag Similarity      : {r_sim:.4f}")
    print(f"Difference (Pause - Random)              : {d_sim:.4f}")
    print(f"Peak Lag in Profile                      : {peak_l:.1f} s")
    print(f"Zero-lag Similarity in Profile           : {z_sim:.4f}")
    print(f"Validation Evaluation Items Evaluated    : {len(val_eval_items)}")
    print("==================================\n")

    out_json = Path(getattr(args, "out_json", None) or (ckpt_file.parent / "val_metrics.json"))
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    log.info("Saved val metrics to %s", out_json)
    return metrics


def cmd_score_dzs(args: argparse.Namespace) -> pd.DataFrame:
    """Compute dense zero-lag similarity scores on train/val."""
    import torch

    from respsync.sslnet import SSLNet, score_dataset_dzs
    repo_root = Path(__file__).resolve().parent.parent

    ckpt_path = getattr(args, "checkpoint", None)
    if ckpt_path:
        ckpt_file = Path(ckpt_path)
    else:
        runs_dir = repo_root / "outputs/h1/runs"
        all_runs = sorted(runs_dir.glob("ssl_*"))
        if not all_runs:
            log.error("No SSL runs found in %s", runs_dir)
            sys.exit(1)
        ckpt_file = all_runs[-1] / "best_model.pt"

    log.info("Scoring d-zs using checkpoint %s...", ckpt_file)
    ckpt = torch.load(ckpt_file, map_location="cpu")
    ckpt_cfg = ckpt.get("config", {})
    emb_dim = ckpt_cfg.get("emb_dim", 64)
    shoulder_in_ch = ckpt_cfg.get("shoulder_in_channels", 4)
    segment_len = getattr(args, "segment_len", None) or ckpt_cfg.get("segment_len", 40)
    audio_stats = ckpt_cfg.get("audio_stats")
    audio_norm = ckpt_cfg.get("audio_norm", "dataset")
    include_quality = ckpt_cfg.get("include_quality_channels", False)

    model = SSLNet(shoulder_in_channels=shoulder_in_ch, emb_dim=emb_dim)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    windows_csv = repo_root / "outputs/h1/windows.csv"
    surrogates_csv = repo_root / "outputs/h1/surrogates.csv"
    sig_dir = repo_root / "outputs/h1/sig10"
    default_out_csv = repo_root / "outputs/h1/scores/d_zs.csv"
    out_scores_csv = Path(getattr(args, "out_csv", None) or default_out_csv)
    final = getattr(args, "final", False)

    shoulder_band = ckpt_cfg.get("shoulder_band", "all")

    return score_dataset_dzs(
        model=model,
        windows_csv=windows_csv,
        surrogates_csv=surrogates_csv,
        sig_dir=sig_dir,
        out_scores_csv=out_scores_csv,
        audio_stats=audio_stats,
        segment_len=segment_len,
        stride_s=1.0,
        include_quality_channels=include_quality,
        shoulder_band=shoulder_band,
        audio_norm=audio_norm,
        checkpoint_path=ckpt_file,
        final=final,
    )


def cmd_eval_shift(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Compute shift-sensitivity curve on val real windows."""
    import torch

    from respsync.sslnet import SSLNet, compute_shift_sensitivity

    repo_root = Path(__file__).resolve().parent.parent
    ckpt_path = getattr(args, "checkpoint", None)
    if not ckpt_path:
        log.error("--checkpoint is required for eval-shift")
        sys.exit(1)

    ckpt_file = Path(ckpt_path)
    ckpt = torch.load(ckpt_file, map_location="cpu")
    ckpt_cfg = ckpt.get("config", {})
    emb_dim = ckpt_cfg.get("emb_dim", 64)
    shoulder_in_ch = ckpt_cfg.get("shoulder_in_channels", 4)
    shoulder_band = ckpt_cfg.get("shoulder_band", "all")
    segment_len = ckpt_cfg.get("segment_len", 40)
    audio_stats = ckpt_cfg.get("audio_stats")
    include_quality = ckpt_cfg.get("include_quality_channels", False)

    model = SSLNet(shoulder_in_channels=shoulder_in_ch, emb_dim=emb_dim)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    windows_csv = repo_root / "outputs/h1/windows.csv"
    sig_dir = repo_root / "outputs/h1/sig10"
    split = getattr(args, "split", "val")
    final = getattr(args, "final", False)

    results = compute_shift_sensitivity(
        model=model,
        windows_csv=windows_csv,
        sig_dir=sig_dir,
        shifts_s=[0.5, 1.0, 2.0, 4.0],
        audio_stats=audio_stats,
        segment_len=segment_len,
        stride_s=1.0,
        shoulder_band=shoulder_band,
        include_quality_channels=include_quality,
        split=split,
        final=final,
    )

    print("\n=== Shift Sensitivity Curve (Real vs Circular-Shifted Audio) ===")
    print(f"Checkpoint: {ckpt_file}")
    header = f"{'Shift (s)':<10} {'L (s)':<8} {'AUC':<8} {'95% CI':<16} {'N (Real / Shifted)':<20}"
    print(header)
    print("-" * len(header))
    for r in results:
        ci_str = f"[{r['auc_ci_lower']:.2f}, {r['auc_ci_upper']:.2f}]"
        n_str = f"{r['n_real']} / {r['n_shifted']}"
        print(f"{r['shift_s']:<10.1f} {r['L']:<8} {r['auc']:<8.4f} {ci_str:<16} {n_str:<20}")
    print("=" * len(header) + "\n")

    out_json = repo_root / "outputs/h1/shift_sensitivity.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"checkpoint": str(ckpt_file), "results": results}, f, indent=2)
    log.info("Saved shift sensitivity results to %s", out_json)
    return results


def cmd_eval_pause(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Compute pause vs non-pause segment split AUC on val (Real vs S-within)."""
    import torch

    from respsync.sslnet import SSLNet, compute_pause_split

    repo_root = Path(__file__).resolve().parent.parent
    ckpt_path = getattr(args, "checkpoint", None)
    if not ckpt_path:
        log.error("--checkpoint is required for eval-pause")
        sys.exit(1)

    ckpt_file = Path(ckpt_path)
    ckpt = torch.load(ckpt_file, map_location="cpu")
    ckpt_cfg = ckpt.get("config", {})
    emb_dim = ckpt_cfg.get("emb_dim", 64)
    shoulder_in_ch = ckpt_cfg.get("shoulder_in_channels", 4)
    shoulder_band = ckpt_cfg.get("shoulder_band", "all")
    segment_len = ckpt_cfg.get("segment_len", 40)
    audio_stats = ckpt_cfg.get("audio_stats")
    include_quality = ckpt_cfg.get("include_quality_channels", False)

    model = SSLNet(shoulder_in_channels=shoulder_in_ch, emb_dim=emb_dim)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    windows_csv = repo_root / "outputs/h1/windows.csv"
    surrogates_csv = repo_root / "outputs/h1/surrogates.csv"
    sig_dir = repo_root / "outputs/h1/sig10"
    split = getattr(args, "split", "val")
    final = getattr(args, "final", False)

    results = compute_pause_split(
        model=model,
        windows_csv=windows_csv,
        surrogates_csv=surrogates_csv,
        sig_dir=sig_dir,
        audio_stats=audio_stats,
        segment_len=segment_len,
        stride_s=1.0,
        shoulder_band=shoulder_band,
        include_quality_channels=include_quality,
        split=split,
        final=final,
    )

    print("\n=== Pause vs Non-Pause Segment Split (Real vs S-within) ===")
    print(f"Checkpoint: {ckpt_file}")
    header = f"{'Subset':<12} {'L (s)':<8} {'AUC':<8} {'95% CI':<16} {'N (Real / Fake)':<20}"
    print(header)
    print("-" * len(header))
    for r in results:
        ci_str = f"[{r['auc_ci_lower']:.2f}, {r['auc_ci_upper']:.2f}]"
        n_str = f"{r['n_real']} / {r['n_fake']}"
        print(f"{r['subset']:<12} {r['L']:<8} {r['auc']:<8.4f} {ci_str:<16} {n_str:<20}")
    print("=" * len(header) + "\n")

    out_json = repo_root / "outputs/h1/pause_split.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"checkpoint": str(ckpt_file), "results": results}, f, indent=2)
    log.info("Saved pause split results to %s", out_json)
    return results


def cmd_eval_segment_pause(args: argparse.Namespace) -> dict[str, Any]:
    """Compute segment-level pause split AUC on val (Real vs S-within) with random subsampling."""
    import torch

    from respsync.sslnet import SSLNet, compute_segment_pause_split

    repo_root = Path(__file__).resolve().parent.parent
    ckpt_path = getattr(args, "checkpoint", None)
    if not ckpt_path:
        log.error("--checkpoint is required for eval-segment-pause")
        sys.exit(1)

    ckpt_file = Path(ckpt_path)
    ckpt = torch.load(ckpt_file, map_location="cpu")
    ckpt_cfg = ckpt.get("config", {})
    emb_dim = ckpt_cfg.get("emb_dim", 64)
    shoulder_in_ch = ckpt_cfg.get("shoulder_in_channels", 4)
    shoulder_band = ckpt_cfg.get("shoulder_band", "all")
    audio_norm = ckpt_cfg.get("audio_norm", "dataset")
    segment_len = ckpt_cfg.get("segment_len", 40)
    audio_stats = ckpt_cfg.get("audio_stats")
    include_quality = ckpt_cfg.get("include_quality_channels", False)

    model = SSLNet(shoulder_in_channels=shoulder_in_ch, emb_dim=emb_dim)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    windows_csv = repo_root / "outputs/h1/windows.csv"
    surrogates_csv = repo_root / "outputs/h1/surrogates.csv"
    sig_dir = repo_root / "outputs/h1/sig10"
    split = getattr(args, "split", "val")
    final = getattr(args, "final", False)
    n_repeats = int(getattr(args, "n_repeats", 20))
    seed = int(getattr(args, "seed", 42))

    res = compute_segment_pause_split(
        model=model,
        windows_csv=windows_csv,
        surrogates_csv=surrogates_csv,
        sig_dir=sig_dir,
        audio_stats=audio_stats,
        segment_len=segment_len,
        stride_s=1.0,
        shoulder_band=shoulder_band,
        audio_norm=audio_norm,
        include_quality_channels=include_quality,
        split=split,
        n_repeats=n_repeats,
        seed=seed,
        final=final,
    )

    print("\n=== Segment-Level Pause Split (Real vs S-within) ===")
    print(f"Checkpoint: {ckpt_file}")
    m_val = res['subsample_count_per_class']
    print(f"Subsampled segments per class: M = {m_val} (over {n_repeats} repeats)")
    p_m, p_s = res['pause_auc_mean'], res['pause_auc_sd']
    np_m, np_s = res['non_pause_auc_mean'], res['non_pause_auc_sd']
    d_m, d_s = res['diff_auc_mean'], res['diff_auc_sd']
    print(f"Pause-containing segments AUC : {p_m:.4f} ± {p_s:.4f}")
    print(f"Non-pause segments AUC        : {np_m:.4f} ± {np_s:.4f}")
    print(f"Difference (Pause - Non-pause): {d_m:.4f} ± {d_s:.4f}")
    print(f"Counts: {res['counts']}")
    print("===================================================\n")

    out_json = repo_root / "outputs/h1/segment_pause_split.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"checkpoint": str(ckpt_file), "results": res}, f, indent=2)
    log.info("Saved segment pause split results to %s", out_json)
    return res


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser for h1_model."""
    parser = argparse.ArgumentParser(description="H1 learned model and 10 Hz signal pipeline.")
    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    # extract
    p_ext = subparsers.add_parser(
        "extract", help="Extract 10 Hz signal cache (.npz) for real windows or fakes."
    )
    p_ext.add_argument(
        "--manifest", type=str, default=None, help="Path to windows.csv or fake manifest."
    )
    p_ext.add_argument("--boxes", type=str, default=None, help="Path to shoulder_boxes_480.csv.")
    p_ext.add_argument("--real-dir", type=str, default=None, help="Path to outputs/h1/real.")
    p_ext.add_argument("--out-dir", type=str, default=None, help="Output directory for sig10 npz.")
    p_ext.add_argument("--workers", type=int, default=None, help="Number of worker processes.")
    p_ext.add_argument("--limit", type=int, default=None, help="Limit number of units to process.")
    p_ext.add_argument(
        "--force", action="store_true", help="Force recomputation of existing units."
    )
    p_ext.add_argument("--split", type=str, default=None, help="Filter by split (e.g. train, val).")

    # make-surrogates
    p_surr = subparsers.add_parser(
        "make-surrogates", help="Generate deterministic signal-level surrogates on train/val."
    )
    p_surr.add_argument("--windows", type=str, default=None, help="Path to windows.csv")
    p_surr.add_argument(
        "--sig-dir", type=str, default=None, help="Directory containing sig10 .npz files"
    )
    p_surr.add_argument("--out-csv", type=str, default=None, help="Path to output surrogates.csv")
    p_surr.add_argument("--force", action="store_true", help="Force re-materialization.")

    # score-b0
    p_b0 = subparsers.add_parser("score-b0", help="Score B0 on cached signals.")
    p_b0.add_argument(
        "--final", action="store_true", help="Allow scoring on test split (Phase 6 only)."
    )

    # eval
    p_eval = subparsers.add_parser("eval", help="Evaluate scores on val split.")
    p_eval.add_argument("--scores", type=str, default=None, help="Path to score CSV file.")
    p_eval.add_argument("--checkpoint", type=str, default=None, help="Explicit checkpoint path.")
    p_eval.add_argument(
        "--split", type=str, default="val", help="Split to evaluate (default: val)."
    )
    p_eval.add_argument(
        "--final", action="store_true", help="Allow evaluating on test split (Phase 6 only)."
    )

    # ssl-train
    p_strain = subparsers.add_parser(
        "ssl-train", help="Train SSL pretraining model on train split."
    )
    p_strain.add_argument("--run-dir", type=str, default=None, help="Output run directory.")
    p_strain.add_argument("--epochs", type=int, default=None, help="Number of training epochs.")
    p_strain.add_argument("--lr", type=float, default=None, help="Learning rate.")
    p_strain.add_argument("--batch-size", type=int, default=None, help="Batch size.")
    p_strain.add_argument("--patience", type=int, default=None, help="Early stopping patience.")
    p_strain.add_argument("--segment-len", type=int, default=None, help="Segment length in steps.")
    p_strain.add_argument("--anchors-per-win", type=int, default=None, help="Anchors per window.")
    p_strain.add_argument(
        "--shoulder-band",
        type=str,
        default="all",
        choices=["all", "resp", "broad", "high"],
        help="Shoulder view frequency band (all, resp, broad, high).",
    )
    p_strain.add_argument(
        "--direction",
        type=str,
        default="a2v",
        choices=["a2v", "v2a", "sym"],
        help="Contrastive direction (a2v, v2a, sym).",
    )
    p_strain.add_argument(
        "--audio-norm",
        type=str,
        default="dataset",
        choices=["dataset", "window"],
        help="Audio normalisation (dataset or window).",
    )
    p_strain.add_argument("--seed", type=int, default=None, help="Random seed.")
    p_strain.add_argument(
        "--n-neg-shift", type=int, default=None, help="Number of shift negatives."
    )
    p_strain.add_argument(
        "--n-neg-other-win", type=int, default=None, help="Number of other-window negatives."
    )
    p_strain.add_argument(
        "--n-neg-cross-spk", type=int, default=None, help="Number of cross-speaker negatives."
    )
    p_strain.add_argument(
        "--include-quality-channels", action="store_true", help="Include motion_energy/corr_lr."
    )

    # ssl-eval
    p_seval = subparsers.add_parser("ssl-eval", help="Evaluate SSL model on val split.")
    p_seval.add_argument("--checkpoint", type=str, default=None, help="Path to best_model.pt.")
    p_seval.add_argument("--out-json", type=str, default=None, help="Output val metrics JSON path.")

    # score-dzs
    p_sdzs = subparsers.add_parser("score-dzs", help="Score d-zs zero-lag similarity on train/val.")
    p_sdzs.add_argument("--checkpoint", type=str, default=None, help="Path to best_model.pt.")
    p_sdzs.add_argument("--out-csv", type=str, default=None, help="Output score CSV path.")
    p_sdzs.add_argument("--segment-len", type=int, default=None, help="Segment length in steps.")
    p_sdzs.add_argument(
        "--final", action="store_true", help="Allow scoring on test split (Phase 6 only)."
    )

    # eval-shift
    p_eshift = subparsers.add_parser("eval-shift", help="Evaluate shift-sensitivity curve.")
    p_eshift.add_argument("--checkpoint", type=str, required=True, help="Checkpoint path.")
    p_eshift.add_argument("--split", type=str, default="val", help="Split (default: val).")
    p_eshift.add_argument(
        "--final", action="store_true", help="Allow test split (Phase 6 only)."
    )

    # eval-pause
    p_epause = subparsers.add_parser(
        "eval-pause", help="Evaluate pause vs non-pause segment split."
    )
    p_epause.add_argument("--checkpoint", type=str, required=True, help="Checkpoint path.")
    p_epause.add_argument("--split", type=str, default="val", help="Split (default: val).")
    p_epause.add_argument(
        "--final", action="store_true", help="Allow test split (Phase 6 only)."
    )

    # eval-segment-pause
    p_esegpause = subparsers.add_parser(
        "eval-segment-pause", help="Evaluate segment-level pause split with subsampling."
    )
    p_esegpause.add_argument("--checkpoint", type=str, required=True, help="Checkpoint path.")
    p_esegpause.add_argument("--split", type=str, default="val", help="Split (default: val).")
    p_esegpause.add_argument("--n-repeats", type=int, default=20, help="Number of repeats.")
    p_esegpause.add_argument("--seed", type=int, default=42, help="Random seed.")
    p_esegpause.add_argument(
        "--final", action="store_true", help="Allow test split (Phase 6 only)."
    )

    return parser


def main() -> None:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args()

    if args.subcommand == "extract":
        cmd_extract(args)
    elif args.subcommand == "make-surrogates":
        cmd_make_surrogates(args)
    elif args.subcommand == "score-b0":
        cmd_score_b0(args)
    elif args.subcommand == "eval":
        cmd_eval(args)
    elif args.subcommand == "ssl-train":
        cmd_ssl_train(args)
    elif args.subcommand == "ssl-eval":
        cmd_ssl_eval(args)
    elif args.subcommand == "score-dzs":
        cmd_score_dzs(args)
    elif args.subcommand == "eval-shift":
        cmd_eval_shift(args)
    elif args.subcommand == "eval-pause":
        cmd_eval_pause(args)
    elif args.subcommand == "eval-segment-pause":
        cmd_eval_segment_pause(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
