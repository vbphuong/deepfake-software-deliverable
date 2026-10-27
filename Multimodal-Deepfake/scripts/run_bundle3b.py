"""Runner script for Bundle 3b: SSL direction ablation + high-band run + segment pause split."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from respsync.config import load_config
from respsync.h1eval import compute_window_auc
from respsync.sslnet import (
    compute_segment_pause_split,
    score_dataset_dzs,
    train_ssl,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("bundle3b")


def run_all():
    repo_root = Path(__file__).resolve().parent.parent
    base_cfg = load_config(repo_root / "config.yaml")

    windows_csv = repo_root / "outputs/h1/windows.csv"
    surrogates_csv = repo_root / "outputs/h1/surrogates.csv"
    sig_dir = repo_root / "outputs/h1/sig10"
    runs_dir = repo_root / "outputs/h1/runs"
    scores_dir = repo_root / "outputs/h1/scores"
    scores_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------
    # 1. Direction Ablation: 3 arms x 3 seeds = 9 runs
    # -------------------------------------------------------------
    arms = ["a2v", "v2a", "sym"]
    seeds = [42, 43, 44]
    ablation_records: list[dict[str, Any]] = []

    for arm in arms:
        for seed in seeds:
            run_name = f"ssl_dir_{arm}_s{seed}"
            run_dir = runs_dir / run_name
            ckpt_file = run_dir / "best_model.pt"
            score_csv = scores_dir / f"d_zs__{run_name}.csv"
            eval_json = repo_root / f"outputs/h1/eval_d_zs__{run_name}.json"

            log.info("=== Running Direction Ablation: arm=%s, seed=%d ===", arm, seed)

            cfg = dict(base_cfg)
            cfg["seed"] = seed
            cfg.setdefault("ssl", {})
            cfg["ssl"]["direction"] = arm
            cfg["ssl"]["audio_norm"] = "window"
            cfg["ssl"]["shoulder_band"] = "all"
            cfg["ssl"]["epochs"] = 80
            cfg["ssl"]["patience"] = 15
            cfg["ssl"]["segment_len"] = 40
            cfg["ssl"]["anchors_per_win"] = 8
            cfg["ssl"]["n_neg_shift"] = 4
            cfg["ssl"]["n_neg_other_win"] = 4
            cfg["ssl"]["n_neg_cross_spk"] = 0

            # Train if checkpoint doesn't exist
            t0 = time.perf_counter()
            if not ckpt_file.exists():
                train_ssl(windows_csv, sig_dir, run_dir, cfg=cfg)
                wall_time_s = time.perf_counter() - t0
            else:
                log.info("Checkpoint %s already exists, loading...", ckpt_file)
                wall_time_s = 0.0

            # Read val_metrics
            val_metrics_p = run_dir / "val_metrics.json"
            if val_metrics_p.exists():
                with open(val_metrics_p, encoding="utf-8") as f:
                    v_met = json.load(f)
            else:
                v_met = {}

            t1_a2v = v_met.get("val_top1_a2v", 0.0)
            t1_v2a = v_met.get("val_top1_v2a", 0.0)
            t1_mean = v_met.get("val_top1_mean", 0.0)

            # Score d-zs if score_csv doesn't exist
            if not score_csv.exists():
                import torch

                from respsync.sslnet import SSLNet

                ckpt = torch.load(ckpt_file, map_location="cpu")
                model = SSLNet(shoulder_in_channels=4, emb_dim=64)
                model.load_state_dict(ckpt["model_state_dict"])
                model.eval()

                score_dataset_dzs(
                    model=model,
                    windows_csv=windows_csv,
                    surrogates_csv=surrogates_csv,
                    sig_dir=sig_dir,
                    out_scores_csv=score_csv,
                    audio_stats=ckpt.get("config", {}).get("audio_stats"),
                    segment_len=40,
                    stride_s=1.0,
                    shoulder_band="all",
                    audio_norm="window",
                    checkpoint_path=ckpt_file,
                    final=False,
                )

            # Eval on val split
            scores_df = pd.read_csv(score_csv)
            eval_dict: dict[str, Any] = {}
            eval_list = []
            for L in [10, 30]:
                for ftype in ["S-within", "S-cross"]:
                    res = compute_window_auc(
                        scores_df, split="val", fake_type=ftype, L=L, n_boot=2000, seed=42
                    )
                    eval_dict[f"{ftype}_{L}"] = res["auc"]
                    res["method"] = f"D-ZS-{run_name}"
                    res["split"] = "val"
                    res["type"] = ftype
                    res["L"] = L
                    res["checkpoint"] = str(ckpt_file)
                    eval_list.append(res)

            with open(eval_json, "w", encoding="utf-8") as f:
                json.dump(eval_list, f, indent=2)

            rec = {
                "arm": arm,
                "seed": seed,
                "wall_time_s": round(wall_time_s, 1),
                "top1_a2v": round(t1_a2v, 4),
                "top1_v2a": round(t1_v2a, 4),
                "top1_mean": round(t1_mean, 4),
                "within_10": round(eval_dict.get("S-within_10", 0.0), 4),
                "cross_10": round(eval_dict.get("S-cross_10", 0.0), 4),
                "within_30": round(eval_dict.get("S-within_30", 0.0), 4),
                "cross_30": round(eval_dict.get("S-cross_30", 0.0), 4),
                "mean_auc": round(
                    float(
                        np.mean([
                            eval_dict["S-within_10"],
                            eval_dict["S-cross_10"],
                            eval_dict["S-within_30"],
                            eval_dict["S-cross_30"],
                        ])
                    ),
                    4,
                ),
                "checkpoint": str(ckpt_file),
            }
            ablation_records.append(rec)
            log.info(
                "Finished %s: Mean AUC=%.4f, Top1 Mean=%.4f",
                run_name,
                rec["mean_auc"],
                rec["top1_mean"],
            )

    # -------------------------------------------------------------
    # 2. High-Band Run: shoulder_band "high" = broad - resp
    # -------------------------------------------------------------
    log.info("=== Running High-Band Run: band=high, seed=42 ===")
    hb_run_name = "ssl_seg40_high"
    hb_run_dir = runs_dir / hb_run_name
    hb_ckpt_file = hb_run_dir / "best_model.pt"
    hb_score_csv = scores_dir / f"d_zs__{hb_run_name}.csv"
    hb_eval_json = repo_root / f"outputs/h1/eval_d_zs__{hb_run_name}.json"

    cfg_hb = dict(base_cfg)
    cfg_hb["seed"] = 42
    cfg_hb.setdefault("ssl", {})
    cfg_hb["ssl"]["direction"] = "a2v"
    cfg_hb["ssl"]["audio_norm"] = "dataset"
    cfg_hb["ssl"]["shoulder_band"] = "high"
    cfg_hb["ssl"]["epochs"] = 80
    cfg_hb["ssl"]["patience"] = 15
    cfg_hb["ssl"]["segment_len"] = 40
    cfg_hb["ssl"]["anchors_per_win"] = 8
    cfg_hb["ssl"]["n_neg_shift"] = 4
    cfg_hb["ssl"]["n_neg_other_win"] = 4
    cfg_hb["ssl"]["n_neg_cross_spk"] = 0

    t0 = time.perf_counter()
    if not hb_ckpt_file.exists():
        train_ssl(windows_csv, sig_dir, hb_run_dir, cfg=cfg_hb)
        hb_wall_time = time.perf_counter() - t0
    else:
        hb_wall_time = 0.0

    if not hb_score_csv.exists():
        import torch

        from respsync.sslnet import SSLNet

        ckpt = torch.load(hb_ckpt_file, map_location="cpu")
        model = SSLNet(shoulder_in_channels=2, emb_dim=64)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        score_dataset_dzs(
            model=model,
            windows_csv=windows_csv,
            surrogates_csv=surrogates_csv,
            sig_dir=sig_dir,
            out_scores_csv=hb_score_csv,
            audio_stats=ckpt.get("config", {}).get("audio_stats"),
            segment_len=40,
            stride_s=1.0,
            shoulder_band="high",
            audio_norm="dataset",
            checkpoint_path=hb_ckpt_file,
            final=False,
        )

    hb_scores_df = pd.read_csv(hb_score_csv)
    hb_eval_dict: dict[str, Any] = {}
    hb_eval_list = []
    for L in [10, 30]:
        for ftype in ["S-within", "S-cross"]:
            res = compute_window_auc(
                hb_scores_df, split="val", fake_type=ftype, L=L, n_boot=2000, seed=42
            )
            hb_eval_dict[f"{ftype}_{L}"] = res["auc"]
            res["method"] = f"D-ZS-{hb_run_name}"
            res["split"] = "val"
            res["type"] = ftype
            res["L"] = L
            res["checkpoint"] = str(hb_ckpt_file)
            hb_eval_list.append(res)

    with open(hb_eval_json, "w", encoding="utf-8") as f:
        json.dump(hb_eval_list, f, indent=2)

    with open(hb_run_dir / "val_metrics.json", encoding="utf-8") as f:
        hb_v_met = json.load(f)

    hb_record = {
        "band": "high (0.7-3 Hz)",
        "epochs": 80,
        "seed": 42,
        "wall_time_s": round(hb_wall_time, 1),
        "top1_a2v": round(hb_v_met.get("val_top1_a2v", 0.0), 4),
        "top1_v2a": round(hb_v_met.get("val_top1_v2a", 0.0), 4),
        "within_10": round(hb_eval_dict.get("S-within_10", 0.0), 4),
        "cross_10": round(hb_eval_dict.get("S-cross_10", 0.0), 4),
        "within_30": round(hb_eval_dict.get("S-within_30", 0.0), 4),
        "cross_30": round(hb_eval_dict.get("S-cross_30", 0.0), 4),
    }

    # -------------------------------------------------------------
    # 3. Segment-Level Pause Split on the Best Ablation Run
    # -------------------------------------------------------------
    # Select best run by mean_auc on val
    best_ablation = max(ablation_records, key=lambda r: r["mean_auc"])
    log.info(
        "Best ablation run selected: arm=%s, seed=%d, mean AUC=%.4f (checkpoint: %s)",
        best_ablation["arm"],
        best_ablation["seed"],
        best_ablation["mean_auc"],
        best_ablation["checkpoint"],
    )

    import torch

    from respsync.sslnet import SSLNet

    b_ckpt = torch.load(best_ablation["checkpoint"], map_location="cpu")
    b_model = SSLNet(shoulder_in_channels=4, emb_dim=64)
    b_model.load_state_dict(b_ckpt["model_state_dict"])
    b_model.eval()

    seg_pause_res = compute_segment_pause_split(
        model=b_model,
        windows_csv=windows_csv,
        surrogates_csv=surrogates_csv,
        sig_dir=sig_dir,
        audio_stats=b_ckpt.get("config", {}).get("audio_stats"),
        segment_len=40,
        stride_s=1.0,
        shoulder_band="all",
        audio_norm="window",
        include_quality_channels=False,
        split="val",
        n_repeats=20,
        seed=42,
        final=False,
    )

    out_seg_json = repo_root / "outputs/h1/segment_pause_split.json"
    with open(out_seg_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "best_run": best_ablation,
                "results": seg_pause_res,
            },
            f,
            indent=2,
        )

    # Save all summary results to outputs/h1/bundle3b_summary.json
    summary_out = repo_root / "outputs/h1/bundle3b_summary.json"
    with open(summary_out, "w", encoding="utf-8") as f:
        json.dump(
            {
                "direction_ablation": ablation_records,
                "high_band": hb_record,
                "best_ablation": best_ablation,
                "segment_pause_split": seg_pause_res,
            },
            f,
            indent=2,
        )

    log.info("Saved complete Bundle 3b summary to %s", summary_out)


if __name__ == "__main__":
    run_all()
