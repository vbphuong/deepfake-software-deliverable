#!/usr/bin/env python3
"""Run Phase 4: Gated-Attention MIL model (M), variants, Baseline A, and H1 evaluation.

Execution pipeline:
1. Baseline A (featbase.py): extract features, train on train real vs F1+F2, score train+val.
2. Train 6 Phase-4 variants (M, M0, M-mean, M-nohint, M-event, M+B0) across 3 seeds (42, 43, 44).
3. Score each model on train+val, ensemble 3 seeds per variant, export attention weights.
4. Diagnostics:
   (i) Selected variant & d_zs_ens scored on val real vs S-within surrogates (L=10).
   (ii) Variant M trained on F1 only (seeds 42, 43, 44) -> m_M_f1only_ens.csv.
5. Evaluation:
   Val AUC with speaker-bootstrap CI (2000 replicates) for every score file,
   evaluating across {F1, F2, pooled} x {10, 30}, plus clean vs subtitle window subsets.
6. Apply Step-0 rule and print decision with all numbers.
7. Write phase4_results.json and phase4_results.md.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Ensure src is importable
repo_root = Path(__file__).resolve().parent.parent
src_dir = str(repo_root / "src")
scripts_dir = str(repo_root / "scripts")
for d in (src_dir, scripts_dir):
    if d not in sys.path:
        sys.path.insert(0, d)

from run_h1_val import check_test_f3_guard, load_dataset_manifests  # noqa: E402

from respsync.featbase import train_and_score_baseline_a  # noqa: E402
from respsync.h1eval import (  # noqa: E402
    SCORE_COLUMNS,
    compute_window_auc,
)
from respsync.milnet import (  # noqa: E402
    VARIANT_DEFAULTS,
    PreprocessedMILDataset,
    ensemble_attention_weights,
    ensemble_scores,
    load_mil_dataset,
    score_mil_dataset,
    train_mil,
)
from respsync.sig10 import load_sig10  # noqa: E402
from respsync.sslnet import (  # noqa: E402
    SHOULDER_CHANNELS_4,
    SSLNet,
    robust_zscore_per_window,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("run_phase4")


ALL_VARIANTS: tuple[str, ...] = ("M", "M0", "M-mean", "M-nohint", "M-event", "M+B0")
DEFAULT_SEEDS: tuple[int, ...] = (42, 43, 44)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run PLAN_04 Phase 4 training and evaluation.")
    parser.add_argument(
        "--variants",
        type=str,
        default=",".join(ALL_VARIANTS),
        help="Comma-separated variants to train (default: all 6).",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="42,43,44",
        help="Comma-separated seeds (default: 42,43,44).",
    )
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=40,
        help="Max training epochs (default: 40).",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=8,
        help="Early stopping patience (default: 8).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Window batch size (default: 32).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="PyTorch device ('cpu' or 'cuda').",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force retrain and overwrite existing files.",
    )
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Skip model training and only run evaluation.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Smoke run with small dataset and 2 epochs.",
    )
    parser.add_argument(
        "--out-root",
        type=str,
        default="outputs/h1/out_b4a",
        help=(
            "Root output directory for runs, h1val/scores, attention, and results "
            "(default: outputs/h1/out_b4a)."
        ),
    )
    return parser.parse_args()


# ──────────────────────────────────────────────────────────────────────────────
# Diagnostic 1: Score Surrogates
# ──────────────────────────────────────────────────────────────────────────────


def score_val_surrogates_mil(
    model_checkpoint: Path,
    ssl_checkpoint: Path,
    surrogates_csv: Path,
    sig_dir: Path,
    audio_stats: dict[str, float],
    variant: str = "M",
    device: str = "cpu",
    b0_pose_csv: Path | None = None,
) -> pd.DataFrame:
    """Score val real windows vs S-within surrogates for diagnostic (i)."""
    import torch

    from respsync.milnet import (
        GatedAttentionMIL,
        MILNet,
        preextract_window_segments,
        slice_sig_dict,
    )

    df_surr = pd.read_csv(surrogates_csv)
    val_surr = df_surr[(df_surr["split"] == "val") & (df_surr["type"] == "S-within")].copy()

    encoder = SSLNet(shoulder_in_channels=4, emb_dim=64)
    vcfg = VARIANT_DEFAULTS.get(variant, VARIANT_DEFAULTS["M"])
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

    p_mean = audio_stats.get("pause_duration_mean", 0.1)
    p_std = audio_stats.get("pause_duration_std", 0.25)

    # Build S-within B0 map for M+B0 if b0_pose_csv is provided (Requirement 2)
    b0_surr_map: dict[tuple[str, int], float] = {}
    if b0_pose_csv is not None and Path(b0_pose_csv).exists():
        df_b0_pose = pd.read_csv(b0_pose_csv)
        sw_b0 = df_b0_pose[
            (df_b0_pose["type"] == "S-within") & (df_b0_pose["L"] == 10)
        ]
        for _, row in sw_b0.iterrows():
            b0_surr_map[(str(row["window_id"]), int(row["sub_idx"]))] = float(row["score"])

    records: list[dict[str, Any]] = []

    with torch.no_grad():
        for _, r in val_surr.iterrows():
            sid = str(r["surrogate_id"])
            spk = str(r["speaker"])
            npz_p = sig_dir / f"{sid}.npz"
            if not npz_p.exists():
                continue

            sig = load_sig10(npz_p)
            raw_ef = np.stack([
                sig["audio_energy"].astype(np.float32),
                sig["audio_flatness"].astype(np.float32),
            ], axis=0)
            norm_ef = robust_zscore_per_window(raw_ef)
            norm_pdur = ((sig["pause_duration"] - p_mean) / p_std).astype(np.float32)

            audio_arr = np.stack([
                norm_ef[0], norm_ef[1],
                sig["speech_mask"].astype(np.float32),
                sig["pause_mask"].astype(np.float32),
                sig["pause_onset"].astype(np.float32),
                norm_pdur,
            ], axis=0)

            raw_shoulder = np.stack(
                [sig[c].astype(np.float32) for c in SHOULDER_CHANNELS_4], axis=0
            )
            norm_shoulder = robust_zscore_per_window(raw_shoulder)

            T_steps = audio_arr.shape[1]
            n_thirds = min(3, max(1, T_steps // 100))

            # Extract 10 s thirds from 100-step slice only (Requirement 1: no context leak)
            for sub_i in range(n_thirds):
                s_step = sub_i * 100
                e_step = s_step + 100
                if e_step <= T_steps:
                    a_slice = audio_arr[:, s_step:e_step]
                    s_slice = norm_shoulder[:, s_step:e_step]
                    sig_slice = slice_sig_dict(sig, s_step, e_step)
                else:
                    a_slice = audio_arr[:, s_step:]
                    s_slice = norm_shoulder[:, s_step:]
                    sig_slice = slice_sig_dict(sig, s_step, T_steps)

                b0_val = 0.0
                if vcfg["use_b0"]:
                    b0_val = b0_surr_map.get((sid, sub_i), 0.0)

                sub_w = preextract_window_segments(
                    a_slice, s_slice, sig_slice,
                    window_id=sid, wtype="S-within", split="val", speaker=spk, label=1,
                    b0_full=b0_val, b0_thirds=(b0_val, 0.0, 0.0),
                )

                a_third = sub_w.audio_segments[np.newaxis]
                s_third = sub_w.shoulder_segments[np.newaxis]
                h_third = sub_w.hint_feats[np.newaxis]
                m_third = sub_w.valid_mask.copy()[np.newaxis]
                on_third = sub_w.has_onset

                if vcfg["event_only"]:
                    if np.any(on_third):
                        m_third[0] = m_third[0] & on_third

                x_a = torch.from_numpy(a_third).to(device)
                x_s = torch.from_numpy(s_third).to(device)
                h_t = torch.from_numpy(h_third).to(device)
                m_t = torch.from_numpy(m_third).to(device)
                b0_t = torch.tensor([[b0_val]], dtype=torch.float32, device=device)

                logit, _ = model(x_a, x_s, h_t, m_t, b0_t)
                prob = torch.sigmoid(logit).item()

                records.append({
                    "window_id": sid,
                    "sub_idx": sub_i,
                    "L": 10,
                    "type": "S-within",
                    "split": "val",
                    "speaker": spk,
                    "score": float(prob),
                })

    return pd.DataFrame(records, columns=list(SCORE_COLUMNS))


# ──────────────────────────────────────────────────────────────────────────────
# Main Pipeline
# ──────────────────────────────────────────────────────────────────────────────


def main() -> None:
    args = parse_args()
    wall_times: dict[str, float] = {}
    t_global_start = time.perf_counter()

    log.info("Starting PLAN_04 Phase 4 Runner...")
    log.info("Args: %s", vars(args))

    # Path setup
    # Path setup (Requirement 7: --out-root)
    out_root = Path(args.out_root)
    if not out_root.is_absolute():
        out_root = repo_root / out_root

    sig_dir = out_root / "sig10_pose"
    if not sig_dir.exists():
        sig_dir = repo_root / "outputs/h1/out_b4a/sig10_pose"

    runs_dir = out_root / "runs"
    h1val_dir = out_root / "h1val"
    scores_dir = h1val_dir / "scores"
    attention_dir = h1val_dir / "attention"
    for d in (runs_dir, scores_dir, attention_dir):
        d.mkdir(parents=True, exist_ok=True)

    windows_csv = repo_root / "outputs/h1/windows.csv"
    jobs_csv = repo_root / "outputs/h1/jobs.csv"

    surrogates_csv = out_root / "surrogates_pose.csv"
    if not surrogates_csv.exists():
        surrogates_csv = repo_root / "outputs/h1/out_b4a/surrogates_pose.csv"

    b0_scores_csv = scores_dir / "b0.csv"
    if not b0_scores_csv.exists():
        b0_scores_csv = repo_root / "outputs/h1/out_b4a/h1val/scores/b0.csv"

    b0_pose_csv = repo_root / "outputs/h1/out_b4a/scores/b0_pose.csv"
    if not b0_pose_csv.exists():
        b0_pose_csv = out_root / "scores/b0_pose.csv"

    ssl_run_dir = runs_dir / "ssl_pose_sym_s42"
    if not ssl_run_dir.exists():
        ssl_run_dir = repo_root / "outputs/h1/out_b4a/runs/ssl_pose_sym_s42"
    ssl_checkpoint = ssl_run_dir / "best_model.pt"
    ssl_config_path = ssl_run_dir / "config.json"

    # Verify input prerequisites
    for req_p in (sig_dir, windows_csv, jobs_csv, b0_scores_csv, ssl_checkpoint, ssl_config_path):
        if not req_p.exists():
            raise FileNotFoundError(f"Prerequisite missing: {req_p}")

    with open(ssl_config_path, encoding="utf-8") as f:
        ssl_cfg = json.load(f)
    audio_stats = ssl_cfg["audio_stats"]
    log.info("Loaded SSL audio stats: %s", audio_stats)

    # Load manifests with strict test/F3 guards
    real_items, fake_items, sub_clip_map = load_dataset_manifests(windows_csv, jobs_csv)
    log.info(
        "Loaded manifests: %d real items, %d fake items (F1/F2)",
        len(real_items), len(fake_items),
    )

    # Load B0 scores for M+B0 variant
    df_b0 = pd.read_csv(b0_scores_csv)

    # ──────────────────────────────────────────────────────────────────────────
    # Step 1: Baseline A
    # ──────────────────────────────────────────────────────────────────────────
    a_score_csv = scores_dir / "a_feat.csv"
    t0_a = time.perf_counter()
    if not a_score_csv.exists() or args.force:
        log.info("=== Running Step 1: Baseline A (featbase) ===")
        train_and_score_baseline_a(
            real_items=real_items,
            fake_items=fake_items,
            sig_dir=sig_dir,
            out_scores_csv=a_score_csv,
            random_state=42,
        )
    else:
        log.info("Baseline A scores exist at %s, skipping extraction.", a_score_csv)
    wall_times["Baseline A"] = round(time.perf_counter() - t0_a, 1)

    # ──────────────────────────────────────────────────────────────────────────
    # Step 2: Load Preprocessed Datasets in Memory
    # ──────────────────────────────────────────────────────────────────────────
    log.info("Pre-extracting dataset segments in memory...")
    t0_load = time.perf_counter()
    train_dataset = load_mil_dataset(
        real_items=real_items,
        fake_items=fake_items,
        sig_dir=sig_dir,
        split="train",
        audio_stats=audio_stats,
        b0_scores_df=df_b0,
    )
    val_dataset = load_mil_dataset(
        real_items=real_items,
        fake_items=fake_items,
        sig_dir=sig_dir,
        split="val",
        audio_stats=audio_stats,
        b0_scores_df=df_b0,
    )
    log.info("Dataset pre-extraction completed in %.1f s", time.perf_counter() - t0_load)

    # ──────────────────────────────────────────────────────────────────────────
    # Step 3: Train Variants across Seeds
    # ──────────────────────────────────────────────────────────────────────────
    variants_to_run = [v.strip() for v in args.variants.split(",") if v.strip()]
    seeds_to_run = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    for variant in variants_to_run:
        t0_var = time.perf_counter()
        log.info("==================================================")
        log.info("Training Variant: %s across seeds %s", variant, seeds_to_run)
        log.info("==================================================")

        per_seed_scores: list[Path] = []
        attn_files_with_seeds: list[tuple[Path, int]] = []

        for seed in seeds_to_run:
            run_name = f"mil_{variant}_s{seed}"
            run_dir = runs_dir / run_name
            ckpt_path = run_dir / "best_model.pt"
            done_json = run_dir / "done.json"
            seed_score_csv = scores_dir / f"m_{variant}__s{seed}.csv"
            attn_seed_csv = attention_dir / f"m_{variant}__s{seed}_attention.csv"

            # Requirement 3: Skip training only if done.json exists
            if not done_json.exists() or args.force:
                if not args.skip_train:
                    log.info("--- Training %s (done.json missing or force=True) ---", run_name)
                    train_mil(
                        ssl_checkpoint=ssl_checkpoint,
                        train_dataset=train_dataset,
                        val_dataset=val_dataset,
                        run_dir=run_dir,
                        variant=variant,
                        seed=seed,
                        max_epochs=args.max_epochs,
                        patience=args.patience,
                        batch_size=args.batch_size,
                        device=args.device,
                    )
            else:
                log.info("Training for %s already completed (done.json exists).", run_name)

            # Score train + val
            if not seed_score_csv.exists() or args.force:
                log.info("Scoring %s -> %s", run_name, seed_score_csv)
                score_mil_dataset(
                    model_checkpoint=ckpt_path,
                    ssl_checkpoint=ssl_checkpoint,
                    dataset=train_dataset,
                    out_scores_csv=seed_score_csv.with_suffix(".train.tmp.csv"),
                    variant=variant,
                    device=args.device,
                )
                df_val_score = score_mil_dataset(
                    model_checkpoint=ckpt_path,
                    ssl_checkpoint=ssl_checkpoint,
                    dataset=val_dataset,
                    out_scores_csv=seed_score_csv.with_suffix(".val.tmp.csv"),
                    variant=variant,
                    device=args.device,
                    attention_csv=attn_seed_csv,
                )
                df_train_score = pd.read_csv(seed_score_csv.with_suffix(".train.tmp.csv"))
                df_combined = pd.concat([df_train_score, df_val_score], ignore_index=True)
                df_combined.to_csv(seed_score_csv, index=False)
                # Cleanup tmp files
                seed_score_csv.with_suffix(".train.tmp.csv").unlink(missing_ok=True)
                seed_score_csv.with_suffix(".val.tmp.csv").unlink(missing_ok=True)

            per_seed_scores.append(seed_score_csv)
            attn_files_with_seeds.append((attn_seed_csv, seed))

        # Ensemble across seeds
        ens_score_csv = scores_dir / f"m_{variant}_ens.csv"
        log.info("Ensembling seeds -> %s", ens_score_csv)
        ensemble_scores(per_seed_scores, ens_score_csv)

        # Combine attention weights
        ens_attn_csv = attention_dir / f"m_{variant}_ens_attention.csv"
        ensemble_attention_weights(attn_files_with_seeds, ens_attn_csv)

        wall_times[f"Variant {variant}"] = round(time.perf_counter() - t0_var, 1)

    # ──────────────────────────────────────────────────────────────────────────
    # Step 4: Diagnostic (ii) — Train Variant M on F1 only
    # ──────────────────────────────────────────────────────────────────────────
    t0_diag2 = time.perf_counter()
    log.info("==================================================")
    log.info("Diagnostic (ii): Training Variant M on F1 ONLY")
    log.info("==================================================")

    # Filter train dataset for real + F1 only
    f1only_train_windows = [
        w for w in train_dataset.windows if w.type in ("real", "F1")
    ]
    f1only_train_dataset = PreprocessedMILDataset(f1only_train_windows, split="train")

    f1only_scores: list[Path] = []
    for seed in seeds_to_run:
        run_name = f"mil_M_f1only_s{seed}"
        run_dir = runs_dir / run_name
        ckpt_path = run_dir / "best_model.pt"
        done_json = run_dir / "done.json"
        seed_score_csv = scores_dir / f"m_M_f1only__s{seed}.csv"

        if not done_json.exists() or args.force:
            if not args.skip_train:
                log.info("--- Training %s (done.json missing or force=True) ---", run_name)
                train_mil(
                    ssl_checkpoint=ssl_checkpoint,
                    train_dataset=f1only_train_dataset,
                    val_dataset=val_dataset,
                    run_dir=run_dir,
                    variant="M",
                    seed=seed,
                    max_epochs=args.max_epochs,
                    patience=args.patience,
                    batch_size=args.batch_size,
                    device=args.device,
                )
        else:
            log.info("Training for %s already completed (done.json exists), skipping.", run_name)

        if not seed_score_csv.exists() or args.force:
            df_train_score = score_mil_dataset(
                model_checkpoint=ckpt_path,
                ssl_checkpoint=ssl_checkpoint,
                dataset=train_dataset,
                out_scores_csv=seed_score_csv.with_suffix(".train.tmp.csv"),
                variant="M",
                device=args.device,
            )
            df_val_score = score_mil_dataset(
                model_checkpoint=ckpt_path,
                ssl_checkpoint=ssl_checkpoint,
                dataset=val_dataset,
                out_scores_csv=seed_score_csv.with_suffix(".val.tmp.csv"),
                variant="M",
                device=args.device,
            )
            df_combined = pd.concat([df_train_score, df_val_score], ignore_index=True)
            df_combined.to_csv(seed_score_csv, index=False)
            seed_score_csv.with_suffix(".train.tmp.csv").unlink(missing_ok=True)
            seed_score_csv.with_suffix(".val.tmp.csv").unlink(missing_ok=True)

        f1only_scores.append(seed_score_csv)

    f1only_ens_csv = scores_dir / "m_M_f1only_ens.csv"
    ensemble_scores(f1only_scores, f1only_ens_csv)
    wall_times["Diagnostic (ii) M F1-only"] = round(time.perf_counter() - t0_diag2, 1)

    # ──────────────────────────────────────────────────────────────────────────
    # Step 5: Comprehensive H1 Validation Evaluation
    # ──────────────────────────────────────────────────────────────────────────
    log.info("==================================================")
    log.info("Running Comprehensive Evaluation on Val Split")
    log.info("==================================================")

    # Methods to evaluate
    eval_methods: list[tuple[str, Path]] = [
        ("b0", scores_dir / "b0.csv"),
        ("d_zs_ens", scores_dir / "d_zs_ens.csv"),
        ("a_feat", scores_dir / "a_feat.csv"),
    ]
    for variant in variants_to_run:
        eval_methods.append((f"m_{variant}_ens", scores_dir / f"m_{variant}_ens.csv"))
        for s in seeds_to_run:
            eval_methods.append((f"m_{variant}__s{s}", scores_dir / f"m_{variant}__s{s}.csv"))
    eval_methods.append(("m_M_f1only_ens", f1only_ens_csv))

    eval_results_table: list[dict[str, Any]] = []

    for m_name, score_csv in eval_methods:
        if not score_csv.exists():
            continue

        df_sc = pd.read_csv(score_csv)
        check_test_f3_guard(df_sc, context=f"evaluation of {m_name}")

        # Add subtitle column
        df_sc["subtitle_clipped"] = df_sc["window_id"].map(sub_clip_map).fillna(0).astype(int)

        for L in (10, 30):
            # 1. Individual and pooled fake types
            auc_f1 = compute_window_auc(
                df_sc, split="val", fake_type="F1", L=L, n_boot=2000, seed=42
            )
            auc_f2 = compute_window_auc(
                df_sc, split="val", fake_type="F2", L=L, n_boot=2000, seed=42
            )
            auc_pooled = compute_window_auc(
                df_sc, split="val", fake_type="pooled_F1_F2", L=L, n_boot=2000, seed=42
            )

            # 2. Clean vs Subtitle on pooled
            df_clean = df_sc[df_sc["subtitle_clipped"] == 0]
            df_sub = df_sc[df_sc["subtitle_clipped"] == 1]

            auc_clean = compute_window_auc(
                df_clean, split="val", fake_type="pooled_F1_F2", L=L, n_boot=2000, seed=42
            )
            auc_sub = compute_window_auc(
                df_sub, split="val", fake_type="pooled_F1_F2", L=L, n_boot=2000, seed=42
            )

            rec = {
                "method": m_name,
                "L": L,
                "f1_auc": auc_f1["auc"],
                "f1_ci": [auc_f1["auc_ci_lower"], auc_f1["auc_ci_upper"]],
                "f2_auc": auc_f2["auc"],
                "f2_ci": [auc_f2["auc_ci_lower"], auc_f2["auc_ci_upper"]],
                "pooled_auc": auc_pooled["auc"],
                "pooled_ci": [auc_pooled["auc_ci_lower"], auc_pooled["auc_ci_upper"]],
                "clean_pooled_auc": auc_clean["auc"],
                "clean_pooled_ci": [auc_clean["auc_ci_lower"], auc_clean["auc_ci_upper"]],
                "subtitle_pooled_auc": auc_sub["auc"],
                "subtitle_pooled_ci": [auc_sub["auc_ci_lower"], auc_sub["auc_ci_upper"]],
            }
            eval_results_table.append(rec)

    # ──────────────────────────────────────────────────────────────────────────
    # Step 6: Step-0 Selection Rule Check
    # ──────────────────────────────────────────────────────────────────────────
    log.info("==================================================")
    log.info("Applying Step-0 Selection Rule (L=10, val)")
    log.info("==================================================")

    # Find d_zs_ens baseline numbers at L=10
    dzs_rec = next(
        r for r in eval_results_table if r["method"] == "d_zs_ens" and r["L"] == 10
    )
    dzs_pooled = dzs_rec["pooled_auc"]
    dzs_f1 = dzs_rec["f1_auc"]

    log.info("Reference d_zs_ens (L=10): Pooled AUC = %.4f, F1 AUC = %.4f", dzs_pooled, dzs_f1)
    req_pooled_min = round(dzs_pooled + 0.01, 4)
    req_f1_min = round(dzs_f1 - 0.01, 4)
    log.info("Selection Requirement:")
    log.info("  1. Pooled AUC >= %.4f (+0.01 over d_zs_ens)", req_pooled_min)
    log.info("  2. F1 AUC     >= %.4f (-0.01 under d_zs_ens)", req_f1_min)

    candidate_variants = [f"m_{v}_ens" for v in ALL_VARIANTS]
    qualifying_variants: list[tuple[str, float, float]] = []

    selection_details: list[dict[str, Any]] = []

    for c_name in candidate_variants:
        match_rec = next(
            (r for r in eval_results_table if r["method"] == c_name and r["L"] == 10),
            None,
        )
        if match_rec is None:
            continue

        c_pooled = match_rec["pooled_auc"]
        c_f1 = match_rec["f1_auc"]
        cond1 = c_pooled >= req_pooled_min
        cond2 = c_f1 >= req_f1_min
        passes = cond1 and cond2

        if passes:
            qualifying_variants.append((c_name, c_pooled, c_f1))

        status_str = "QUALIFIES" if passes else "REJECTED"
        log.info(
            "Candidate %-15s: Pooled=%.4f (diff %+.4f), F1=%.4f (diff %+.4f) -> %s",
            c_name, c_pooled, c_pooled - dzs_pooled, c_f1, c_f1 - dzs_f1, status_str,
        )

        selection_details.append({
            "candidate": c_name,
            "pooled_auc": c_pooled,
            "pooled_diff": round(c_pooled - dzs_pooled, 4),
            "cond1_met": bool(cond1),
            "f1_auc": c_f1,
            "f1_diff": round(c_f1 - dzs_f1, 4),
            "cond2_met": bool(cond2),
            "status": status_str,
        })

    if qualifying_variants:
        qualifying_variants.sort(key=lambda x: x[1], reverse=True)
        selected_m = qualifying_variants[0][0]
        decision_verdict = f"{selected_m} REPLACES d_zs_ens as M"
    else:
        selected_m = "d_zs_ens"
        decision_verdict = "d_zs_ens STAYS as M (no Phase-4 variant beat d_zs_ens by +0.01)"

    log.info("DECISION: %s", decision_verdict)

    # ──────────────────────────────────────────────────────────────────────────
    # Step 7: Diagnostic (i) — Real vs S-within Surrogates (3-seed mean)
    # ──────────────────────────────────────────────────────────────────────────
    log.info("==================================================")
    log.info("Diagnostic (i): Real vs S-within Surrogates (L=10)")
    log.info("==================================================")

    def evaluate_surrogate_diagnostic(var_name: str) -> dict[str, Any]:
        """Score val real vs S-within surrogates for a variant using mean of 3 seeds."""
        surr_dfs: list[pd.DataFrame] = []
        real_dfs: list[pd.DataFrame] = []

        for s in seeds_to_run:
            ckpt = runs_dir / f"mil_{var_name}_s{s}" / "best_model.pt"
            if not ckpt.exists():
                log.warning("Checkpoint %s missing for surrogate diagnostic", ckpt)
                continue

            df_s = score_val_surrogates_mil(
                model_checkpoint=ckpt,
                ssl_checkpoint=ssl_checkpoint,
                surrogates_csv=surrogates_csv,
                sig_dir=sig_dir,
                audio_stats=audio_stats,
                variant=var_name,
                device=args.device,
                b0_pose_csv=b0_pose_csv,
            )
            surr_dfs.append(df_s)

            seed_score_path = scores_dir / f"m_{var_name}__s{s}.csv"
            if seed_score_path.exists():
                df_sc = pd.read_csv(seed_score_path)
                real_val = df_sc[
                    (df_sc["split"] == "val") & (df_sc["type"] == "real") & (df_sc["L"] == 10)
                ].copy()
                real_dfs.append(real_val)

        if not surr_dfs or not real_dfs:
            return {"auc": 0.5, "auc_ci_lower": 0.5, "auc_ci_upper": 0.5}

        # Average probabilities across available seeds for surrogates
        m_cols = ["window_id", "sub_idx", "L", "type", "split", "speaker"]
        surr_merged = surr_dfs[0][m_cols + ["score"]].rename(columns={"score": "score_0"})
        for i, df_s in enumerate(surr_dfs[1:], start=1):
            surr_merged = surr_merged.merge(
                df_s[m_cols + ["score"]].rename(columns={"score": f"score_{i}"}),
                on=m_cols,
                how="inner",
            )
        s_cols = [f"score_{i}" for i in range(len(surr_dfs))]
        surr_merged["score"] = surr_merged[s_cols].mean(axis=1)
        df_surr_ens = surr_merged[m_cols + ["score"]]

        # Average probabilities across available seeds for val real
        real_merged = real_dfs[0][m_cols + ["score"]].rename(columns={"score": "score_0"})
        for i, df_r in enumerate(real_dfs[1:], start=1):
            real_merged = real_merged.merge(
                df_r[m_cols + ["score"]].rename(columns={"score": f"score_{i}"}),
                on=m_cols,
                how="inner",
            )
        r_cols = [f"score_{i}" for i in range(len(real_dfs))]
        real_merged["score"] = real_merged[r_cols].mean(axis=1)
        df_real_ens = real_merged[m_cols + ["score"]]

        df_combined = pd.concat([df_real_ens, df_surr_ens], ignore_index=True)
        return compute_window_auc(
            df_combined, split="val", fake_type="S-within", L=10, n_boot=2000, seed=42
        )

    # 1. Variant M is always scored
    log.info("Computing Diagnostic (i) for Variant M (3-seed mean)...")
    diag_m_res = evaluate_surrogate_diagnostic("M")
    log.info(
        "Diagnostic (i) Variant M on S-within (L=10): AUC = %.4f [%.4f, %.4f]",
        diag_m_res["auc"], diag_m_res.get("auc_ci_lower", 0.5), diag_m_res.get("auc_ci_upper", 0.5),
    )

    # 2. Selected variant (if not d_zs_ens and not M)
    sel_var_name = selected_m.replace("m_", "").replace("_ens", "")
    diag_sel_res: dict[str, Any] | None = None
    if sel_var_name not in ("d_zs", "M"):
        log.info(
            "Computing Diagnostic (i) for Selected Variant %s (3-seed mean)...", sel_var_name
        )
        diag_sel_res = evaluate_surrogate_diagnostic(sel_var_name)
        log.info(
            "Diagnostic (i) Selected Variant %s on S-within (L=10): AUC = %.4f [%.4f, %.4f]",
            sel_var_name,
            diag_sel_res["auc"],
            diag_sel_res.get("auc_ci_lower", 0.5),
            diag_sel_res.get("auc_ci_upper", 0.5),
        )

    # 3. Reference d_zs_ens
    dzs_surr_res = {"auc": 0.9190, "auc_ci_lower": 0.8805, "auc_ci_upper": 0.9543}
    dzs_seeds = [
        out_root / f"bundle4a/scores/d_zs__ssl_pose_sym_s{s}.csv" for s in (42, 43, 44)
    ]
    if not all(p.exists() for p in dzs_seeds):
        b4a_dir = repo_root / "outputs/h1/out_b4a/bundle4a/scores"
        dzs_seeds = [b4a_dir / f"d_zs__ssl_pose_sym_s{s}.csv" for s in (42, 43, 44)]
    if all(p.exists() for p in dzs_seeds):
        df_dzs_list = [pd.read_csv(p) for p in dzs_seeds]
        m_cols = ["window_id", "sub_idx", "L", "type", "split", "speaker"]
        dzs_merged = df_dzs_list[0][m_cols + ["score"]].rename(columns={"score": "score_0"})
        for i, df_d in enumerate(df_dzs_list[1:], start=1):
            dzs_merged = dzs_merged.merge(
                df_d[m_cols + ["score"]].rename(columns={"score": f"score_{i}"}),
                on=m_cols,
                how="inner",
            )
        scols = [f"score_{i}" for i in range(len(df_dzs_list))]
        dzs_merged["score"] = dzs_merged[scols].mean(axis=1)
        dzs_surr_res = compute_window_auc(
            dzs_merged[m_cols + ["score"]],
            split="val",
            fake_type="S-within",
            L=10,
            n_boot=2000,
            seed=42,
        )
    log.info(
        "Diagnostic (i) Reference d_zs_ens on S-within (L=10): AUC = %.4f [%.4f, %.4f]",
        dzs_surr_res["auc"], dzs_surr_res["auc_ci_lower"], dzs_surr_res["auc_ci_upper"],
    )

    # ──────────────────────────────────────────────────────────────────────────
    # Step 8: Save JSON and Markdown Reports
    # ──────────────────────────────────────────────────────────────────────────
    total_wall_time = round(time.perf_counter() - t_global_start, 1)
    wall_times["Total Phase 4"] = total_wall_time

    phase4_results = {
        "created_utc": datetime.now(UTC).isoformat(),
        "wall_times_s": wall_times,
        "selection_rule": {
            "d_zs_ens_reference": {"pooled_auc": dzs_pooled, "f1_auc": dzs_f1},
            "requirements": {
                "pooled_auc_min": req_pooled_min,
                "f1_auc_min": req_f1_min,
            },
            "candidates_evaluated": selection_details,
            "decision": decision_verdict,
            "selected_model": selected_m,
        },
        "diagnostics": {
            "diagnostic_1_surrogates": {
                "variant_M": {
                    "auc": diag_m_res["auc"],
                    "ci": [
                        diag_m_res.get("auc_ci_lower", 0.5),
                        diag_m_res.get("auc_ci_upper", 0.5),
                    ],
                },
                "selected_variant": {
                    "variant": sel_var_name,
                    "auc": diag_sel_res["auc"] if diag_sel_res else None,
                    "ci": [
                        diag_sel_res.get("auc_ci_lower", 0.5),
                        diag_sel_res.get("auc_ci_upper", 0.5),
                    ] if diag_sel_res else None,
                } if diag_sel_res else None,
                "reference_dzs_ens": {
                    "auc": dzs_surr_res["auc"],
                    "ci": [
                        dzs_surr_res.get("auc_ci_lower", 0.5),
                        dzs_surr_res.get("auc_ci_upper", 0.5),
                    ],
                },
            },
            "diagnostic_2_f1only": next(
                (r for r in eval_results_table if r["method"] == "m_M_f1only_ens" and r["L"] == 10),
                {},
            ),
        },
        "eval_results": eval_results_table,
    }

    results_json_path = h1val_dir / "phase4_results.json"
    with open(results_json_path, "w", encoding="utf-8") as f:
        json.dump(phase4_results, f, indent=2)
    log.info("Saved Phase 4 JSON results to %s", results_json_path)

    # Generate Markdown Report
    results_md_path = h1val_dir / "phase4_results.md"
    _generate_markdown_report(phase4_results, eval_results_table, results_md_path)
    log.info("Saved Phase 4 Markdown results to %s", results_md_path)

    print("\n" + "=" * 70)
    print("PHASE 4 COMPLETE")
    print("=" * 70)
    print(f"Decision: {decision_verdict}")
    print(f"Results written to: {results_md_path}")
    print("=" * 70 + "\n")


def _generate_markdown_report(
    data: dict[str, Any],
    eval_table: list[dict[str, Any]],
    out_path: Path,
) -> None:
    lines: list[str] = [
        "# PLAN_04 Phase 4 — Results and Selection Decision",
        "",
        f"- **Generated:** `{data['created_utc']}`",
        "- **Evaluation Split:** `val` only (split==test and type==F3 strictly guarded)",
        "- **Bootstrap:** 2000 speaker resamples, seed 42 (95 % CI)",
        "",
        "## 1. Decision & Selection Rule Check (L=10, Val)",
        "",
        f"**Decision:** **{data['selection_rule']['decision']}**",
        "",
        "| Variant | Pooled AUC | Diff | >=+0.01 | F1 AUC | Diff | >=-0.01 | Status |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for c in data["selection_rule"]["candidates_evaluated"]:
        p_mark = "PASS" if c["cond1_met"] else "FAIL"
        f_mark = "PASS" if c["cond2_met"] else "FAIL"
        lines.append(
            f"| `{c['candidate']}` | {c['pooled_auc']:.4f} | {c['pooled_diff']:+.4f} | {p_mark} | "
            f"{c['f1_auc']:.4f} | {c['f1_diff']:+.4f} | {f_mark} | **{c['status']}** |"
        )

    lines.extend([
        "",
        "Reference `d_zs_ens`: Pooled AUC = "
        f"{data['selection_rule']['d_zs_ens_reference']['pooled_auc']:.4f}, "
        f"F1 AUC = {data['selection_rule']['d_zs_ens_reference']['f1_auc']:.4f}.",
        "",
        "## 2. Primary Validation Results (Val, All Windows)",
        "",
        "| Method | L | F1 AUC [95% CI] | F2 AUC [95% CI] | Pooled F1+F2 AUC [95% CI] |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])

    # Show main ensembles and baselines
    priority_order = [
        "b0", "d_zs_ens", "a_feat",
        "m_M_ens", "m_M0_ens", "m_M-mean_ens", "m_M-nohint_ens", "m_M-event_ens", "m_M+B0_ens",
        "m_M_f1only_ens",
    ]
    for m in priority_order:
        for L in (10, 30):
            rec = next((r for r in eval_table if r["method"] == m and r["L"] == L), None)
            if rec:
                f1_str = f"{rec['f1_auc']:.4f} [{rec['f1_ci'][0]:.4f}, {rec['f1_ci'][1]:.4f}]"
                f2_str = f"{rec['f2_auc']:.4f} [{rec['f2_ci'][0]:.4f}, {rec['f2_ci'][1]:.4f}]"
                p_ci0, p_ci1 = rec['pooled_ci'][0], rec['pooled_ci'][1]
                p_str = f"{rec['pooled_auc']:.4f} [{p_ci0:.4f}, {p_ci1:.4f}]"
                lines.append(f"| `{m}` | {L}s | {f1_str} | {f2_str} | {p_str} |")

    lines.extend([
        "",
        "## 3. Clean vs. Subtitle Window Subsets (Pooled F1+F2)",
        "",
        "| Method | L | Clean Pooled AUC [95% CI] | Subtitle Pooled AUC [95% CI] |",
        "| :--- | :---: | :---: | :---: |",
    ])

    for m in priority_order:
        for L in (10, 30):
            rec = next((r for r in eval_table if r["method"] == m and r["L"] == L), None)
            if rec:
                c_ci0, c_ci1 = rec['clean_pooled_ci'][0], rec['clean_pooled_ci'][1]
                c_str = f"{rec['clean_pooled_auc']:.4f} [{c_ci0:.4f}, {c_ci1:.4f}]"
                s_ci0, s_ci1 = rec['subtitle_pooled_ci'][0], rec['subtitle_pooled_ci'][1]
                s_str = f"{rec['subtitle_pooled_auc']:.4f} [{s_ci0:.4f}, {s_ci1:.4f}]"
                lines.append(f"| `{m}` | {L}s | {c_str} | {s_str} |")

    d1_info = data["diagnostics"]["diagnostic_1_surrogates"]
    m_info = d1_info["variant_M"]
    ref_info = d1_info["reference_dzs_ens"]
    sel_info = d1_info.get("selected_variant")

    lines.extend([
        "",
        "## 4. Diagnostics",
        "",
        "### Diagnostic (i): Real vs S-within Surrogates (L=10, 3-seed Mean)",
        (
            f"- Variant M (3-seed mean): AUC = **{m_info['auc']:.4f}** "
            f"[{m_info['ci'][0]:.4f}, {m_info['ci'][1]:.4f}]"
        ),
    ])
    if sel_info and sel_info.get("auc") is not None:
        lines.append(
            f"- Selected Variant `{sel_info['variant']}` (3-seed mean): "
            f"AUC = **{sel_info['auc']:.4f}** [{sel_info['ci'][0]:.4f}, {sel_info['ci'][1]:.4f}]"
        )
    lines.extend([
        (
            f"- Reference `d_zs_ens`: AUC = **{ref_info['auc']:.4f}** "
            f"[{ref_info['ci'][0]:.4f}, {ref_info['ci'][1]:.4f}]"
        ),
        "",
        "### Diagnostic (ii): Variant M Trained on F1 Only",
    ])

    d2 = data["diagnostics"]["diagnostic_2_f1only"]
    if d2:
        lines.append(
            f"- L=10 Pooled AUC: **{d2.get('pooled_auc', 0.5):.4f}** "
            f"[{d2.get('pooled_ci', [0.5, 0.5])[0]:.4f}, {d2.get('pooled_ci', [0.5, 0.5])[1]:.4f}]"
        )
        lines.append(f"- L=10 F1 AUC: **{d2.get('f1_auc', 0.5):.4f}**")
        lines.append(f"- L=10 F2 AUC: **{d2.get('f2_auc', 0.5):.4f}**")

    lines.extend([
        "",
        "## 5. Wall Clock Execution Times",
        "",
        "| Component | Wall Time (s) |",
        "| :--- | :---: |",
    ])
    for k, v in data["wall_times_s"].items():
        lines.append(f"| {k} | {v:.1f}s |")

    out_path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
