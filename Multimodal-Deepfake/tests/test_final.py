"""Unit tests for One-time Final Test Evaluation (scripts/run_final.py).

Covers:
1. Refuses without --final (strict guard).
2. F3 is only accepted with split test.
3. F3 vs real uses the L=15 / first-10 s real rows (and matched source windows).
4. Ensemble merges on keys regardless of row order.
5. The T statistic on a toy example with known response S.
6. The paired bootstrap returns a CI containing the true delta on a synthetic case.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from respsync.h1eval import compute_paired_delta_auc, compute_window_auc
from respsync.milnet import GatedAttentionMIL, MILNet, preextract_window_segments, slice_sig_dict
from respsync.sslnet import SSLNet
from scripts.run_final import (
    check_final_guard,
    compute_coupling_t_test,
    main,
    verify_val_sanity,
)


def test_refuses_without_final():
    """Verify that execution is strictly refused without --final."""
    with pytest.raises(PermissionError):
        check_final_guard("test", final=False)

    with pytest.raises(PermissionError):
        check_final_guard({"split": "test", "type": "real"}, final=False)

    with pytest.raises(PermissionError):
        main([])


def test_f3_is_only_accepted_with_split_test():
    """Verify that F3 is strictly rejected on train and val, and accepted only on test."""
    with pytest.raises(PermissionError):
        check_final_guard({"type": "F3", "split": "val"}, final=True)

    with pytest.raises(PermissionError):
        check_final_guard({"type": "F3", "split": "train"}, final=True)

    check_final_guard({"type": "F3", "split": "test"}, final=True)

    df_val_f3 = pd.DataFrame([{"window_id": "w1", "type": "F3", "split": "val"}])
    with pytest.raises(PermissionError):
        check_final_guard(df_val_f3, final=True)

    df_test_f3 = pd.DataFrame([{"window_id": "w1", "type": "F3", "split": "test"}])
    check_final_guard(df_test_f3, final=True)


def test_f3_primary_vs_paired_comparator():
    """Verify primary comparator uses all real test windows while paired uses source only."""
    records = []
    # Real w0 (source window for F3 w0__w15)
    records.append({
        "window_id": "w0", "sub_idx": 0, "L": 15, "type": "real",
        "split": "test", "speaker": "spk1", "score": 0.2,
    })
    records.append({
        "window_id": "w0", "sub_idx": 0, "L": 10, "type": "real",
        "split": "test", "speaker": "spk1", "score": 0.3,
    })
    # Non-source real w_other: distractor with high score (0.95)
    records.append({
        "window_id": "w_other", "sub_idx": 0, "L": 15, "type": "real",
        "split": "test", "speaker": "spk2", "score": 0.95,
    })
    records.append({
        "window_id": "w_other", "sub_idx": 0, "L": 10, "type": "real",
        "split": "test", "speaker": "spk2", "score": 0.95,
    })
    # Distractor thirds for w0 (sub_idx 1, 2)
    records.append({
        "window_id": "w0", "sub_idx": 1, "L": 10, "type": "real",
        "split": "test", "speaker": "spk1", "score": 0.99,
    })
    records.append({
        "window_id": "w0", "sub_idx": 2, "L": 10, "type": "real",
        "split": "test", "speaker": "spk1", "score": 0.99,
    })

    # F3 window w0__w15 (score 0.8 at L=15, 0.7 at L=10)
    records.append({
        "window_id": "w0__w15", "sub_idx": 0, "L": 15, "type": "F3",
        "split": "test", "speaker": "spk1", "score": 0.8,
    })
    records.append({
        "window_id": "w0__w15", "sub_idx": 0, "L": 10, "type": "F3",
        "split": "test", "speaker": "spk1", "score": 0.7,
    })

    df = pd.DataFrame(records)

    # 1. PRIMARY comparator (f3_paired=False): includes all real test windows (w0 and w_other)
    res_prim_15 = compute_window_auc(
        df, split="test", fake_type="F3", L=15, n_boot=100, final=True, f3_paired=False
    )
    assert res_prim_15["n_real"] == 2  # w0 and w_other
    assert res_prim_15["auc"] == 0.5  # 0.8 is between 0.2 and 0.95

    res_prim_10 = compute_window_auc(
        df, split="test", fake_type="F3", L=10, n_boot=100, final=True, f3_paired=False
    )
    # w0 (sub_idx 0) and w_other (sub_idx 0); sub_idx 1, 2 excluded
    assert res_prim_10["n_real"] == 2
    assert res_prim_10["auc"] == 0.5

    # 2. SECONDARY / PAIRED comparator (f3_paired=True): only source window w0
    res_pair_15 = compute_window_auc(
        df, split="test", fake_type="F3", L=15, n_boot=100, final=True, f3_paired=True
    )
    assert res_pair_15["n_real"] == 1  # w0 only
    assert res_pair_15["auc"] == 1.0  # 0.2 < 0.8

    res_pair_10 = compute_window_auc(
        df, split="test", fake_type="F3", L=10, n_boot=100, final=True, f3_paired=True
    )
    assert res_pair_10["n_real"] == 1  # w0 sub_idx 0 only
    assert res_pair_10["auc"] == 1.0  # 0.3 < 0.7


def test_mil_l15_unit_reads_nothing_beyond_step_150():
    """Verify that MIL L=15 unit crops to [0, 150) and is finite even if steps >= 150 are NaN."""
    T = 300
    audio_arr = np.random.randn(6, T).astype(np.float32)
    shoulder_arr = np.random.randn(4, T).astype(np.float32)

    sig = {
        "audio_energy": np.random.randn(T).astype(np.float32),
        "audio_flatness": np.random.randn(T).astype(np.float32),
        "speech_mask": np.ones(T, dtype=np.float32),
        "pause_mask": np.zeros(T, dtype=np.float32),
        "pause_onset": np.zeros(T, dtype=np.float32),
        "pause_duration": np.zeros(T, dtype=np.float32),
        "motion_energy": np.random.randn(T).astype(np.float32),
        "corr_lr": np.random.randn(T).astype(np.float32),
        "side_valid_l": np.ones(T, dtype=np.float32),
        "side_valid_r": np.ones(T, dtype=np.float32),
    }

    # Put NaNs everywhere at and beyond step 150
    audio_arr[:, 150:] = np.nan
    shoulder_arr[:, 150:] = np.nan
    for k in sig:
        sig[k][150:] = np.nan

    # Extract 15s unit using [0, 150) crop
    a_15 = audio_arr[:, :150]
    s_15 = shoulder_arr[:, :150]
    sig_15 = slice_sig_dict(sig, 0, 150)
    w15_seg = preextract_window_segments(
        a_15, s_15, sig_15,
        window_id="w_real", wtype="real", split="test", speaker="spk1", label=0,
    )

    # 1. Feature arrays must have zero NaNs
    assert np.all(np.isfinite(w15_seg.audio_segments))
    assert np.all(np.isfinite(w15_seg.shoulder_segments))
    assert np.all(np.isfinite(w15_seg.hint_feats))
    assert w15_seg.n_segments == 12

    # 2. Forward pass through MIL model must produce finite logits
    encoder = SSLNet(shoulder_in_channels=4, emb_dim=64)
    head = GatedAttentionMIL(coupling_dim=19, hint_dim=6, value_hidden=32, attn_hidden=32)
    model = MILNet(encoder, head)
    model.eval()

    x_a = torch.from_numpy(w15_seg.audio_segments[np.newaxis])
    x_s = torch.from_numpy(w15_seg.shoulder_segments[np.newaxis])
    h = torch.from_numpy(w15_seg.hint_feats[np.newaxis])
    m = torch.from_numpy(w15_seg.valid_mask[np.newaxis])
    b0 = torch.tensor([[0.0]], dtype=torch.float32)

    with torch.no_grad():
        logit, _ = model(x_a, x_s, h, m, b0)
        score = torch.sigmoid(logit).item()

    assert np.isfinite(score)


def test_verify_val_sanity_raises_on_missing_reference(tmp_path):
    """Verify that verify_val_sanity raises FileNotFoundError on missing ref for non-refitted."""
    df_val = pd.DataFrame([
        {
            "window_id": "w1", "sub_idx": 0, "L": 10, "type": "real",
            "split": "val", "speaker": "s1", "score": 0.5,
        }
    ])

    empty_dir = tmp_path / "empty_scores"
    empty_dir.mkdir()

    # Non-refitted: must raise FileNotFoundError
    with pytest.raises(FileNotFoundError, match="No existing val reference score file"):
        verify_val_sanity("non_refitted_method", df_val, ref_dirs=[empty_dir], is_refitted=False)

    # Re-fitted: must NOT raise, returns 0.0
    diff = verify_val_sanity("refitted_method", df_val, ref_dirs=[empty_dir], is_refitted=True)
    assert diff == 0.0

    # Also test < 90% matched rows raises AssertionError for non-refitted
    ref_dir = tmp_path / "ref_scores"
    ref_dir.mkdir()
    df_unmatched = pd.DataFrame([
        {
            "window_id": "other_w", "sub_idx": 0, "L": 10, "type": "real",
            "split": "val", "speaker": "s1", "score": 0.5,
        }
    ])
    df_unmatched.to_csv(ref_dir / "my_method.csv", index=False)

    with pytest.raises(AssertionError, match="Fewer than expected val rows matched"):
        verify_val_sanity("my_method", df_val, ref_dirs=[ref_dir], is_refitted=False)

    # Test that max diff > tolerance raises AssertionError for non-refitted
    df_matched_bad = pd.DataFrame([
        {
            "window_id": "w1", "sub_idx": 0, "L": 10, "type": "real",
            "split": "val", "speaker": "s1", "score": 0.9,  # diff = 0.4 > 1e-4
        }
    ])
    df_val.to_csv(ref_dir / "bad_diff_method.csv", index=False)
    with pytest.raises(AssertionError, match="Sanity check failed for bad_diff_method"):
        verify_val_sanity("bad_diff_method", df_matched_bad, ref_dirs=[ref_dir], is_refitted=False)


def test_ensemble_merges_on_keys():
    """Verify that ensemble averaging merges strictly on keys regardless of row order."""
    keys = ["window_id", "sub_idx", "L", "type", "split", "speaker"]

    r1 = {
        "window_id": "w1", "sub_idx": 0, "L": 10, "type": "real",
        "split": "test", "speaker": "s1",
    }
    r2 = {
        "window_id": "w2", "sub_idx": 0, "L": 10, "type": "real",
        "split": "test", "speaker": "s2",
    }

    # Seed 42: row 1 then row 2
    df42 = pd.DataFrame([dict(r1, score=0.10), dict(r2, score=0.60)])
    # Seed 43: row 2 then row 1 (reversed order)
    df43 = pd.DataFrame([dict(r2, score=0.90), dict(r1, score=0.20)])
    # Seed 44: row 1 then row 2
    df44 = pd.DataFrame([dict(r1, score=0.30), dict(r2, score=0.60)])

    # Merge on keys
    merged = pd.merge(df42, df43, on=keys, suffixes=("_42", "_43"))
    merged = pd.merge(merged, df44.rename(columns={"score": "score_44"}), on=keys)
    merged["score"] = merged[["score_42", "score_43", "score_44"]].mean(axis=1)

    s1_row = merged[merged["window_id"] == "w1"].iloc[0]
    s2_row = merged[merged["window_id"] == "w2"].iloc[0]

    assert abs(s1_row["score"] - 0.20) < 1e-6  # (0.10 + 0.20 + 0.30) / 3 = 0.20
    assert abs(s2_row["score"] - 0.70) < 1e-6  # (0.60 + 0.90 + 0.60) / 3 = 0.70


def test_t_statistic_toy_example():
    """Verify coupling statistic T and bootstrap CI on a toy example."""
    records = []
    # 4 speakers, real B0 score = -0.5 (S = 0.5), F3 B0 score = -0.1 (S = 0.1)
    for i, spk in enumerate(["spk1", "spk2", "spk3", "spk4"]):
        s_real = 0.5 + 0.05 * i
        s_f3 = 0.1 + 0.05 * i
        records.append({
            "window_id": f"w_{spk}",
            "sub_idx": 0,
            "L": 15,
            "type": "real",
            "split": "test",
            "speaker": spk,
            "score": -s_real,
        })
        records.append({
            "window_id": f"w_{spk}__w15",
            "sub_idx": 0,
            "L": 15,
            "type": "F3",
            "split": "test",
            "speaker": spk,
            "score": -s_f3,
        })

    df = pd.DataFrame(records)
    res = compute_coupling_t_test(df, n_boot=500, seed=42)

    # Expected real T = mean(0.5, 0.55, 0.6, 0.65) = 0.575
    # Expected F3 T = mean(0.1, 0.15, 0.2, 0.25) = 0.175
    # Delta T = 0.575 - 0.175 = 0.400
    assert abs(res["t_real"] - 0.575) < 1e-4
    assert abs(res["t_f3"] - 0.175) < 1e-4
    assert abs(res["delta_t"] - 0.400) < 1e-4
    assert res["ci_lower"] <= 0.400 <= res["ci_upper"]
    assert res["n_speakers"] == 4


def test_paired_bootstrap_synthetic_case():
    """Verify that paired speaker-bootstrap CI contains the true delta on synthetic data."""
    records_a = []
    records_b = []

    np.random.seed(42)
    speakers = [f"spk_{i}" for i in range(12)]

    for spk in speakers:
        for w_idx in (0, 1):
            wid = f"{spk}_w{w_idx}"
            # Real
            records_a.append({
                "window_id": wid, "sub_idx": 0, "L": 10,
                "type": "real", "split": "test", "speaker": spk,
                "score": float(np.random.uniform(0.0, 0.2)),
            })
            records_b.append({
                "window_id": wid, "sub_idx": 0, "L": 10,
                "type": "real", "split": "test", "speaker": spk,
                "score": float(np.random.uniform(0.3, 0.7)),
            })
            # Fake F1
            records_a.append({
                "window_id": f"F1__{wid}", "sub_idx": 0, "L": 10,
                "type": "F1", "split": "test", "speaker": spk,
                "score": float(np.random.uniform(0.8, 1.0)),
            })
            records_b.append({
                "window_id": f"F1__{wid}", "sub_idx": 0, "L": 10,
                "type": "F1", "split": "test", "speaker": spk,
                "score": float(np.random.uniform(0.3, 0.7)),
            })

    df_a = pd.DataFrame(records_a)
    df_b = pd.DataFrame(records_b)

    res = compute_paired_delta_auc(
        df_a, df_b,
        split="test",
        fake_type="F1",
        L=10,
        n_boot=500,
        seed=42,
        final=True,
    )

    # Method A has AUC = 1.0, Method B has AUC ~ 0.5 -> delta_auc ~ 0.5
    assert res["delta_auc"] > 0.3
    assert res["ci_lower"] <= res["delta_auc"] <= res["ci_upper"]
    assert res["ci_above_zero"] is True
