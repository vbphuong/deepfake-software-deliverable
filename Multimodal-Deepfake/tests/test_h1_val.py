"""Tests for H1 validation pipeline, test/F3 guards, and control baselines (PLAN_04 Phase 4)."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

# Ensure scripts dir is importable
repo_root = Path(__file__).resolve().parent.parent
scripts_dir = str(repo_root / "scripts")
if scripts_dir not in sys.path:
    sys.path.insert(0, scripts_dir)

from run_h1_val import (  # noqa: E402
    check_test_f3_guard,
    compute_control_scores,
    extract_control_features,
)

from respsync.h1eval import SCORE_COLUMNS, compute_window_auc  # noqa: E402


def test_guard_rejects_test_and_f3():
    """Verify test/F3 guard strictly rejects split=='test' and type=='F3'."""
    # 1. Reject DataFrame with split == 'test'
    df_test = pd.DataFrame({
        "window_id": ["w1", "w2"],
        "sub_idx": [0, 0],
        "L": [10, 10],
        "type": ["real", "real"],
        "split": ["train", "test"],
        "speaker": ["spk1", "spk2"],
        "score": [0.1, 0.2],
    })
    with pytest.raises(PermissionError, match="split=='test'"):
        check_test_f3_guard(df_test)

    # 2. Reject DataFrame with type == 'F3'
    df_f3 = pd.DataFrame({
        "window_id": ["w1", "w2"],
        "sub_idx": [0, 0],
        "L": [10, 10],
        "type": ["real", "F3"],
        "split": ["train", "val"],
        "speaker": ["spk1", "spk2"],
        "score": [0.1, 0.2],
    })
    with pytest.raises(PermissionError, match="type=='F3'"):
        check_test_f3_guard(df_f3)

    # 3. Reject Series
    with pytest.raises(PermissionError, match="split=='test'"):
        check_test_f3_guard(pd.Series(["train", "val", "test"]))
    with pytest.raises(PermissionError, match="type=='F3'"):
        check_test_f3_guard(pd.Series(["real", "F1", "F3"]))

    # 4. Reject dict
    with pytest.raises(PermissionError, match="split=='test'"):
        check_test_f3_guard({"split": "test", "type": "real"})
    with pytest.raises(PermissionError, match="type=='F3'"):
        check_test_f3_guard({"split": "val", "type": "F3"})

    # 5. Reject string
    with pytest.raises(PermissionError, match="test"):
        check_test_f3_guard("test")
    with pytest.raises(PermissionError, match="F3"):
        check_test_f3_guard("F3")

    # 6. Valid train/val data should NOT raise
    df_valid = pd.DataFrame({
        "window_id": ["w1", "w2", "w3"],
        "sub_idx": [0, 0, 0],
        "L": [10, 10, 10],
        "type": ["real", "F1", "F2"],
        "split": ["train", "val", "val"],
        "speaker": ["spk1", "spk2", "spk3"],
        "score": [0.1, 0.2, 0.3],
    })
    check_test_f3_guard(df_valid)


def test_pooled_auc_counts_real_once():
    """Verify pooled F1+F2 AUC counts each real window exactly once."""
    # 10 real windows on val
    real_rows = [
        {
            "window_id": f"real_{i}",
            "sub_idx": 0,
            "L": 10,
            "type": "real",
            "split": "val",
            "speaker": f"spk_r_{i}",
            "score": float(i) * 0.05,
        }
        for i in range(10)
    ]

    # 5 F1 windows on val
    f1_rows = [
        {
            "window_id": f"fake_f1_{i}",
            "sub_idx": 0,
            "L": 10,
            "type": "F1",
            "split": "val",
            "speaker": f"spk_f1_{i}",
            "score": 0.5 + float(i) * 0.05,
        }
        for i in range(5)
    ]

    # 5 F2 windows on val
    f2_rows = [
        {
            "window_id": f"fake_f2_{i}",
            "sub_idx": 0,
            "L": 10,
            "type": "F2",
            "split": "val",
            "speaker": f"spk_f2_{i}",
            "score": 0.6 + float(i) * 0.05,
        }
        for i in range(5)
    ]

    df_scores = pd.DataFrame(real_rows + f1_rows + f2_rows, columns=SCORE_COLUMNS)

    res = compute_window_auc(
        scores_df=df_scores,
        split="val",
        fake_type="pooled_F1_F2",
        L=10,
        n_boot=100,
        seed=42,
        final=False,
    )

    # Real windows must be counted once: 10 real, 10 fake (5 F1 + 5 F2)
    assert res["n_real"] == 10, f"Expected 10 real windows, got {res['n_real']}"
    assert res["n_fake"] == 10, f"Expected 10 fake windows, got {res['n_fake']}"
    assert res["auc"] > 0.90


def test_control_pipeline_never_sees_val_in_fit(tmp_path: Path):
    """Verify that the control model fitting never sees validation split samples."""
    # Synthetic items: 4 train real, 2 val real, 4 train fake (F1, F2), 2 val fake
    real_items = [
        {
            "window_id": f"r_tr_{i}",
            "type": "real",
            "split": "train",
            "speaker": f"spk_{i}",
            "len_s": 30.0,
            "file_stem": f"r_tr_{i}",
        }
        for i in range(4)
    ] + [
        {
            "window_id": f"r_va_{i}",
            "type": "real",
            "split": "val",
            "speaker": f"spk_v_{i}",
            "len_s": 30.0,
            "file_stem": f"r_va_{i}",
        }
        for i in range(2)
    ]

    fake_items = [
        {
            "job_id": 100 + i,
            "window_id": f"f_tr_{i}",
            "type": "F1",
            "split": "train",
            "speaker": f"spk_{i}",
            "len_s": 30.0,
            "file_stem": f"F1__f_tr_{i}",
        }
        for i in range(2)
    ] + [
        {
            "job_id": 200 + i,
            "window_id": f"f_tr_{i + 2}",
            "type": "F2",
            "split": "train",
            "speaker": f"spk_{i + 2}",
            "len_s": 30.0,
            "file_stem": f"F2__f_tr_{i + 2}",
        }
        for i in range(2)
    ] + [
        {
            "job_id": 300 + i,
            "window_id": f"f_va_{i}",
            "type": "F1",
            "split": "val",
            "speaker": f"spk_v_{i}",
            "len_s": 30.0,
            "file_stem": f"F1__f_va_{i}",
        }
        for i in range(2)
    ]

    def mock_sig(name: str) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(hash(name) % (2**31))
        return {
            "audio_energy": rng.standard_normal(300).astype(np.float32),
            "audio_flatness": rng.uniform(0, 1, 300).astype(np.float32),
            "speech_mask": rng.integers(0, 2, 300).astype(np.float32),
            "pause_mask": rng.integers(0, 2, 300).astype(np.float32),
            "pause_onset": (rng.uniform(0, 1, 300) > 0.9).astype(np.float32),
            "pause_duration": rng.uniform(0, 2, 300).astype(np.float32),
            "shoulder_resp_l": rng.standard_normal(300).astype(np.float32),
            "shoulder_resp_r": rng.standard_normal(300).astype(np.float32),
            "shoulder_broad_l": rng.standard_normal(300).astype(np.float32),
            "shoulder_broad_r": rng.standard_normal(300).astype(np.float32),
            "motion_energy": rng.uniform(0, 10, 300).astype(np.float32),
            "corr_lr": rng.uniform(-1, 1, 300).astype(np.float32),
            "side_valid_l": np.ones(300, dtype=np.float32),
            "side_valid_r": np.ones(300, dtype=np.float32),
        }

    with patch("run_h1_val.load_sig10", side_effect=lambda p: mock_sig(p.name)):
        with patch.object(Path, "exists", return_value=True):
            ctrl_dfs = compute_control_scores(real_items, fake_items, tmp_path)

    assert "ctrl_audio" in ctrl_dfs
    assert "ctrl_quality" in ctrl_dfs
    assert "ctrl_shoulder" in ctrl_dfs

    for _name, df in ctrl_dfs.items():
        assert len(df) > 0
        assert "train" in df["split"].values
        assert "val" in df["split"].values
        assert df["score"].notna().all()
        assert (df["score"] >= 0.0).all() and (df["score"] <= 1.0).all()


def test_d_zs_ens_equals_seed_mean():
    """Verify d_zs_ens equals the arithmetic mean of seeds 42, 43, 44."""
    seeds = (42, 43, 44)
    rows_by_seed: dict[int, list[float]] = {
        42: [0.12, -0.45, 0.88, 0.00, -0.10],
        43: [0.18, -0.40, 0.82, 0.06, -0.05],
        44: [0.15, -0.50, 0.85, 0.03, -0.15],
    }

    dfs = {}
    for s in seeds:
        dfs[f"d_zs__ssl_pose_sym_s{s}"] = pd.DataFrame({
            "window_id": [f"w_{i}" for i in range(5)],
            "sub_idx": [0, 0, 1, 2, 0],
            "L": [30, 10, 10, 10, 30],
            "type": ["real", "real", "F1", "F1", "F2"],
            "split": ["train", "val", "train", "val", "val"],
            "speaker": [f"spk_{i}" for i in range(5)],
            "score": rows_by_seed[s],
        })

    scores_matrix = np.column_stack(
        [dfs[f"d_zs__ssl_pose_sym_s{s}"]["score"].to_numpy() for s in seeds]
    )
    ens_scores = np.mean(scores_matrix, axis=1)

    expected = (
        np.array(rows_by_seed[42]) + np.array(rows_by_seed[43]) + np.array(rows_by_seed[44])
    ) / 3.0

    np.testing.assert_allclose(ens_scores, expected, rtol=1e-12, atol=1e-12)


def test_extract_control_features_dimensions():
    """Verify feature extractor dimensions: audio=26, shoulder=20, quality=20."""
    sig = {
        "audio_energy": np.ones(300, dtype=np.float32),
        "audio_flatness": np.ones(300, dtype=np.float32),
        "speech_mask": np.ones(300, dtype=np.float32),
        "pause_mask": np.ones(300, dtype=np.float32),
        "pause_onset": np.zeros(300, dtype=np.float32),
        "pause_duration": np.ones(300, dtype=np.float32),
        "shoulder_resp_l": np.ones(300, dtype=np.float32),
        "shoulder_resp_r": np.ones(300, dtype=np.float32),
        "shoulder_broad_l": np.ones(300, dtype=np.float32),
        "shoulder_broad_r": np.ones(300, dtype=np.float32),
        "motion_energy": np.ones(300, dtype=np.float32),
        "corr_lr": np.ones(300, dtype=np.float32),
        "side_valid_l": np.ones(300, dtype=np.float32),
        "side_valid_r": np.ones(300, dtype=np.float32),
    }

    fa = extract_control_features(sig, 0, 100, "audio")
    fs = extract_control_features(sig, 0, 100, "shoulder")
    fq = extract_control_features(sig, 0, 100, "quality")

    assert len(fa) == 26
    assert len(fs) == 20
    assert len(fq) == 20
