"""Offline unit tests for H1 evaluation harness and B0 scoring (PLAN_04 §4).

Tests:
- AUC and bootstrap on synthetic scores with a known answer;
- the test-split guard;
- surrogate pairing is deterministic, same-speaker and never a = b;
- the B0 scorer equals the H0 code on a synthetic example.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from respsync.coupling import compute_event_response
from respsync.h1eval import (
    SCORE_COLUMNS,
    check_test_split_guard,
    compute_paired_delta_auc,
    compute_window_auc,
    score_window_b0,
    validate_scores_df,
)


def test_auc_and_bootstrap_synthetic_known_answer():
    """Test AUC calculation and bootstrap CI on synthetic data with known separation."""
    rng = np.random.default_rng(42)
    n_spk = 20
    rows = []

    # Real: score centered at -0.4 (std 0.1)
    # Fake: score centered at +0.4 (std 0.1)
    for spk_i in range(n_spk):
        spk_name = f"Speaker_{spk_i:02d}"
        for w_i in range(5):
            # Real
            score_real = float(rng.normal(-0.4, 0.1))
            rows.append({
                "window_id": f"real_{spk_name}_{w_i}",
                "sub_idx": 0,
                "L": 30,
                "type": "real",
                "split": "val",
                "speaker": spk_name,
                "score": score_real,
            })
            # Fake
            score_fake = float(rng.normal(+0.4, 0.1))
            rows.append({
                "window_id": f"fake_{spk_name}_{w_i}",
                "sub_idx": 0,
                "L": 30,
                "type": "S-within",
                "split": "val",
                "speaker": spk_name,
                "score": score_fake,
            })

    scores_df = pd.DataFrame(rows, columns=SCORE_COLUMNS)
    validate_scores_df(scores_df)

    res = compute_window_auc(
        scores_df, split="val", fake_type="S-within", L=30, n_boot=500, seed=42
    )

    # Clean separation -> AUC should be ~1.0
    assert res["auc"] >= 0.99
    assert res["auc_ci_lower"] >= 0.95
    assert res["auc_ci_upper"] <= 1.0
    assert res["n_real"] == 100
    assert res["n_fake"] == 100
    assert res["n_speakers"] == n_spk


def test_test_split_guard_refuses_without_final():
    """Harness strictly refuses to compute on split == 'test' unless final=True."""
    # Test string check
    with pytest.raises(PermissionError, match="prohibited without --final"):
        check_test_split_guard("test", final=False)

    # Allowed when final=True
    check_test_split_guard("test", final=True)

    # Test DataFrame check
    df = pd.DataFrame([{
        "window_id": "win_01",
        "sub_idx": 0,
        "L": 10,
        "type": "real",
        "split": "test",
        "speaker": "SpeakerA",
        "score": 0.1,
    }])

    with pytest.raises(PermissionError, match="prohibited without --final"):
        check_test_split_guard(df, final=False)

    # compute_window_auc also refuses
    with pytest.raises(PermissionError, match="prohibited without --final"):
        compute_window_auc(df, split="test", fake_type="F1", L=10, final=False)

    with pytest.raises(PermissionError, match="prohibited without --final"):
        compute_paired_delta_auc(df, df, split="test", fake_type="F1", L=10, final=False)


def test_surrogate_pairing_deterministic_and_never_self(tmp_path: Path):
    """Surrogate pairing is deterministic, same-speaker, and never a = b using tmp_path only."""
    from respsync.sig10 import save_sig10
    from scripts.h1_model import cmd_make_surrogates

    # Paths in tmp_path
    win_csv = tmp_path / "windows.csv"
    sig_dir = tmp_path / "sig10"
    out_csv = tmp_path / "surrogates.csv"
    sig_dir.mkdir(parents=True, exist_ok=True)

    # Check real files before test
    repo_root = Path(__file__).resolve().parent.parent
    real_surr = repo_root / "outputs/h1/surrogates.csv"
    real_surr_mtime = real_surr.stat().st_mtime if real_surr.exists() else None
    real_sig_dir = repo_root / "outputs/h1/sig10"
    real_sig_count = len(list(real_sig_dir.glob("*.npz"))) if real_sig_dir.exists() else 0

    # Create synthetic windows with 3 speakers, 4 windows each
    rows = []
    dummy_channels = {
        "audio_energy": np.zeros(300, dtype=np.float32),
        "audio_flatness": np.zeros(300, dtype=np.float32),
        "speech_mask": np.zeros(300, dtype=np.float32),
        "pause_mask": np.zeros(300, dtype=np.float32),
        "pause_onset": np.zeros(300, dtype=np.float32),
        "pause_duration": np.zeros(300, dtype=np.float32),
        "shoulder_resp_l": np.zeros(300, dtype=np.float32),
        "shoulder_resp_r": np.zeros(300, dtype=np.float32),
        "shoulder_broad_l": np.zeros(300, dtype=np.float32),
        "shoulder_broad_r": np.zeros(300, dtype=np.float32),
        "motion_energy": np.zeros(300, dtype=np.float32),
        "corr_lr": np.zeros(300, dtype=np.float32),
        "side_valid_l": np.ones(300, dtype=np.float32),
        "side_valid_r": np.ones(300, dtype=np.float32),
        "head_motion": np.zeros(300, dtype=np.float32),
        "r_shoulder": np.zeros(300, dtype=np.float32),
    }

    for spk_i in range(3):
        spk = f"Speaker_{spk_i}"
        for w_i in range(4):
            wid = f"win_{spk}_{w_i}"
            rows.append({
                "window_id": wid,
                "speaker": spk,
                "group": "RD",
                "split": "val",
                "clip_id": f"clip_{spk}",
                "sub_id": f"sub_{spk}",
                "start_s": float(w_i * 30),
                "end_s": float((w_i + 1) * 30),
                "len_s": 30.0,
                "shoulder_box_L": "100:100:100:100",
                "shoulder_box_R": "100:100:400:100",
                "subtitle_clipped": 0,
            })
            # Save synthetic dummy sig10 file in tmp_path
            save_sig10(sig_dir / f"{wid}.npz", dummy_channels, {"window_id": wid, "status": "ok"})

    pd.DataFrame(rows).to_csv(win_csv, index=False)

    args = argparse.Namespace(
        windows=str(win_csv),
        sig_dir=str(sig_dir),
        out_csv=str(out_csv),
        force=True,
    )

    # Run cmd_make_surrogates twice with tmp_path args
    df_surr1 = cmd_make_surrogates(args)
    df_surr2 = cmd_make_surrogates(args)

    # Check determinism
    pd.testing.assert_frame_equal(df_surr1, df_surr2)

    # Check S-within rules: same speaker, never a = b
    within = df_surr1[df_surr1["type"] == "S-within"]
    assert len(within) > 0
    for _, r in within.iterrows():
        assert r["window_a"] != r["window_b"], f"Self-pairing found: {r}"
        assert r["speaker"] in r["window_a"]
        assert r["speaker"] in r["window_b"]

    # Check S-cross rules: different speaker
    cross = df_surr1[df_surr1["type"] == "S-cross"]
    assert len(cross) > 0
    for _, r in cross.iterrows():
        assert r["window_a"] != r["window_b"]
        spk_a = "_".join(r["window_a"].split("_")[1:3])
        spk_b = "_".join(r["window_b"].split("_")[1:3])
        assert spk_a != spk_b, f"Cross-speaker pairing should be different: {r}"

    # Assert surrogate file was written to tmp_path
    assert out_csv.exists()
    assert len(list(sig_dir.glob("S-within__*.npz"))) > 0

    # Assert real outputs are completely untouched
    if real_surr.exists():
        assert real_surr.stat().st_mtime == real_surr_mtime, "Real surrogates.csv was modified!"
    if real_sig_dir.exists():
        new_real_count = len(list(real_sig_dir.glob("*.npz")))
        assert new_real_count == real_sig_count, "Real sig10 directory had files added or removed!"


def test_b0_scorer_equals_h0_code_on_synthetic_example():
    """The B0 scorer equals the H0 event response code on a synthetic signal."""
    rate_hz = 10
    dur_s = 30.0
    n_samples = int(dur_s * rate_hz)

    # Synthetic shoulder motion with upward ramp at event
    r_shoulder = np.zeros(n_samples, dtype=np.float32)

    # Known event at 15.0 s (step 150)
    pause_onset = np.zeros(n_samples, dtype=np.float32)
    event_step = 150
    pause_onset[event_step] = 1.0

    # Inhalation upward response: dip pre-event (-1.0 to 0.0), rise post-event (+0.5 to +2.0)
    r_shoulder[event_step - 10 : event_step] = -0.5  # Pre-window
    r_shoulder[event_step + 5 : event_step + 20] = +0.8  # Post-window

    # Compute expected S directly using coupling.py function
    expected_s = compute_event_response(r_shoulder, onset_idx=event_step, rate_hz=rate_hz)
    assert expected_s is not None
    assert expected_s == pytest.approx(0.8 - (-0.5))  # 1.3

    # Call score_window_b0
    scores = score_window_b0(r_shoulder, pause_onset, rate_hz=rate_hz, dur_s=dur_s)

    # Find L=30 score
    sc_30 = next(s for s in scores if s["L"] == 30)
    assert sc_30["score"] == pytest.approx(-expected_s)

    # Find 10 s third containing the event (third 1: 10s-20s, step 100-200)
    sc_third_1 = next(s for s in scores if s["L"] == 10 and s["sub_idx"] == 1)
    assert sc_third_1["score"] == pytest.approx(-expected_s)

    # Thirds 0 and 2 have no events -> neutral score 0.0
    sc_third_0 = next(s for s in scores if s["L"] == 10 and s["sub_idx"] == 0)
    sc_third_2 = next(s for s in scores if s["L"] == 10 and s["sub_idx"] == 2)
    assert sc_third_0["score"] == 0.0
    assert sc_third_2["score"] == 0.0


def test_eval_subtitle_membership_and_synthetic_auc():
    """Subtitle membership: real uses subtitle_clipped; surrogate inherits from window_b.

    Tests that surrogates inherit subtitle status from window_b (shoulder view source)
    and validates exact known AUC on synthetic subsets.
    """
    # 1. Synthetic windows manifest
    win_records = [
        {"window_id": wid, "speaker": spk, "split": "val", "subtitle_clipped": sc}
        for wid, spk, sc in [
            ("win_real_clean_1", "spk_1", 0),
            ("win_real_clean_2", "spk_2", 0),
            ("win_real_sub_1", "spk_3", 1),
            ("win_real_sub_2", "spk_4", 1),
            ("win_donor_clean", "spk_1", 0),
            ("win_donor_sub", "spk_3", 1),
        ]
    ]
    win_df = pd.DataFrame(win_records)

    # 2. Synthetic surrogates:
    # surr_from_clean_donor has window_a with subtitle (1), but window_b is clean (0) -> clean
    # surr_from_sub_donor has window_a clean (0), but window_b has subtitle (1) -> subtitle
    surr_records = [
        {
            "surrogate_id": "surr_from_clean_donor",
            "window_a": "win_real_sub_1",
            "window_b": "win_donor_clean",
            "speaker": "spk_1",
            "split": "val",
            "type": "S-within",
        },
        {
            "surrogate_id": "surr_from_sub_donor_1",
            "window_a": "win_real_clean_1",
            "window_b": "win_donor_sub",
            "speaker": "spk_3",
            "split": "val",
            "type": "S-within",
        },
        {
            "surrogate_id": "surr_from_sub_donor_2",
            "window_a": "win_real_clean_2",
            "window_b": "win_donor_sub",
            "speaker": "spk_4",
            "split": "val",
            "type": "S-within",
        },
    ]
    surr_df = pd.DataFrame(surr_records)

    win_sub_map = dict(
        zip(win_df["window_id"].astype(str), win_df["subtitle_clipped"], strict=False)
    )
    surr_sub_map = {
        str(r["surrogate_id"]): win_sub_map.get(str(r["window_b"]), 0)
        for _, r in surr_df.iterrows()
    }

    def get_sub_group(wid: str) -> str:
        val = surr_sub_map.get(wid, win_sub_map.get(wid, 0))
        return "subtitle" if val == 1 else "clean"

    # Verify membership rule
    assert get_sub_group("win_real_clean_1") == "clean"
    assert get_sub_group("win_real_sub_1") == "subtitle"
    # Surrogate whose window_b has subtitle_clipped=0 must be clean
    assert get_sub_group("surr_from_clean_donor") == "clean"
    # Surrogate whose window_b has subtitle_clipped=1 must be subtitle
    assert get_sub_group("surr_from_sub_donor_1") == "subtitle"
    assert get_sub_group("surr_from_sub_donor_2") == "subtitle"

    # 3. Construct synthetic scores with known AUC on the subtitle subset
    # Subtitle subset:
    # Reals:
    #   win_real_sub_1 (score = 0.1)
    #   win_real_sub_2 (score = 0.4)
    # Fakes:
    #   surr_from_sub_donor_1 (score = 0.2)
    #   surr_from_sub_donor_2 (score = 0.6)
    # Pairs (real < fake):
    #   0.1 < 0.2 (yes: 1.0)
    #   0.1 < 0.6 (yes: 1.0)
    #   0.4 < 0.2 (no:  0.0)
    #   0.4 < 0.6 (yes: 1.0)
    # Known exact AUC = (1 + 1 + 0 + 1) / 4 = 0.75
    scores_records = [
        {
            "window_id": "win_real_sub_1",
            "sub_idx": 0,
            "L": 10,
            "type": "real",
            "split": "val",
            "speaker": "spk_3",
            "score": 0.1,
        },
        {
            "window_id": "win_real_sub_2",
            "sub_idx": 0,
            "L": 10,
            "type": "real",
            "split": "val",
            "speaker": "spk_4",
            "score": 0.4,
        },
        {
            "window_id": "surr_from_sub_donor_1",
            "sub_idx": 0,
            "L": 10,
            "type": "S-within",
            "split": "val",
            "speaker": "spk_3",
            "score": 0.2,
        },
        {
            "window_id": "surr_from_sub_donor_2",
            "sub_idx": 0,
            "L": 10,
            "type": "S-within",
            "split": "val",
            "speaker": "spk_4",
            "score": 0.6,
        },
        # Clean subset:
        {
            "window_id": "win_real_clean_1",
            "sub_idx": 0,
            "L": 10,
            "type": "real",
            "split": "val",
            "speaker": "spk_1",
            "score": 0.1,
        },
        {
            "window_id": "surr_from_clean_donor",
            "sub_idx": 0,
            "L": 10,
            "type": "S-within",
            "split": "val",
            "speaker": "spk_1",
            "score": 0.9,
        },
    ]
    df_scores = pd.DataFrame(scores_records)
    df_scores["sub_group"] = df_scores["window_id"].map(get_sub_group)

    df_sub = df_scores[df_scores["sub_group"] == "subtitle"]
    res_sub = compute_window_auc(df_sub, split="val", fake_type="S-within", L=10, n_boot=0)
    assert res_sub["auc"] == 0.75

    df_clean = df_scores[df_scores["sub_group"] == "clean"]
    res_clean = compute_window_auc(df_clean, split="val", fake_type="S-within", L=10, n_boot=0)
    assert res_clean["auc"] == 1.0

