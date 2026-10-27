"""Unit tests for PLAN_06 input-representation ablations."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from respsync.sslnet import (
    AudioEncoder,
    SSLNet,
    apply_augmentations_audio,
    build_audio_channels,
    build_shoulder_channels,
    compute_train_shoulder_stats,
    get_audio_channel_names,
    get_shoulder_channel_names,
    load_ssl_model_from_checkpoint,
)


def test_audio_channel_names():
    all_ch = get_audio_channel_names("all")
    assert len(all_ch) == 6
    assert "pause_duration" in all_ch

    no_pause = get_audio_channel_names("no_pause")
    assert len(no_pause) == 3
    assert no_pause == ["audio_energy", "audio_flatness", "speech_mask"]

    pause_only = get_audio_channel_names("pause_only")
    assert len(pause_only) == 3
    assert pause_only == ["pause_mask", "pause_onset", "pause_duration"]

    with pytest.raises(ValueError):
        get_audio_channel_names("invalid_mode")


def test_shoulder_channel_names():
    assert len(get_shoulder_channel_names("all")) == 4
    assert len(get_shoulder_channel_names("resp")) == 2
    assert len(get_shoulder_channel_names("broad")) == 2
    assert len(get_shoulder_channel_names("high")) == 2
    assert len(get_shoulder_channel_names("all", include_quality_channels=True)) == 6


def test_audio_encoder_channels():
    # 6 channels
    enc6 = AudioEncoder(in_channels=6, emb_dim=64)
    x6 = torch.randn(4, 6, 40)
    out6 = enc6(x6)
    assert out6.shape == (4, 64)
    # L2 normalized
    norms6 = torch.norm(out6, p=2, dim=-1)
    assert torch.allclose(norms6, torch.ones_like(norms6), atol=1e-5)

    # 3 channels (no_pause or pause_only)
    enc3 = AudioEncoder(in_channels=3, emb_dim=64)
    x3 = torch.randn(4, 3, 40)
    out3 = enc3(x3)
    assert out3.shape == (4, 64)
    norms3 = torch.norm(out3, p=2, dim=-1)
    assert torch.allclose(norms3, torch.ones_like(norms3), atol=1e-5)


def test_sslnet_arbitrary_channels():
    # SSLNet with 3 audio channels (nopause) and 2 shoulder channels (resp)
    model = SSLNet(shoulder_in_channels=2, audio_in_channels=3, emb_dim=64)
    x_a = torch.randn(2, 3, 40)
    x_s = torch.randn(2, 2, 40)

    sim = model.compute_similarity(x_a, x_s)
    assert sim.shape == (2,)


def test_apply_augmentations_audio_hint_dropout():
    torch.manual_seed(42)
    B, T = 10, 40

    # 1. "all" (6 channels): channels 3:6 dropped
    x_all = torch.ones(B, 6, T)
    aug_all = apply_augmentations_audio(
        x_all.clone(),
        hint_dropout=1.0,
        noise_std=0.0,
        scale_range=(1.0, 1.0),
        audio_channels="all",
    )
    assert torch.all(aug_all[:, :3, :] == 1.0)
    assert torch.all(aug_all[:, 3:6, :] == 0.0)

    # 2. "pause_only" (3 channels): hint dropout is a no-op (as for no_pause)
    x_pause = torch.ones(B, 3, T)
    aug_pause = apply_augmentations_audio(
        x_pause.clone(),
        hint_dropout=1.0,
        noise_std=0.0,
        scale_range=(1.0, 1.0),
        audio_channels="pause_only",
    )
    assert torch.all(aug_pause == 1.0)

    # 3. "no_pause" (3 channels): hint dropout is a no-op
    x_no_pause = torch.ones(B, 3, T)
    aug_no_pause = apply_augmentations_audio(
        x_no_pause.clone(),
        hint_dropout=1.0,
        noise_std=0.0,
        scale_range=(1.0, 1.0),
        audio_channels="no_pause",
    )
    assert torch.all(aug_no_pause == 1.0)


def test_build_audio_channels():
    T = 100
    mock_sig = {
        "audio_energy": np.ones(T, dtype=np.float32) * 5.0,
        "audio_flatness": np.ones(T, dtype=np.float32) * 0.1,
        "speech_mask": np.ones(T, dtype=np.float32),
        "pause_mask": np.zeros(T, dtype=np.float32),
        "pause_onset": np.zeros(T, dtype=np.float32),
        "pause_duration": np.zeros(T, dtype=np.float32),
    }

    # all
    arr_all = build_audio_channels(mock_sig, audio_channels="all")
    assert arr_all.shape == (6, T)

    # no_pause
    arr_np = build_audio_channels(mock_sig, audio_channels="no_pause")
    assert arr_np.shape == (3, T)

    # pause_only
    arr_po = build_audio_channels(mock_sig, audio_channels="pause_only")
    assert arr_po.shape == (3, T)


def test_build_shoulder_channels():
    T = 100
    mock_sig = {
        "shoulder_resp_l": np.ones(T, dtype=np.float32),
        "shoulder_resp_r": np.ones(T, dtype=np.float32) * 2.0,
        "shoulder_broad_l": np.ones(T, dtype=np.float32) * 3.0,
        "shoulder_broad_r": np.ones(T, dtype=np.float32) * 4.0,
    }

    # all (4 channels)
    s_all = build_shoulder_channels(mock_sig, shoulder_band="all", shoulder_norm="window")
    assert s_all.shape == (4, T)

    # resp (2 channels)
    s_resp = build_shoulder_channels(mock_sig, shoulder_band="resp", shoulder_norm="window")
    assert s_resp.shape == (2, T)

    # high (broad - resp) (2 channels)
    s_high = build_shoulder_channels(mock_sig, shoulder_band="high", shoulder_norm="window")
    assert s_high.shape == (2, T)

    # dataset normalisation
    stats = {
        "shoulder_resp_l_mean": 1.0,
        "shoulder_resp_l_std": 0.5,
        "shoulder_resp_r_mean": 2.0,
        "shoulder_resp_r_std": 0.5,
    }
    s_ds = build_shoulder_channels(
        mock_sig, shoulder_band="resp", shoulder_norm="dataset", shoulder_stats=stats
    )
    assert s_ds.shape == (2, T)
    assert np.allclose(s_ds[0], 0.0)
    assert np.allclose(s_ds[1], 0.0)


def test_compute_train_shoulder_stats():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_p = Path(tmpdir)
        # Create 2 mock sig10 files
        for wid in ["win1", "win2"]:
            np.savez(
                tmp_p / f"{wid}.npz",
                shoulder_resp_l=np.array([1.0, 2.0, 3.0], dtype=np.float32),
                shoulder_resp_r=np.array([2.0, 3.0, 4.0], dtype=np.float32),
                shoulder_broad_l=np.array([4.0, 5.0, 6.0], dtype=np.float32),
                shoulder_broad_r=np.array([5.0, 6.0, 7.0], dtype=np.float32),
            )

        stats = compute_train_shoulder_stats(tmp_p, ["win1", "win2"], shoulder_band="all")
        assert "shoulder_resp_l_mean" in stats
        assert "shoulder_resp_l_std" in stats
        assert np.isclose(stats["shoulder_resp_l_mean"], 2.0)


def test_load_ssl_model_from_checkpoint_dynamic():
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = Path(tmpdir) / "test_model.pt"

        # Model with 3 audio and 2 shoulder channels
        model = SSLNet(shoulder_in_channels=2, audio_in_channels=3, emb_dim=32)
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "config": {
                    "emb_dim": 32,
                    "shoulder_in_channels": 2,
                    "audio_in_channels": 3,
                    "audio_channels": "no_pause",
                    "shoulder_band": "resp",
                },
            },
            ckpt_path,
        )

        loaded_model, loaded_cfg = load_ssl_model_from_checkpoint(ckpt_path)
        assert loaded_model.audio_encoder.net[0].conv.in_channels == 3
        assert loaded_model.shoulder_encoder.net[0].conv.in_channels == 2
        assert loaded_cfg["audio_channels"] == "no_pause"


def test_final_flag_guard_in_run_ablations():
    import subprocess
    import sys

    # Attempting to call scripts/run_ablations.py --final should fail with PermissionError
    res = subprocess.run(
        [sys.executable, "scripts/run_ablations.py", "--final"],
        capture_output=True,
        text=True,
    )
    assert res.returncode != 0
    assert "PermissionError" in res.stderr


def test_hint_dropout_pause_only_is_noop():
    """Verify that hint dropout with audio_channels == 'pause_only' is strictly a no-op."""
    B, T = 8, 40
    x = torch.ones(B, 3, T)
    # Even with hint_dropout = 1.0, no channels should be zeroed
    out = apply_augmentations_audio(
        x.clone(),
        hint_dropout=1.0,
        noise_std=0.0,
        scale_range=(1.0, 1.0),
        audio_channels="pause_only",
    )
    assert torch.all(out == 1.0)
    assert out.shape == (B, 3, T)


def test_interpret_variant_dynamic_a0():
    """Verify that interpret_variant uses dynamic computed A0 F1 instead of hardcoded 0.865."""
    from scripts.run_ablations import interpret_variant

    mock_metrics = {
        "delta_f1_10": -0.025,
        "delta_f1_10_ci": [-0.040, -0.010],
        "delta_f1_10_ci_excludes_zero": True,
        "f1_10": 0.840,
        "pooled_10": 0.810,
    }

    computed_a0 = 0.8712
    verdict = interpret_variant("A5", "pauseonly", mock_metrics, a0_f1_10=computed_a0)
    assert "0.865" not in verdict
    assert "vs A0 F1=0.8712" in verdict


def test_final_test_flag_refuses_without_final():
    """Verify that --final-test refuses without --final (raises PermissionError)."""
    import subprocess
    import sys

    # 1. Calling --final-test alone must fail
    res = subprocess.run(
        [sys.executable, "scripts/run_ablations.py", "--final-test"],
        capture_output=True,
        text=True,
    )
    assert res.returncode != 0
    assert "PermissionError" in res.stderr
    assert "--final-test requires --final" in res.stderr

    # 2. Calling --final alone without --final-test must also fail
    res2 = subprocess.run(
        [sys.executable, "scripts/run_ablations.py", "--final"],
        capture_output=True,
        text=True,
    )
    assert res2.returncode != 0
    assert "PermissionError" in res2.stderr


def test_final_test_missing_checkpoint_raises():
    """Verify that in --final-test mode, missing checkpoints raise FileNotFoundError."""
    import subprocess
    import sys

    # Point out-dir to an empty temporary directory with no checkpoints
    with tempfile.TemporaryDirectory() as tmpdir:
        res = subprocess.run(
            [
                sys.executable,
                "scripts/run_ablations.py",
                "--final-test",
                "--final",
                "--out-dir",
                tmpdir,
                "--smoke",
            ],
            capture_output=True,
            text=True,
        )
        assert res.returncode != 0
        assert "FileNotFoundError" in res.stderr
        assert "checkpoint" in res.stderr.lower()


def test_val_summary_merges_across_calls():
    """Verify that val summary.md and summary.json merge all variants across calls."""
    import json

    from scripts.run_ablations import merge_and_save_val_summary

    with tempfile.TemporaryDirectory() as tmpdir:
        out_p = Path(tmpdir)

        a0_m = {
            "top1_retrieval": 0.545,
            "surrogate_10": 0.919,
            "surrogate_30": 0.962,
            "f1_10": 0.9228,
            "f1_10_ci": [0.901, 0.941],
            "f2_10": 0.925,
            "pooled_10": 0.9294,
            "pooled_10_ci": [0.912, 0.945],
            "pooled_30": 0.960,
            "delta_f1_10": 0.0,
            "delta_f1_10_ci": [0.0, 0.0],
            "delta_f1_10_ci_excludes_zero": False,
        }

        # Call 1: evaluates A1 (nopause)
        a1_m = dict(a0_m)
        a1_m["f1_10"] = 0.9252
        a1_m["delta_f1_10"] = +0.0024
        a1_m["delta_f1_10_ci"] = [-0.005, +0.010]
        call1_metrics = {"A0": a0_m, "nopause": a1_m}

        merge_and_save_val_summary(
            out_dir=out_p,
            all_variant_metrics=call1_metrics,
            a0_metrics=a0_m,
            a0_check_passed=True,
            a0_max_diff=1e-5,
            wall_times={"A0": 10.0, "nopause": 15.0},
            device="cpu",
            seeds=[42, 43, 44],
            smoke=False,
        )

        # Check call 1 saved A0 and A1
        with open(out_p / "summary.json", encoding="utf-8") as f:
            j1 = json.load(f)
        assert "A0" in j1["variants"]
        assert "A1" in j1["variants"]
        assert "A2" not in j1["variants"]

        # Call 2: evaluates A2 (resp) in a subsequent call
        a2_m = dict(a0_m)
        a2_m["f1_10"] = 0.9150
        a2_m["delta_f1_10"] = -0.0078
        a2_m["delta_f1_10_ci"] = [-0.015, -0.001]
        call2_metrics = {"A0": a0_m, "resp": a2_m}

        merge_and_save_val_summary(
            out_dir=out_p,
            all_variant_metrics=call2_metrics,
            a0_metrics=a0_m,
            a0_check_passed=True,
            a0_max_diff=1e-5,
            wall_times={"A0": 10.0, "resp": 14.0},
            device="cpu",
            seeds=[42, 43, 44],
            smoke=False,
        )

        # Check call 2 MERGED so summary.json now has A0, A1, AND A2!
        with open(out_p / "summary.json", encoding="utf-8") as f:
            j2 = json.load(f)
        assert "A0" in j2["variants"]
        assert "A1" in j2["variants"]
        assert "A2" in j2["variants"]
        assert j2["variants"]["A1"]["name"] == "nopause"
        assert j2["variants"]["A2"]["name"] == "resp"

        # Check summary.md contains table rows for A0, A1, and A2
        with open(out_p / "summary.md", encoding="utf-8") as f:
            md_text = f.read()
        assert "| A0 | `reference (A0)` |" in md_text
        assert "| A1 | `nopause` |" in md_text
        assert "| A2 | `resp` |" in md_text


def test_test_summary_generation_structure():
    """Verify that generate_and_save_test_summary outputs proper table columns and rows."""
    from scripts.run_ablations import generate_and_save_test_summary

    with tempfile.TemporaryDirectory() as tmpdir:
        test_dir = Path(tmpdir)
        mock_a0_test = {
            "name": "reference (A0)",
            "val_delta_f1_10": 0.0,
            "val_delta_f1_10_ci": [0.0, 0.0],
            "val_delta_f1_10_str": "0.0000 (ref)",
            "test_f1_10": 0.9228,
            "test_f1_10_ci": [0.901, 0.941],
            "test_f2_10": 0.9250,
            "test_f2_10_ci": [0.902, 0.943],
            "test_pooled_10": 0.9294,
            "test_pooled_10_ci": [0.912, 0.945],
            "test_pooled_30": 0.9600,
            "test_pooled_30_ci": [0.940, 0.975],
            "test_f3_10": 0.7420,
            "test_f3_10_ci": [0.650, 0.820],
            "test_f3_15": 0.7815,
            "test_f3_15_ci": [0.690, 0.850],
            "test_delta_f1_10": 0.0,
            "test_delta_f1_10_ci": [0.0, 0.0],
        }
        mock_a1_test = dict(mock_a0_test)
        mock_a1_test["name"] = "nopause"
        mock_a1_test["val_delta_f1_10_str"] = "+0.0024 [-0.0050, +0.0100]"
        mock_a1_test["test_f1_10"] = 0.9240
        mock_a1_test["test_delta_f1_10"] = +0.0012
        mock_a1_test["test_delta_f1_10_ci"] = [-0.0080, +0.0095]

        metrics = {"A0": mock_a0_test, "A1": mock_a1_test}
        generate_and_save_test_summary(
            test_out_dir=test_dir,
            all_test_metrics=metrics,
            a0_max_diff=5e-6,
            device="cpu",
            seeds=[42, 43, 44],
            smoke=False,
        )

        assert (test_dir / "summary_test.json").exists()
        assert (test_dir / "summary_test.md").exists()

        with open(test_dir / "summary_test.md", encoding="utf-8") as f:
            md = f.read()

        # Check required columns
        assert "Val ΔF1 10 [95% CI]" in md
        assert "Test F1 10" in md
        assert "Test F2 10" in md
        assert "Test Pooled 10 [95% CI]" in md
        assert "Test Pooled 30" in md
        assert "Test F3 10" in md
        assert "Test F3 15" in md
        assert "Test ΔF1 10 [95% CI vs A0]" in md

        # Check rows
        assert "| A0 | `reference (A0)` | 0.0000 (ref) |" in md
        assert "| A1 | `nopause` | +0.0024 [-0.0050, +0.0100] |" in md


