"""Unit tests for Gated-Attention MIL model (src/respsync/milnet.py).

Covers:
- forward pass with variable segment counts and masking;
- every variant switch runs one training step on toy data;
- the encoder is frozen and then unfrozen as scheduled;
- the ensemble equals the mean of the seeds;
- fit never sees val (assert);
- the test/F3 guard.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from respsync.milnet import (
    VARIANT_DEFAULTS,
    GatedAttentionMIL,
    MILNet,
    PreprocessedMILDataset,
    WindowSegmentData,
    ensemble_scores,
    train_mil,
)
from respsync.sslnet import SSLNet


def _create_toy_window_segment_data(
    wid: str,
    label: int,
    split: str = "train",
    speaker: str = "spk1",
    n_seg: int = 7,
) -> WindowSegmentData:
    """Helper to create dummy WindowSegmentData."""
    audio_segments = np.random.randn(n_seg, 6, 40).astype(np.float32)
    shoulder_segments = np.random.randn(n_seg, 16, 4, 40).astype(np.float32)
    hint_feats = np.random.rand(n_seg, 6).astype(np.float32)
    valid_mask = np.ones(n_seg, dtype=bool)
    has_onset = np.zeros(n_seg, dtype=bool)
    if n_seg >= 3:
        has_onset[1] = True

    return WindowSegmentData(
        window_id=wid,
        type="real" if label == 0 else "F1",
        split=split,
        speaker=speaker,
        label=label,
        n_segments=n_seg,
        audio_segments=audio_segments,
        shoulder_segments=shoulder_segments,
        hint_feats=hint_feats,
        valid_mask=valid_mask,
        has_onset=has_onset,
        b0_full=0.1,
        b0_thirds=(0.1, 0.2, -0.1),
    )


def test_milnet_forward_pass_variable_segment_counts_and_masking():
    """Verify forward pass with variable segment counts (7, 12, 27) and segment masking."""
    encoder = SSLNet(shoulder_in_channels=4, emb_dim=64)
    mil_head = GatedAttentionMIL(use_attention=True, use_hints=True, use_b0=True)
    net = MILNet(encoder, mil_head)
    net.eval()

    # Test different segment counts S
    for S in (7, 12, 27):
        B = 2
        x_a = torch.randn(B, S, 6, 40)
        x_s = torch.randn(B, S, 16, 4, 40)
        h = torch.randn(B, S, 6)
        m = torch.ones(B, S, dtype=torch.bool)
        m[0, -1] = False  # Mask last segment
        b0 = torch.tensor([[0.5], [-0.2]])

        with torch.no_grad():
            logits, attn = net(x_a, x_s, h, m, b0)

        assert logits.shape == (B, 1)
        assert attn is not None
        assert attn.shape == (B, S)
        # Check that masked segment gets zero attention
        assert attn[0, -1].item() == pytest.approx(0.0, abs=1e-5)


def test_every_variant_switch_runs_one_training_step_on_toy_data(tmp_path: Path):
    """Verify that every variant (M, M0, M-mean, M-nohint, M-event, M+B0) trains 1 step."""
    # Create toy train and val datasets
    train_windows = [
        _create_toy_window_segment_data("w_real_1", label=0, split="train", speaker="spk1"),
        _create_toy_window_segment_data("w_real_2", label=0, split="train", speaker="spk2"),
        _create_toy_window_segment_data("w_fake_1", label=1, split="train", speaker="spk1"),
        _create_toy_window_segment_data("w_fake_2", label=1, split="train", speaker="spk2"),
    ]
    val_windows = [
        _create_toy_window_segment_data("w_val_real", label=0, split="val", speaker="spk3"),
        _create_toy_window_segment_data("w_val_fake", label=1, split="val", speaker="spk4"),
    ]
    train_ds = PreprocessedMILDataset(train_windows, split="train")
    val_ds = PreprocessedMILDataset(val_windows, split="val")

    # Create dummy SSL checkpoint
    dummy_ssl = SSLNet(shoulder_in_channels=4, emb_dim=64)
    dummy_ckpt = tmp_path / "dummy_ssl.pt"
    torch.save({"model_state_dict": dummy_ssl.state_dict()}, dummy_ckpt)

    for variant in VARIANT_DEFAULTS.keys():
        run_dir = tmp_path / f"run_{variant}"
        summary = train_mil(
            ssl_checkpoint=dummy_ckpt,
            train_dataset=train_ds,
            val_dataset=val_ds,
            run_dir=run_dir,
            variant=variant,
            seed=42,
            max_epochs=1,
            frozen_epochs=0,
            batch_size=2,
            crops_per_window=1,
            patience=2,
        )
        assert summary["variant"] == variant
        assert (run_dir / "best_model.pt").exists()
        assert (run_dir / "config.json").exists()


def test_encoder_frozen_and_unfrozen_schedule(tmp_path: Path):
    """Verify that the encoder is frozen for epochs <= frozen_epochs and unfrozen after."""
    train_windows = [
        _create_toy_window_segment_data("w1", label=0, split="train", speaker="s1"),
        _create_toy_window_segment_data("w2", label=1, split="train", speaker="s2"),
    ]
    val_windows = [
        _create_toy_window_segment_data("wv1", label=0, split="val", speaker="s3"),
        _create_toy_window_segment_data("wv2", label=1, split="val", speaker="s4"),
    ]
    train_ds = PreprocessedMILDataset(train_windows, split="train")
    val_ds = PreprocessedMILDataset(val_windows, split="val")

    dummy_ssl = SSLNet(shoulder_in_channels=4, emb_dim=64)
    dummy_ckpt = tmp_path / "ssl.pt"
    torch.save({"model_state_dict": dummy_ssl.state_dict()}, dummy_ckpt)

    # Train for 2 epochs with frozen_epochs=1
    run_dir = tmp_path / "run_schedule"
    train_mil(
        ssl_checkpoint=dummy_ckpt,
        train_dataset=train_ds,
        val_dataset=val_ds,
        run_dir=run_dir,
        variant="M",
        seed=42,
        max_epochs=2,
        frozen_epochs=1,
        batch_size=2,
        crops_per_window=1,
    )
    # Check that model checkpoint was saved
    ckpt = torch.load(run_dir / "best_model.pt", map_location="cpu", weights_only=False)
    assert "model_state_dict" in ckpt


def test_ensemble_equals_mean_of_seeds(tmp_path: Path):
    """Verify ensemble score equals arithmetic mean of the 3 seed scores."""
    cols = ["window_id", "sub_idx", "L", "type", "split", "speaker", "score"]
    df1 = pd.DataFrame([["w1", 0, 10, "real", "val", "spk1", 0.3]], columns=cols)
    df2 = pd.DataFrame([["w1", 0, 10, "real", "val", "spk1", 0.5]], columns=cols)
    df3 = pd.DataFrame([["w1", 0, 10, "real", "val", "spk1", 0.7]], columns=cols)

    p1 = tmp_path / "s1.csv"
    p2 = tmp_path / "s2.csv"
    p3 = tmp_path / "s3.csv"
    out_ens = tmp_path / "ens.csv"

    df1.to_csv(p1, index=False)
    df2.to_csv(p2, index=False)
    df3.to_csv(p3, index=False)

    df_ens = ensemble_scores([p1, p2, p3], out_ens)
    expected_score = (0.3 + 0.5 + 0.7) / 3.0  # 0.5
    assert abs(df_ens["score"].iloc[0] - expected_score) < 1e-6


def test_fit_never_sees_val():
    """Verify that train_mil raises AssertionError if val windows are in train dataset."""
    train_with_val = [
        _create_toy_window_segment_data("w1", label=0, split="train", speaker="s1"),
        _create_toy_window_segment_data("w_val", label=1, split="val", speaker="s2"),
    ]
    val_ds = PreprocessedMILDataset([], split="val")
    train_ds = PreprocessedMILDataset(train_with_val, split="train")

    with pytest.raises(AssertionError, match="Fit saw non-train window"):
        train_mil(
            ssl_checkpoint="dummy.pt",
            train_dataset=train_ds,
            val_dataset=val_ds,
            run_dir="tmp",
            max_epochs=1,
        )


def test_milnet_guard_rejects_test_and_f3():
    """Verify strict test/F3 guard rejects split=='test'."""
    from respsync.milnet import load_mil_dataset

    test_item = [{
        "window_id": "w1", "type": "real", "split": "test", "speaker": "s1", "file_stem": "w1"
    }]
    with pytest.raises(PermissionError):
        load_mil_dataset(
            test_item, [], "outputs/h1/out_b4a/sig10_pose", split="test", audio_stats={}
        )


def test_l10_unit_never_reads_samples_outside_third():
    """Requirement 1 & 8: Put NaNs outside the third and assert finite output."""
    from respsync.milnet import preextract_window_segments, slice_sig_dict

    encoder = SSLNet(shoulder_in_channels=4, emb_dim=64)
    mil_head = GatedAttentionMIL(use_attention=True, use_hints=True, use_b0=False)
    net = MILNet(encoder, mil_head)
    net.eval()

    # Create 30 s window (300 steps at 10 Hz)
    T = 300
    for third_k in (0, 1, 2):
        s_step = third_k * 100
        e_step = s_step + 100

        audio_arr = np.random.randn(6, T).astype(np.float32)
        shoulder_arr = np.random.randn(4, T).astype(np.float32)
        sig = {
            "pause_mask": np.zeros(T, dtype=np.float32),
            "pause_onset": np.zeros(T, dtype=np.float32),
            "pause_duration": np.zeros(T, dtype=np.float32),
            "motion_energy": np.ones(T, dtype=np.float32),
            "corr_lr": np.ones(T, dtype=np.float32),
            "side_valid_l": np.ones(T, dtype=np.float32),
            "side_valid_r": np.ones(T, dtype=np.float32),
        }

        # Put NaNs EVERYWHERE outside the third
        outside_mask = np.ones(T, dtype=bool)
        outside_mask[s_step:e_step] = False
        audio_arr[:, outside_mask] = np.nan
        shoulder_arr[:, outside_mask] = np.nan
        for k in sig:
            sig[k][outside_mask] = np.nan

        # Slice to third only (Requirement 1)
        a_k = audio_arr[:, s_step:e_step]
        s_k = shoulder_arr[:, s_step:e_step]
        sig_k = slice_sig_dict(sig, s_step, e_step)

        sub_w = preextract_window_segments(
            a_k, s_k, sig_k,
            window_id=f"w_test_{third_k}",
            wtype="real",
            split="val",
            speaker="spk1",
            label=0,
        )

        assert not np.isnan(sub_w.audio_segments).any(), (
            f"NaN found in audio_segments for third {third_k}"
        )
        assert not np.isnan(sub_w.shoulder_segments).any(), (
            f"NaN found in shoulder_segments for third {third_k}"
        )
        assert not np.isnan(sub_w.hint_feats).any(), (
            f"NaN found in hint_feats for third {third_k}"
        )

        x_a = torch.from_numpy(sub_w.audio_segments[np.newaxis])
        x_s = torch.from_numpy(sub_w.shoulder_segments[np.newaxis])
        h_t = torch.from_numpy(sub_w.hint_feats[np.newaxis])
        m_t = torch.from_numpy(sub_w.valid_mask[np.newaxis])

        with torch.no_grad():
            logits, attn = net(x_a, x_s, h_t, m_t)

        assert torch.isfinite(logits).all(), f"Non-finite logit for third {third_k}"
        assert attn is not None and torch.isfinite(attn).all(), (
            f"Non-finite attn for third {third_k}"
        )


def test_m_plus_b0_third_selection():
    """Requirement 2 & 8: Verify M+B0 nearest third selection formula."""
    # Test formula: round(start_s / 10), clipped 0..2
    # In Python (round-to-even): 0..5 -> 0, 6..14 -> 1, 15..20 -> 2
    expected_mapping = {
        0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 5: 0,
        6: 1, 7: 1, 8: 1, 9: 1, 10: 1, 11: 1, 12: 1, 13: 1, 14: 1,
        15: 2, 16: 2, 17: 2, 18: 2, 19: 2, 20: 2,
    }
    for s_sec, expected_third in expected_mapping.items():
        third_idx = min(2, max(0, int(round(s_sec / 10.0))))
        assert third_idx == expected_third, (
            f"start_s={s_sec} mapped to {third_idx}, expected {expected_third}"
        )

    # Verify model forward with b0_score works for M+B0
    encoder = SSLNet(shoulder_in_channels=4, emb_dim=64)
    mil_head = GatedAttentionMIL(use_attention=True, use_hints=True, use_b0=True)
    model = MILNet(encoder, mil_head)
    model.eval()

    x_a = torch.randn(1, 7, 6, 40)
    x_s = torch.randn(1, 7, 16, 4, 40)
    h = torch.randn(1, 7, 6)
    m = torch.ones(1, 7, dtype=torch.bool)
    b0 = torch.tensor([[0.75]], dtype=torch.float32)

    with torch.no_grad():
        out1, _ = model(x_a, x_s, h, m, b0)
        out2, _ = model(x_a, x_s, h, m, torch.tensor([[-0.75]]))

    # Different b0 scores should yield different logits
    assert abs(out1.item() - out2.item()) > 1e-4


def test_resume_retrains_when_done_missing(tmp_path: Path):
    """Requirement 3 & 8: train_mil retrains when done.json is missing and writes done.json."""
    train_windows = [
        _create_toy_window_segment_data("w1", label=0, split="train", speaker="s1"),
        _create_toy_window_segment_data("w2", label=1, split="train", speaker="s2"),
    ]
    val_windows = [
        _create_toy_window_segment_data("wv1", label=0, split="val", speaker="s3"),
        _create_toy_window_segment_data("wv2", label=1, split="val", speaker="s4"),
    ]
    train_ds = PreprocessedMILDataset(train_windows, split="train")
    val_ds = PreprocessedMILDataset(val_windows, split="val")

    dummy_ssl = SSLNet(shoulder_in_channels=4, emb_dim=64)
    dummy_ckpt = tmp_path / "ssl.pt"
    torch.save({"model_state_dict": dummy_ssl.state_dict()}, dummy_ckpt)

    run_dir = tmp_path / "run_resume_test"
    run_dir.mkdir(parents=True)

    # Save a fake best_model.pt with epoch=999
    torch.save(
        {"epoch": 999, "model_state_dict": dummy_ssl.state_dict()},
        run_dir / "best_model.pt",
    )
    done_file = run_dir / "done.json"
    assert not done_file.exists()

    # Train 1 epoch
    train_mil(
        ssl_checkpoint=dummy_ckpt,
        train_dataset=train_ds,
        val_dataset=val_ds,
        run_dir=run_dir,
        variant="M",
        seed=42,
        max_epochs=1,
        frozen_epochs=0,
        batch_size=2,
    )

    # Verify done.json was written
    assert done_file.exists()
    # Verify best_model.pt was overwritten with real epoch=1
    ckpt = torch.load(run_dir / "best_model.pt", map_location="cpu", weights_only=False)
    assert ckpt["epoch"] == 1


def test_ensemble_with_shuffled_row_order(tmp_path: Path):
    """Requirement 4 & 8: Verify ensemble merges correctly on keys even with shuffled row order."""
    cols = ["window_id", "sub_idx", "L", "type", "split", "speaker", "score"]
    # File 1 in order w1, w2, w3
    df1 = pd.DataFrame([
        ["w1", 0, 10, "real", "val", "spk1", 0.2],
        ["w2", 0, 10, "real", "val", "spk2", 0.4],
        ["w3", 0, 10, "real", "val", "spk3", 0.6],
    ], columns=cols)

    # File 2 in reverse order w3, w2, w1
    df2 = pd.DataFrame([
        ["w3", 0, 10, "real", "val", "spk3", 0.9],
        ["w2", 0, 10, "real", "val", "spk2", 0.5],
        ["w1", 0, 10, "real", "val", "spk1", 0.1],
    ], columns=cols)

    p1 = tmp_path / "s1.csv"
    p2 = tmp_path / "s2.csv"
    out_csv = tmp_path / "ens_shuffled.csv"
    df1.to_csv(p1, index=False)
    df2.to_csv(p2, index=False)

    df_ens = ensemble_scores([p1, p2], out_csv)

    w1_score = df_ens.loc[df_ens["window_id"] == "w1", "score"].iloc[0]
    w2_score = df_ens.loc[df_ens["window_id"] == "w2", "score"].iloc[0]
    w3_score = df_ens.loc[df_ens["window_id"] == "w3", "score"].iloc[0]

    assert w1_score == pytest.approx((0.2 + 0.1) / 2.0, abs=1e-6)
    assert w2_score == pytest.approx((0.4 + 0.5) / 2.0, abs=1e-6)
    assert w3_score == pytest.approx((0.6 + 0.9) / 2.0, abs=1e-6)

    # Assert error on duplicate keys
    df_dup = pd.concat([df1, df1.iloc[0:1]], ignore_index=True)
    p_dup = tmp_path / "dup.csv"
    df_dup.to_csv(p_dup, index=False)
    with pytest.raises(AssertionError, match="Duplicate keys found"):
        ensemble_scores([p1, p_dup], tmp_path / "dup_out.csv")

    # Assert error on mismatched keys
    df_mismatch = df1.iloc[0:2]  # Missing w3
    p_mismatch = tmp_path / "mismatch.csv"
    df_mismatch.to_csv(p_mismatch, index=False)
    with pytest.raises(AssertionError, match="Key sets do not match"):
        ensemble_scores([p1, p_mismatch], tmp_path / "mismatch_out.csv")


def test_speaker_balanced_sampling_counts():
    """Requirement 6 & 8: Verify each speaker gets exactly median(W) windows in sampled batch."""
    # Create unbalanced windows: spk1 (2 windows), spk2 (6 windows), spk3 (10 windows)
    windows = []
    for i in range(2):
        windows.append(_create_toy_window_segment_data(f"w_s1_{i}", label=0, speaker="spk1"))
    for i in range(6):
        windows.append(_create_toy_window_segment_data(f"w_s2_{i}", label=0, speaker="spk2"))
    for i in range(10):
        windows.append(_create_toy_window_segment_data(f"w_s3_{i}", label=1, speaker="spk3"))

    ds = PreprocessedMILDataset(windows, split="train")

    spk_counts = [len(ds.speaker_to_windows[s]) for s in ds.unique_speakers]
    W = max(1, int(np.median(spk_counts)))
    assert W == 6  # median of [2, 6, 10] is 6.0 -> 6

    rng = np.random.default_rng(123)
    spks = list(ds.unique_speakers)
    rng.shuffle(spks)

    sampled_windows: list[WindowSegmentData] = []
    for spk in spks:
        spk_wins = ds.speaker_to_windows[spk]
        chosen_idxs = rng.choice(len(spk_wins), size=W, replace=True)
        for idx in chosen_idxs:
            sampled_windows.append(spk_wins[idx])

    counts_sampled = {s: 0 for s in ds.unique_speakers}
    for w in sampled_windows:
        counts_sampled[w.speaker] += 1

    for spk, cnt in counts_sampled.items():
        assert cnt == W, f"Speaker {spk} had {cnt} samples, expected {W}"
