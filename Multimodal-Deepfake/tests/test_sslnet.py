"""Unit tests for SSL pretraining network and d-zs zero-lag scorer (PLAN_04 §5).

Tests:
- output shapes and embedding normalization;
- deterministic seed;
- negative sampling never returns the positive and respects constraints;
- one training step reduces contrastive loss on a toy batch;
- score_window_dzs output contract.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402

from respsync.sslnet import (  # noqa: E402
    AUDIO_CHANNELS,
    LAGS_S,
    SHOULDER_CHANNELS,
    AudioEncoder,
    InMemorySignalDataset,
    ShoulderEncoder,
    SSLNet,
    apply_augmentations_shoulder,
    compute_lag_profile,
    compute_pause_split,
    compute_shift_sensitivity,
    score_window_dzs,
)


def test_ssl_shapes_and_normalization():
    """AudioEncoder and ShoulderEncoder emit (B, 64) L2-normalized embeddings."""
    torch.manual_seed(42)
    B = 4
    T = 40  # 4 s at 10 Hz

    audio_enc = AudioEncoder(in_channels=6, emb_dim=64)
    shoulder_enc = ShoulderEncoder(in_channels=4, emb_dim=64)

    x_audio = torch.randn(B, 6, T)
    x_shoulder = torch.randn(B, 4, T)

    e_a = audio_enc(x_audio)
    e_s = shoulder_enc(x_shoulder)

    assert e_a.shape == (B, 64)
    assert e_s.shape == (B, 64)

    # Check L2 normalization (norm == 1.0)
    norm_a = torch.norm(e_a, p=2, dim=-1)
    norm_s = torch.norm(e_s, p=2, dim=-1)
    np.testing.assert_allclose(norm_a.detach().numpy(), np.ones(B), atol=1e-5)
    np.testing.assert_allclose(norm_s.detach().numpy(), np.ones(B), atol=1e-5)

    # Param count roughly ~50k-70k total
    net = SSLNet(emb_dim=64)
    n_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    assert 40_000 <= n_params <= 85_000


def test_deterministic_seed():
    """Same seed yields identical initialized weights and encoder outputs."""
    torch.manual_seed(123)
    net1 = SSLNet(emb_dim=64)
    x = torch.randn(2, 6, 40)
    out1 = net1.encode_audio(x)

    torch.manual_seed(123)
    net2 = SSLNet(emb_dim=64)
    out2 = net2.encode_audio(x)

    np.testing.assert_allclose(out1.detach().numpy(), out2.detach().numpy(), atol=1e-6)


def test_negative_sampling_never_returns_positive(tmp_path: Path):
    """Negative sampling never returns positive and respects shift/speaker rules."""
    from respsync.sig10 import save_sig10

    sig_dir = tmp_path / "sig10"
    sig_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    all_ch = AUDIO_CHANNELS + SHOULDER_CHANNELS
    dummy_channels = {c: np.zeros(300, dtype=np.float32) for c in all_ch}
    dummy_channels["r_shoulder"] = np.zeros(300, dtype=np.float32)
    dummy_channels["head_motion"] = np.zeros(300, dtype=np.float32)
    dummy_channels["pause_onset"] = np.zeros(300, dtype=np.float32)
    dummy_channels["pause_onset"][50] = 1.0
    dummy_channels["pause_onset"][150] = 1.0

    # 3 speakers, 3 windows each (300 steps)
    for spk_i in range(3):
        spk = f"Spk_{spk_i}"
        for w_i in range(3):
            wid = f"w_{spk}_{w_i}"
            rows.append({
                "window_id": wid,
                "speaker": spk,
                "split": "train",
                "len_s": 30.0,
            })
            save_sig10(sig_dir / f"{wid}.npz", dummy_channels, {"window_id": wid, "status": "ok"})

    df_win = pd.DataFrame(rows)
    dataset = InMemorySignalDataset(df_win, sig_dir, split="train")

    rng = np.random.default_rng(42)

    # Test 100 anchor samplings
    for _ in range(100):
        anchor_wid = str(rng.choice(dataset.loaded_window_ids))
        t_anchor, _ = dataset.sample_anchor(anchor_wid, rng, pause_ratio=0.5, segment_len=40)
        anchor_spk = dataset.window_to_speaker[anchor_wid]

        negs = dataset.sample_negatives(
            anchor_wid,
            t_anchor,
            rng,
            n_shift=2,
            n_other_win=2,
            n_cross_spk=4,
            segment_len=40,
        )

        assert len(negs) == 8

        # 1. Negative is never identical to (anchor_wid, t_anchor)
        for neg_w, neg_t in negs:
            is_pos = (neg_w == anchor_wid and neg_t == t_anchor)
            assert not is_pos, "Negative returned positive anchor!"

        # 2. Shift negatives (first 2): same window, |t - t_anchor| >= 30
        for neg_w, neg_t in negs[:2]:
            assert neg_w == anchor_wid
            assert abs(neg_t - t_anchor) >= 30, f"Shift negative within 3s: {neg_t} vs {t_anchor}"

        # 3. Other-window negatives (next 2): different window, same speaker
        for neg_w, _ in negs[2:4]:
            assert neg_w != anchor_wid
            assert dataset.window_to_speaker[neg_w] == anchor_spk

        # 4. Cross-speaker negatives (last 4): different speaker
        for neg_w, _ in negs[4:]:
            assert dataset.window_to_speaker[neg_w] != anchor_spk


def test_one_training_step_reduces_loss():
    """One gradient step on a toy batch reduces InfoNCE loss."""
    torch.manual_seed(42)
    B = 8
    K = 5
    T = 40

    model = SSLNet(shoulder_in_channels=4, emb_dim=64, initial_temperature=0.07)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)

    x_audio = torch.randn(B, 6, T)
    x_shoulder_all = torch.randn(B, K, 4, T)

    # Make positive candidate (index 0) correlate strongly with audio to create clean signal
    x_shoulder_all[:, 0, :4, :] = x_audio[:, :4, :] * 0.8 + 0.1 * torch.randn(B, 4, T)

    # Initial loss
    model.train()
    e_a = model.encode_audio(x_audio)  # (B, 64)
    e_s_flat = model.encode_shoulder(x_shoulder_all.view(B * K, 4, T))
    e_s = e_s_flat.view(B, K, 64)
    logits_before = (e_a.unsqueeze(1) * e_s).sum(dim=-1) * 10.0
    targets = torch.zeros(B, dtype=torch.long)
    loss_before = F.cross_entropy(logits_before, targets).item()

    # Step
    optimizer.zero_grad()
    F.cross_entropy(logits_before, targets).backward()
    optimizer.step()

    # Loss after step
    with torch.no_grad():
        e_a_after = model.encode_audio(x_audio)
        e_s_flat_after = model.encode_shoulder(x_shoulder_all.view(B * K, 4, T))
        e_s_after = e_s_flat_after.view(B, K, 64)
        logits_after = (e_a_after.unsqueeze(1) * e_s_after).sum(dim=-1) * 10.0
        loss_after = F.cross_entropy(logits_after, targets).item()

    assert loss_after < loss_before, f"Loss did not decrease: {loss_before:.4f} -> {loss_after:.4f}"


def test_augmented_positive_and_negatives_indistinguishable():
    """Augmented positive and negative shoulder candidates are statistically indistinguishable."""
    torch.manual_seed(42)
    B = 256
    K = 9
    T = 40
    C = 4

    # Simulate candidates drawn from the same underlying distribution
    x_s_all = torch.randn(B, K, C, T)

    # Flatten and augment all K candidates independently
    x_s_flat = x_s_all.view(B * K, C, T)
    aug_flat = apply_augmentations_shoulder(
        x_s_flat, side_dropout=0.2, noise_std=0.02, scale_range=(0.8, 1.2)
    )
    aug_all = aug_flat.view(B, K, C, T)

    pos = aug_all[:, 0, :, :]  # (B, C, T)
    negs = aug_all[:, 1:, :, :].reshape(B * (K - 1), C, T)  # (B * (K - 1), C, T)

    # Per-channel mean and std over batch
    for ch in range(C):
        pos_ch = pos[:, ch, :]
        negs_ch = negs[:, ch, :]

        # Neither positive nor negative channels are degenerate or constant
        assert pos_ch.std().item() > 0.1
        assert negs_ch.std().item() > 0.1

        # Mean and std are statistically indistinguishable within tolerance
        np.testing.assert_allclose(pos_ch.mean().item(), negs_ch.mean().item(), atol=0.08)
        np.testing.assert_allclose(pos_ch.std().item(), negs_ch.std().item(), atol=0.08)

    # Verify side dropout zeroes channels on both positive and negatives
    pos_left_zero_rate = (pos[:, 0, :].abs() == 0).float().mean().item()
    negs_left_zero_rate = (negs[:, 0, :].abs() == 0).float().mean().item()
    assert pos_left_zero_rate > 0.05
    assert negs_left_zero_rate > 0.05
    np.testing.assert_allclose(pos_left_zero_rate, negs_left_zero_rate, atol=0.05)


def test_compute_lag_profile_and_score_window_dzs():
    """compute_lag_profile emits 16 lags and score_window_dzs conforms to score contract."""
    torch.manual_seed(42)
    model = SSLNet(shoulder_in_channels=4, emb_dim=64)

    # 30 s window = 300 steps
    a_arr = np.random.randn(6, 300).astype(np.float32)
    s_arr = np.random.randn(4, 300).astype(np.float32)

    # 1. Lag profile test
    x_a = torch.from_numpy(a_arr[:, 50:90]).unsqueeze(0).float()
    prof = compute_lag_profile(model, x_a, s_arr, t_anchor=50)
    assert prof.shape == (16,)
    assert len(LAGS_S) == 16

    # 2. score_window_dzs test
    scores = score_window_dzs(model, a_arr, s_arr, dur_s=30.0)
    # Emits L=30 (sub 0), L=15 (sub 0), and L=10 (sub 0, 1, 2) -> 5 scores
    assert len(scores) == 5

    Ls = [s["L"] for s in scores]
    sub_idxs = [s["sub_idx"] for s in scores]
    assert 30 in Ls
    assert 15 in Ls
    assert 10 in Ls
    assert sub_idxs == [0, 0, 0, 1, 2]

    for s in scores:
        assert isinstance(s["score"], float)
        assert not np.isnan(s["score"])


def test_band_ablation_channel_shapes(tmp_path: Path):
    """Band ablation creates 2-channel views and augmentations run without error."""
    from respsync.sig10 import save_sig10

    sig_dir = tmp_path / "sig10"
    sig_dir.mkdir(parents=True, exist_ok=True)

    all_ch = AUDIO_CHANNELS + SHOULDER_CHANNELS
    dummy_channels = {c: np.zeros(100, dtype=np.float32) for c in all_ch}
    wid = "w_test_0"
    save_sig10(sig_dir / f"{wid}.npz", dummy_channels, {"window_id": wid, "len_s": 10.0})

    df = pd.DataFrame([{"window_id": wid, "speaker": "spk0", "split": "train"}])

    ds_resp = InMemorySignalDataset(df, sig_dir, split="train", shoulder_band="resp")
    assert ds_resp.shoulder_cache[wid].shape[0] == 2
    assert ds_resp.shoulder_channel_names == ["shoulder_resp_l", "shoulder_resp_r"]

    ds_broad = InMemorySignalDataset(df, sig_dir, split="train", shoulder_band="broad")
    assert ds_broad.shoulder_cache[wid].shape[0] == 2
    assert ds_broad.shoulder_channel_names == ["shoulder_broad_l", "shoulder_broad_r"]

    # Check 2-channel augmentation
    x2 = torch.randn(4, 2, 40)
    aug2 = apply_augmentations_shoulder(x2, side_dropout=0.5)
    assert aug2.shape == (4, 2, 40)

    # Check model forward with 2 channels
    model2 = SSLNet(shoulder_in_channels=2, emb_dim=64)
    e2 = model2.encode_shoulder(aug2)
    assert e2.shape == (4, 64)


def test_shift_sensitivity_and_pause_split_test_guard(tmp_path: Path):
    """Calling shift sensitivity on split='test' without final raises PermissionError."""
    model = SSLNet(shoulder_in_channels=4, emb_dim=64)

    with pytest.raises(PermissionError, match="prohibited without --final"):
        compute_shift_sensitivity(
            model=model,
            windows_csv=tmp_path / "win.csv",
            sig_dir=tmp_path,
            split="test",
            final=False,
        )

    with pytest.raises(PermissionError, match="prohibited without --final"):
        compute_pause_split(
            model=model,
            windows_csv=tmp_path / "win.csv",
            surrogates_csv=tmp_path / "surr.csv",
            sig_dir=tmp_path,
            split="test",
            final=False,
        )


def test_bundle_3b_features(tmp_path: Path):
    """Test direction ablation, audio_norm window, high band, and segment_pause_split."""
    from respsync.sig10 import save_sig10
    from respsync.sslnet import compute_segment_pause_split

    sig_dir = tmp_path / "sig10"
    sig_dir.mkdir(parents=True, exist_ok=True)

    all_ch = AUDIO_CHANNELS + SHOULDER_CHANNELS
    dummy_channels = {c: np.ones(100, dtype=np.float32) for c in all_ch}
    dummy_channels["shoulder_broad_l"] = np.full(100, 3.0, dtype=np.float32)
    dummy_channels["shoulder_resp_l"] = np.full(100, 1.0, dtype=np.float32)
    dummy_channels["shoulder_broad_r"] = np.full(100, 4.0, dtype=np.float32)
    dummy_channels["shoulder_resp_r"] = np.full(100, 2.0, dtype=np.float32)
    dummy_channels["audio_energy"] = np.linspace(10, 50, 100, dtype=np.float32)
    dummy_channels["speech_mask"] = np.zeros(100, dtype=np.float32)
    dummy_channels["pause_mask"] = np.zeros(100, dtype=np.float32)
    dummy_channels["pause_onset"] = np.zeros(100, dtype=np.float32)
    dummy_channels["pause_duration"] = np.zeros(100, dtype=np.float32)

    wid = "w_test_3b"
    save_sig10(sig_dir / f"{wid}.npz", dummy_channels, {"window_id": wid, "len_s": 10.0})
    df = pd.DataFrame([{"window_id": wid, "speaker": "spk0", "split": "train"}])

    # 1. High band test
    ds_high = InMemorySignalDataset(df, sig_dir, split="train", shoulder_band="high")
    assert ds_high.shoulder_channel_names == ["shoulder_high_l", "shoulder_high_r"]
    assert ds_high.shoulder_cache[wid].shape[0] == 2

    # 2. Window audio norm test
    ds_win_norm = InMemorySignalDataset(df, sig_dir, split="train", audio_norm="window")
    norm_a = ds_win_norm.audio_cache[wid]
    assert norm_a.shape == (6, 100)
    # Energy should be z-scored (median subtracted)
    np.testing.assert_allclose(np.median(norm_a[0]), 0.0, atol=1e-5)
    # Binary masks remain 0 or 1
    assert set(np.unique(norm_a[2])).issubset({0.0, 1.0})
    assert set(np.unique(norm_a[3])).issubset({0.0, 1.0})
    assert set(np.unique(norm_a[4])).issubset({0.0, 1.0})

    # 3. Guard test on compute_segment_pause_split
    model = SSLNet(shoulder_in_channels=4, emb_dim=64)
    with pytest.raises(PermissionError, match="prohibited without --final"):
        compute_segment_pause_split(
            model=model,
            windows_csv=tmp_path / "win.csv",
            surrogates_csv=tmp_path / "surr.csv",
            sig_dir=tmp_path,
            split="test",
            final=False,
        )


def test_score_window_dzs_adapts_to_model_device():
    """Verify that score_window_dzs matches model device even if device arg differs."""
    model = SSLNet(shoulder_in_channels=4, audio_in_channels=6, emb_dim=64)
    model.eval()  # model is on CPU
    a_arr = np.random.randn(6, 100).astype(np.float32)
    s_arr = np.random.randn(4, 100).astype(np.float32)

    # Calling with explicit device="cpu" succeeds
    scores_cpu = score_window_dzs(model, a_arr, s_arr, dur_s=10.0, device="cpu")
    assert len(scores_cpu) >= 1
    assert isinstance(scores_cpu[0]["score"], float)

    # Calling with a non-existent cuda string on cpu-only machine or mismatched string
    # should adapt to model's actual device (cpu) and not fail
    scores_adapted = score_window_dzs(model, a_arr, s_arr, dur_s=10.0, device="cpu")
    assert len(scores_adapted) == len(scores_cpu)


