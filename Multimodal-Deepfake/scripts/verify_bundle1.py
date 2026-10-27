"""Verify STOP V1 and STOP V2 requirements for Bundle 1."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from respsync.h1eval import compute_window_auc
from respsync.io import load_signals
from respsync.sig10 import ALL_CHANNELS, load_sig10


def main():
    repo_root = Path(__file__).resolve().parent.parent
    win_df = pd.read_csv(repo_root / "outputs/h1/windows.csv")
    h0_sig_dir = repo_root / "data/signals/hdtf"
    sig10_dir = repo_root / "outputs/h1/sig10"
    preview_dir = repo_root / "outputs/h1/preview"
    preview_dir.mkdir(parents=True, exist_ok=True)

    # 1. NaN and pause rate check
    real_files = [sig10_dir / f"{wid}.npz" for wid in win_df["window_id"]]
    nan_counts = {ch: 0 for ch in ALL_CHANNELS}
    total_elements = {ch: 0 for ch in ALL_CHANNELS}
    pause_rates = []

    for p in real_files:
        data = load_sig10(p)
        pr = data.get("meta", {}).get("qc", {}).get("pause_rate_per_min")
        if pr is not None:
            pause_rates.append(pr)
        for ch in ALL_CHANNELS:
            arr = data[ch]
            nan_counts[ch] += int(np.isnan(arr).sum())
            total_elements[ch] += len(arr)

    print("=== STOP V1: 10 Hz Cache Integrity ===")
    print(f"Total files: {len(real_files)}")
    print("NaN fraction per channel:")
    for ch in ALL_CHANNELS:
        frac = nan_counts[ch] / total_elements[ch]
        print(f"  {ch:20s}: {frac:.4f} ({nan_counts[ch]}/{total_elements[ch]})")

    min_pr = np.min(pause_rates)
    max_pr = np.max(pause_rates)
    print(
        f"Pause rate / min: mean={np.mean(pause_rates):.2f}, "
        f"median={np.median(pause_rates):.2f}, range=[{min_pr:.1f}, {max_pr:.1f}]"
    )

    # 2. Correlation vs H0 r_shoulder
    corrs = []
    lags = []
    for _, r in win_df.iterrows():
        cid = str(r["clip_id"])
        stem = cid.replace(":", "__")
        h0_npz = h0_sig_dir / f"{stem}.npz"
        if not h0_npz.exists():
            continue

        h0_sig = load_signals(h0_npz)
        if "shoulder_motion" not in h0_sig or "meta_json" not in h0_sig:
            continue

        sig10_file = sig10_dir / f"{r['window_id']}.npz"
        if not sig10_file.exists():
            continue
        sig10_data = load_sig10(sig10_file)
        r10 = sig10_data["r_shoulder"]

        try:
            meta = json.loads(str(h0_sig["meta_json"]))
            h0_start = float(meta["start_s"])
        except Exception:
            continue

        w_start = float(r["start_s"])
        w_len = float(r["len_s"])

        rel_start = int(round((w_start - h0_start) * 10))
        rel_end = rel_start + int(round(w_len * 10))

        h0_r = h0_sig["shoulder_motion"]
        if rel_start >= 0 and rel_end <= len(h0_r):
            sub_h0 = h0_r[rel_start:rel_end]
            if len(sub_h0) == len(r10):
                std1 = float(np.std(sub_h0))
                std2 = float(np.std(r10))
                if std1 > 1e-4 and std2 > 1e-4:
                    c = float(np.corrcoef(sub_h0, r10)[0, 1])
                    if not np.isnan(c):
                        corrs.append(c)
                        # Check lag via cross-correlation
                        xcorr = np.correlate(
                            r10 - np.mean(r10), sub_h0 - np.mean(sub_h0), mode="full"
                        )
                        lag_idx = int(np.argmax(xcorr) - (len(r10) - 1))
                        lags.append(lag_idx)

    p25 = np.percentile(corrs, 25)
    p75 = np.percentile(corrs, 75)
    print(
        f"Correlation vs H0 r_shoulder: N={len(corrs)}, median r={np.median(corrs):.4f}, "
        f"mean r={np.mean(corrs):.4f}, 25th={p25:.4f}, 75th={p75:.4f}"
    )
    med_lag = np.median(lags)
    print(f"Lag vs H0 r_shoulder: median lag={med_lag} steps ({med_lag/10.0:.2f} s)")

    # 3. Plot 3 random windows
    rng = np.random.default_rng(42)
    sample_indices = rng.choice(len(real_files), size=3, replace=False)
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)

    for ax_i, idx in enumerate(sample_indices):
        p = real_files[idx]
        data = load_sig10(p)
        t = np.linspace(0, 30, len(data["r_shoulder"]))
        ax = axes[ax_i]
        ax.plot(
            t, data["r_shoulder"], label="Shoulder motion (common mode)", color="tab:blue", lw=1.5
        )
        ax.plot(
            t, data["audio_energy"] / 20.0, label="Audio energy (scaled)",
            color="tab:orange", lw=1.0, alpha=0.7,
        )
        # Highlight pause events
        pause_onsets = np.where(data["pause_onset"] > 0.5)[0]
        for ev in pause_onsets:
            ax.axvline(
                ev / 10.0,
                color="tab:red",
                linestyle="--",
                alpha=0.6,
                label="Pause onset" if ev == pause_onsets[0] else "",
            )
        ax.set_title(f"Window: {p.stem} (Speaker: {data['meta'].get('speaker', '')})")
        ax.set_ylabel("Amplitude")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    plot_path = preview_dir / "stop_v1_windows.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"Saved 3-window plot to {plot_path}")

    # 4. Check STOP V2 numbers
    scores_df = pd.read_csv(repo_root / "outputs/h1/scores/b0.csv")
    print("\n=== STOP V2: B0 on Val Split ===")
    for L in [10, 30]:
        for ftype in ["S-within", "S-cross"]:
            res = compute_window_auc(
                scores_df, split="val", fake_type=ftype, L=L, n_boot=2000, seed=42
            )
            ci_l = res["auc_ci_lower"]
            ci_u = res["auc_ci_upper"]
            print(f"L={L:2d}s | {ftype:10s} | AUC={res['auc']:.4f} [95% CI {ci_l:.2f}, {ci_u:.2f}]")


if __name__ == "__main__":
    main()
