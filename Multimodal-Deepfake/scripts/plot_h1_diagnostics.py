"""Plot diagnostic figures for H1 Bundle 3a: shift sensitivity and pause split."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

repo_root = Path(__file__).resolve().parent.parent


def get_metric(
    results: list[dict[str, Any]], length: int, subset: str, key: str
) -> float:
    """Helper to extract metric by L and subset."""
    for r in results:
        if r.get("L") == length and r.get("subset") == subset:
            return float(r[key])
    return 0.0


def plot_shift_sensitivity() -> None:
    """Plot shift sensitivity curve."""
    shift_json = repo_root / "outputs/h1/shift_sensitivity.json"
    if not shift_json.exists():
        return

    with open(shift_json, encoding="utf-8") as f:
        data = json.load(f)
    results = data.get("results", [])

    shifts_10 = [r["shift_s"] for r in results if r["L"] == 10]
    aucs_10 = [r["auc"] for r in results if r["L"] == 10]
    ci_low_10 = [r["auc"] - r["auc_ci_lower"] for r in results if r["L"] == 10]
    ci_high_10 = [r["auc_ci_upper"] - r["auc"] for r in results if r["L"] == 10]

    shifts_30 = [r["shift_s"] for r in results if r["L"] == 30]
    aucs_30 = [r["auc"] for r in results if r["L"] == 30]
    ci_low_30 = [r["auc"] - r["auc_ci_lower"] for r in results if r["L"] == 30]
    ci_high_30 = [r["auc_ci_upper"] - r["auc"] for r in results if r["L"] == 30]

    fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
    ax.errorbar(
        shifts_30,
        aucs_30,
        yerr=[ci_low_30, ci_high_30],
        fmt="-o",
        color="#1f77b4",
        linewidth=2,
        capsize=5,
        capthick=1.5,
        label="L = 30 s (Full Window)",
    )
    ax.errorbar(
        shifts_10,
        aucs_10,
        yerr=[ci_low_10, ci_high_10],
        fmt="-s",
        color="#ff7f0e",
        linewidth=2,
        capsize=5,
        capthick=1.5,
        label="L = 10 s (1/3 Window)",
    )

    ax.axhline(0.5, color="gray", linestyle="--", alpha=0.7, label="Chance Level (0.50)")
    ax.set_xlabel("Circular Audio Shift Delay (seconds)", fontsize=11)
    ax.set_ylabel("ROC-AUC (Real vs Circular-Shifted)", fontsize=11)
    ax.set_title(
        "Shift Sensitivity: Detection of Desynchronized Audio",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xticks([0.5, 1.0, 2.0, 4.0])
    ax.set_ylim(0.45, 1.0)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()

    out_shift_png = repo_root / "outputs/h1/shift_sensitivity.png"
    fig.savefig(out_shift_png)
    plt.close(fig)
    print(f"Saved shift sensitivity figure to {out_shift_png}")


def plot_pause_split() -> None:
    """Plot pause vs non-pause split."""
    pause_json = repo_root / "outputs/h1/pause_split.json"
    if not pause_json.exists():
        return

    with open(pause_json, encoding="utf-8") as f:
        p_data = json.load(f)
    p_results = p_data.get("results", [])

    labels = ["L = 10 s", "L = 30 s"]
    x = np.arange(len(labels))
    width = 0.35

    pause_vals = [
        get_metric(p_results, 10, "pause", "auc"),
        get_metric(p_results, 30, "pause", "auc"),
    ]
    p_err_low = [
        get_metric(p_results, 10, "pause", "auc")
        - get_metric(p_results, 10, "pause", "auc_ci_lower"),
        get_metric(p_results, 30, "pause", "auc")
        - get_metric(p_results, 30, "pause", "auc_ci_lower"),
    ]
    p_err_high = [
        get_metric(p_results, 10, "pause", "auc_ci_upper")
        - get_metric(p_results, 10, "pause", "auc"),
        get_metric(p_results, 30, "pause", "auc_ci_upper")
        - get_metric(p_results, 30, "pause", "auc"),
    ]

    np_vals = [
        get_metric(p_results, 10, "non_pause", "auc"),
        get_metric(p_results, 30, "non_pause", "auc"),
    ]
    np_err_low = [
        get_metric(p_results, 10, "non_pause", "auc")
        - get_metric(p_results, 10, "non_pause", "auc_ci_lower"),
        get_metric(p_results, 30, "non_pause", "auc")
        - get_metric(p_results, 30, "non_pause", "auc_ci_lower"),
    ]
    np_err_high = [
        get_metric(p_results, 10, "non_pause", "auc_ci_upper")
        - get_metric(p_results, 10, "non_pause", "auc"),
        get_metric(p_results, 30, "non_pause", "auc_ci_upper")
        - get_metric(p_results, 30, "non_pause", "auc"),
    ]

    fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
    rects1 = ax.bar(
        x - width / 2,
        pause_vals,
        width,
        yerr=[p_err_low, p_err_high],
        capsize=5,
        label="Pause-Containing Segments (>= 1 Onset)",
        color="#2ca02c",
        alpha=0.9,
    )
    rects2 = ax.bar(
        x + width / 2,
        np_vals,
        width,
        yerr=[np_err_low, np_err_high],
        capsize=5,
        label="Non-Pause Segments (0 Onsets)",
        color="#7f7f7f",
        alpha=0.9,
    )

    ax.set_ylabel("ROC-AUC (Real vs S-within)", fontsize=11)
    ax.set_title(
        "Pause vs Non-Pause Discriminative Power",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylim(0.5, 1.05)
    ax.grid(True, linestyle=":", alpha=0.6, axis="y")
    ax.legend(loc="lower right", frameon=True)

    def autolabel(rects: Any) -> None:
        for rect in rects:
            height = rect.get_height()
            ax.annotate(
                f"{height:.4f}",
                xy=(rect.get_x() + rect.get_width() / 2, height),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontweight="bold",
                fontsize=9,
            )

    autolabel(rects1)
    autolabel(rects2)

    fig.tight_layout()
    out_pause_png = repo_root / "outputs/h1/pause_split.png"
    fig.savefig(out_pause_png)
    plt.close(fig)
    print(f"Saved pause split figure to {out_pause_png}")


if __name__ == "__main__":
    plot_shift_sensitivity()
    plot_pause_split()
