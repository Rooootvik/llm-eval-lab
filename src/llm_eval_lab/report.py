"""Plotting helpers shared by the analysis script and the notebook.

Every function takes prepared frames and returns a matplotlib Figure so the
caller decides whether to show or save it. Styling is deliberately plain:
readable, greyscale-friendly, no chart-junk.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams.update({
    "figure.dpi": 120,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "font.size": 10,
})


def plot_win_rates(win_rate_df: pd.DataFrame):
    """Horizontal bar chart of win rates with bootstrap CIs."""
    df = win_rate_df.sort_values("win_rate")
    fig, ax = plt.subplots(figsize=(7, 4))
    y = range(len(df))
    err_low = df["win_rate"] - df["ci_low"]
    err_high = df["ci_high"] - df["win_rate"]
    ax.barh(y, df["win_rate"], color="#4C72B0", alpha=0.85)
    ax.errorbar(df["win_rate"], y, xerr=[err_low, err_high],
                fmt="none", ecolor="#333333", capsize=3, lw=1)
    ax.axvline(0.5, color="#888888", ls="--", lw=1)
    ax.set_yticks(list(y))
    ax.set_yticklabels(df["model"])
    ax.set_xlabel("Win rate (ties = 0.5), 95% bootstrap CI")
    ax.set_title("Model win rates")
    fig.tight_layout()
    return fig


def plot_strength_recovery(bt_df: pd.DataFrame, truth_df: pd.DataFrame):
    """Scatter of recovered Bradley-Terry strength vs ground truth."""
    merged = bt_df.merge(truth_df, on="model")
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(merged["true_strength"], merged["bt_strength"],
               color="#4C72B0", s=45)
    lims = [
        min(merged["true_strength"].min(), merged["bt_strength"].min()) - 0.2,
        max(merged["true_strength"].max(), merged["bt_strength"].max()) + 0.2,
    ]
    ax.plot(lims, lims, color="#888888", ls="--", lw=1)
    for _, r in merged.iterrows():
        ax.annotate(r["model"].replace("model_", "m"),
                    (r["true_strength"], r["bt_strength"]),
                    fontsize=8, xytext=(4, 2), textcoords="offset points")
    ax.set_xlabel("True latent strength")
    ax.set_ylabel("Recovered Bradley-Terry strength")
    ax.set_title("Ranking recovery")
    fig.tight_layout()
    return fig


def plot_cohen_heatmap(kappa_matrix: pd.DataFrame):
    """Heatmap of pairwise Cohen's kappa between annotators."""
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(kappa_matrix.values, vmin=-0.2, vmax=1.0, cmap="viridis")
    ax.set_xticks(range(len(kappa_matrix)))
    ax.set_yticks(range(len(kappa_matrix)))
    ax.set_xticklabels(kappa_matrix.columns, rotation=45, ha="right")
    ax.set_yticklabels(kappa_matrix.index)
    for i in range(len(kappa_matrix)):
        for j in range(len(kappa_matrix)):
            ax.text(j, i, f"{kappa_matrix.values[i, j]:.2f}",
                    ha="center", va="center",
                    color="white" if kappa_matrix.values[i, j] < 0.6 else "black",
                    fontsize=8)
    fig.colorbar(im, ax=ax, label="Cohen's kappa")
    ax.set_title("Pairwise annotator agreement")
    fig.tight_layout()
    return fig


def plot_position_bias(pos_df: pd.DataFrame):
    """Bar chart of first-shown win rate per annotator with the 0.5 reference."""
    df = pos_df.sort_values("first_win_rate")
    fig, ax = plt.subplots(figsize=(7, 3.6))
    colors = ["#C44E52" if p < 0.05 else "#4C72B0" for p in df["position_bias_p"]] \
        if "position_bias_p" in df else "#4C72B0"
    ax.barh(range(len(df)), df["first_win_rate"], color=colors, alpha=0.85)
    ax.axvline(0.5, color="#888888", ls="--", lw=1)
    ax.set_yticks(range(len(df)))
    ax.set_yticklabels(df["annotator_id"])
    ax.set_xlabel("P(picks first-shown response)")
    ax.set_title("Position-bias check (red = significant at 5%)")
    fig.tight_layout()
    return fig
