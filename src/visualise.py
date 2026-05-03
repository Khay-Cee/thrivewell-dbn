"""
Visualise the inferred risk trajectories alongside the true hidden risk.

Produces two figures:
    1. risk_trajectories.png — small-multiples grid, one panel per student,
       showing P(Low), P(Medium), P(High) over time as stacked area, with
       the true risk shown as a dashed reference line.
    2. risk_heatmap.png — a heatmap of P(High) for each student × week,
       useful for spotting the moment of transition.

Author: Wisdom Nana-Abena Ogbonna
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ----------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------
SCORES_PATH = Path(__file__).parent.parent / "data" / "risk_scores.csv"
DATA_PATH   = Path(__file__).parent.parent / "data" / "synthetic_student_wellbeing.csv"
FIG_DIR     = Path(__file__).parent.parent / "data"

RISK_COLOURS = {
    "Low":    "#2ecc71",   # green
    "Medium": "#f39c12",   # amber
    "High":   "#e74c3c",   # red
}
RISK_TO_Y = {"Low": 0.15, "Medium": 0.50, "High": 0.85}

# Style
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# ----------------------------------------------------------------------
# FIGURE 1: Stacked-area trajectories per student
# ----------------------------------------------------------------------
def plot_trajectories(scores: pd.DataFrame, raw: pd.DataFrame, output_path: Path):
    student_ids = scores["student_id"].unique()
    n = len(student_ids)
    n_cols = min(n, 3)
    n_rows = int(np.ceil(n / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.2 * n_cols, 3.6 * n_rows),
                             squeeze=False)
    fig.suptitle("Thrivewell DBN — Inferred Risk Trajectories",
                 fontsize=14, fontweight="bold", y=1.00)

    for idx, sid in enumerate(student_ids):
        r, c = divmod(idx, n_cols)
        ax = axes[r][c]

        sub = scores[scores["student_id"] == sid].sort_values("week")
        weeks = sub["week"].values
        p_low, p_med, p_high = sub["p_low"].values, sub["p_medium"].values, sub["p_high"].values

        # Stacked area: P(Low) at bottom, P(Medium) middle, P(High) top
        ax.stackplot(
            weeks, p_low, p_med, p_high,
            labels=["P(Low)", "P(Medium)", "P(High)"],
            colors=[RISK_COLOURS["Low"], RISK_COLOURS["Medium"], RISK_COLOURS["High"]],
            alpha=0.85,
        )

        # Overlay true risk as dashed line at level 0.15 / 0.50 / 0.85
        true_y = sub["true_risk"].map(RISK_TO_Y).values
        ax.plot(weeks, true_y, "k--", linewidth=1.5, label="True risk (hidden)",
                marker="o", markersize=4, markerfacecolor="white", markeredgewidth=1)

        # Profile line
        prof = raw[raw["student_id"] == sid].iloc[0]
        ax.set_title(
            f"Student {sid}\n"
            f"adversity={prof.childhood_adversity} · "
            f"parental MH={prof.parental_mh_history} · SES={prof.ses}",
            fontsize=10, loc="left",
        )
        ax.set_xlim(1, weeks.max())
        ax.set_ylim(0, 1)
        ax.set_xticks(range(1, int(weeks.max()) + 1))
        ax.set_ylabel("Probability")
        if r == n_rows - 1:
            ax.set_xlabel("Week")

    # Hide any unused panels
    for idx in range(n, n_rows * n_cols):
        r, c = divmod(idx, n_cols)
        axes[r][c].axis("off")

    # Single shared legend
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")


# ----------------------------------------------------------------------
# FIGURE 2: P(High) heatmap across students × weeks
# ----------------------------------------------------------------------
def plot_heatmap(scores: pd.DataFrame, output_path: Path):
    pivot = scores.pivot(index="student_id", columns="week", values="p_high")

    fig, ax = plt.subplots(figsize=(8, 0.55 * len(pivot) + 1.5))
    im = ax.imshow(pivot.values, aspect="auto", cmap="Reds", vmin=0, vmax=1)

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([f"Student {sid}" for sid in pivot.index])
    ax.set_xlabel("Week")
    ax.set_title("P(High Risk) — when each student first crosses concern threshold",
                 loc="left", fontweight="bold")

    # Annotate cells
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = pivot.values[i, j]
            colour = "white" if v > 0.4 else "black"
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    fontsize=8, color=colour)

    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("P(risk = High)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")


# ----------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------
def main():
    print("Loading data...")
    scores = pd.read_csv(SCORES_PATH)
    raw = pd.read_csv(DATA_PATH, keep_default_na=False, na_values=[""])

    plot_trajectories(scores, raw, FIG_DIR / "risk_trajectories.png")
    plot_heatmap(scores, FIG_DIR / "risk_heatmap.png")

    print("\nDone. Two figures saved in the data/ folder.")


if __name__ == "__main__":
    main()