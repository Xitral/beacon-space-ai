"""Figures for the primary repeated stratified k-fold evaluation (cv_eval.py)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


RESULTS_DIR = Path("results")
FIGURES_DIR = Path("figures")
HORIZON_ORDER = ["early", "3d", "2d", "1d"]

RANKING_VARIANTS = [
    ("current_risk", "Current CDM risk"),
    ("gb", "GB (snapshot features)"),
    ("gb_no_risk_proxies", "GB without risk proxies"),
    ("gb_hist", "GB + CDM-history features"),
    ("gb_hist_tuned", "GB + history, weighted/tuned"),
    ("pooled_hist", "Pooled-horizon GB + history"),
]
ESCALATION_VARIANTS = [
    ("random", "Random"),
    ("current_risk", "Current CDM risk"),
    ("ens_mean", "Ensemble mean"),
    ("ens_sd", "Ensemble SD"),
    ("combined", "Combined rank"),
]


def plot_grouped(
    summary: pd.DataFrame,
    variants: list[tuple[str, str]],
    metric: str,
    ylabel: str,
    title: str,
    output: Path,
    scale: float = 1.0,
) -> None:
    present = [(v, label) for v, label in variants if v in set(summary["variant"])]
    x = np.arange(len(HORIZON_ORDER))
    width = 0.8 / max(1, len(present))

    plt.figure(figsize=(10, 5))
    for i, (variant, label) in enumerate(present):
        block = summary[summary["variant"] == variant].set_index("horizon").reindex(HORIZON_ORDER)
        mean = block[f"{metric}_mean"].to_numpy(dtype=float) * scale
        low = block[f"{metric}_p2_5"].to_numpy(dtype=float) * scale
        high = block[f"{metric}_p97_5"].to_numpy(dtype=float) * scale
        plt.bar(
            x + (i - (len(present) - 1) / 2) * width,
            mean,
            width,
            yerr=[np.clip(mean - low, 0, None), np.clip(high - mean, 0, None)],
            capsize=2,
            label=label,
        )

    plt.xticks(x, HORIZON_ORDER)
    plt.xlabel("Input horizon (label: last CDM < 1 day before TCA)")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, axis="y", alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(output, dpi=300, bbox_inches="tight")
    plt.close()


def main() -> None:
    FIGURES_DIR.mkdir(exist_ok=True)
    summary = pd.read_csv(RESULTS_DIR / "cv_summary.csv")

    plot_grouped(
        summary,
        RANKING_VARIANTS,
        "pr_auc",
        "PR-AUC (pooled out-of-fold)",
        "Ranking: 10x5-fold CV, mean and 2.5-97.5% range over repeats",
        FIGURES_DIR / "cv_pr_auc_by_horizon.png",
    )
    plot_grouped(
        summary,
        ESCALATION_VARIANTS,
        "recall_at_10",
        "High-risk events captured (%)",
        "Escalating 10% of events for review",
        FIGURES_DIR / "cv_escalation_10pct.png",
        scale=100.0,
    )
    print("Wrote cv figures to", FIGURES_DIR)


if __name__ == "__main__":
    main()
