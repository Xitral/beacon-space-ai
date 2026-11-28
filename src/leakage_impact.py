"""Quantify how much the legacy horizon construction inflates results.

Compares, under the same 10x5 repeated stratified CV:
  legacy_all        legacy (leaky) task, all events
  legacy_no_leak    legacy-trained predictions scored only on rows whose input
                    is not the label row (isolates the evaluation effect)
  leak_free         the fixed task (cv_eval.py default)

Inputs: results/cv_legacy_predictions.parquet, results/cv_repeat_metrics.csv,
data/processed/horizon_snapshots_legacy.parquet.
Output: results/leakage_impact.csv
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from cv_eval import compute_metrics

RESULTS_DIR = Path("results")
VARIANTS = ["current_risk", "gb", "ens_mean", "gb_no_risk_proxies"]


def main() -> None:
    pred = pd.read_parquet(RESULTS_DIR / "cv_legacy_predictions.parquet")
    flags = pd.read_parquet(
        "data/processed/horizon_snapshots_legacy.parquet",
        columns=["event_id", "horizon", "input_is_label_row"],
    )
    flags["event_id"] = flags["event_id"].astype(str)
    pred = pred.merge(flags, on=["event_id", "horizon"], how="left", validate="many_to_one")

    legacy_all = compute_metrics(pred, VARIANTS, ["repeat", "horizon"]).assign(setting="legacy_all")
    legacy_no_leak = compute_metrics(
        pred[~pred["input_is_label_row"]], VARIANTS, ["repeat", "horizon"]
    ).assign(setting="legacy_no_leak")
    leak_free = pd.read_csv(RESULTS_DIR / "cv_repeat_metrics.csv")
    leak_free = leak_free[leak_free["variant"].isin(VARIANTS)].assign(setting="leak_free")

    allm = pd.concat([legacy_all, legacy_no_leak, leak_free], ignore_index=True)
    summary = (
        allm.groupby(["setting", "horizon", "variant"])
        .agg(
            positives=("positives", "first"),
            n=("n", "first"),
            pr_auc=("pr_auc", "mean"),
            pr_auc_sd=("pr_auc", "std"),
            roc_auc=("roc_auc", "mean"),
            recall_at_10=("recall_at_10", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(RESULTS_DIR / "leakage_impact.csv", index=False)
    pd.set_option("display.width", 200)
    print(
        summary.pivot_table(index=["horizon", "variant"], columns="setting", values="pr_auc")
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    main()
