"""Post-hoc check, added after seeing the primary CV results.

The pre-registered pooled-horizon model (pooled_hist) trains on ~28k rows, so
scikit-learn's default early_stopping="auto" silently holds out 10% of rows
(about 7 positive rows) and stops early. The per-horizon models train on
<10k rows and never early-stop. This script refits the pooled model on the
identical folds with early stopping disabled, so the pooled-vs-per-horizon
comparison is not confounded. It is reported as post hoc, not as a
pre-registered result.
"""

from __future__ import annotations

import argparse

from joblib import Parallel, delayed
import numpy as np
import pandas as pd

from cv_eval import (
    RESULTS_DIR,
    assign_folds,
    build_comparisons,
    compute_metrics,
    fit_predict,
    load,
    sanitize,
    summarize,
    threadpool_limits,
)
from train_models import EARLY_HORIZONS, get_feature_columns

VARIANT = "pooled_hist_no_es"


def fit_fold(df, folds, fold, seed, cols, max_iter):
    is_test = df["event_id"].map(folds).to_numpy() == fold
    train, test = df[~is_test], df[is_test]
    with threadpool_limits(limits=1):
        prob = fit_predict(
            train[cols].to_numpy(),
            train["high_risk"].to_numpy(),
            test[cols].to_numpy(),
            seed + 7,
            max_iter,
            early_stopping=False,
        )
    return pd.DataFrame({"event_id": test["event_id"].to_numpy(), "horizon": test["horizon"].to_numpy(), VARIANT: prob})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-repeats", type=int, default=10)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--max-iter", type=int, default=150)
    parser.add_argument("--start-seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=4)
    args = parser.parse_args()

    df = load(None, EARLY_HORIZONS)
    df, cols = sanitize(df, get_feature_columns(df, include_history=True))
    depth = {"1d": 1, "2d": 2, "3d": 3}
    events = (
        df.assign(depth=df["horizon"].map(depth).fillna(0))
        .groupby("event_id")
        .agg(high_risk=("high_risk", "first"), depth=("depth", "max"))
        .reset_index()
    )

    jobs = []
    for repeat in range(args.n_repeats):
        seed = args.start_seed + repeat
        folds = assign_folds(events, args.n_folds, seed)
        for fold in range(args.n_folds):
            jobs.append((repeat, fold, seed * 100 + fold, folds))

    parts = Parallel(n_jobs=args.n_jobs)(
        delayed(fit_fold)(df, folds, fold, seed, cols, args.max_iter)
        for repeat, fold, seed, folds in jobs
    )
    for (repeat, fold, _, _), part in zip(jobs, parts):
        part["repeat"] = repeat
        part["fold"] = fold
    extra = pd.concat(parts, ignore_index=True)

    pred = pd.read_parquet(RESULTS_DIR / "cv_predictions.parquet")
    pred = pred.merge(extra, on=["repeat", "fold", "horizon", "event_id"], how="left", validate="one_to_one")
    assert pred[VARIANT].notna().all()

    variants = ["current_risk", "gb", "pooled_hist", VARIANT]
    repeat_metrics = compute_metrics(pred, variants, ["repeat", "horizon"])
    fold_metrics = compute_metrics(pred, variants, ["repeat", "fold", "horizon"])

    import cv_eval

    cv_eval.COMPARISONS = [
        ("posthoc", "pr_auc", VARIANT, "gb"),
        ("posthoc", "pr_auc", VARIANT, "current_risk"),
        ("posthoc", "pr_auc", VARIANT, "pooled_hist"),
    ]
    comparisons = build_comparisons(fold_metrics, repeat_metrics, 1.0 / (args.n_folds - 1), variants)
    summary = summarize(repeat_metrics)

    summary.to_csv(RESULTS_DIR / "cv_posthoc_summary.csv", index=False)
    comparisons.to_csv(RESULTS_DIR / "cv_posthoc_comparisons.csv", index=False)
    pd.set_option("display.width", 200)
    print(summary[summary["variant"] == VARIANT][["horizon", "pr_auc_mean", "pr_auc_p2_5", "pr_auc_p97_5", "recall_at_10_mean"]].to_string(index=False))
    print(comparisons.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
