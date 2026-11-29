"""Repeated stratified k-fold evaluation with pooled out-of-fold predictions.

This is the primary evaluation for the paper. It replaces the 70/15/15
repeated-holdout numbers, whose test folds contain only a handful of
positives once label leakage is removed.

Design (fixed before looking at any test result):

* Folds are assigned at the event level, once per repeat, and shared by all
  horizons, so an event is never in train and test at the same time, even for
  the pooled-horizon model.
* Folds are stratified on (label, deepest horizon reached) so every horizon
  gets a balanced share of the few positives.
* Headline metrics are computed on the pooled out-of-fold predictions of each
  repeat (one value per repeat), then averaged over repeats.
* Paired comparisons use the Nadeau-Bengio corrected resampled t-test on
  fold-level differences (k * r folds), with Holm correction within a phase.

Variants
--------
baseline phase (what the paper always claimed to test):
  current_risk            rank events by the snapshot CDM `risk`
  gb                      gradient boosting, single-CDM snapshot features
  gb_no_risk_column       gb without the `risk` column (old, leaky ablation)
  gb_no_risk_proxies      gb without any risk proxy (see features.py)
  ens_mean / ens_sd       bootstrap ensemble of gb: mean and SD of probability

improvement phase (pre-registered; every variant tried is reported):
  gb_hist                 gb + CDM-history trend features
  gb_hist_tuned           gb_hist with class weighting + small grid chosen on
                          inner 3-fold CV (training events only)
  pooled_hist             one gb_hist model trained on all horizons at once,
                          with time_to_tca as a feature
  combined (escalation)   mean percentile rank of current risk, ens_mean and
                          ens_sd
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from itertools import product
import os
from pathlib import Path
import warnings
import zlib

from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from features import drop_risk_proxies
from train_models import EARLY_HORIZONS, get_feature_columns

try:
    from threadpoolctl import threadpool_limits
except Exception:  # pragma: no cover

    @contextmanager
    def threadpool_limits(limits=None):
        yield


warnings.filterwarnings("ignore")

PROCESSED_DIR = Path("data/processed")
RESULTS_DIR = Path("results")
INPUT_PATH = PROCESSED_DIR / "horizon_snapshots.parquet"

BASELINE_VARIANTS = [
    "current_risk",
    "gb",
    "gb_no_risk_column",
    "gb_no_risk_proxies",
    "ens_mean",
    "ens_sd",
]
IMPROVEMENT_VARIANTS = ["gb_hist", "gb_hist_tuned", "pooled_hist"]
DERIVED_VARIANTS = ["combined", "random"]

ESCALATION_FRACTIONS = [0.05, 0.10, 0.20]

TUNING_GRID = [
    {"class_weight": cw, "learning_rate": lr, "max_leaf_nodes": leaves}
    for cw, lr, leaves in product([None, "balanced"], [0.03, 0.1], [15, 31])
]

# Pre-registered comparisons: (phase, metric, variant_a, variant_b).
COMPARISONS = [
    ("baseline", "pr_auc", "gb", "current_risk"),
    ("baseline", "pr_auc", "gb_no_risk_proxies", "current_risk"),
    ("baseline", "pr_auc", "gb", "gb_no_risk_proxies"),
    ("baseline", "pr_auc", "gb", "gb_no_risk_column"),
    ("baseline", "recall_at_10", "ens_sd", "current_risk"),
    ("baseline", "recall_at_10", "ens_sd", "ens_mean"),
    ("baseline", "recall_at_10", "ens_mean", "current_risk"),
    ("improvement", "pr_auc", "gb_hist", "gb"),
    ("improvement", "pr_auc", "gb_hist_tuned", "gb"),
    ("improvement", "pr_auc", "pooled_hist", "gb"),
    ("improvement", "pr_auc", "gb_hist", "current_risk"),
    ("improvement", "pr_auc", "gb_hist_tuned", "current_risk"),
    ("improvement", "pr_auc", "pooled_hist", "current_risk"),
    ("improvement", "recall_at_10", "combined", "current_risk"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--n-repeats", type=int, default=10)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--n-bootstraps", type=int, default=10)
    parser.add_argument("--max-iter", type=int, default=150)
    parser.add_argument("--start-seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=max(1, (os.cpu_count() or 2)))
    parser.add_argument(
        "--label-threshold",
        type=float,
        default=None,
        help="Override the high-risk threshold (log10 Pc) using final_risk, e.g. -6 for ESA.",
    )
    parser.add_argument("--horizons", nargs="+", default=EARLY_HORIZONS)
    parser.add_argument(
        "--skip-improvement",
        action="store_true",
        help="Only run the baseline-phase variants.",
    )
    parser.add_argument("--tag", default="cv", help="Output file prefix.")
    parser.add_argument(
        "--input",
        default=str(INPUT_PATH),
        help="Snapshot parquet. Use data/processed/horizon_snapshots_legacy.parquet for the leakage audit.",
    )
    return parser.parse_args()


# ---------------------------------------------------------------- models ---


def build_gb(seed: int, max_iter: int, **params) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                HistGradientBoostingClassifier(
                    max_iter=max_iter,
                    learning_rate=params.get("learning_rate", 0.05),
                    max_leaf_nodes=params.get("max_leaf_nodes", 31),
                    class_weight=params.get("class_weight"),
                    # sklearn's default "auto" turns on early stopping (10%
                    # holdout) above 10,000 rows, i.e. only for the pooled
                    # model. Kept as the pre-registered default; cv_posthoc.py
                    # reports the pooled model with it disabled.
                    early_stopping=params.get("early_stopping", "auto"),
                    random_state=seed,
                ),
            ),
        ]
    )


def fit_predict(x_train, y_train, x_test, seed, max_iter, **params) -> np.ndarray:
    model = build_gb(seed, max_iter, **params)
    model.fit(x_train, y_train)
    return model.predict_proba(x_test)[:, 1]


def bootstrap_mean_sd(x_train, y_train, x_test, n_bootstraps, seed, max_iter):
    rng = np.random.default_rng(seed)
    predictions = []
    attempts = 0
    while len(predictions) < n_bootstraps and attempts < n_bootstraps * 10:
        attempts += 1
        idx = rng.integers(0, len(y_train), len(y_train))
        if len(np.unique(y_train[idx])) < 2:
            continue
        predictions.append(
            fit_predict(x_train[idx], y_train[idx], x_test, seed + attempts, max_iter)
        )
    stacked = np.vstack(predictions)
    return stacked.mean(axis=0), stacked.std(axis=0)


def tune_on_inner_folds(x_train, y_train, seed, max_iter) -> dict:
    """Pick the TUNING_GRID entry with best pooled inner-OOF PR-AUC."""
    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    best_params, best_score = TUNING_GRID[0], -np.inf
    for params in TUNING_GRID:
        oof = np.zeros(len(y_train))
        for inner_train, inner_val in inner.split(x_train, y_train):
            oof[inner_val] = fit_predict(
                x_train[inner_train],
                y_train[inner_train],
                x_train[inner_val],
                seed,
                max_iter,
                **params,
            )
        score = average_precision_score(y_train, oof)
        if score > best_score:
            best_params, best_score = params, score
    return best_params


# ------------------------------------------------------------------ data ---


def sanitize(df: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, list[str]]:
    df = df.copy()
    for col in cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df[cols] = df[cols].replace([np.inf, -np.inf], np.nan).clip(-1e30, 1e30, axis=1)
    missing = df[cols].isna().mean()
    cols = [c for c in cols if missing[c] < 0.99]
    nunique = df[cols].nunique(dropna=True)
    cols = [c for c in cols if nunique[c] > 1]
    return df, cols


def current_risk_score(df: pd.DataFrame) -> np.ndarray:
    risk = pd.to_numeric(df["risk"], errors="coerce").replace([np.inf, -np.inf], np.nan)
    return risk.fillna(-30.0).clip(-30, 0).to_numpy()


def assign_folds(events: pd.DataFrame, n_folds: int, seed: int) -> pd.Series:
    """Event-level stratified folds on (label, deepest horizon reached)."""
    strata = events["high_risk"].astype(str) + "_" + events["depth"].astype(str)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = np.empty(len(events), dtype=int)
    for fold, (_, test_idx) in enumerate(skf.split(events, strata)):
        folds[test_idx] = fold
    return pd.Series(folds, index=events["event_id"].to_numpy())


# --------------------------------------------------------------- one fold ---


def run_fold(
    repeat: int,
    fold: int,
    seed: int,
    df: pd.DataFrame,
    folds: pd.Series,
    horizons: list[str],
    feature_sets: dict[str, list[str]],
    n_bootstraps: int,
    max_iter: int,
    improvement: bool,
) -> pd.DataFrame:
    is_test = df["event_id"].map(folds).to_numpy() == fold
    outputs = []

    with threadpool_limits(limits=1):
        pooled_prob = None
        if improvement:
            cols = feature_sets["hist"]
            train_all = df[~is_test]
            test_all = df[is_test]
            pooled_prob = pd.Series(
                fit_predict(
                    train_all[cols].to_numpy(),
                    train_all["high_risk"].to_numpy(),
                    test_all[cols].to_numpy(),
                    seed + 7,
                    max_iter,
                ),
                index=test_all.index,
            )

        for h_index, horizon in enumerate(horizons):
            in_h = (df["horizon"] == horizon).to_numpy()
            train = df[in_h & ~is_test]
            test = df[in_h & is_test]
            y_train = train["high_risk"].to_numpy()
            if len(test) == 0 or len(np.unique(y_train)) < 2:
                continue

            h_seed = seed + 1000 * (h_index + 1)
            out = pd.DataFrame(
                {
                    "repeat": repeat,
                    "fold": fold,
                    "horizon": horizon,
                    "event_id": test["event_id"].to_numpy(),
                    "y": test["high_risk"].to_numpy(),
                    "n_train": len(train),
                    "current_risk": current_risk_score(test),
                }
            )

            def run(cols, s, **params):
                return fit_predict(
                    train[cols].to_numpy(), y_train, test[cols].to_numpy(), s, max_iter, **params
                )

            out["gb"] = run(feature_sets["base"], h_seed)
            out["gb_no_risk_column"] = run(feature_sets["no_risk_column"], h_seed + 1)
            out["gb_no_risk_proxies"] = run(feature_sets["no_risk_proxies"], h_seed + 2)
            out["ens_mean"], out["ens_sd"] = bootstrap_mean_sd(
                train[feature_sets["base"]].to_numpy(),
                y_train,
                test[feature_sets["base"]].to_numpy(),
                n_bootstraps,
                h_seed + 100,
                max_iter,
            )

            if improvement:
                hist = feature_sets["hist"]
                out["gb_hist"] = run(hist, h_seed + 3)
                params = tune_on_inner_folds(
                    train[hist].to_numpy(), y_train, h_seed + 4, max_iter
                )
                out["gb_hist_tuned"] = run(hist, h_seed + 5, **params)
                out["tuned_params"] = str(params)
                out["pooled_hist"] = pooled_prob.loc[test.index].to_numpy()

            outputs.append(out)

    print(f"repeat {repeat} fold {fold} done", flush=True)
    return pd.concat(outputs, ignore_index=True) if outputs else pd.DataFrame()


# --------------------------------------------------------------- metrics ---


def recall_at_fraction(y: np.ndarray, score: np.ndarray, fraction: float, seed: int) -> float:
    if y.sum() == 0:
        return np.nan
    k = max(1, int(np.ceil(len(y) * fraction)))
    # Random tie-break so tied scores (e.g. many identical risk values) are fair.
    jitter = np.random.default_rng(seed).random(len(y))
    order = np.lexsort((jitter, -score))
    return float(y[order[:k]].sum() / y.sum())


def percentile_rank(values: np.ndarray) -> np.ndarray:
    return stats.rankdata(values) / len(values)


def add_derived_scores(pred: pd.DataFrame, seed: int) -> pd.DataFrame:
    pred = pred.copy()
    pred["random"] = np.random.default_rng(seed).random(len(pred))
    pred["combined"] = np.nan
    for _, idx in pred.groupby(["repeat", "horizon"]).groups.items():
        block = pred.loc[idx]
        pred.loc[idx, "combined"] = (
            percentile_rank(block["current_risk"].to_numpy())
            + percentile_rank(block["ens_mean"].to_numpy())
            + percentile_rank(block["ens_sd"].to_numpy())
        ) / 3.0
    return pred


# Scores that are ranks or log-risks, not probabilities (no Brier score).
NON_PROBABILITY_VARIANTS = {
    "current_risk", "ens_sd", "combined", "random",
    "max_risk", "risk_tiebreak", "gb_reg", "blend",  # methods_eval.py
}


def score_block(y: np.ndarray, score: np.ndarray, variant: str, seed: int) -> dict:
    row = {
        "n": len(y),
        "positives": int(y.sum()),
        "pr_auc": float(average_precision_score(y, score)) if y.sum() > 0 else np.nan,
        "roc_auc": float(roc_auc_score(y, score)) if 0 < y.sum() < len(y) else np.nan,
    }
    for fraction in ESCALATION_FRACTIONS:
        row[f"recall_at_{int(fraction * 100)}"] = recall_at_fraction(y, score, fraction, seed)
    is_probability = variant not in NON_PROBABILITY_VARIANTS
    row["brier"] = float(brier_score_loss(y, score)) if is_probability else np.nan
    return row


def compute_metrics(pred: pd.DataFrame, variants: list[str], by: list[str]) -> pd.DataFrame:
    rows = []
    for keys, block in pred.groupby(by):
        keys = keys if isinstance(keys, tuple) else (keys,)
        y = block["y"].to_numpy()
        seed = zlib.crc32(str(keys).encode())
        for variant in variants:
            rows.append(
                {
                    **dict(zip(by, keys)),
                    "variant": variant,
                    **score_block(y, block[variant].to_numpy(), variant, seed),
                }
            )
    return pd.DataFrame(rows)


def nadeau_bengio_ttest(diffs: np.ndarray, test_train_ratio: float) -> tuple[float, float]:
    """Corrected resampled t-test (Nadeau & Bengio 2003; Bouckaert & Frank 2004)."""
    diffs = np.asarray(diffs, dtype=float)
    diffs = diffs[np.isfinite(diffs)]
    j = len(diffs)
    if j < 2:
        return np.nan, np.nan
    var = diffs.var(ddof=1)
    if var == 0:
        return (np.inf if diffs.mean() != 0 else 0.0), (0.0 if diffs.mean() != 0 else 1.0)
    t = diffs.mean() / np.sqrt((1.0 / j + test_train_ratio) * var)
    p = 2 * stats.t.sf(abs(t), df=j - 1)
    return float(t), float(p)


def holm(p_values: pd.Series) -> pd.Series:
    p = p_values.to_numpy(dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    m = np.isfinite(p).sum()
    for rank, idx in enumerate(order):
        if not np.isfinite(p[idx]):
            adjusted[idx] = np.nan
            continue
        running = max(running, min(1.0, (m - rank) * p[idx]))
        adjusted[idx] = running
    return pd.Series(adjusted, index=p_values.index)


def build_comparisons(
    fold_metrics: pd.DataFrame,
    repeat_metrics: pd.DataFrame,
    test_train_ratio: float,
    variants: list[str],
) -> pd.DataFrame:
    rows = []
    for phase, metric, a, b in COMPARISONS:
        if a not in variants or b not in variants:
            continue
        for horizon in fold_metrics["horizon"].unique():
            f = fold_metrics[fold_metrics["horizon"] == horizon].pivot_table(
                index=["repeat", "fold"], columns="variant", values=metric
            )
            r = repeat_metrics[repeat_metrics["horizon"] == horizon].pivot_table(
                index="repeat", columns="variant", values=metric
            )
            diffs = (f[a] - f[b]).to_numpy()
            t, p = nadeau_bengio_ttest(diffs, test_train_ratio)
            pooled_diff = (r[a] - r[b]).to_numpy()
            rows.append(
                {
                    "phase": phase,
                    "metric": metric,
                    "horizon": horizon,
                    "variant_a": a,
                    "variant_b": b,
                    "pooled_mean_a": float(r[a].mean()),
                    "pooled_mean_b": float(r[b].mean()),
                    "pooled_mean_diff": float(pooled_diff.mean()),
                    "repeats_a_better": int((pooled_diff > 0).sum()),
                    "n_repeats": int(len(pooled_diff)),
                    "fold_mean_diff": float(np.nanmean(diffs)),
                    "n_folds": int(np.isfinite(diffs).sum()),
                    "nb_t": t,
                    "nb_p": p,
                }
            )
    out = pd.DataFrame(rows)
    if not out.empty:
        out["nb_p_holm"] = np.nan
        for phase, idx in out.groupby("phase").groups.items():
            out.loc[idx, "nb_p_holm"] = holm(out.loc[idx, "nb_p"])
    return out


def summarize(repeat_metrics: pd.DataFrame) -> pd.DataFrame:
    metric_cols = ["pr_auc", "roc_auc", "recall_at_5", "recall_at_10", "recall_at_20", "brier"]
    grouped = repeat_metrics.groupby(["horizon", "variant"])
    summary = grouped[metric_cols].agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    for metric in ["pr_auc", "recall_at_10"]:
        summary[f"{metric}_p2_5"] = grouped[metric].quantile(0.025)
        summary[f"{metric}_p97_5"] = grouped[metric].quantile(0.975)
    summary["positives"] = grouped["positives"].first()
    summary["n"] = grouped["n"].first()
    return summary.reset_index()


def mean_sd_relationship(pred: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (repeat, horizon), block in pred.groupby(["repeat", "horizon"]):
        rho = stats.spearmanr(block["ens_mean"], block["ens_sd"]).correlation
        k = max(1, int(np.ceil(len(block) * 0.10)))
        top_mean = set(block.nlargest(k, "ens_mean").index)
        top_sd = set(block.nlargest(k, "ens_sd").index)
        rows.append(
            {
                "repeat": repeat,
                "horizon": horizon,
                "spearman_mean_sd": rho,
                "top10_overlap_mean_sd": len(top_mean & top_sd) / k,
            }
        )
    return (
        pd.DataFrame(rows)
        .groupby("horizon")[["spearman_mean_sd", "top10_overlap_mean_sd"]]
        .agg(["mean", "std"])
        .pipe(lambda d: d.set_axis(["_".join(c) for c in d.columns], axis=1))
        .reset_index()
    )


# ------------------------------------------------------------------ main ---


def load(
    label_threshold: float | None, horizons: list[str], path: Path | str = INPUT_PATH
) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df["event_id"] = df["event_id"].astype(str)
    df = df[df["horizon"].isin(horizons)].reset_index(drop=True)
    if label_threshold is not None:
        df["high_risk"] = (df["final_risk"] >= label_threshold).astype(int)
    return df


def main() -> None:
    args = parse_args()
    RESULTS_DIR.mkdir(exist_ok=True)
    improvement = not args.skip_improvement

    df = load(args.label_threshold, args.horizons, args.input)

    base = get_feature_columns(df)
    hist = get_feature_columns(df, include_history=True)
    df, base = sanitize(df, base)
    df, hist = sanitize(df, hist)
    feature_sets = {
        "base": base,
        "no_risk_column": [c for c in base if c != "risk"],
        "no_risk_proxies": drop_risk_proxies(base),
        "hist": hist,
    }
    for name, cols in feature_sets.items():
        print(f"{name}: {len(cols)} features")
    print("risk-proxy-free features:", ", ".join(feature_sets["no_risk_proxies"]))

    depth_order = {"1d": 1, "2d": 2, "3d": 3}
    events = (
        df.assign(depth=df["horizon"].map(depth_order).fillna(0))
        .groupby("event_id")
        .agg(high_risk=("high_risk", "first"), depth=("depth", "max"))
        .reset_index()
    )
    print(
        f"events: {len(events):,}; positives: {int(events['high_risk'].sum())}; "
        f"rows: {len(df):,}"
    )
    print(df.groupby("horizon")["high_risk"].agg(["size", "sum"]))

    jobs = []
    for repeat in range(args.n_repeats):
        seed = args.start_seed + repeat
        folds = assign_folds(events, args.n_folds, seed)
        for fold in range(args.n_folds):
            jobs.append((repeat, fold, seed * 100 + fold, folds))

    results = Parallel(n_jobs=args.n_jobs, backend="loky")(
        delayed(run_fold)(
            repeat,
            fold,
            seed,
            df,
            folds,
            args.horizons,
            feature_sets,
            args.n_bootstraps,
            args.max_iter,
            improvement,
        )
        for repeat, fold, seed, folds in jobs
    )

    pred = pd.concat(results, ignore_index=True)
    pred = add_derived_scores(pred, args.start_seed)

    variants = BASELINE_VARIANTS + (IMPROVEMENT_VARIANTS if improvement else []) + DERIVED_VARIANTS
    repeat_metrics = compute_metrics(pred, variants, ["repeat", "horizon"])
    fold_metrics = compute_metrics(pred, variants, ["repeat", "fold", "horizon"])
    test_train_ratio = 1.0 / (args.n_folds - 1)
    comparisons = build_comparisons(fold_metrics, repeat_metrics, test_train_ratio, variants)
    summary = summarize(repeat_metrics)
    mean_sd = mean_sd_relationship(pred)

    prefix = RESULTS_DIR / args.tag
    pred.drop(columns=["random"]).to_parquet(f"{prefix}_predictions.parquet", index=False)
    repeat_metrics.to_csv(f"{prefix}_repeat_metrics.csv", index=False)
    fold_metrics.to_csv(f"{prefix}_fold_metrics.csv", index=False)
    summary.to_csv(f"{prefix}_summary.csv", index=False)
    comparisons.to_csv(f"{prefix}_comparisons.csv", index=False)
    mean_sd.to_csv(f"{prefix}_mean_sd.csv", index=False)
    if "tuned_params" in pred.columns:
        (
            pred.drop_duplicates(["repeat", "fold", "horizon"])
            .groupby(["horizon", "tuned_params"])
            .size()
            .rename("n_folds")
            .reset_index()
            .to_csv(f"{prefix}_tuned_params.csv", index=False)
        )

    pd.set_option("display.width", 200)
    print(summary[["horizon", "variant", "positives", "pr_auc_mean", "pr_auc_std", "recall_at_10_mean"]].to_string(index=False))
    print(comparisons.to_string(index=False))
    print(mean_sd.to_string(index=False))


if __name__ == "__main__":
    main()
