"""Alternative methods for the high-risk task (docs/protocol_methods.md).

Same leak-free snapshots, folds and metrics as cv_eval.py. Candidates:
max_risk, risk_tiebreak, logit_small, gb_mono, gb_aux6, gb_reg, blend.

Outputs: results/methods_{summary,comparisons,fold_metrics,repeat_metrics}.csv
and, with --heldout, results/methods_heldout.csv.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import warnings

from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from cv_eval import (
    EARLY_HORIZONS,
    INPUT_PATH,
    assign_folds,
    build_gb,
    compute_metrics,
    current_risk_score,
    holm,
    load,
    nadeau_bengio_ttest,
    percentile_rank,
    sanitize,
    summarize,
)
from new_targets_eval import clip_risk
from train_models import get_feature_columns

try:
    from threadpoolctl import threadpool_limits
except ImportError:  # pragma: no cover
    from contextlib import nullcontext as threadpool_limits  # type: ignore

RESULTS_DIR = Path("results")
MAX_ITER = 150
REFERENCES = ["current_risk", "gb"]
CANDIDATES = ["max_risk", "risk_tiebreak", "logit_small", "gb_mono", "gb_aux6", "gb_reg", "blend"]
SMALL_FEATURES = [
    "risk_c", "max_risk_estimate", "log_max_risk_scaling", "log_miss_distance",
    "mahalanobis_distance", "time_to_tca", "hist_risk_slope_last3",
]
AUX_THRESHOLD = -6.0


def add_small_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    num = lambda c: pd.to_numeric(df[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
    df["risk_c"] = current_risk_score(df)
    df["log_max_risk_scaling"] = np.log10(num("max_risk_scaling").clip(lower=1e-6))
    df["log_miss_distance"] = np.log10(num("miss_distance").clip(lower=1e-3))
    for c in SMALL_FEATURES:
        df[c] = pd.to_numeric(df[c], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return df


def max_risk_score(df: pd.DataFrame) -> np.ndarray:
    return pd.to_numeric(df["max_risk_estimate"], errors="coerce").fillna(-30.0).to_numpy()


def tiebreak_score(df: pd.DataFrame) -> np.ndarray:
    return current_risk_score(df) + 1e-3 * percentile_rank(max_risk_score(df))


def logit_small() -> Pipeline:
    return Pipeline([
        ("scale", StandardScaler()),
        ("model", LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)),
    ])


def gb_mono(seed: int, cols: list[str]) -> Pipeline:
    cst = [1 if c in ("risk", "max_risk_estimate") else 0 for c in cols]
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", HistGradientBoostingClassifier(
            max_iter=MAX_ITER, learning_rate=0.05, max_leaf_nodes=31,
            monotonic_cst=cst, random_state=seed)),
    ])


def gb_reg(seed: int) -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", HistGradientBoostingRegressor(
            max_iter=MAX_ITER, learning_rate=0.05, max_leaf_nodes=31, random_state=seed)),
    ])


def fit_score(train: pd.DataFrame, test: pd.DataFrame, cols: list[str], seed: int) -> dict:
    """All model-based scores for one train/test split (one horizon)."""
    xtr, xte = train[cols].to_numpy(), test[cols].to_numpy()
    y = train["high_risk"].to_numpy()
    y6 = (train["final_risk"] >= AUX_THRESHOLD).astype(int).to_numpy()
    out = {}
    out["gb"] = build_gb(seed, MAX_ITER).fit(xtr, y).predict_proba(xte)[:, 1]
    out["gb_mono"] = gb_mono(seed + 1, cols).fit(xtr, y).predict_proba(xte)[:, 1]
    out["gb_aux6"] = build_gb(seed + 2, MAX_ITER).fit(xtr, y6).predict_proba(xte)[:, 1]
    out["gb_reg"] = gb_reg(seed + 3).fit(xtr, clip_risk(train["final_risk"])).predict(xte)
    out["logit_small"] = (
        logit_small().fit(train[SMALL_FEATURES].to_numpy(), y)
        .predict_proba(test[SMALL_FEATURES].to_numpy())[:, 1]
    )
    out["current_risk"] = current_risk_score(test)
    out["max_risk"] = max_risk_score(test)
    out["risk_tiebreak"] = tiebreak_score(test)
    return out


def run_fold(repeat, fold, seed, df, folds, horizons, cols):
    is_test = df["event_id"].map(folds).to_numpy() == fold
    outs = []
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for h_index, horizon in enumerate(horizons):
            in_h = (df["horizon"] == horizon).to_numpy()
            train, test = df[in_h & ~is_test], df[in_h & is_test]
            if len(test) == 0 or train["high_risk"].nunique() < 2:
                continue
            scores = fit_score(train, test, cols, seed + 1000 * (h_index + 1))
            outs.append(pd.DataFrame({
                "repeat": repeat, "fold": fold, "horizon": horizon,
                "event_id": test["event_id"].to_numpy(), "y": test["high_risk"].to_numpy(),
                **scores,
            }))
    return pd.concat(outs, ignore_index=True) if outs else pd.DataFrame()


def add_blend(pred: pd.DataFrame) -> pd.DataFrame:
    pred = pred.copy()
    pred["blend"] = np.nan
    for _, idx in pred.groupby(["repeat", "horizon"]).groups.items():
        b = pred.loc[idx]
        pred.loc[idx, "blend"] = (
            percentile_rank(b["current_risk"].to_numpy()) + percentile_rank(b["gb_aux6"].to_numpy())
        ) / 2.0
    return pred


def comparisons(fold_m: pd.DataFrame, rep_m: pd.DataFrame, ratio: float) -> pd.DataFrame:
    rows = []
    for a in CANDIDATES:
        for b in REFERENCES:
            for h in fold_m["horizon"].unique():
                f = fold_m[fold_m.horizon == h].pivot_table(index=["repeat", "fold"], columns="variant", values="pr_auc")
                r = rep_m[rep_m.horizon == h].pivot_table(index="repeat", columns="variant", values="pr_auc")
                d = (f[a] - f[b]).to_numpy()
                t, p = nadeau_bengio_ttest(d, ratio)
                pd_ = (r[a] - r[b]).to_numpy()
                rows.append(dict(horizon=h, variant_a=a, variant_b=b,
                                 pooled_a=float(r[a].mean()), pooled_b=float(r[b].mean()),
                                 pooled_diff=float(pd_.mean()), repeats_a_better=int((pd_ > 0).sum()),
                                 fold_mean_a=float(f[a].mean()), fold_mean_b=float(f[b].mean()),
                                 nb_t=t, nb_p=p))
    out = pd.DataFrame(rows)
    out["nb_p_holm"] = holm(out["nb_p"])
    return out


def heldout(best: str, train_all: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    from confirm_test import RAW, build_test_snapshots, paired_bootstrap
    from sklearn.metrics import average_precision_score

    test = build_test_snapshots(pd.read_csv(RAW / "test_data.csv"), pd.read_csv(RAW / "test_data_private.csv"))
    test = add_small_features(test)
    rows = []
    for h in ["2d", "3d", "early"]:
        tr = train_all[train_all.horizon == h].reset_index(drop=True)
        te = test[test.horizon == h].reset_index(drop=True)
        te_x = te.reindex(columns=cols).apply(pd.to_numeric, errors="coerce")
        te_x = te_x.replace([np.inf, -np.inf], np.nan).clip(-1e30, 1e30)
        te = pd.concat([te.drop(columns=[c for c in cols if c in te.columns]), te_x], axis=1)
        s = fit_score(tr, te, cols, 2026)
        if best == "blend":
            s["blend"] = (percentile_rank(s["current_risk"]) + percentile_rank(s["gb_aux6"])) / 2.0
        y = te["high_risk"].to_numpy()
        for ref in REFERENCES:
            d, lo, hi = paired_bootstrap(y, s[best], s[ref], "pr_auc")
            rows.append(dict(horizon=h, candidate=best, reference=ref, n=len(y), positives=int(y.sum()),
                             candidate_pr_auc=float(average_precision_score(y, s[best])),
                             reference_pr_auc=float(average_precision_score(y, s[ref])),
                             diff=d, diff_lo=lo, diff_hi=hi))
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-repeats", type=int, default=10)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--start-seed", type=int, default=42)
    ap.add_argument("--n-jobs", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--heldout", action="store_true", help="also run the exploratory held-out check")
    args = ap.parse_args()

    df = load(None, EARLY_HORIZONS, INPUT_PATH)
    df, cols = sanitize(df, get_feature_columns(df))
    df = add_small_features(df)
    depth = {"1d": 1, "2d": 2, "3d": 3}
    events = (df.assign(depth=df["horizon"].map(depth).fillna(0)).groupby("event_id")
              .agg(high_risk=("high_risk", "first"), depth=("depth", "max")).reset_index())

    jobs = []
    for repeat in range(args.n_repeats):
        seed = args.start_seed + repeat
        folds = assign_folds(events, args.n_folds, seed)
        jobs += [(repeat, fold, seed * 100 + fold, folds) for fold in range(args.n_folds)]
    parts = Parallel(n_jobs=args.n_jobs, backend="loky")(
        delayed(run_fold)(r, f, s, df, fo, EARLY_HORIZONS, cols) for r, f, s, fo in jobs)
    pred = add_blend(pd.concat(parts, ignore_index=True))

    variants = REFERENCES + CANDIDATES
    rep_m = compute_metrics(pred, variants, ["repeat", "horizon"])
    fold_m = compute_metrics(pred, variants, ["repeat", "fold", "horizon"])
    comp = comparisons(fold_m, rep_m, 1.0 / (args.n_folds - 1))
    summary = summarize(rep_m)
    fm = fold_m.groupby(["horizon", "variant"]).pr_auc.mean().rename("pr_auc_fold_mean").reset_index()
    summary = summary.merge(fm, on=["horizon", "variant"])

    RESULTS_DIR.mkdir(exist_ok=True)
    rep_m.to_csv(RESULTS_DIR / "methods_repeat_metrics.csv", index=False)
    fold_m.to_csv(RESULTS_DIR / "methods_fold_metrics.csv", index=False)
    summary.to_csv(RESULTS_DIR / "methods_summary.csv", index=False)
    comp.to_csv(RESULTS_DIR / "methods_comparisons.csv", index=False)

    pd.set_option("display.width", 220)
    print(summary.pivot_table(index="variant", columns="horizon", values="pr_auc_mean").round(3))
    print(summary.pivot_table(index="variant", columns="horizon", values="pr_auc_fold_mean").round(3))
    print(comp.round(4).to_string(index=False))

    cand_means = summary[summary.variant.isin(CANDIDATES)].groupby("variant").pr_auc_mean.mean()
    best = cand_means.idxmax()
    print(f"\nbest candidate by mean pooled PR-AUC over horizons: {best} ({cand_means.max():.3f})")
    if args.heldout:
        ho = heldout(best, df, cols)
        ho.to_csv(RESULTS_DIR / "methods_heldout.csv", index=False)
        print(ho.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
