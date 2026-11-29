"""Method search under the leakage-free CV (no held-out data is read here).

Purpose: try alternative model families / objectives / features against the
current reference (`gb`) and the `current_risk` baseline, using exactly the
same event-level folds as src/cv_eval.py (same seeds, same stratification).

Every candidate below was fixed before the first run and every one is
reported; none of them is tuned on the test folds. Comparisons use the
Nadeau-Bengio corrected t-test on fold-level differences with Holm correction
across ALL candidate comparisons of a run (selection-aware).

Candidates
----------
current_risk   snapshot CDM `risk` (baseline)
gb             reference HistGradientBoosting, single-CDM features (as cv_eval)
lr_risk        logistic regression on risk + time_to_tca only
lr_traj        L2 logistic regression on a small risk-trajectory feature set
gb_mono        gb with monotone-increasing constraint on risk-type columns
gb_seq         gb + richer CDM-sequence features (see sequence_features)
gb_aux         gb trained on an auxiliary, lower threshold (label - 1 decade)
               to get more positives; scored on the real label
gb_reg         gradient-boosted regressor on final log-risk, used as a ranker
gb_reg_strong  gb with fixed stronger regularisation (min leaf 40, l2 1.0)
blend          mean percentile rank of current_risk and gb
blend_aux      mean percentile rank of current_risk and gb_aux

Sequence features only use CDMs with time_to_tca >= the snapshot CDM's
time_to_tca, i.e. data available at prediction time; see
`assert_sequence_is_causal`.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import zlib

from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from cv_eval import (
    assign_folds,
    current_risk_score,
    fit_predict,
    holm,
    load,
    nadeau_bengio_ttest,
    sanitize,
    score_block,
    threadpool_limits,
)
from preprocess import clean_base_columns, find_file, load_table
from train_models import EARLY_HORIZONS, get_feature_columns

RESULTS_DIR = Path("results")

CANDIDATES = [
    "lr_risk",
    "lr_traj",
    "gb_mono",
    "gb_seq",
    "gb_aux",
    "gb_reg",
    "gb_reg_strong",
    "blend",
    "blend_aux",
]
ROUND2_CANDIDATES = [
    "gb_cw10",
    "gb_seq_cw10",
    "gb_seq_strong",
    "lgb_rank",
    "lr_seq",
    "blend_seq",
]
VARIANTS = ["current_risk", "gb"] + CANDIDATES

LR_SEQ_FEATURES = [
    "risk_filled",
    "time_to_tca",
    "seq_risk_max",
    "seq_risk_min",
    "seq_risk_mean",
    "seq_risk_std",
    "seq_risk_mean_last3",
    "seq_risk_slope_all",
    "seq_risk_extrap_tca",
    "seq_risk_n_up",
    "seq_risk_n_down",
    "seq_risk_frac_floor",
]

MONOTONE_UP = {"risk", "max_risk_estimate"}
MONOTONE_DOWN = {"miss_distance", "mahalanobis_distance"}

TRAJ_FEATURES = [
    "risk_filled",
    "max_risk_estimate",
    "time_to_tca",
    "seq_risk_max",
    "seq_risk_mean_last3",
    "seq_risk_slope_all",
    "seq_risk_extrap_tca",
    "seq_log_miss",
    "seq_log_miss_slope_all",
    "seq_n_cdms",
]


# ---------------------------------------------------------- sequence feats ---


def _slope(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 2 or np.ptp(x[m]) == 0:
        return np.nan
    return float(np.polyfit(x[m], y[m], 1)[0])


def sequence_features(history: pd.DataFrame) -> dict:
    """Features over all CDMs up to (and including) the snapshot CDM."""
    tta = history["time_to_tca"].to_numpy(dtype=float)
    risk = pd.to_numeric(history["risk"], errors="coerce").to_numpy(dtype=float)
    risk = np.clip(np.where(np.isfinite(risk), risk, -30.0), -30, 0)
    miss = pd.to_numeric(history.get("miss_distance"), errors="coerce").to_numpy(dtype=float)
    log_miss = np.log10(np.clip(miss, 1.0, None))
    elapsed = -tta
    slope = _slope(elapsed, risk)
    # Linear extrapolation of log-risk to TCA (time remaining = tta[-1]).
    extrap = risk[-1] + (slope * tta[-1] if np.isfinite(slope) else 0.0)
    return {
        "seq_n_cdms": float(len(history)),
        "seq_risk_max": float(risk.max()),
        "seq_risk_min": float(risk.min()),
        "seq_risk_mean": float(risk.mean()),
        "seq_risk_std": float(risk.std()) if len(risk) > 1 else 0.0,
        "seq_risk_mean_last3": float(risk[-3:].mean()),
        "seq_risk_slope_all": slope,
        "seq_risk_extrap_tca": float(np.clip(extrap, -30, 0)),
        "seq_risk_n_up": float((np.diff(risk) > 0).sum()),
        "seq_risk_n_down": float((np.diff(risk) < 0).sum()),
        "seq_risk_frac_floor": float((risk <= -29.9).mean()),
        "seq_log_miss": float(log_miss[-1]),
        "seq_log_miss_min": float(np.nanmin(log_miss)) if np.isfinite(log_miss).any() else np.nan,
        "seq_log_miss_slope_all": _slope(elapsed, log_miss),
    }


def build_sequence_table(snapshots: pd.DataFrame) -> pd.DataFrame:
    raw = clean_base_columns(load_table(find_file("train")))
    raw["event_id"] = raw["event_id"].astype(str)
    raw = raw[raw["time_to_tca"] >= 0]
    groups = {k: g.sort_values("time_to_tca", ascending=False) for k, g in raw.groupby("event_id")}
    rows = []
    for idx, snap in snapshots[["event_id", "time_to_tca"]].iterrows():
        g = groups[snap["event_id"]]
        history = g[g["time_to_tca"] >= snap["time_to_tca"]]
        assert_sequence_is_causal(history, snap["time_to_tca"])
        rows.append({"event_id": snap["event_id"], "horizon": snapshots.at[idx, "horizon"], **sequence_features(history)})
    return pd.DataFrame(rows)


def assert_sequence_is_causal(history: pd.DataFrame, snapshot_tta: float) -> None:
    if len(history) == 0:
        raise AssertionError("empty history: snapshot CDM missing from raw data")
    if (history["time_to_tca"] < snapshot_tta).any():
        raise AssertionError("sequence uses CDMs after the snapshot")
    if not np.isclose(history["time_to_tca"].iloc[-1], snapshot_tta):
        raise AssertionError("last history CDM is not the snapshot CDM")


# ----------------------------------------------------------------- models ---


def lr_predict(x_train, y_train, x_test, seed) -> np.ndarray:
    model = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(C=1.0, max_iter=2000, random_state=seed)),
        ]
    )
    model.fit(x_train, y_train)
    return model.predict_proba(x_test)[:, 1]


def gb_reg_predict(x_train, target, x_test, seed, max_iter) -> np.ndarray:
    model = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                HistGradientBoostingRegressor(
                    max_iter=max_iter, learning_rate=0.05, max_leaf_nodes=31, random_state=seed
                ),
            ),
        ]
    )
    model.fit(x_train, target)
    return model.predict(x_test)


def monotone_vector(cols: list[str]) -> list[int]:
    return [1 if c in MONOTONE_UP else -1 if c in MONOTONE_DOWN else 0 for c in cols]


def gb_custom(x_train, y_train, x_test, seed, max_iter, pos_weight=None, **kw) -> np.ndarray:
    model = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                HistGradientBoostingClassifier(
                    max_iter=max_iter, learning_rate=0.05, max_leaf_nodes=kw.pop("max_leaf_nodes", 31),
                    random_state=seed, **kw,
                ),
            ),
        ]
    )
    fit_kw = {}
    if pos_weight is not None:
        fit_kw["model__sample_weight"] = np.where(y_train == 1, pos_weight, 1.0)
    model.fit(x_train, y_train, **fit_kw)
    return model.predict_proba(x_test)[:, 1]


def lgb_rank_predict(x_train, y_train, x_test, seed, max_iter) -> np.ndarray:
    import lightgbm as lgb

    model = lgb.LGBMRanker(
        objective="lambdarank",
        n_estimators=max_iter,
        learning_rate=0.05,
        num_leaves=31,
        random_state=seed,
        n_jobs=1,
        verbose=-1,
        # One query holding the whole training fold; truncation at the full
        # list so the objective is a global ranking loss.
        lambdarank_truncation_level=len(y_train),
        label_gain=[0, 1],
    )
    model.fit(x_train, y_train, group=[len(y_train)])
    return model.predict(x_test)


def run_fold(repeat, fold, seed, df, folds, horizons, fs, max_iter, threshold, aux_offset, round_=1):
    is_test = df["event_id"].map(folds).to_numpy() == fold
    outs = []
    with threadpool_limits(limits=1):
        for h_index, horizon in enumerate(horizons):
            in_h = (df["horizon"] == horizon).to_numpy()
            train, test = df[in_h & ~is_test], df[in_h & is_test]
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
                    "current_risk": current_risk_score(test),
                }
            )
            X = lambda d, c: d[c].to_numpy()
            base, seq = fs["base"], fs["seq"]
            # Same seed as cv_eval's `gb`, so this column reproduces it.
            out["gb"] = fit_predict(X(train, base), y_train, X(test, base), h_seed, max_iter)
            out["lr_risk"] = lr_predict(X(train, fs["lr_risk"]), y_train, X(test, fs["lr_risk"]), h_seed)
            out["lr_traj"] = lr_predict(X(train, fs["traj"]), y_train, X(test, fs["traj"]), h_seed)
            out["gb_mono"] = gb_custom(
                X(train, base), y_train, X(test, base), h_seed, max_iter,
                monotonic_cst=monotone_vector(base),
            )
            out["gb_seq"] = gb_custom(X(train, seq), y_train, X(test, seq), h_seed, max_iter)
            y_aux = (train["final_risk"].to_numpy() >= threshold - aux_offset).astype(int)
            out["gb_aux"] = gb_custom(X(train, base), y_aux, X(test, base), h_seed, max_iter)
            target = np.clip(train["final_risk"].fillna(-30).to_numpy(), -30, 0)
            out["gb_reg"] = gb_reg_predict(X(train, base), target, X(test, base), h_seed, max_iter)
            out["gb_reg_strong"] = gb_custom(
                X(train, base), y_train, X(test, base), h_seed, max_iter,
                min_samples_leaf=40, l2_regularization=1.0, max_leaf_nodes=15,
            )
            if round_ == 2:
                out["gb_cw10"] = gb_custom(X(train, base), y_train, X(test, base), h_seed, max_iter, pos_weight=10.0)
                out["gb_seq_cw10"] = gb_custom(X(train, seq), y_train, X(test, seq), h_seed, max_iter, pos_weight=10.0)
                out["gb_seq_strong"] = gb_custom(
                    X(train, seq), y_train, X(test, seq), h_seed, max_iter,
                    min_samples_leaf=40, l2_regularization=1.0, max_leaf_nodes=15,
                )
                xs_tr = SimpleImputer(strategy="median").fit(X(train, seq))
                out["lgb_rank"] = lgb_rank_predict(
                    xs_tr.transform(X(train, seq)), y_train, xs_tr.transform(X(test, seq)), h_seed, max_iter
                )
                out["lr_seq"] = lr_predict(X(train, fs["lr_seq"]), y_train, X(test, fs["lr_seq"]), h_seed)
            outs.append(out)
    print(f"repeat {repeat} fold {fold} done", flush=True)
    return pd.concat(outs, ignore_index=True) if outs else pd.DataFrame()


def add_blends(pred: pd.DataFrame) -> pd.DataFrame:
    """Rank blends within each (repeat, horizon) OOF block (no labels used)."""
    pred = pred.copy()
    pairs = {"blend": ("current_risk", "gb"), "blend_aux": ("current_risk", "gb_aux")}
    if "gb_seq" in pred.columns:
        pairs["blend_seq"] = ("current_risk", "gb_seq")
    for col, (a, b) in pairs.items():
        pred[col] = np.nan
        for _, idx in pred.groupby(["repeat", "horizon"]).groups.items():
            blk = pred.loc[idx]
            pred.loc[idx, col] = (stats.rankdata(blk[a]) + stats.rankdata(blk[b])) / (2 * len(blk))
    return pred


def metrics(pred, by):
    rows = []
    for keys, blk in pred.groupby(by):
        keys = keys if isinstance(keys, tuple) else (keys,)
        seed = zlib.crc32(str(keys).encode())
        y = blk["y"].to_numpy()
        for v in VARIANTS:
            # Brier only meaningful for calibrated probabilities; score_block decides.
            variant_kind = v if v in {"gb", "lr_risk", "lr_traj", "gb_mono", "gb_seq", "gb_reg_strong", "lr_seq", "gb_seq_strong"} else "combined"
            rows.append({**dict(zip(by, keys)), "variant": v, **score_block(y, blk[v].to_numpy(), variant_kind, seed)})
    return pd.DataFrame(rows)


def comparisons(fold_m, repeat_m, ratio):
    rows = []
    for metric in ["pr_auc", "recall_at_10"]:
        for horizon in fold_m["horizon"].unique():
            f = fold_m[fold_m["horizon"] == horizon].pivot_table(index=["repeat", "fold"], columns="variant", values=metric)
            r = repeat_m[repeat_m["horizon"] == horizon].pivot_table(index="repeat", columns="variant", values=metric)
            for ref in ["gb", "current_risk"]:
                for cand in CANDIDATES + (["gb"] if ref == "current_risk" else []):
                    d = (f[cand] - f[ref]).to_numpy()
                    t, p = nadeau_bengio_ttest(d, ratio)
                    rows.append(
                        {
                            "metric": metric, "horizon": horizon, "candidate": cand, "reference": ref,
                            "fold_mean_cand": float(f[cand].mean()), "fold_mean_ref": float(f[ref].mean()),
                            "fold_mean_diff": float(np.nanmean(d)),
                            "pooled_mean_cand": float(r[cand].mean()), "pooled_mean_ref": float(r[ref].mean()),
                            "folds_cand_better": int((d > 0).sum()), "n_folds": int(np.isfinite(d).sum()),
                            "nb_t": t, "nb_p": p,
                        }
                    )
    out = pd.DataFrame(rows)
    out["nb_p_holm"] = np.nan
    for _, idx in out.groupby("metric").groups.items():
        out.loc[idx, "nb_p_holm"] = holm(out.loc[idx, "nb_p"])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n-repeats", type=int, default=10)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--max-iter", type=int, default=150)
    ap.add_argument("--start-seed", type=int, default=42)
    ap.add_argument("--label-threshold", type=float, default=None)
    ap.add_argument("--aux-offset", type=float, default=1.0)
    ap.add_argument("--horizons", nargs="+", default=EARLY_HORIZONS)
    ap.add_argument("--n-jobs", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--tag", default="ms")
    ap.add_argument("--round", type=int, default=1, choices=[1, 2])
    args = ap.parse_args()
    threshold = -5.0 if args.label_threshold is None else args.label_threshold

    df = load(args.label_threshold, args.horizons)
    seq_path = Path("data/processed/sequence_features.parquet")
    if seq_path.exists():
        seq_tab = pd.read_parquet(seq_path)
    else:
        seq_tab = build_sequence_table(load(None, EARLY_HORIZONS))
        seq_tab.to_parquet(seq_path, index=False)
    df = df.merge(seq_tab, on=["event_id", "horizon"], how="left", validate="one_to_one")

    base = get_feature_columns(df.drop(columns=[c for c in df.columns if c.startswith("seq_")]))
    df, base = sanitize(df, base)
    seq_cols = [c for c in df.columns if c.startswith("seq_")]
    df, seq = sanitize(df, base + seq_cols)
    fs = {
        "base": base,
        "seq": seq,
        "lr_risk": ["risk_filled", "time_to_tca"],
        "traj": [c for c in TRAJ_FEATURES if c in df.columns],
        "lr_seq": LR_SEQ_FEATURES,
    }
    # cv_eval's gb sees median-imputed raw risk; only the LR inputs use the
    # -30 floor fill (the same fill current_risk_score uses).
    df["risk_filled"] = current_risk_score(df)
    for k, v in fs.items():
        print(k, len(v))
    if args.label_threshold is not None:
        df["high_risk"] = (df["final_risk"] >= args.label_threshold).astype(int)
    print(df.groupby("horizon")["high_risk"].agg(["size", "sum"]))

    depth_order = {"1d": 1, "2d": 2, "3d": 3}
    events = (
        df.assign(depth=df["horizon"].map(depth_order).fillna(0))
        .groupby("event_id").agg(high_risk=("high_risk", "first"), depth=("depth", "max")).reset_index()
    )
    jobs = []
    for repeat in range(args.n_repeats):
        seed = args.start_seed + repeat
        folds = assign_folds(events, args.n_folds, seed)
        for fold in range(args.n_folds):
            jobs.append((repeat, fold, seed * 100 + fold, folds))
    res = Parallel(n_jobs=args.n_jobs, backend="loky")(
        delayed(run_fold)(r, f, s, df, fo, args.horizons, fs, args.max_iter, threshold, args.aux_offset, args.round)
        for r, f, s, fo in jobs
    )
    global CANDIDATES, VARIANTS
    if args.round == 2:
        CANDIDATES = CANDIDATES + ROUND2_CANDIDATES
        VARIANTS = VARIANTS + ROUND2_CANDIDATES
    pred = add_blends(pd.concat(res, ignore_index=True))
    rm = metrics(pred, ["repeat", "horizon"])
    fm = metrics(pred, ["repeat", "fold", "horizon"])
    comp = comparisons(fm, rm, 1.0 / (args.n_folds - 1))
    prefix = RESULTS_DIR / args.tag
    pred.to_parquet(f"{prefix}_predictions.parquet", index=False)
    rm.to_csv(f"{prefix}_repeat_metrics.csv", index=False)
    fm.to_csv(f"{prefix}_fold_metrics.csv", index=False)
    comp.to_csv(f"{prefix}_comparisons.csv", index=False)
    pd.set_option("display.width", 250)
    print(fm.groupby(["horizon", "variant"])[["pr_auc", "recall_at_10"]].mean().unstack(0).round(3).to_string())
    print(comp.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
