"""Regression and risk-direction targets, evaluated per docs/protocol_new_targets.md.

Targets (all risks clipped to [CLIP_FLOOR, 0] first):
  R  regression of the label-CDM log10 risk (final_c)
  D  direction: does risk rise (> +0.5 decade) before TCA? plus sensitivity
     targets rise_1 (> +1.0), fall (< -0.5) and a current_c >= -7 subgroup.

Baselines are persistence (latest risk) for R and momentum (recent slope)
for D. Evaluation: 10x5 repeated event-level CV, pooled OOF metrics per
repeat, Nadeau-Bengio corrected t-test on fold differences, Holm per family.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import warnings
import zlib

from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from cv_eval import holm, nadeau_bengio_ttest, sanitize, threadpool_limits
from train_models import EARLY_HORIZONS, get_feature_columns

warnings.filterwarnings("ignore")

INPUT_PATH = Path("data/processed/horizon_snapshots.parquet")
RESULTS_DIR = Path("results")

CLIP_FLOOR = -10.0
HR_THRESHOLD = -6.0
RISE = 0.5
RISE_1 = 1.0
SUBGROUP_FLOOR = -7.0

GB_PARAMS = dict(
    max_iter=200,
    learning_rate=0.05,
    max_leaf_nodes=15,
    min_samples_leaf=20,
    early_stopping=False,
)

REG_VARIANTS = ["persistence", "persistence_bias", "trend_extrap", "gb_delta", "gb_delta_hist"]
DIR_TARGETS = ["rise", "rise_1", "fall", "rise_sub"]
DIR_VARIANTS = ["momentum", "current_risk", "gb_dir", "gb_dir_hist", "random"]

REG_COMPARISONS = [
    ("mse_hr", "gb_delta_hist", "persistence"),
    ("mae", "gb_delta_hist", "persistence"),
    ("mse_hr", "gb_delta", "persistence"),
    ("mae", "gb_delta", "persistence"),
    ("mae", "gb_delta_hist", "gb_delta"),
    ("mae", "persistence_bias", "persistence"),
    ("mae", "trend_extrap", "persistence"),
]
DIR_COMPARISONS = [
    ("rise", "gb_dir_hist", "momentum"),
    ("rise_1", "gb_dir_hist", "momentum"),
    ("fall", "gb_dir_hist", "momentum"),
    ("rise_sub", "gb_dir_hist", "momentum"),
    ("rise", "gb_dir", "momentum"),
    ("rise", "gb_dir_hist", "gb_dir"),
]
# Lower is better for these metrics.
LOWER_IS_BETTER = {"mse_hr", "mae", "rmse", "mae_changed"}


def clip_risk(values) -> np.ndarray:
    values = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float)
    values = np.where(np.isfinite(values), values, CLIP_FLOOR)
    return np.clip(values, CLIP_FLOOR, 0.0)


def add_targets(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["final_c"] = clip_risk(df["final_risk"])
    df["current_c"] = clip_risk(df["risk"])
    df["delta"] = df["final_c"] - df["current_c"]
    df["rise"] = (df["delta"] > RISE).astype(int)
    df["rise_1"] = (df["delta"] > RISE_1).astype(int)
    df["fall"] = (df["delta"] < -RISE).astype(int)
    df["in_subgroup"] = df["current_c"] >= SUBGROUP_FLOOR
    df["slope"] = (
        pd.to_numeric(df["hist_risk_slope_last3"], errors="coerce").fillna(0.0).to_numpy()
    )
    return df


def gb(kind: str, seed: int) -> Pipeline:
    model_cls = HistGradientBoostingRegressor if kind == "reg" else HistGradientBoostingClassifier
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("model", model_cls(random_state=seed, **GB_PARAMS)),
        ]
    )


def assign_folds(events: pd.DataFrame, n_folds: int, seed: int) -> pd.Series:
    bins = np.where(
        events["final_c"] <= CLIP_FLOOR + 1e-9,
        0,
        np.where(events["final_risk"] >= HR_THRESHOLD, 2, 1),
    )
    strata = pd.Series(bins).astype(str).to_numpy() + "_" + events["depth"].astype(str).to_numpy()
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = np.empty(len(events), dtype=int)
    for fold, (_, test_idx) in enumerate(skf.split(events, strata)):
        folds[test_idx] = fold
    return pd.Series(folds, index=events["event_id"].to_numpy())


def run_fold(repeat, fold, seed, df, folds, horizons, base, hist):
    is_test = df["event_id"].map(folds).to_numpy() == fold
    outputs = []
    with threadpool_limits(limits=1):
        for h_index, horizon in enumerate(horizons):
            in_h = (df["horizon"] == horizon).to_numpy()
            train = df[in_h & ~is_test]
            test = df[in_h & is_test]
            if len(test) == 0:
                continue
            s = seed + 1000 * (h_index + 1)
            out = pd.DataFrame(
                {
                    "repeat": repeat,
                    "fold": fold,
                    "horizon": horizon,
                    "event_id": test["event_id"].to_numpy(),
                    "final_risk": test["final_risk"].to_numpy(),
                    "final_c": test["final_c"].to_numpy(),
                    "current_c": test["current_c"].to_numpy(),
                    "delta": test["delta"].to_numpy(),
                    "in_subgroup": test["in_subgroup"].to_numpy(),
                    "slope": test["slope"].to_numpy(),
                }
            )
            for target in ["rise", "rise_1", "fall"]:
                out[f"y_{target}"] = test[target].to_numpy()

            # ---- regression
            cur = test["current_c"].to_numpy()
            out["reg_persistence"] = cur
            out["reg_persistence_bias"] = np.clip(cur + train["delta"].mean(), CLIP_FLOOR, 0)
            out["reg_trend_extrap"] = np.clip(
                cur + test["slope"].to_numpy() * test["time_to_tca"].to_numpy(), CLIP_FLOOR, 0
            )
            for name, cols, off in [("gb_delta", base, 1), ("gb_delta_hist", hist, 2)]:
                m = gb("reg", s + off).fit(train[cols].to_numpy(), train["delta"].to_numpy())
                out[f"reg_{name}"] = np.clip(cur + m.predict(test[cols].to_numpy()), CLIP_FLOOR, 0)

            # ---- direction
            for t_index, target in enumerate(["rise", "rise_1", "fall"]):
                sign = -1.0 if target == "fall" else 1.0
                out[f"{target}_momentum"] = sign * out["slope"]
                out[f"{target}_current_risk"] = -sign * out["current_c"]
                out[f"{target}_random"] = np.random.default_rng(s + 50 + t_index).random(len(out))
                y_train = train[target].to_numpy()
                out[f"{target}_base_rate"] = y_train.mean()
                for name, cols, off in [("gb_dir", base, 10), ("gb_dir_hist", hist, 20)]:
                    if len(np.unique(y_train)) < 2:
                        out[f"{target}_{name}"] = y_train.mean()
                        continue
                    m = gb("clf", s + off + t_index).fit(train[cols].to_numpy(), y_train)
                    out[f"{target}_{name}"] = m.predict_proba(test[cols].to_numpy())[:, 1]
            outputs.append(out)
    print(f"repeat {repeat} fold {fold} done", flush=True)
    return pd.concat(outputs, ignore_index=True)


# --------------------------------------------------------------- metrics ---


def reg_metrics(block: pd.DataFrame, variant: str) -> dict:
    y = block["final_c"].to_numpy()
    p = block[f"reg_{variant}"].to_numpy()
    hr = block["final_risk"].to_numpy() >= HR_THRESHOLD
    changed = block["delta"].to_numpy() != 0
    p_hr = np.maximum(p[hr], HR_THRESHOLD)
    return {
        "n": len(y),
        "n_hr": int(hr.sum()),
        "mse_hr": float(np.mean((block["final_risk"].to_numpy()[hr] - p_hr) ** 2)) if hr.any() else np.nan,
        "mae": float(np.mean(np.abs(y - p))),
        "rmse": float(np.sqrt(np.mean((y - p) ** 2))),
        "mae_changed": float(np.mean(np.abs(y[changed] - p[changed]))) if changed.any() else np.nan,
    }


def dir_metrics(block: pd.DataFrame, target: str, variant: str) -> dict:
    base_target = "rise" if target == "rise_sub" else target
    if target == "rise_sub":
        block = block[block["in_subgroup"]]
    y = block[f"y_{base_target}"].to_numpy()
    score = block[f"{base_target}_{variant}"].to_numpy()
    row = {
        "n": len(y),
        "positives": int(y.sum()),
        "pr_auc": float(average_precision_score(y, score)) if 0 < y.sum() else np.nan,
        "roc_auc": float(roc_auc_score(y, score)) if 0 < y.sum() < len(y) else np.nan,
        "bss": np.nan,
    }
    if variant.startswith("gb_") and len(y):
        ref = np.mean((y - block[f"{base_target}_base_rate"].to_numpy()) ** 2)
        brier = np.mean((y - score) ** 2)
        row["bss"] = float(1 - brier / ref) if ref > 0 else np.nan
    return row


def compute_metrics(pred: pd.DataFrame, by: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    reg_rows, dir_rows = [], []
    for keys, block in pred.groupby(by):
        keys = dict(zip(by, keys if isinstance(keys, tuple) else (keys,)))
        for v in REG_VARIANTS:
            reg_rows.append({**keys, "variant": v, **reg_metrics(block, v)})
        for t in DIR_TARGETS:
            for v in DIR_VARIANTS:
                dir_rows.append({**keys, "target": t, "variant": v, **dir_metrics(block, t, v)})
    return pd.DataFrame(reg_rows), pd.DataFrame(dir_rows)


def compare(fold_df, repeat_df, specs, ratio, family) -> pd.DataFrame:
    rows = []
    for spec in specs:
        if family == "R":
            metric, a, b = spec
            target = "final_c"
            f_sel, r_sel = fold_df, repeat_df
        else:
            target, a, b = spec
            metric = "pr_auc"
            f_sel = fold_df[fold_df["target"] == target]
            r_sel = repeat_df[repeat_df["target"] == target]
        for horizon in f_sel["horizon"].unique():
            f = f_sel[f_sel["horizon"] == horizon].pivot_table(
                index=["repeat", "fold"], columns="variant", values=metric
            )
            r = r_sel[r_sel["horizon"] == horizon].pivot_table(
                index="repeat", columns="variant", values=metric
            )
            sign = -1.0 if metric in LOWER_IS_BETTER else 1.0
            # Improvement of a over b, positive = a better.
            diffs = sign * (f[a] - f[b]).to_numpy()
            t, p = nadeau_bengio_ttest(diffs, ratio)
            rdiff = sign * (r[a] - r[b]).to_numpy()
            rows.append(
                {
                    "family": family,
                    "target": target,
                    "metric": metric,
                    "horizon": horizon,
                    "variant_a": a,
                    "variant_b": b,
                    "pooled_mean_a": float(r[a].mean()),
                    "pooled_mean_b": float(r[b].mean()),
                    "improvement_a_over_b": float(rdiff.mean()),
                    "improvement_p2_5": float(np.quantile(rdiff, 0.025)),
                    "improvement_p97_5": float(np.quantile(rdiff, 0.975)),
                    "repeats_a_better": int((rdiff > 0).sum()),
                    "n_repeats": len(rdiff),
                    "n_folds": int(np.isfinite(diffs).sum()),
                    "nb_t": t,
                    "nb_p": p,
                }
            )
    out = pd.DataFrame(rows)
    out["nb_p_holm"] = holm(out["nb_p"])
    out["ml_adds_value"] = (out["nb_p_holm"] < 0.05) & (out["improvement_a_over_b"] > 0) & (
        out["repeats_a_better"] >= 9
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--n-repeats", type=int, default=10)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--start-seed", type=int, default=2026)
    parser.add_argument("--n-jobs", type=int, default=os.cpu_count() or 2)
    parser.add_argument("--tag", default="nt")
    args = parser.parse_args()

    df = pd.read_parquet(INPUT_PATH)
    df["event_id"] = df["event_id"].astype(str)
    df = df[df["horizon"].isin(EARLY_HORIZONS)].reset_index(drop=True)
    base = get_feature_columns(df)
    hist = get_feature_columns(df, include_history=True)
    df, base = sanitize(df, base)
    df, hist = sanitize(df, hist)
    df = add_targets(df)
    print(f"base: {len(base)} features, hist: {len(hist)} features")

    depth = df["horizon"].map({"1d": 1, "2d": 2, "3d": 3}).fillna(0)
    events = (
        df.assign(depth=depth)
        .groupby("event_id")
        .agg(final_c=("final_c", "first"), final_risk=("final_risk", "first"), depth=("depth", "max"))
        .reset_index()
    )
    print(f"events: {len(events):,}, rows: {len(df):,}")
    print(
        df.groupby("horizon").agg(
            n=("event_id", "size"),
            n_hr=("final_risk", lambda x: int((x >= HR_THRESHOLD).sum())),
            rise=("rise", "sum"),
            rise_1=("rise_1", "sum"),
            fall=("fall", "sum"),
            sub_n=("in_subgroup", "sum"),
            sub_rise=("rise", lambda x: int(x[df.loc[x.index, "in_subgroup"]].sum())),
        )
    )

    jobs = []
    for repeat in range(args.n_repeats):
        seed = args.start_seed + repeat
        folds = assign_folds(events, args.n_folds, seed)
        jobs += [(repeat, fold, seed * 100 + fold, folds) for fold in range(args.n_folds)]
    results = Parallel(n_jobs=args.n_jobs, backend="loky")(
        delayed(run_fold)(r, f, s, df, folds, EARLY_HORIZONS, base, hist) for r, f, s, folds in jobs
    )
    pred = pd.concat(results, ignore_index=True)

    reg_rep, dir_rep = compute_metrics(pred, ["repeat", "horizon"])
    reg_fold, dir_fold = compute_metrics(pred, ["repeat", "fold", "horizon"])
    ratio = 1.0 / (args.n_folds - 1)
    comparisons = pd.concat(
        [
            compare(reg_fold, reg_rep, REG_COMPARISONS, ratio, "R"),
            compare(dir_fold, dir_rep, DIR_COMPARISONS, ratio, "D"),
        ],
        ignore_index=True,
    )

    reg_summary = (
        reg_rep.groupby(["horizon", "variant"])[["n", "n_hr", "mse_hr", "mae", "rmse", "mae_changed"]]
        .mean()
        .reset_index()
    )
    dir_summary = (
        dir_rep.groupby(["target", "horizon", "variant"])[["n", "positives", "pr_auc", "roc_auc", "bss"]]
        .mean()
        .reset_index()
    )

    prefix = RESULTS_DIR / args.tag
    pred.to_parquet(f"{prefix}_predictions.parquet", index=False)
    reg_rep.to_csv(f"{prefix}_reg_repeat_metrics.csv", index=False)
    dir_rep.to_csv(f"{prefix}_dir_repeat_metrics.csv", index=False)
    reg_fold.to_csv(f"{prefix}_reg_fold_metrics.csv", index=False)
    dir_fold.to_csv(f"{prefix}_dir_fold_metrics.csv", index=False)
    reg_summary.to_csv(f"{prefix}_reg_summary.csv", index=False)
    dir_summary.to_csv(f"{prefix}_dir_summary.csv", index=False)
    comparisons.to_csv(f"{prefix}_comparisons.csv", index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(reg_summary.to_string(index=False))
    print(dir_summary.to_string(index=False))
    print(comparisons.to_string(index=False))


if __name__ == "__main__":
    main()
