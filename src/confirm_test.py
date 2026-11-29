"""Confirmation on the ESA held-out test labels (docs/protocol_confirm_test.md).

Trains once per horizon on all leak-free training snapshots and scores the
ESA Kelvins test events (inputs >= 2 days before TCA, label CDM < 1 day).

Analysis A (primary): fall (de-escalation) in elevated events, gb_dir_hist vs
current risk, 2d horizon, paired bootstrap CI on the PR-AUC difference.
Analysis B (secondary): the paper's binary high-risk task, GB vs current risk.

Inputs: data/raw/test_data.csv, data/raw/test_data_private.csv,
data/processed/horizon_snapshots.parquet.
Outputs: results/confirm_test_fall.csv, results/confirm_test_highrisk.csv,
results/confirm_test_population.csv.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from cv_eval import build_gb, current_risk_score
from new_targets_eval import SUBGROUP_FLOOR, add_targets, gb
from preprocess import HORIZONS, history_features, pre_tca_rows, select_horizon_row
from train_models import get_feature_columns

RAW = Path("data/raw")
TRAIN_PATH = Path("data/processed/horizon_snapshots.parquet")
RESULTS = Path("results")
TEST_HORIZONS = ["2d", "3d", "early"]
SEED = 2026
N_BOOT = 10_000
# Distinct exit status for "inputs missing, nothing computed": run_all.py
# reports it as SKIPPED so stale results/confirm_test_*.csv are not mistaken
# for a fresh run.
SKIP_EXIT_CODE = 3


def build_test_snapshots(
    inputs: pd.DataFrame, labels: pd.DataFrame, include_post_tca_labels: bool = False
) -> pd.DataFrame:
    inputs = inputs.copy()
    inputs["event_id"] = inputs["event_id"].astype(str)
    inputs["time_to_tca"] = pd.to_numeric(inputs["time_to_tca"], errors="coerce")
    inputs["risk"] = pd.to_numeric(inputs["risk"], errors="coerce")
    inputs = inputs.dropna(subset=["time_to_tca", "risk"])
    labels = labels[["event_id", "time_to_tca", "true_risk"]].copy()
    labels["event_id"] = labels["event_id"].astype(str)
    labels = labels.rename(columns={"true_risk": "final_risk", "time_to_tca": "final_time_to_tca"})
    assert (labels["final_time_to_tca"] < 1.0).all()
    if not include_post_tca_labels:
        # Deviation 1: training labels are the last *pre-TCA* CDM.
        labels = labels[labels["final_time_to_tca"] >= 0]

    rows = []
    for event_id, event_df in inputs.groupby("event_id"):
        ordered = pre_tca_rows(event_df).sort_values("time_to_tca", ascending=False)
        for horizon in TEST_HORIZONS:
            row = select_horizon_row(event_df, horizon, HORIZONS[horizon])
            if row is None:
                continue
            row = row.copy()
            history = ordered[ordered["time_to_tca"] >= row["time_to_tca"]]
            for key, value in history_features(history).items():
                row[key] = value
            row["event_id"] = str(event_id)
            row["horizon"] = horizon
            rows.append(row)
    snaps = pd.DataFrame(rows).reset_index(drop=True).merge(labels, on="event_id", how="inner")
    assert (snaps["time_to_tca"] >= 2.0).all()
    assert (snaps["time_to_tca"] > snaps["final_time_to_tca"]).all()
    snaps["high_risk"] = (snaps["final_risk"] >= -5).astype(int)
    return snaps


def prepare(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    x = df.reindex(columns=cols).apply(pd.to_numeric, errors="coerce")
    return x.replace([np.inf, -np.inf], np.nan).clip(-1e30, 1e30).to_numpy()


def train_columns(train: pd.DataFrame, include_history: bool) -> list[str]:
    cols = get_feature_columns(train, include_history=include_history)
    x = train[cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    return [c for c in cols if x[c].isna().mean() < 0.99 and x[c].nunique(dropna=True) > 1]


def recall_top(y: np.ndarray, s: np.ndarray, frac: float = 0.10) -> float:
    k = max(1, int(np.ceil(frac * len(y))))
    rng = np.random.default_rng(0)
    order = np.lexsort((rng.random(len(s)), -s))
    return float(y[order[:k]].sum() / max(1, y.sum()))


METRICS = {"pr_auc": average_precision_score, "roc_auc": roc_auc_score, "recall_at_10": recall_top}


def paired_bootstrap(y, a, b, metric, n_boot=N_BOOT, seed=SEED) -> tuple[float, float, float]:
    fn = METRICS[metric]
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yy = y[idx]
        if yy.min() == yy.max():
            continue
        diffs.append(fn(yy, a[idx]) - fn(yy, b[idx]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(fn(y, a) - fn(y, b)), float(lo), float(hi)


def score_block(y, gb_score, base_score, metrics) -> dict:
    out = {"n": int(len(y)), "positives": int(y.sum()), "base_rate": float(y.mean())}
    if y.sum() == 0 or y.sum() == len(y):
        return out
    for m in metrics:
        out[f"gb_{m}"] = float(METRICS[m](y, gb_score))
        out[f"current_{m}"] = float(METRICS[m](y, base_score))
        d, lo, hi = paired_bootstrap(y, gb_score, base_score, m)
        out[f"diff_{m}"], out[f"diff_{m}_lo"], out[f"diff_{m}_hi"] = d, lo, hi
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--include-post-tca-labels", action="store_true")
    args = parser.parse_args()
    suffix = "_with_post_tca" if args.include_post_tca_labels else ""
    if not (RAW / "test_data.csv").exists() or not (RAW / "test_data_private.csv").exists():
        print(
            "SKIPPED: ESA test files not in data/raw/ (see data/README.md). "
            "results/confirm_test_*.csv were NOT regenerated.",
            file=sys.stderr,
        )
        sys.exit(SKIP_EXIT_CODE)
    train_all = pd.read_parquet(TRAIN_PATH)
    train_all["event_id"] = train_all["event_id"].astype(str)
    test = build_test_snapshots(
        pd.read_csv(RAW / "test_data.csv"), pd.read_csv(RAW / "test_data_private.csv"),
        include_post_tca_labels=args.include_post_tca_labels,
    )
    base_cols = train_columns(train_all, include_history=False)
    hist_cols = train_columns(train_all, include_history=True)
    print(f"test snapshots: {len(test):,} rows, {test.event_id.nunique():,} events")

    pop, fall_rows, hr_rows = [], [], []
    for horizon in TEST_HORIZONS:
        tr = add_targets(train_all[train_all["horizon"] == horizon].reset_index(drop=True))
        te = add_targets(test[test["horizon"] == horizon].reset_index(drop=True))
        for name, d in [("train", tr), ("test", te)]:
            sub = d[d["in_subgroup"]]
            pop.append(
                dict(horizon=horizon, set=name, n=len(d), hr5=int((d.final_risk >= -5).sum()),
                     hr6=int((d.final_risk >= -6).sum()), fall=int(d.fall.sum()),
                     sub_n=len(sub), sub_fall=int(sub.fall.sum()),
                     median_time_to_tca=float(d.time_to_tca.median()))
            )

        # ---- Analysis A: fall
        m = gb("clf", SEED).fit(prepare(tr, hist_cols), tr["fall"].to_numpy())
        te["fall_gb"] = m.predict_proba(prepare(te, hist_cols))[:, 1]
        te["fall_cur"] = te["current_c"]
        for pop_name, block in [("subgroup", te[te["in_subgroup"]]), ("all", te)]:
            r = score_block(block["fall"].to_numpy(), block["fall_gb"].to_numpy(),
                            block["fall_cur"].to_numpy(), ["pr_auc", "roc_auc"])
            fall_rows.append(dict(horizon=horizon, population=pop_name,
                                  primary=(horizon == "2d" and pop_name == "subgroup"), **r))

        # ---- Analysis B: binary high risk
        for thr in [-5.0, -6.0]:
            y_tr = (tr["final_risk"] >= thr).astype(int).to_numpy()
            y_te = (te["final_risk"] >= thr).astype(int).to_numpy()
            model = build_gb(SEED, 150).fit(prepare(tr, base_cols), y_tr)
            s_gb = model.predict_proba(prepare(te, base_cols))[:, 1]
            r = score_block(y_te, s_gb, current_risk_score(te), ["pr_auc", "roc_auc", "recall_at_10"])
            hr_rows.append(dict(horizon=horizon, threshold=thr, underpowered=r["positives"] < 10, **r))
        print(f"{horizon} done", flush=True)

    RESULTS.mkdir(exist_ok=True)
    pd.set_option("display.width", 250)
    for name, rows in [("population", pop), ("fall", fall_rows), ("highrisk", hr_rows)]:
        df = pd.DataFrame(rows)
        df.to_csv(RESULTS / f"confirm_test_{name}{suffix}.csv", index=False)
        print(f"\n== {name}\n" + df.round(3).to_string(index=False))

    primary = next(r for r in fall_rows if r["primary"])
    verdict = "CONFIRMED" if primary.get("diff_pr_auc_lo", -1) > 0 else "NOT CONFIRMED"
    print(f"\nPrimary (fall, 2d, subgroup current >= {SUBGROUP_FLOOR}): {verdict}")


if __name__ == "__main__":
    main()
