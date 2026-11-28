"""Rebuild the legacy (leaky) horizon construction for the leakage audit.

Versions up to v0.3.0-rc1 built snapshots like this:

* label = final pre-TCA CDM, with no constraint on how close it is to TCA,
* h-day input = closest CDM at least h days before TCA, or, if none, the
  earliest CDM (fallback).

When an event's last CDM is >= h days before TCA, the h-day input and the
label are the same row. This module reproduces that construction exactly so
the paper can measure (a) how often it happens and (b) how much it inflates
the reported metrics under the same cross-validation as the leak-free task.
It is kept only for that audit; never train on its output for real results.

Outputs:
  data/processed/horizon_snapshots_legacy.parquet
  results/leakage_audit.csv
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from preprocess import HIGH_RISK_THRESHOLD_LOG10, INPUT_HORIZONS, clean_base_columns, find_file, load_table

PROCESSED_DIR = Path("data/processed")
RESULTS_DIR = Path("results")
OUTPUT_PATH = PROCESSED_DIR / "horizon_snapshots_legacy.parquet"
AUDIT_PATH = RESULTS_DIR / "leakage_audit.csv"

LEGACY_HORIZON_DAYS = {"early": None, "3d": 3.0, "2d": 2.0, "1d": 1.0}


def _candidates(event_df: pd.DataFrame) -> pd.DataFrame:
    pre = event_df[event_df["time_to_tca"] >= 0]
    return pre if len(pre) else event_df


def build_legacy_snapshots(train: pd.DataFrame) -> pd.DataFrame:
    """Reproduce the pre-fix construction, flagging rows where input == label."""
    rows = []
    for event_id, event_df in train.groupby("event_id"):
        cand = _candidates(event_df).sort_values("time_to_tca")
        label_row = cand.iloc[0]
        earliest = cand.iloc[-1]
        for horizon, days in LEGACY_HORIZON_DAYS.items():
            if days is None:
                row, fallback = earliest, False
            else:
                eligible = cand[cand["time_to_tca"] >= days]
                row, fallback = (eligible.iloc[0], False) if len(eligible) else (earliest, True)
            out = row.copy()
            out["event_id"] = str(event_id)
            out["horizon"] = horizon
            out["is_horizon_fallback"] = fallback
            out["input_is_label_row"] = bool(row.name == label_row.name)
            out["final_risk"] = label_row["risk"]
            out["final_time_to_tca"] = label_row["time_to_tca"]
            rows.append(out)
    snapshots = pd.DataFrame(rows).reset_index(drop=True)
    snapshots["high_risk"] = (snapshots["final_risk"] >= HIGH_RISK_THRESHOLD_LOG10).astype(int)
    return snapshots


def leakage_audit(snapshots: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for horizon in INPUT_HORIZONS:
        block = snapshots[snapshots["horizon"] == horizon]
        pos = block[block["high_risk"] == 1]
        rows.append(
            {
                "horizon": horizon,
                "events": len(block),
                "high_risk_events": len(pos),
                "input_is_label_row_all": float(block["input_is_label_row"].mean()),
                "input_is_label_row_high_risk": float(pos["input_is_label_row"].mean()),
                "fallback_rows": int(block["is_horizon_fallback"].sum()),
                "fallback_rows_high_risk": int(pos["is_horizon_fallback"].sum()),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    train = clean_base_columns(load_table(find_file("train")))
    snapshots = build_legacy_snapshots(train)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    snapshots.to_parquet(OUTPUT_PATH, index=False)
    audit = leakage_audit(snapshots)
    audit.to_csv(AUDIT_PATH, index=False)
    print(audit.to_string(index=False))
    print("Wrote", OUTPUT_PATH, "and", AUDIT_PATH)


if __name__ == "__main__":
    main()
