from pathlib import Path

import numpy as np
import pandas as pd


RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
RESULTS_DIR = Path("results")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Label definition (leakage-safe, mirrors the ESA Kelvins test protocol):
# the label CDM is the last pre-TCA CDM, and it must lie strictly less than
# LABEL_MAX_DAYS_BEFORE_TCA days before TCA. Events whose last pre-TCA CDM is
# further out have no valid label and are excluded.
#
# Input snapshots:
# "early" = earliest pre-TCA CDM, kept only if it is at least
#           LABEL_MAX_DAYS_BEFORE_TCA days before TCA.
# "3d"/"2d"/"1d" = closest CDM at or before that many days before TCA. Events
#           with no such CDM are excluded at that horizon (no fallback).
# "final" = the label CDM itself; written for diagnostics only, never used
#           as a model input.
# Because every input snapshot has time_to_tca >= LABEL_MAX_DAYS_BEFORE_TCA and
# every label CDM has time_to_tca < LABEL_MAX_DAYS_BEFORE_TCA, the label CDM can
# never be the input CDM. assert_no_label_leakage() enforces this.
LABEL_MAX_DAYS_BEFORE_TCA = 1.0
INPUT_HORIZONS = ["early", "3d", "2d", "1d"]

HORIZONS = {
    "early": None,
    "3d": 3.0,
    "2d": 2.0,
    "1d": 1.0,
    "final": 0.0,
}

# ESA risk is log10(probability), so -5 means 10^-5.
HIGH_RISK_THRESHOLD_LOG10 = -5.0

POST_TCA_DIAGNOSTICS_PATH = RESULTS_DIR / "horizon_post_tca_diagnostics.csv"


def find_file(name_part: str) -> Path:
    matches = sorted(RAW_DIR.glob(f"*{name_part}*"))

    if not matches:
        raise FileNotFoundError(f"No file containing '{name_part}' found in {RAW_DIR}")

    return matches[0]


def load_table(path: Path) -> pd.DataFrame:
    if path.suffix == ".csv":
        return pd.read_csv(path)

    if path.suffix == ".zip":
        return pd.read_csv(path, compression="zip")

    raise ValueError(f"Unsupported file type: {path}")


def validate_columns(df: pd.DataFrame) -> None:
    required = {"event_id", "time_to_tca", "risk"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    print("Required columns found: event_id, time_to_tca, risk")


def clean_base_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["event_id"] = df["event_id"].astype(str)
    df["time_to_tca"] = pd.to_numeric(df["time_to_tca"], errors="coerce")
    df["risk"] = pd.to_numeric(df["risk"], errors="coerce")

    df = df.dropna(subset=["event_id", "time_to_tca", "risk"])

    return df


def pre_tca_rows(event_df: pd.DataFrame) -> pd.DataFrame:
    return event_df[event_df["time_to_tca"] >= 0].copy()


def event_has_pre_tca_row(event_df: pd.DataFrame) -> bool:
    return bool((event_df["time_to_tca"] >= 0).any())


def select_final_row(event_df: pd.DataFrame) -> pd.Series | None:
    """Label CDM: the last pre-TCA CDM. None if the event has no pre-TCA CDM."""
    candidate_df = pre_tca_rows(event_df)
    if candidate_df.empty:
        return None
    return candidate_df.sort_values("time_to_tca", ascending=True).iloc[0]


def select_early_row(event_df: pd.DataFrame) -> pd.Series | None:
    candidate_df = pre_tca_rows(event_df)
    if candidate_df.empty:
        return None
    row = candidate_df.sort_values("time_to_tca", ascending=False).iloc[0]
    if row["time_to_tca"] < LABEL_MAX_DAYS_BEFORE_TCA:
        return None
    return row


def select_requested_horizon_row(
    event_df: pd.DataFrame,
    requested_days: float,
) -> pd.Series | None:
    """Closest CDM at or before `requested_days` before TCA, or None.

    There is no fallback: an event that has no CDM that far out is excluded at
    this horizon instead of silently using a later CDM.
    """
    if requested_days < LABEL_MAX_DAYS_BEFORE_TCA:
        raise ValueError(
            "Input horizons must be at least LABEL_MAX_DAYS_BEFORE_TCA days "
            "before TCA, otherwise the input could be the label CDM."
        )

    candidate_df = pre_tca_rows(event_df)
    eligible = candidate_df[candidate_df["time_to_tca"] >= requested_days]

    if eligible.empty:
        return None

    return eligible.sort_values("time_to_tca", ascending=True).iloc[0]


def select_horizon_row(
    event_df: pd.DataFrame,
    horizon_name: str,
    requested_days: float | None,
) -> pd.Series | None:
    if horizon_name == "early":
        return select_early_row(event_df)

    if horizon_name == "final":
        return select_final_row(event_df)

    if requested_days is None:
        raise ValueError(f"Requested days cannot be None for horizon {horizon_name}")

    return select_requested_horizon_row(event_df, requested_days)


def get_final_event_risk(train: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for event_id, event_df in train.groupby("event_id"):
        final_row = select_final_row(event_df)

        if final_row is None:
            rows.append(
                {
                    "event_id": str(event_id),
                    "final_risk": np.nan,
                    "final_time_to_tca": np.nan,
                    "label_eligible": False,
                }
            )
            continue

        rows.append(
            {
                "event_id": str(event_id),
                "final_risk": final_row["risk"],
                "final_time_to_tca": final_row["time_to_tca"],
                "label_eligible": bool(
                    final_row["time_to_tca"] < LABEL_MAX_DAYS_BEFORE_TCA
                ),
            }
        )

    final_risk = pd.DataFrame(rows)

    final_risk["high_risk"] = (
        final_risk["final_risk"] >= HIGH_RISK_THRESHOLD_LOG10
    ).astype(int)

    return final_risk


def _slope(times_before_tca: np.ndarray, values: np.ndarray) -> float:
    """Slope of value per day of elapsed time (time runs toward TCA)."""
    mask = np.isfinite(values) & np.isfinite(times_before_tca)
    if mask.sum() < 2:
        return np.nan
    elapsed = -times_before_tca[mask]
    if np.ptp(elapsed) == 0:
        return np.nan
    return float(np.polyfit(elapsed, values[mask], 1)[0])


def _safe_ratio(current: float, first: float) -> float:
    if not np.isfinite(current) or not np.isfinite(first) or first == 0:
        return np.nan
    return float(current / first)


def history_features(history: pd.DataFrame) -> dict:
    """CDM-history (trend) features from CDMs available at the snapshot.

    `history` must contain only CDMs at or before the snapshot CDM in time
    (time_to_tca >= snapshot time_to_tca), ordered oldest first; its last row
    is the snapshot CDM.
    """
    tta = history["time_to_tca"].to_numpy(dtype=float)
    n = len(history)
    span = float(tta[0] - tta[-1])
    last3 = history.iloc[-3:]

    def col(name: str) -> np.ndarray:
        if name not in history.columns:
            return np.full(n, np.nan)
        return pd.to_numeric(history[name], errors="coerce").to_numpy(dtype=float)

    def delta(values: np.ndarray) -> float:
        return float(values[-1] - values[-2]) if n >= 2 else np.nan

    risk = col("risk")
    miss = col("miss_distance")
    mahal = col("mahalanobis_distance")
    last3_tta = last3["time_to_tca"].to_numpy(dtype=float)

    output = {
        "hist_n_cdms": float(n),
        "hist_span_days": span,
        "hist_update_rate_per_day": (n - 1) / span if span > 0 else np.nan,
        "hist_risk_delta": delta(risk),
        "hist_risk_slope_last3": _slope(last3_tta, risk[-3:]),
        "hist_risk_change_from_first": float(risk[-1] - risk[0]),
        "hist_miss_distance_delta": delta(miss),
        "hist_miss_distance_slope_last3": _slope(last3_tta, miss[-3:]),
        "hist_mahalanobis_delta": delta(mahal),
    }

    for obj in ("t", "c"):
        for axis in ("r", "t", "n"):
            values = col(f"{obj}_sigma_{axis}")
            output[f"hist_sigma_{obj}_{axis}_ratio_to_first"] = _safe_ratio(
                values[-1], values[0]
            )

    return output


def build_horizon_snapshots(
    train: pd.DataFrame,
    final_risk: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    eligible_events = set(
        final_risk.loc[final_risk["label_eligible"], "event_id"].astype(str)
    )

    for event_id, event_df in train.groupby("event_id"):
        if str(event_id) not in eligible_events:
            continue

        ordered = pre_tca_rows(event_df).sort_values("time_to_tca", ascending=False)

        for horizon_name, requested_days in HORIZONS.items():
            selected_row = select_horizon_row(
                event_df=event_df,
                horizon_name=horizon_name,
                requested_days=requested_days,
            )

            if selected_row is None:
                continue

            row = selected_row.copy()
            history = ordered[ordered["time_to_tca"] >= selected_row["time_to_tca"]]
            for key, value in history_features(history).items():
                row[key] = value

            row["event_id"] = str(event_id)
            row["horizon"] = horizon_name
            row["requested_horizon_days"] = (
                np.nan if requested_days is None else requested_days
            )
            row["meets_requested_horizon"] = True
            row["is_horizon_fallback"] = False
            row["event_has_pre_tca_row"] = True
            row["selected_row_is_post_tca"] = bool(row["time_to_tca"] < 0)

            rows.append(row)

    snapshots = pd.DataFrame(rows).reset_index(drop=True)
    snapshots = snapshots.merge(
        final_risk.drop(columns=["label_eligible"]), on="event_id", how="left"
    )

    assert_no_label_leakage(snapshots)

    return snapshots


def assert_no_label_leakage(snapshots: pd.DataFrame) -> None:
    """Fail if any input snapshot could be (or come after) the label CDM."""
    inputs = snapshots[snapshots["horizon"].isin(INPUT_HORIZONS)]

    if inputs.empty:
        return

    bad = inputs[
        ~(inputs["time_to_tca"] > inputs["final_time_to_tca"])
        | (inputs["time_to_tca"] < LABEL_MAX_DAYS_BEFORE_TCA)
        | ~(inputs["final_time_to_tca"] < LABEL_MAX_DAYS_BEFORE_TCA)
    ]

    if not bad.empty:
        raise AssertionError(
            f"{len(bad)} input snapshot(s) are not strictly earlier than the "
            "label CDM or violate the label window."
        )


def build_post_tca_diagnostics(snapshots: pd.DataFrame) -> pd.DataFrame:
    diagnostics = (
        snapshots.groupby("horizon")
        .agg(
            rows=("event_id", "count"),
            unique_events=("event_id", "nunique"),
            post_tca_rows=("selected_row_is_post_tca", "sum"),
            fallback_rows=("is_horizon_fallback", "sum"),
            events_without_pre_tca=(
                "event_has_pre_tca_row",
                lambda x: int((~x.astype(bool)).sum()),
            ),
            min_time_to_tca=("time_to_tca", "min"),
            median_time_to_tca=("time_to_tca", "median"),
            max_time_to_tca=("time_to_tca", "max"),
        )
        .reset_index()
    )

    diagnostics["percent_post_tca_rows"] = (
        diagnostics["post_tca_rows"] / diagnostics["rows"] * 100.0
    )
    diagnostics["percent_events_without_pre_tca"] = (
        diagnostics["events_without_pre_tca"] / diagnostics["rows"] * 100.0
    )

    return diagnostics


def print_horizon_summary(snapshots: pd.DataFrame) -> None:
    print("\nHorizon snapshot counts:")
    print(snapshots["horizon"].value_counts().sort_index())

    print("\nHorizon timing summary:")
    summary = (
        snapshots.groupby("horizon")
        .agg(
            rows=("event_id", "count"),
            unique_events=("event_id", "nunique"),
            median_time_to_tca=("time_to_tca", "median"),
            min_time_to_tca=("time_to_tca", "min"),
            max_time_to_tca=("time_to_tca", "max"),
            percent_meeting_requested_horizon=(
                "meets_requested_horizon",
                lambda x: float(x.mean() * 100),
            ),
            percent_fallback_rows=(
                "is_horizon_fallback",
                lambda x: float(x.mean() * 100),
            ),
        )
        .reset_index()
    )

    print(summary.to_string(index=False))


def main() -> None:
    train_path = find_file("train")
    train = load_table(train_path)

    print(f"Loaded train data from {train_path}")
    print(f"Rows: {len(train):,}")
    print(f"Columns: {len(train.columns):,}")

    validate_columns(train)

    train = clean_base_columns(train)

    final_risk = get_final_event_risk(train)
    snapshots = build_horizon_snapshots(train, final_risk)
    post_tca_diagnostics = build_post_tca_diagnostics(snapshots)

    final_risk.to_csv(PROCESSED_DIR / "event_labels.csv", index=False)
    snapshots.to_parquet(PROCESSED_DIR / "horizon_snapshots.parquet", index=False)
    post_tca_diagnostics.to_csv(POST_TCA_DIAGNOSTICS_PATH, index=False)

    print("\nWrote:")
    print(PROCESSED_DIR / "event_labels.csv")
    print(PROCESSED_DIR / "horizon_snapshots.parquet")
    print(POST_TCA_DIAGNOSTICS_PATH)

    eligible = final_risk[final_risk["label_eligible"]]
    print("\nLabel eligibility:")
    print(
        f"{len(eligible):,} of {len(final_risk):,} events have a label CDM "
        f"< {LABEL_MAX_DAYS_BEFORE_TCA:g} day before TCA"
    )
    print("\nEvent label summary (eligible events):")
    print(eligible["high_risk"].value_counts(normalize=True).rename("rate"))
    print(eligible["high_risk"].value_counts().rename("count"))

    print_horizon_summary(snapshots)

    print("\nPost-TCA selected-row diagnostics:")
    print(post_tca_diagnostics.to_string(index=False))


if __name__ == "__main__":
    main()
