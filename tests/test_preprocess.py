from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from preprocess import (
    INPUT_HORIZONS,
    LABEL_MAX_DAYS_BEFORE_TCA,
    assert_no_label_leakage,
    build_horizon_snapshots,
    build_post_tca_diagnostics,
    get_final_event_risk,
    select_final_row,
    select_requested_horizon_row,
)


def test_final_row_prefers_pre_tca_when_available() -> None:
    event_df = pd.DataFrame(
        {
            "event_id": ["a", "a", "a"],
            "time_to_tca": [2.0, 0.2, -0.1],
            "risk": [-7.0, -6.0, -4.0],
        }
    )

    final_row = select_final_row(event_df)

    assert final_row["time_to_tca"] == 0.2
    assert final_row["risk"] == -6.0


def test_requested_horizon_has_no_fallback() -> None:
    event_df = pd.DataFrame(
        {
            "event_id": ["a", "a"],
            "time_to_tca": [1.5, 0.2],
            "risk": [-7.0, -6.0],
        }
    )

    assert select_requested_horizon_row(event_df, requested_days=3.0) is None
    assert select_requested_horizon_row(event_df, requested_days=1.0)["time_to_tca"] == 1.5


def test_requested_horizon_below_label_window_is_rejected() -> None:
    event_df = pd.DataFrame({"event_id": ["a"], "time_to_tca": [0.5], "risk": [-6.0]})

    with pytest.raises(ValueError):
        select_requested_horizon_row(event_df, requested_days=0.5)


def _events(spec: dict[str, list[tuple[float, float]]]) -> pd.DataFrame:
    rows = []
    for event_id, cdms in spec.items():
        for time_to_tca, risk in cdms:
            rows.append(
                {
                    "event_id": event_id,
                    "time_to_tca": time_to_tca,
                    "risk": risk,
                    "miss_distance": 1000.0 + 100 * time_to_tca,
                    "c_sigma_r": 10.0 * (1 + time_to_tca),
                }
            )
    return pd.DataFrame(rows)


def test_label_cdm_is_never_an_input_snapshot() -> None:
    train = _events(
        {
            # Normal event: inputs at 3.5 / 2.2 / 1.4 days, label at 0.3 days.
            "ok": [(3.5, -7.0), (2.2, -6.5), (1.4, -6.0), (0.3, -4.0)],
            # Last CDM is 2.5 days out: old pipeline used it as both the 1d/2d
            # input and the label. Must be dropped entirely.
            "far": [(4.0, -6.0), (2.5, -4.0)],
            # Last CDM at 1.2 days: label window not met.
            "edge": [(1.5, -6.0), (1.2, -4.5)],
            # Only CDMs inside the label window: no valid input.
            "late": [(0.8, -6.0), (0.5, -4.0)],
            # Post-TCA CDM must not become the label.
            "post": [(2.1, -7.0), (0.4, -6.5), (-0.1, -3.0)],
        }
    )

    final_risk = get_final_event_risk(train)
    snapshots = build_horizon_snapshots(train, final_risk)
    inputs = snapshots[snapshots["horizon"].isin(INPUT_HORIZONS)]

    assert set(inputs["event_id"]) == {"ok", "post"}
    assert (inputs["time_to_tca"] > inputs["final_time_to_tca"]).all()
    assert (inputs["time_to_tca"] >= LABEL_MAX_DAYS_BEFORE_TCA).all()
    assert (inputs["final_time_to_tca"] < LABEL_MAX_DAYS_BEFORE_TCA).all()

    ok = inputs[inputs["event_id"] == "ok"].set_index("horizon")["time_to_tca"]
    assert ok.to_dict() == {"early": 3.5, "3d": 3.5, "2d": 2.2, "1d": 1.4}

    post = snapshots[snapshots["event_id"] == "post"].iloc[0]
    assert post["final_time_to_tca"] == 0.4
    assert post["high_risk"] == 0

    assert set(snapshots[snapshots["event_id"] == "post"]["horizon"]) == {
        "early",
        "2d",
        "1d",
        "final",
    }


def test_history_features_only_use_past_cdms() -> None:
    train = _events({"ok": [(3.5, -7.0), (2.2, -6.5), (1.4, -6.0), (0.3, -4.0)]})
    snapshots = build_horizon_snapshots(train, get_final_event_risk(train))
    one_day = snapshots[snapshots["horizon"] == "1d"].iloc[0]
    three_day = snapshots[snapshots["horizon"] == "3d"].iloc[0]

    assert one_day["hist_n_cdms"] == 3
    assert one_day["hist_risk_delta"] == pytest.approx(0.5)
    assert one_day["hist_risk_change_from_first"] == pytest.approx(1.0)
    assert three_day["hist_n_cdms"] == 1
    assert np.isnan(three_day["hist_risk_delta"])


def test_assert_no_label_leakage_rejects_label_as_input() -> None:
    snapshots = pd.DataFrame(
        {
            "event_id": ["a"],
            "horizon": ["2d"],
            "time_to_tca": [2.5],
            "final_time_to_tca": [2.5],
        }
    )

    with pytest.raises(AssertionError):
        assert_no_label_leakage(snapshots)


SNAPSHOT_PATH = Path(__file__).resolve().parents[1] / "data/processed/horizon_snapshots.parquet"


@pytest.mark.skipif(not SNAPSHOT_PATH.exists(), reason="processed data not built")
def test_processed_snapshots_have_no_label_leakage() -> None:
    snapshots = pd.read_parquet(SNAPSHOT_PATH)
    assert_no_label_leakage(snapshots)
    inputs = snapshots[snapshots["horizon"].isin(INPUT_HORIZONS)]
    assert (inputs["time_to_tca"] > inputs["final_time_to_tca"]).all()


def test_post_tca_diagnostics_count_selected_post_tca_rows() -> None:
    snapshots = pd.DataFrame(
        {
            "event_id": ["a", "b", "c"],
            "horizon": ["1d", "1d", "1d"],
            "time_to_tca": [1.2, -0.1, 0.5],
            "selected_row_is_post_tca": [False, True, False],
            "is_horizon_fallback": [False, True, False],
            "event_has_pre_tca_row": [True, False, True],
        }
    )

    diagnostics = build_post_tca_diagnostics(snapshots)
    row = diagnostics.iloc[0]

    assert row["rows"] == 3
    assert row["post_tca_rows"] == 1
    assert row["fallback_rows"] == 1
    assert row["events_without_pre_tca"] == 1
    assert row["percent_post_tca_rows"] == pytest.approx(100 / 3)


def test_legacy_construction_reproduces_the_leak() -> None:
    from legacy_protocol import build_legacy_snapshots

    train = _events(
        {
            # Last CDM 2.5 days out: legacy 1d and 2d inputs are the label row.
            "far": [(4.0, -6.0), (2.5, -4.0)],
            "ok": [(3.5, -7.0), (2.2, -6.5), (1.4, -6.0), (0.3, -4.0)],
        }
    )

    legacy = build_legacy_snapshots(train).set_index(["event_id", "horizon"])

    assert legacy.loc[("far", "1d"), "input_is_label_row"]
    assert legacy.loc[("far", "2d"), "input_is_label_row"]
    assert legacy.loc[("far", "1d"), "risk"] == legacy.loc[("far", "1d"), "final_risk"]
    assert not legacy.loc[("ok", "1d"), "input_is_label_row"]

    # The fixed construction drops the leaky event entirely.
    fixed = build_horizon_snapshots(train, get_final_event_risk(train))
    assert "far" not in set(fixed["event_id"])
