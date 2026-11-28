import numpy as np
import pandas as pd

import new_targets_eval as nt


def _snap(risk, final_risk, slope=np.nan):
    return pd.DataFrame(
        {"risk": risk, "final_risk": final_risk, "hist_risk_slope_last3": slope}
    )


def test_clip_risk_floors_esa_sentinel_and_nan():
    out = nt.clip_risk([-30.0, np.nan, -4.2, 0.5])
    assert out.tolist() == [nt.CLIP_FLOOR, nt.CLIP_FLOOR, -4.2, 0.0]


def test_direction_targets_use_clipped_delta():
    df = nt.add_targets(
        _snap(
            risk=[-30.0, -8.0, -5.0, -6.0],
            final_risk=[-30.0, -7.2, -6.0, -4.5],
        )
    )
    # -30 -> -30 is no change once both are floored at -10.
    assert df["delta"].round(6).tolist() == [0.0, 0.8, -1.0, 1.5]
    assert df["rise"].tolist() == [0, 1, 0, 1]
    assert df["rise_1"].tolist() == [0, 0, 0, 1]
    assert df["fall"].tolist() == [0, 0, 1, 0]
    assert df["in_subgroup"].tolist() == [False, False, True, True]


def test_missing_slope_becomes_zero():
    df = nt.add_targets(_snap([-6.0], [-6.0], slope=np.nan))
    assert df["slope"].tolist() == [0.0]


def test_mse_hr_follows_esa_definition():
    block = pd.DataFrame(
        {
            "final_risk": [-5.0, -7.0, -30.0],
            "final_c": nt.clip_risk([-5.0, -7.0, -30.0]),
            "delta": [1.0, 0.0, 0.0],
            "reg_x": [-9.0, -7.0, -10.0],
        }
    )
    m = nt.reg_metrics(block, "x")
    # Only the -5 event is high risk; its prediction is clipped up to -6.
    assert m["n_hr"] == 1
    assert m["mse_hr"] == 1.0


def test_folds_are_event_level_and_cover_all_events():
    events = pd.DataFrame(
        {
            "event_id": [str(i) for i in range(50)],
            "final_c": np.r_[np.full(20, -10.0), np.full(20, -8.0), np.full(10, -5.0)],
            "final_risk": np.r_[np.full(20, -30.0), np.full(20, -8.0), np.full(10, -5.0)],
            "depth": np.tile([1, 3], 25),
        }
    )
    folds = nt.assign_folds(events, 5, seed=0)
    assert folds.index.is_unique
    assert sorted(folds.unique()) == [0, 1, 2, 3, 4]
