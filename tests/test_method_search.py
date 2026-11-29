import numpy as np
import pandas as pd
import pytest

from method_search import assert_sequence_is_causal, monotone_vector, sequence_features


def _history(tta, risk):
    return pd.DataFrame({"time_to_tca": tta, "risk": risk, "miss_distance": [1000.0] * len(tta)})


def test_sequence_features_use_only_given_history():
    h = _history([5.0, 4.0, 3.0], [-10.0, -8.0, -6.0])
    f = sequence_features(h)
    assert f["seq_n_cdms"] == 3
    assert f["seq_risk_max"] == -6.0
    assert f["seq_risk_slope_all"] == pytest.approx(2.0)
    # Extrapolate -6 by slope 2/day over the 3 days left, clipped at 0.
    assert f["seq_risk_extrap_tca"] == pytest.approx(0.0, abs=1e-9)
    assert f["seq_risk_n_up"] == 2 and f["seq_risk_n_down"] == 0


def test_single_cdm_has_no_slope():
    f = sequence_features(_history([6.0], [-12.0]))
    assert np.isnan(f["seq_risk_slope_all"])
    assert f["seq_risk_extrap_tca"] == -12.0


def test_causality_guard_rejects_future_cdms():
    h = _history([5.0, 4.0, 1.5], [-10.0, -8.0, -4.0])
    with pytest.raises(AssertionError):
        assert_sequence_is_causal(h, 4.0)
    assert_sequence_is_causal(h.iloc[:2], 4.0)


def test_monotone_vector():
    assert monotone_vector(["risk", "miss_distance", "x"]) == [1, -1, 0]
