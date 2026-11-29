import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from confirm_test import build_test_snapshots  # noqa: E402


def _inputs():
    rows = []
    for event_id, times in {"a": [6.0, 3.5, 2.2], "b": [2.5, 2.1]}.items():
        for t in times:
            rows.append({"event_id": event_id, "time_to_tca": t, "risk": -6.0 + 0.1 * t})
    return pd.DataFrame(rows)


def _labels():
    return pd.DataFrame(
        {"event_id": ["a", "b"], "time_to_tca": [0.4, -0.02], "true_risk": [-4.0, -8.0]}
    )


def test_post_tca_labels_excluded_by_default():
    snaps = build_test_snapshots(_inputs(), _labels())
    assert set(snaps["event_id"]) == {"a"}
    assert set(snaps["horizon"]) == {"2d", "3d", "early"}


def test_inputs_never_reach_label_window():
    snaps = build_test_snapshots(_inputs(), _labels(), include_post_tca_labels=True)
    assert (snaps["time_to_tca"] >= 2.0).all()
    assert (snaps["time_to_tca"] > snaps["final_time_to_tca"]).all()
    # event b has no CDM >= 3 days out: no 3d row, no fallback
    assert not ((snaps["event_id"] == "b") & (snaps["horizon"] == "3d")).any()
    a = snaps[snaps["event_id"] == "a"].set_index("horizon")
    assert a.loc["2d", "time_to_tca"] == 2.2 and a.loc["3d", "time_to_tca"] == 3.5
    assert a.loc["early", "time_to_tca"] == 6.0
    assert (snaps.loc[snaps.event_id == "a", "high_risk"] == 1).all()


def test_missing_test_data_exits_with_skip_code(tmp_path, monkeypatch):
    import confirm_test
    import pytest

    monkeypatch.setattr(confirm_test, "RAW", tmp_path)
    monkeypatch.setattr(sys, "argv", ["confirm_test.py"])
    with pytest.raises(SystemExit) as exc:
        confirm_test.main()
    assert exc.value.code == confirm_test.SKIP_EXIT_CODE


def test_run_all_treats_skip_code_as_skipped_for_optional_steps():
    import run_all

    assert run_all.SKIP_EXIT_CODE == __import__("confirm_test").SKIP_EXIT_CODE
    step = next(s for s in run_all.DEFAULT_STEPS if s["script"] == "src/confirm_test.py")
    assert step["optional"] is True
