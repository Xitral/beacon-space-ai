import numpy as np
import pandas as pd
import pytest
from scipy import stats

from cv_eval import assign_folds, holm, nadeau_bengio_ttest, recall_at_fraction


def test_nadeau_bengio_is_more_conservative_than_naive_ttest() -> None:
    rng = np.random.default_rng(0)
    diffs = rng.normal(0.02, 0.05, size=50)

    t_corrected, p_corrected = nadeau_bengio_ttest(diffs, test_train_ratio=0.25)
    t_naive, p_naive = stats.ttest_1samp(diffs, 0.0)

    assert abs(t_corrected) < abs(t_naive)
    assert p_corrected > p_naive
    expected_t = diffs.mean() / np.sqrt((1 / 50 + 0.25) * diffs.var(ddof=1))
    assert t_corrected == pytest.approx(expected_t)


def test_folds_are_event_level_and_stratified() -> None:
    events = pd.DataFrame(
        {
            "event_id": [str(i) for i in range(100)],
            "high_risk": [1 if i < 10 else 0 for i in range(100)],
            "depth": [3 if i % 2 else 1 for i in range(100)],
        }
    )

    folds = assign_folds(events, n_folds=5, seed=1)

    assert folds.index.is_unique
    positives_per_fold = events.assign(fold=folds.to_numpy()).groupby("fold")["high_risk"].sum()
    assert positives_per_fold.tolist() == [2, 2, 2, 2, 2]


def test_holm_adjustment_is_monotone_and_bounded() -> None:
    adjusted = holm(pd.Series([0.01, 0.04, 0.03, 0.5]))

    assert adjusted.tolist() == pytest.approx([0.04, 0.09, 0.09, 0.5])


def test_recall_at_fraction_breaks_ties_randomly_not_by_position() -> None:
    y = np.array([0] * 9 + [1])
    score = np.zeros(10)

    recalls = [recall_at_fraction(y, score, 0.1, seed) for seed in range(200)]

    assert 0.03 < np.mean(recalls) < 0.2
