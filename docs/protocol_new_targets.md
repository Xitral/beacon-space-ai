# Pre-registered protocol: regression and risk-direction targets

Status: **fixed before any result for these targets was computed** (committed
on its own, ahead of `src/new_targets_eval.py` output). Any change after
results exist must be listed under "Deviations" at the bottom with a reason,
and the original analysis must still be reported.

## Why

With label leakage removed (see `docs/results_interpretation.md`), no model
significantly beats ranking events by the CDM's own current risk for the
binary high-risk (>= -5) target. This protocol tests two different targets
where history could plausibly add information the latest CDM lacks:

* **R (regression):** predict the label-CDM log10 risk (`final_risk`).
* **D (direction):** predict whether risk will rise before TCA.

Prior expectation, stated in advance: the ESA Kelvins challenge (Uriot et al.
2021) found the "latest risk" persistence baseline very hard to beat on the
regression target. A negative result is the expected outcome and will be
reported as such.

## Data and snapshots

* Leakage-free snapshots from `src/preprocess.py` (label = last pre-TCA CDM,
  < 1 day before TCA; inputs = early/3d/2d/1d, >= 1 day before TCA, no
  fallback; `assert_no_label_leakage` enforced).
* Features: the numeric snapshot columns from `train_models.get_feature_columns`
  plus the `hist_*` CDM-history trend features (computed only from CDMs at or
  before the snapshot). `final_risk`, `final_time_to_tca`, `high_risk` and
  diagnostic columns are never features.
* Clipping: the ESA data encodes "negligible" risk as about -30. All risk
  values used as targets, baselines or predictions are clipped to
  **[-10, 0]** first (`CLIP_FLOOR = -10`). Models are trained on the clipped
  scale.
* Each horizon is evaluated separately (models trained per horizon).

## Targets

* `final_c = clip(final_risk)`, `current_c = clip(risk)` at the snapshot,
  `delta = final_c - current_c`.
* **R:** predict `final_c`.
* **D (primary):** `rise = delta > +0.5` (risk rises by more than half a
  decade, about 3x).
* **D sensitivity:** `rise_1 = delta > +1.0`; `fall = delta < -0.5`.
* **D subgroup:** events with `current_c >= -7` (within two decades of the
  -5 high-risk threshold), primary `rise` target only.

## Variants (all are reported)

Regression:

| name | description |
|---|---|
| `persistence` | prediction = `current_c` (the baseline) |
| `persistence_bias` | `current_c` + mean training-fold `delta` for that horizon |
| `trend_extrap` | `current_c` + `hist_risk_slope_last3` x `time_to_tca` (missing slope -> 0), clipped |
| `gb_delta` | HistGradientBoostingRegressor on snapshot features predicting `delta`; prediction = `current_c` + predicted delta, clipped |
| `gb_delta_hist` | same, snapshot + `hist_*` features |

Direction:

| name | description |
|---|---|
| `momentum` | score = `hist_risk_slope_last3` (missing -> 0), negated for `fall` (the baseline) |
| `current_risk` | score = `-current_c` (mean reversion: low risk has more room to rise), `+current_c` for `fall` |
| `gb_dir` | HistGradientBoostingClassifier, snapshot features |
| `gb_dir_hist` | same, snapshot + `hist_*` features |
| `random` | reference |

Fixed hyperparameters, no tuning (to avoid a garden of forking paths):
`max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20,
early_stopping=False`, median imputation.

## Evaluation

* 10 repeats x 5-fold cross-validation, folds assigned **per event** and
  shared by all horizons and targets, so no event is ever in train and test.
* Strata: (`final_c` bin: < -10+eps, [-10, -6), >= -6) x (deepest horizon
  reached).
* Metrics computed on pooled out-of-fold predictions per repeat, then averaged
  over repeats; per-fold values are used for tests.
* Regression metrics:
  * **Primary R1: `mse_hr`** = MSE on events with `final_risk >= -6`, with
    predictions clipped below at -6 (the ESA Kelvins MSE_HR definition).
  * **Primary R2: `mae`** = MAE over all events on the clipped scale.
  * Secondary: `rmse`, and MAE on events whose `delta != 0`.
* Direction metrics: **primary `pr_auc`**; secondary `roc_auc`, Brier skill
  score vs. the training-fold base rate (GB variants only).
* Tests: Nadeau-Bengio corrected resampled t-test on the 50 fold-level
  differences (test/train ratio 1/4), Holm correction within each family:
  family R (all regression comparisons, all horizons) and family D (all
  direction comparisons, all horizons, incl. sensitivity and subgroup).

Pre-registered comparisons (each at every horizon):

* R: `gb_delta_hist` vs `persistence` (R1, R2); `gb_delta` vs `persistence`
  (R1, R2); `gb_delta_hist` vs `gb_delta` (R2); `persistence_bias` vs
  `persistence` (R2); `trend_extrap` vs `persistence` (R2).
* D: `gb_dir_hist` vs `momentum` (pr_auc) for `rise`, `rise_1`, `fall` and
  the subgroup; `gb_dir` vs `momentum` (`rise`); `gb_dir_hist` vs `gb_dir`
  (`rise`).

## Decision rule

"ML adds value" on a target only if, at one or more horizons, the ML variant is better than
the baseline on the primary metric with Holm-adjusted p < 0.05 **and** better
in at least 9 of 10 repeats. Anything else is reported as "no significant
improvement", with the effect size and interval, not as a trend.

## Deviations

1. Before the full run, a 1-repeat smoke run of the unchanged script was
   executed to check the code; its numbers were seen. Nothing in the protocol
   or script was changed afterwards (the fixed analysis above is what ran).
2. Post-hoc, clearly labelled, in `src/new_targets_posthoc.py`
   (`results/nt_posthoc_*.csv`), added after seeing results:
   * For `fall`, `momentum` proved a near-useless baseline (fall is mostly
     explained by how high the current risk is), so GB is also compared with
     the `current_risk` score, for all direction targets.
   * `fall` within the `current_c >= -7` subgroup (not pre-registered for
     `fall`).
   * Share of high-risk events that the GB regressor predicts at or below -6,
     to explain the `mse_hr` result.
   These are hypothesis-generating only and need confirmation on data not
   used here (see `docs/data_sources.md`).
