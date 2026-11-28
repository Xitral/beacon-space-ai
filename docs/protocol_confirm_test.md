# Pre-registered protocol: confirmation on the ESA held-out test labels

Status: **fixed before any metric on the test labels was computed.** This file
is committed on its own, ahead of `src/confirm_test.py` and its output. Before
writing it, only the file shapes and a `describe()` of the label file were
inspected (2,167 events, one label CDM per event, all < 1 day before TCA).
Any change after results exist goes under "Deviations", and the original
analysis is still reported.

## Data

* The ESA Kelvins Collision Avoidance Challenge release on Zenodo
  (doi:10.5281/zenodo.4463683, CC BY 4.0).
  * `test_data.csv` holds the inputs. It has 2,167 events, and every CDM is
    at least 2 days before TCA.
  * `test_data_private.csv` holds the labels. It has one row per event, the
    label CDM, with `true_risk` in place of `risk` and every row < 1 day
    before TCA.
* Labels use the same definition as training: `final_risk = true_risk`. Every
  test event meets the < 1 day label rule by construction.
* Test snapshots are built with the same selection code as training
  (`preprocess.select_horizon_row`, `history_features`), with no fallback.
  * **2d** is the closest CDM at least 2 days before TCA.
  * **3d** is the closest CDM at least 3 days before TCA.
  * **early** is the earliest CDM.
  * 1d does not exist in the test set, since it has no inputs under 2 days.
* Training uses all leak-free training snapshots
  (`data/processed/horizon_snapshots.parquet`). No test data is used for
  training, tuning or threshold selection. Models are fit once per horizon.

Known shift: the challenge's test events were filtered by ESA, and the
training events were not. The base rates are reported for both sets. The test
set is a shifted population, not an i.i.d. replicate.

## Analysis A (primary): de-escalation lead from PR 2

This is the hypothesis found post hoc in `docs/results_new_targets.md`: among
elevated events, a CDM-history GB model ranks future de-escalation better
than the current risk level does.

* Clipping and targets are exactly those of `new_targets_eval.add_targets`:
  * risks clipped to [-10, 0];
  * `fall = clip(final) - clip(current) < -0.5`;
  * subgroup `current_c >= -7`.
* Model: `gb_dir_hist`, a HistGradientBoostingClassifier with
  `new_targets_eval.GB_PARAMS` on snapshot plus `hist_*` features. The
  training rows are the training-set snapshots of that horizon (all events,
  as in PR 2). Seed 2026.
* Baseline: the `current_risk` score for fall, which is `+current_c`, so a
  higher current risk ranks as more likely to fall.
* **Primary test:** at the 2d horizon, in the subgroup, compare the PR-AUC
  (average precision) of the fall target for `gb_dir_hist` against
  `current_risk`.
* **Success rule:** the lower bound of the paired event-level bootstrap 95%
  percentile CI (10,000 resamples, seed 2026) for PR-AUC(GB) - PR-AUC(current)
  is > 0. If it is not, the lead is **not confirmed** and does not go into the
  paper as a finding.
* Secondary analyses are reported with CIs and are not used for the decision:
  * 3d and early in the subgroup;
  * all events at 2d, 3d and early;
  * ROC-AUC for each of these.

## Analysis B (secondary): the paper's binary high-risk task

This is an external check of the paper's main negative result: GB does not
significantly beat ranking by the current risk.

* Target: `high_risk = final_risk >= -5`, plus a sensitivity analysis at -6.
* Model: the paper's GB, `cv_eval.build_gb` with 150 iterations, learning rate
  0.05, 31 leaves, `early_stopping="auto"`, baseline features
  (`get_feature_columns`, no `hist_*`). Seed 2026.
* Baseline: the current CDM `risk`.
* Horizons are 2d, 3d and early. The metrics are PR-AUC, ROC-AUC and recall at
  the top 10%, each with a paired bootstrap 95% CI of the GB - current
  difference.
* Expectation, stated in advance: there is no CI-excluding-zero advantage for
  GB, which would be consistent with the CV result.
* If a horizon has fewer than 10 test positives, it is reported as
  underpowered.

## Deviations

1. Made before any metric was computed. Of the 2,167 test labels, 97 are CDMs
   issued after TCA (`time_to_tca` from -0.067 to 0). The training label is
   the last *pre-TCA* CDM, and the label file holds only one CDM per event,
   so no pre-TCA label exists for those 97. They are excluded from the
   primary analysis, leaving 2,070 events. Analysis A is also reported with
   them included, as a sensitivity check. The rule depends only on when the
   label CDM was issued, not on its value.
