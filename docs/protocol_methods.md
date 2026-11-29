# Pre-registered protocol: alternative methods for the high-risk task

Status: **fixed before any metric for the methods below was computed.** It is
committed on its own, ahead of `src/methods_eval.py` and its output. Before
writing it, only one table was inspected: a `describe()` of `risk`,
`max_risk_estimate`, `max_risk_scaling` and `final_risk` at 2d. It showed that
`risk` sits at the −30 floor for more than half of all events, so current-risk
ranking is heavily tied, while `max_risk_estimate` is never floored. Any change
made after results exist goes under "Deviations", and the original analysis is
still reported.

## Motivation

On the leak-free task, GB is directionally above current risk in CV but loses
on the held-out labels at −5. With 20 to 28 positives per horizon, the most
likely gains are lower-variance models, more label information and physics
priors, not model capacity. Every candidate below is cheap and targets one of
these.

## Task, data and folds (unchanged from the main benchmark)

* Leak-free snapshots from `data/processed/horizon_snapshots.parquet`, built
  with horizons 1d, 2d, 3d and early. The label is the last pre-TCA CDM, < 1
  day before TCA. The target is `final_risk ≥ −5`.
* 10 × 5 repeated event-level stratified k-fold. The folds are identical to
  `src/cv_eval.py`: `assign_folds`, seeds 42 to 51.
* Metrics are pooled out-of-fold PR-AUC (primary), ROC-AUC and recall at
  10%, computed per repeat and then averaged. Fold-mean PR-AUC is reported
  alongside, because pooling penalises scores whose scale varies by fold.

## Methods

References:

* **current_risk**: the CDM's own risk, clipped to [−30, 0].
* **gb**: the paper's reference HistGradientBoosting (`cv_eval.build_gb`,
  150 iterations, base feature set).

Candidates:

1. **max_risk**: rank by `max_risk_estimate`, the ESA-provided maximum
   collision probability over covariance scaling. This is a physics prior
   for events whose Pc is diluted by large covariance.
2. **risk_tiebreak**: rank by current risk, breaking ties (mostly at the −30
   floor) by `max_risk_estimate`. Implemented as
   `risk + 1e-3 · rank_pct(max_risk_estimate)`.
3. **logit_small**: L2 logistic regression (C = 1.0, balanced classes,
   standardised) on 7 physics features: clipped risk, `max_risk_estimate`,
   log10 `max_risk_scaling`, log10 `miss_distance`, `mahalanobis_distance`,
   `time_to_tca` and `hist_risk_slope_last3` (missing values set to 0). This
   is the low-variance model.
4. **gb_mono**: the reference GB with monotone-increasing constraints on
   `risk` and `max_risk_estimate`.
5. **gb_aux6**: the reference GB trained on the −6 label (about 2.8 times
   more positives), scored against the −5 label. This is label augmentation.
6. **gb_reg**: a HistGradientBoosting regressor on the final risk clipped to
   [−10, 0] (`new_targets_eval.clip_risk`), ranked by its prediction. It uses
   the full label rather than one threshold.
7. **blend**: the mean percentile rank of current_risk and gb_aux6 within each
   repeat and horizon.

Hyperparameters are fixed as stated. Nothing is tuned.

## Comparisons and inference

* Each candidate is compared with current_risk and with gb on PR-AUC at each
  of the 4 horizons, giving 7 × 2 × 4 = 56 comparisons. Each uses a
  Nadeau-Bengio corrected t-test on fold-level differences, with Holm
  correction across all 56.
* A candidate "improves results" only if it beats **both** references at one
  or more horizons after Holm correction. Directional gains are reported but
  not claimed.

## Held-out labels (secondary, exploratory)

The ESA test labels have already been used once (`docs/protocol_confirm_test.md`).
A second look is therefore exploratory and is labelled as such. Exactly one
candidate is evaluated there: the one with the highest mean pooled PR-AUC
over the 4 CV horizons. It is trained once per horizon on all training
snapshots and compared with current_risk and gb at −5 (2d, 3d, early), using
the same paired bootstrap as `src/confirm_test.py`. For gb_aux6, the model is
trained on −6 labels as in CV.

## Deviations

None yet.
