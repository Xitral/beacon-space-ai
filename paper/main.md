# Label Leakage in Horizon-Based Conjunction Risk Prediction: A Leakage-Free Benchmark and Re-evaluation on the ESA CDM Dataset

## Abstract

Machine-learning studies of satellite conjunction triage on the public ESA Kelvins conjunction data message (CDM) dataset usually build early-warning inputs as "the closest CDM at least *h* days before the time of closest approach (TCA)" and take the label from the event's final CDM. We show that this standard construction leaks the label. When an event's last CDM is itself at least *h* days before TCA, the input row and the label row are the same CDM. On the ESA training data this is the case for 58%, 43% and 36% of high-risk events at the 1-, 2- and 3-day horizons. Under identical 10 × 5 repeated stratified cross-validation, the leak inflates 1-day PR-AUC from 0.43 to 0.62 for gradient boosting, from 0.50 to 0.75 for a bootstrap ensemble, and from 0.34 to 0.50 for the CDM's own risk estimate. It makes every method look better, not just the learned ones.

We make three contributions. (1) **A leakage-free benchmark definition.** The label is taken from the last CDM less than 1 day before TCA, as in the ESA challenge test protocol, and every input is at least 1 day before TCA, with no fallback, so the label CDM can never be the input. (2) **A regression test** that enforces this on every build and reproduces the leak on the old construction. (3) **An honest re-evaluation** with pooled out-of-fold metrics, Nadeau-Bengio corrected tests and a full risk-proxy ablation. On the leakage-free task (20 to 28 high-risk events per horizon), gradient boosting's PR-AUC (0.43, 0.40, 0.28 and 0.07 at 1d, 2d, 3d and the earliest CDM) is directionally above current-risk ranking (0.34, 0.21, 0.13 and 0.05), but no gap survives multiple-comparison correction. Current risk has the higher ROC-AUC and top-10% recall. With all risk proxies removed, the model is near random. Bootstrap uncertainty adds nothing over the mean prediction for escalation. A pre-registered improvement phase (CDM-history features, a pooled-horizon model, class weighting with tuning) gave no gain, and an ESA-protocol variant (−6 threshold) shows the same pattern. On the ESA held-out test labels, evaluated once under a pre-registered protocol, current risk significantly outperforms gradient boosting at the −5 threshold (2-day PR-AUC 0.55 vs 0.31). At ESA's own −6 threshold the direction reverses: gradient boosting is ahead at every horizon, though only one gap (earliest CDM, uncorrected) excludes zero. Which method ranks better depends on the threshold, and neither wins reliably. The one confirmed positive result is narrow: among elevated events, a CDM-history model ranks future de-escalation well above chance (2-day PR-AUC 0.74 against a 0.49 base rate).

## 1. Introduction

Collision-avoidance decisions are high-consequence and are made under uncertainty. Truly high-risk conjunctions are rare, so the practical problem is triage. A small review budget should capture the events whose risk will turn out high.

Each conjunction event in the ESA dataset is a short time series of CDMs, and the label is derived from the same series. A natural way to build an *h*-day early-warning task is to take the closest CDM at least *h* days before TCA as the input and the event's final CDM as the label. This paper shows that the construction is broken. For a large share of high-risk events the two rules select the same CDM, so the model is shown the label as an input feature. Events that never reach the horizon also fall back to a later CDM, which leaks in the same direction. Earlier versions of this study (BEACON, up to v0.3.0-rc1, including the archived v0.2.2) used this construction and reported a 1-day PR-AUC of 0.81. Those results are withdrawn.

Contributions:

1. **The leakage finding, quantified.** We measure how often the input is the label (58% / 43% / 36% of high-risk events at 1d / 2d / 3d) and how much this inflates results under identical cross-validation (Section 7.1).
2. **A leakage-free benchmark.** The task definition in Section 4.2 makes the leak impossible by construction. It matches the ESA challenge's label window, and the preprocessing code is released (`src/preprocess.py`).
3. **A leakage regression test.** `assert_no_label_leakage` runs on every build. Unit tests cover the edge cases and also check that the legacy construction (`src/legacy_protocol.py`) does leak, so the test is shown to catch the failure it guards against.
4. **An honest re-evaluation.** Repeated stratified event-level k-fold with pooled out-of-fold metrics, corrected resampled t-tests [NadeauBengio2003; BouckaertFrank2004] with Holm correction [Holm1979], a full risk-proxy ablation, a mean-prediction baseline for uncertainty escalation, and every variant we tried, including a pre-registered improvement phase that did not help.
5. **A held-out check.** A single pre-registered evaluation on the ESA test labels, which confirms the negative main result and one narrow positive lead on de-escalation (Section 7.7).

The software artifact is called BEACON. It is a research artifact, not an operational collision-avoidance system.

## 2. Research Questions

**RQ0.** How often does the standard horizon construction feed the label CDM to the model, and how much does that inflate reported performance?

**RQ1.** After removing label leakage, do learned models rank future high-risk events better than the current CDM risk estimate?

**RQ2.** How does this change with the warning horizon?

**RQ3.** How much of any learned signal is independent of the CDM risk estimate and its proxies?

**RQ4.** Does bootstrap-ensemble uncertainty identify events for human review better than the mean prediction or the current risk?

**RQ5.** Do standard improvements (CDM-history features, pooling horizons, class weighting and tuning) change the answers?

**RQ6.** Do the conclusions hold on the ESA held-out test labels?

## 3. Related Work

### 3.1 Conjunction assessment

Debris-cascade analyses motivate collision avoidance [Kessler1978]. Operationally, conjunction assessment estimates a collision probability from the predicted miss vector and the combined position covariance at TCA. CDMs are reissued as tracking improves, so the estimate changes as TCA approaches. BEACON does not model orbital dynamics or recommend manoeuvres.

### 3.2 Machine learning on the ESA Kelvins CDM dataset

The ESA Spacecraft Collision Avoidance Challenge released the CDM dataset used here. It asked participants to predict the final risk from CDMs received at least two days before TCA, for events whose last CDM is within one day of TCA, and scored high-risk events (log10 Pc ≥ −6) with an F2/MSE metric [Uriot2020]. A key finding of the challenge was that a naive "last known risk" forecast was very hard to beat. Our results agree with this. Pinto et al. [Pinto2020] treated the CDM series as a sequence-forecasting problem and used Bayesian deep learning (LSTM-based models with Monte Carlo dropout) to predict future CDMs and their uncertainty. Acciarini et al. released Kessler, an open library for this kind of work [Acciarini2021]. BEACON differs in scope. It studies event-level triage from a single snapshot (plus optional history features) with tree ensembles, and it focuses on whether the evaluation is valid more than on model capacity.

### 3.3 Leakage and small-sample evaluation

Kaufman et al. describe how leakage arises when information that would not be available at prediction time enters training or evaluation [Kaufman2012]. Our leak is of that kind: for some events, the CDM used as the input was the one that defined the label. With very few positives, a single split is unreliable. Repeated cross-validation folds share training data, so a naive paired t-test over folds understates the variance. Nadeau and Bengio's corrected resampled t-test [NadeauBengio2003], with the repeated k-fold variant evaluated by Bouckaert and Frank [BouckaertFrank2004], accounts for this. Precision-recall metrics are preferred for imbalanced problems [Saito2015].

### 3.4 Calibration and uncertainty

Calibration and probability quality are distinct from ranking [Brier1950; Platt1999; NiculescuMizil2005; Guo2017]. Ensembles and approximate Bayesian methods are common sources of predictive uncertainty [Gal2016; Kendall2017; Lakshminarayanan2017]. A recurring question is whether an uncertainty score carries information beyond the predicted probability itself. We test this directly for escalation.

## 4. Data and Task Definition

We use the ESA Kelvins training set (`train_data.zip`, 162,634 CDMs, 13,154 events, 103 columns). The official test set was not used. Section 7.6 reports an ESA-protocol variant on the training data only.

### 4.1 The leak in the previous construction

The legacy construction (reproduced exactly in `src/legacy_protocol.py`) labels each event by its final pre-TCA CDM, with no constraint on how close that CDM is to TCA. It builds the *h*-day input as "the closest CDM at least *h* days before TCA", falling back to the earliest CDM when none exists. When an event's last CDM is itself at least *h* days out, both rules select the same row, and the model is asked to predict the risk it is given as input. Leak audit on all 13,154 events, of which 76 are high-risk at −5 (`results/leakage_audit.csv`):

| Horizon | Input is label CDM: all events | Input is label CDM: high-risk events | Fallback rows (high-risk) |
| --- | ---: | ---: | ---: |
| `1d` | 29.7% | 57.9% | 565 (6) |
| `2d` | 24.9% | 43.4% | 1,212 (13) |
| `3d` | 20.7% | 35.5% | 1,881 (21) |
| `early` | 1.8% | 3.9% | 0 (0) |

The leak concentrates on positives. At 1d, high-risk events are about twice as likely as the average event to have their label CDM used as the input (57.9% vs 29.7%). The inflation therefore lands on exactly the cases that rare-event metrics such as PR-AUC are most sensitive to.

### 4.2 Leakage-safe definition

- **Label CDM:** the last CDM with `time_to_tca` ≥ 0. It must be **less than 1 day** before TCA, as in the ESA test protocol. The 3,709 events whose last CDM is further out have no valid label and are excluded.
- **High-risk label:** label CDM log10 risk ≥ −5 (Section 7.6 also uses −6).
- **Inputs:** `1d`, `2d` and `3d` use the closest CDM at least 1, 2 or 3 days before TCA. `early` uses the earliest CDM, and that CDM must be at least 1 day before TCA. There is **no fallback**: an event without such a CDM is excluded at that horizon.

Every input therefore has `time_to_tca` ≥ 1 > label `time_to_tca`. The label CDM can never be the input. `preprocess.assert_no_label_leakage` checks this on every run, and unit tests cover the edge cases (a last CDM far from TCA, the label-window boundary, post-TCA CDMs).

| Horizon | Events | High-risk events | Positive rate |
| --- | ---: | ---: | ---: |
| `1d` | 8,891 | 28 | 0.31% |
| `2d` | 8,287 | 24 | 0.29% |
| `3d` | 7,741 | 20 | 0.26% |
| `early` | 8,891 | 28 | 0.31% |

These counts are the main limitation of the study. With 20 to 28 positives, a single changed ranking moves recall by 4 to 5 percentage points.

## 5. Methods

### 5.1 Feature sets

- **Snapshot (baseline):** all numeric CDM columns of the input CDM, including `time_to_tca`. Label-derived columns (`final_risk`, `final_time_to_tca`) and selection metadata are excluded.
- **No `risk` column:** the snapshot set without `risk`. This is the ablation used in previous versions.
- **No risk proxies:** the snapshot set without `risk`, `max_risk_estimate`, `max_risk_scaling`, `miss_distance`, `relative_position_{r,t,n}`, `mahalanobis_distance`, all position and velocity sigmas, all covariance correlation terms, and both covariance determinants. These columns either are the probability or are its direct inputs. The remaining 49 features describe orbits, orbit-determination quality, relative velocity, geometry and space weather.
- **History (`hist_*`):** computed only from CDMs at or before the input CDM. They are the CDM count, the elapsed span, the update rate, the last change in risk, the slope of risk over the last three CDMs, the change in risk since the first CDM, the miss-distance delta and slope, the Mahalanobis delta, and each sigma's ratio to its first value.

### 5.2 Models

- **Current risk:** rank by the input CDM's `risk`.
- **GB:** scikit-learn `HistGradientBoostingClassifier` (150 iterations, learning rate 0.05, 31 leaves, median imputation).
- **Bootstrap ensemble:** 10 GB models on bootstrap resamples of the training fold. The *mean* and *SD* of the predicted probabilities are used as separate scores.

### 5.3 Evaluation protocol

For each of 10 repeats, events are assigned to 5 folds, stratified on (label × deepest horizon reached) so that each horizon's few positives are spread evenly. The folds are shared by all horizons and variants, so an event is never in training and test at once, even for the pooled model. Headline metrics are computed on the pooled out-of-fold predictions of each repeat (all events, one value per repeat). We report the mean over repeats and the 2.5 to 97.5% range. The current-risk ranking does not depend on the folds, so its pooled value is the same in every repeat.

Paired comparisons use the Nadeau-Bengio corrected resampled t-test on the 50 fold-level differences, with test/train ratio 1/4 [NadeauBengio2003; BouckaertFrank2004]. Holm correction is applied within each phase (baseline, improvement) [Holm1979]. The comparisons were fixed in code (`COMPARISONS` in `src/cv_eval.py`) before the full run. A one-repeat, reduced-iteration smoke run was used only to check that the pipeline ran.

### 5.4 Escalation

Escalating a fraction *f* of events means sending the top *f* by a score for review. Ties are broken randomly. We report recall (the share of high-risk events captured) at 5%, 10% and 20%. The scores compared are random, current risk, ensemble mean, ensemble SD, and (in the improvement phase) a combined score: the mean percentile rank of current risk, ensemble mean and ensemble SD.

### 5.5 Improvement phase (pre-registered)

After the leakage-free baseline was in place, and before its test results were examined, we fixed the following variants. Each is compared against both GB and current risk.

1. **GB + history:** snapshot plus `hist_*` features.
2. **GB + history, weighted and tuned:** `class_weight` ∈ {none, balanced} × learning rate ∈ {0.03, 0.1} × leaves ∈ {15, 31}, chosen by PR-AUC on an inner 3-fold CV of the training events only.
3. **Pooled-horizon GB + history:** one model trained on the rows of all four horizons for the training events, with `time_to_tca` as a feature, and evaluated per horizon.
4. **Combined escalation score** (Section 5.4).

No new model families were added.

## 6. Metrics

The metrics are PR-AUC (average precision), ROC-AUC, recall at 5%, 10% and 20% escalation, and the Brier score for probabilistic models. We do not report ECE or reliability curves as results. With 20 to 28 positives, almost every bin with positives holds one or two events, so these estimates are dominated by noise. For reference, the Brier score of a constant prevalence forecast is p(1 − p) ≈ 0.0026 to 0.0031.

## 7. Results

Leak-free numbers come from `results/cv_summary.csv` and `results/cv_comparisons.csv`. Leak-impact numbers come from `results/leakage_impact.csv` and `results/cv_legacy_comparisons.csv`.

### 7.1 How much the leak inflates results (RQ0)

We ran the identical 10 × 5 CV protocol (same models, features and fold procedure) on the legacy construction and on the leakage-free task. Mean pooled out-of-fold PR-AUC:

| Horizon | Method | Legacy (leaky), all events | Legacy, rows where input ≠ label | Leakage-free |
| --- | --- | ---: | ---: | ---: |
| `1d` | Current risk | 0.496 | 0.308 | 0.340 |
| `1d` | GB | 0.618 | 0.401 | 0.429 |
| `1d` | Bootstrap ensemble mean | 0.750 | 0.508 | 0.502 |
| `2d` | Current risk | 0.324 | 0.219 | 0.208 |
| `2d` | GB | 0.489 | 0.340 | 0.402 |
| `2d` | Bootstrap ensemble mean | 0.588 | 0.401 | 0.397 |
| `3d` | Current risk | 0.212 | 0.138 | 0.128 |
| `3d` | GB | 0.352 | 0.199 | 0.278 |
| `3d` | Bootstrap ensemble mean | 0.401 | 0.243 | 0.284 |
| `early` | Current risk | 0.093 | 0.091 | 0.049 |
| `early` | GB | 0.145 | 0.142 | 0.069 |

Positives: legacy 76 per horizon; legacy rows without leak 32 / 43 / 49 / 73; leakage-free 28 / 24 / 20 / 28.

Four points follow.

- **The leak inflates everything.** At 1d it adds about 0.19 PR-AUC to GB, 0.25 to the ensemble and 0.16 to current-risk ranking. The current-risk baseline is inflated too, because on leaked rows its input risk *is* the label. Earlier reports therefore overstated absolute performance much more than the learned-vs-baseline gap.
- **Scoring only the non-leaked rows of the legacy run** (middle column) gives numbers close to the leakage-free task at 1d and 2d. Removing those rows from evaluation recovers most of the drop, even though the legacy models were trained with leaked rows.
- **The `early` horizon** is barely leaked (3.9% of positives), but its legacy event set differs. It includes events whose last CDM is far from TCA, so its legacy and leakage-free numbers are not directly comparable.
- **Significance does not change much.** Under the legacy setup, GB vs current risk gives NB *p* = 0.10, 0.013, 0.007 and 0.13 (Holm 1.0, 0.27, 0.15, 1.0). Even with the leak, the learned-model gain was never significant after correction. The earlier claim that "learned models improve over current risk at every horizon" rested on uncorrected standard deviations across overlapping holdout splits.


### 7.2 Ranking: learned models vs current risk (RQ1, RQ2)

PR-AUC on pooled out-of-fold predictions (mean over 10 repeats, 2.5 to 97.5% range):

| Horizon | Current risk | GB | Ensemble mean | GB, no `risk` column | GB, no risk proxies | Random |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `1d` | 0.340 | 0.429 [0.325, 0.524] | 0.502 [0.412, 0.567] | 0.367 | 0.011 | 0.004 |
| `2d` | 0.208 | 0.402 [0.321, 0.479] | 0.397 [0.294, 0.535] | 0.273 | 0.007 | 0.004 |
| `3d` | 0.128 | 0.278 [0.177, 0.345] | 0.284 [0.236, 0.360] | 0.195 | 0.006 | 0.004 |
| `early` | 0.049 | 0.069 [0.035, 0.135] | 0.078 [0.055, 0.111] | 0.062 | 0.007 | 0.004 |

Corrected paired tests, GB minus current risk (fold-level PR-AUC):

| Horizon | Pooled Δ PR-AUC | Repeats GB better | NB *p* | Holm *p* |
| --- | ---: | ---: | ---: | ---: |
| `1d` | +0.090 | 9 / 10 | 0.33 | 1.00 |
| `2d` | +0.194 | 10 / 10 | 0.028 | 0.59 |
| `3d` | +0.149 | 10 / 10 | 0.12 | 1.00 |
| `early` | +0.020 | 7 / 10 | 0.42 | 1.00 |

![Pooled out-of-fold PR-AUC](../figures/cv_pr_auc_by_horizon.png)

GB's mean PR-AUC is above current risk at every horizon. The gap is consistent in direction at 2d and 3d, but only 2d is nominally significant, and nothing survives Holm correction. ROC-AUC tells a different story: current risk scores 0.985, 0.983, 0.989 and 0.940, against GB's 0.974, 0.925, 0.967 and 0.892. GB gains precision at the very top of the ranking, but it ranks some positives lower than current risk does. Current risk also has the higher top-10% recall (Section 7.4). The ensemble mean has the highest point estimate of PR-AUC at 1d (0.50). This comparison was not pre-registered, so we report it descriptively only. GB's Brier scores (0.0026, 0.0024, 0.0025, 0.0032) are only slightly below the constant-prevalence forecast (0.0031, 0.0029, 0.0026, 0.0031).

**Answer to RQ1 and RQ2.** There is a directional, horizon-dependent PR-AUC gain over current risk, largest at 2 to 3 days and negligible at the earliest CDM. It is not statistically reliable at this sample size, and it does not hold for ROC-AUC or top-10% recall.

### 7.3 Risk-proxy ablation (RQ3)

Removing only the `risk` column costs 0.06 to 0.13 PR-AUC (no difference is significant). The model recovers most of the information from `max_risk_estimate`, the miss vector and the covariances. Removing every risk proxy reduces PR-AUC to 0.006 to 0.011, about two to three times random. The gap is large and significant at 1d, 2d and 3d (Holm *p* ≤ 0.026), and the no-proxy model is significantly worse than current risk at the same horizons. Previous versions of this paper claimed that "non-risk features carry independent ranking signal". That claim came from the incomplete ablation and is withdrawn. Within this feature set, essentially all of the learned signal is risk information.

### 7.4 Uncertainty-aware escalation (RQ4)

Share of high-risk events captured when 10% of events are escalated (mean over repeats):

| Horizon | Random | Current risk | Ensemble mean | Ensemble SD | Combined rank |
| --- | ---: | ---: | ---: | ---: | ---: |
| `1d` | 11.4% | 96.4% | 95.4% | 94.6% | 95.4% |
| `2d` | 7.5% | 95.8% | 89.2% | 89.2% | 91.7% |
| `3d` | 9.0% | 100.0% | 95.0% | 95.0% | 98.5% |
| `early` | 10.4% | 82.1% | 77.5% | 77.5% | 82.1% |

![Escalating 10% of events](../figures/cv_escalation_10pct.png)

Ensemble SD is far above random, but it does not beat current-risk escalation at any horizon. It also does not beat the ensemble mean: the two are strongly correlated (Spearman ρ = 0.73 to 0.84), and 91% to 94% of the top-10% events are the same under both scores (`results/cv_mean_sd.csv`). None of the SD-vs-current or SD-vs-mean differences is significant. Earlier versions said uncertainty "captures 97.5% of high-risk events at 10% escalation". That was measured on leaky data, and the SD there behaved as a proxy for the predicted probability. Our answer to RQ4 is **no**: in this setting, bootstrap SD is mostly the mean probability under another name, and it adds nothing as an escalation signal.

### 7.5 Improvement phase (RQ5)

| Horizon | GB (reference) | GB + history | GB + history, weighted/tuned | Pooled-horizon GB + history | Combined escalation, recall@10% |
| --- | ---: | ---: | ---: | ---: | ---: |
| `1d` | 0.429 | 0.414 | 0.390 | 0.307 | 95.4% (current 96.4%) |
| `2d` | 0.402 | 0.380 | 0.174 | 0.219 | 91.7% (95.8%) |
| `3d` | 0.278 | 0.259 | 0.173 | 0.137 | 98.5% (100%) |
| `early` | 0.069 | 0.069 | 0.044 | 0.042 | 82.1% (82.1%) |

PR-AUC unless stated otherwise. No improvement variant beats GB or current risk after correction. Every variant has a lower point estimate than GB at every horizon.

- **History features** change little. At `early` they are constant (only one CDM is available), so that model is identical to GB.
- **Weighting and tuning** hurts, but the pooled numbers above overstate by how much. The inner folds hold about 15 positives, so model selection is mostly noise. The selected configuration varied from fold to fold (`results/cv_tuned_params.csv`), and balanced class weights lowered ROC-AUC. Because the class weighting changes from fold to fold, the score scale changes too, and pooling out-of-fold scores penalises this variant more than the others. At `2d`, pooled PR-AUC is 0.177 below the per-fold mean for the tuned model, against about 0.08 for every other variant. Averaged per fold, PR-AUC is 0.486, 0.350, 0.299 and 0.106 for the tuned model and 0.486, 0.466, 0.356 and 0.112 for GB + history at 1d, 2d, 3d and early. So tuning ties at `1d` and is worse elsewhere, by roughly half the pooled gap. The pre-registered grid also omits the reference learning rate (0.05), so this variant cannot recover the reference GB configuration. The same caveat applies to the weighted/tuned row in Section 7.6.
- **Pooling horizons** hurts in the pre-registered form. After seeing this, we found a confound. On the pooled training set (more than 10,000 rows), scikit-learn's default `early_stopping="auto"` silently holds out 10% of rows for early stopping, which the per-horizon models never do. A post-hoc refit with early stopping disabled (`src/cv_posthoc.py`, same folds) raises pooled PR-AUC to 0.347, 0.266, 0.171 and 0.057. That is still below per-horizon GB at every horizon, though not significantly (Holm *p* = 1.0), and about equal to current risk. Pooling does not help either way.
- **The combined escalation score** stays within one to four events of current risk and never exceeds it.

### 7.6 ESA-protocol variant

The ESA challenge scored events whose last CDM is less than 1 day before TCA, used inputs at least 2 days before TCA, and set the high-risk threshold at log10 Pc ≥ −6 [Uriot2020]. Our `2d` horizon already matches the first two rules. We reran the same 10 × 5 CV at the −6 threshold on the training data. This is not a leaderboard comparison, and Section 7.7 evaluates on the held-out test labels.

`2d` inputs, log10 Pc ≥ −6, 8,287 events, 67 high-risk:

| Variant | PR-AUC [2.5 to 97.5%] | ROC-AUC | Recall at 10% |
| --- | ---: | ---: | ---: |
| Random | 0.009 | 0.50 | 9.4% |
| Current risk | 0.183 | 0.96 | 91.0% |
| GB | 0.258 [0.216, 0.304] | 0.95 | 84.5% |
| Ensemble mean | 0.282 [0.256, 0.312] | 0.95 | 85.4% |
| Ensemble SD | 0.252 [0.227, 0.268] | 0.95 | 84.3% |
| GB, no `risk` column | 0.236 | 0.94 | 80.4% |
| GB, no risk proxies | 0.018 | 0.66 | 22.5% |
| GB + history | 0.252 | 0.95 | 84.5% |
| GB + history, weighted/tuned | 0.209 | 0.85 | 61.0% |
| Combined escalation rank | 0.298 | 0.96 | 87.6% |

With 2.8 times more positives, the picture is the same. GB beats current risk on PR-AUC in 10 of 10 repeats (+0.075), but the gap is not significant (NB *p* = 0.11, Holm 0.56). Current risk has the better ROC-AUC and top-10% recall. Removing risk proxies collapses performance (Holm *p* < 0.001). SD and mean escalation select 96% of the same top-10% events. No improvement variant helps. With a single horizon, the pooled model is the same as GB + history, so it is not listed.

### 7.7 External check on the ESA held-out test labels (RQ6)

The ESA challenge release on Zenodo [Uriot2020] includes the formerly private test labels. We pre-registered this analysis (`docs/protocol_confirm_test.md`) and committed the protocol before computing any test metric.

* Models were trained once per horizon on all leak-free training snapshots and scored on the 2,070 test events whose label CDM is pre-TCA, at less than 1 day before TCA.
* We excluded 97 test events whose only label CDM was issued after TCA. This rule was fixed before any metric was computed.
* Test inputs are all at least 2 days before TCA, so 1d cannot be evaluated.
* The test set is a shifted population, since ESA filtered the test events. At −5 its high-risk rate is 2.5% against 0.3% in training (52 against 24 positives at 2d).
* The CIs are paired event-level bootstrap percentile intervals (10,000 resamples).

**Binary high-risk task (the paper's main result).** On held-out data, the CDM's own risk estimate is *better* than gradient boosting at −5.

| Horizon | Thr. | Pos. | GB | Current | GB − current [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2d | −5 | 52 | 0.308 | 0.548 | −0.24 [−0.39, −0.09] |
| 3d | −5 | 46 | 0.361 | 0.400 | −0.04 [−0.21, 0.10] |
| early | −5 | 52 | 0.110 | 0.230 | −0.12 [−0.23, −0.02] |
| 2d | −6 | 140 | 0.675 | 0.666 | +0.01 [−0.07, 0.09] |
| 3d | −6 | 129 | 0.571 | 0.479 | +0.09 [−0.01, 0.18] |
| early | −6 | 140 | 0.331 | 0.264 | +0.07 [0.00, 0.14] |

Table values are PR-AUC, with the log10 Pc threshold (Thr.) and the number of test positives (Pos.). Current risk also has the higher ROC-AUC and top-10% recall at −5 at every horizon. The directional PR-AUC advantage of GB seen in cross-validation therefore does not transfer. At −6, the ESA challenge's own threshold, the direction reverses: GB has the higher PR-AUC at all three horizons, although only the earliest-CDM interval excludes zero (lower bound 0.001, not corrected for the six comparisons). The held-out ranking is therefore threshold-dependent. Current risk wins clearly at −5, and GB leads only directionally at −6. This is consistent with the main conclusion that on this data learned triage does not *reliably* beat the CDM's own risk estimate, but the held-out data do not show that current risk is uniformly better.

**De-escalation (secondary finding).** A companion analysis on the training data (`docs/results_new_targets.md`) found, post hoc, that among elevated events (current clipped log10 risk ≥ −7) a gradient-boosted model with CDM-history features ranks future de-escalation (clipped final risk more than half a decade below current) better than the current risk level. The pre-registered primary test was the 2d horizon, in that subgroup, on the held-out test labels.

| Horizon | Events | n | Rate | GB | Current | GB − cur. [95% CI] |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2d* | elevated | 269 | 0.49 | 0.736 | 0.451 | +0.28 [0.21, 0.35] |
| 3d | elevated | 328 | 0.62 | 0.788 | 0.582 | +0.21 [0.14, 0.27] |
| early | elevated | 556 | 0.78 | 0.895 | 0.753 | +0.14 [0.10, 0.18] |
| 2d | all | 2,070 | 0.13 | 0.789 | 0.499 | +0.29 [0.23, 0.34] |

Values are PR-AUC for the fall target; Rate is the fall rate; \* marks the primary test. The pre-registered success criterion (CI lower bound > 0) is met. Two caveats bound the interpretation:

* Within the elevated test subgroup, the current-risk ordering is *below* the no-skill rate (PR-AUC 0.451 against a fall rate of 0.487; ROC-AUC 0.42). The comparison is therefore against a weak baseline. The finding that holds is that GB ranks de-escalation well above chance (ROC-AUC 0.72). That is a narrower claim than "beats a strong operational baseline".
* Including the 97 post-TCA labels changes nothing material: the primary difference is +0.29 [0.21, 0.35], and at −5 and 2d current risk still leads by 0.25 [0.11, 0.39] (`results/confirm_test_*_with_post_tca.csv`).
* De-escalation of an already-elevated event is not the same decision as flagging a high-risk one. Its plausible use is deprioritising events already under review, and that use is not evaluated here.

### 7.8 Alternative methods (pre-registered after Section 7.7)

After the held-out check, we pre-registered seven further candidates (`docs/protocol_methods.md`, committed before any of their metrics) and ran them under the same 10 × 5 CV and folds (`src/methods_eval.py`, `docs/results_methods.md`):

* the ESA maximum-Pc estimate alone;
* current risk with ties broken by it;
* a 7-feature logistic regression;
* GB with monotone constraints on the risk columns;
* GB trained on −6 labels;
* GB regression of clipped final risk;
* a rank blend, the mean within-fold percentile rank of current risk and the −6-trained GB.

**None beats both current risk and GB after Holm correction** (56 tests; smallest Holm *p* for a positive difference 0.32). The maximum-Pc estimate alone is significantly worse than current risk at 1d to 3d. Tie-breaking changes nothing, since no positives sit at the −30 floor. Training on −6 labels alone, regression and the small logistic model all lose to GB, and monotone constraints leave GB unchanged.

The rank blend is the one candidate with a consistent direction:

| Horizon | Blend | GB | Current risk |
| --- | ---: | ---: | ---: |
| `1d` | 0.458 | 0.429 | 0.340 |
| `2d` | 0.396 | 0.402 | 0.208 |
| `3d` | 0.291 | 0.278 | 0.128 |
| `early` | 0.137 | 0.069 | 0.049 |

Values are pooled out-of-fold PR-AUC in CV at −5. The blend is above current risk in 10 of 10 repeats at every horizon. It is above GB at three of four horizons, and slightly below it at `2d`. Unlike GB, it keeps current risk's ROC-AUC (0.98 against 0.93 at `2d`) and nearly all of its top-10% recall.

**Held-out check (exploratory).** This was a *second* look at the ESA test labels, after Section 7.7, restricted to the one candidate pre-selected by mean CV PR-AUC. At −5 the blend beats GB at 2d (+0.17 [0.06, 0.29]) and at the earliest CDM (+0.14 [0.06, 0.24]). It is indistinguishable from current risk at every horizon (2d: 0.477 vs 0.548, −0.07 [−0.17, 0.04]).

We read this as directional only. Among the learned scores tested, the rank blend is the one that never significantly loses to current risk, in CV or on held-out data. It does not beat current risk, and it does not change the main conclusion.

## 8. Discussion

**The leak was the result.** Under identical CV, the standard construction adds 0.16 to 0.25 PR-AUC at 1 day to every method. The headline numbers in earlier versions (0.81) came mostly from evaluating events whose input was their own label, plus uncorrected variance estimates. Once that is removed, the problem is much harder, and the CDM's own risk estimate is a strong baseline. The ESA challenge found the same: a "latest risk" forecast was hard to beat [Uriot2020].

**The learned signal is risk information.** Gradient boosting can re-weight the risk estimate with its own inputs (bounds, miss vector, covariances). That may explain the directional PR-AUC gains at 2 to 3 days. Without those inputs, nothing useful is left. A defensible framing is therefore "learned re-ranking of risk information", not "additional predictive features".

**Uncertainty claims need a mean baseline.** An SD score escalates almost the same events as the mean probability. Any claim that uncertainty helps human review has to beat both the mean probability and current risk, and here it beats neither.

**Small samples need corrected tests.** With 20 to 28 positives, ten repeats of a 70/15/15 split (the protocol used before) give test folds of about four positives, and naive standard deviations across overlapping splits understate the uncertainty. Pooled out-of-fold metrics and corrected tests are the minimum needed.

## 9. Limitations

- Only 20 to 28 high-risk events per horizon at −5 (67 at −6, 2d). All conclusions have wide uncertainty.
- Development used only the ESA training set. The held-out test labels were used twice: once for the pre-registered check in Section 7.7, and once, exploratorily, for the single pre-selected candidate in Section 7.8. Any further use of them carries little evidential weight. That test population was filtered by ESA and is not i.i.d. with training, and it has no 1d inputs. There is no validation on other CDM sources.
- The label is the last CDM's risk estimate, not a ground-truth collision outcome.
- The label window (< 1 day) removes 28% of events, including some high-risk ones whose last CDM was earlier. The remaining events are not a random sample.
- Only one model family (gradient-boosted trees) was evaluated in the primary protocol. Results from the logistic regression, random forest, Bayesian logistic and calibration scripts are produced on single 70/15/15 splits for the artifact and viewer only. They have too few test positives to support claims, and the paper makes none from them.
- The research viewer's uncertainty volumes and display geometry are visual aids. They are not orbital covariance, and no result in this paper depends on them.

## 10. Conclusion

The standard "closest CDM at least *h* days before TCA" horizon construction, with a final-CDM label, feeds the label to the model for 36% to 58% of high-risk events on the ESA CDM dataset. It inflates 1-day PR-AUC by 0.16 to 0.25 for every method we tested. We release a leakage-free benchmark definition and a regression test that makes the leak impossible to reintroduce silently. Re-evaluated on that benchmark, a small-sample-aware evaluation finds no reliable improvement of gradient-boosted triage over the CDM's own risk estimate. It finds no independent signal outside risk proxies, and no escalation value in bootstrap uncertainty beyond the mean prediction. Standard improvements did not change this. We recommend that horizon-based studies on CDM data report the share of inputs that coincide with the label CDM, and evaluate with pooled out-of-fold metrics and corrected tests.

On the ESA held-out test labels, current risk significantly beats gradient boosting at the −5 threshold. The one positive result is narrower: among elevated events, a history-aware model ranks future de-escalation well above chance, a lead found post hoc and confirmed on the held-out labels against a pre-registered rule. Of seven further pre-registered methods, none reliably beats current risk. A rank blend of current risk with a GB score is the only learned option that never significantly loses to it (Section 7.8), and we offer it only as a directional recommendation.

Future work that could change these conclusions includes evaluation on additional CDM sources, sequence models of the full CDM history [Pinto2020; Acciarini2021], and regression of final risk (the ESA task) rather than classification at a threshold.

## Artifact Availability

Code, tests and reproduction scripts are in the BEACON repository. Earlier archived versions (Zenodo DOI `10.5281/zenodo.21209794`, v0.2.2) contain the leaky horizon construction described in Section 4.1. Raw ESA data is not redistributed.

## References

[Kessler1978] Donald J. Kessler and Burton G. Cour-Palais. Collision Frequency of Artificial Satellites: The Creation of a Debris Belt. *Journal of Geophysical Research*, 1978.

[Uriot2020] Thomas Uriot, Dario Izzo, Luís F. Simões, Rasit Abay, Nils Einecke, Sven Rebhan, Jose Martinez-Heras, Francesca Letizia, Jan Siminski, and Klaus Merz. Spacecraft Collision Avoidance Challenge: Design and Results of a Machine Learning Competition. arXiv:2008.03069, 2020.

[Pinto2020] Francesco Pinto, Giacomo Acciarini, Sascha Metz, Sarah Boufelja, Sylvester Kaczmarek, Klaus Merz, José A. Martinez-Heras, Francesca Letizia, Christopher Bridges, and Atılım Güneş Baydin. Towards Automated Satellite Conjunction Management with Bayesian Deep Learning. arXiv:2012.12450, 2020.

[Acciarini2021] Giacomo Acciarini, Francesco Pinto, Francesca Letizia, José A. Martinez-Heras, Klaus Merz, Christopher Bridges, and Atılım Güneş Baydin. Kessler: A Machine Learning Library for Spacecraft Collision Avoidance. *8th European Conference on Space Debris*, 2021.

[Kaufman2012] Shachar Kaufman, Saharon Rosset, Claudia Perlich, and Ori Stitelman. Leakage in Data Mining: Formulation, Detection, and Avoidance. *ACM Transactions on Knowledge Discovery from Data*, 2012.

[NadeauBengio2003] Claude Nadeau and Yoshua Bengio. Inference for the Generalization Error. *Machine Learning*, 2003.

[BouckaertFrank2004] Remco R. Bouckaert and Eibe Frank. Evaluating the Replicability of Significance Tests for Comparing Learning Algorithms. *PAKDD*, 2004.

[Holm1979] Sture Holm. A Simple Sequentially Rejective Multiple Test Procedure. *Scandinavian Journal of Statistics*, 1979.

[Brier1950] Glenn W. Brier. Verification of Forecasts Expressed in Terms of Probability. *Monthly Weather Review*, 1950.

[Platt1999] John C. Platt. Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods. *Advances in Large Margin Classifiers*, 1999.

[NiculescuMizil2005] Alexandru Niculescu-Mizil and Rich Caruana. Predicting Good Probabilities with Supervised Learning. *ICML*, 2005.

[Guo2017] Chuan Guo, Geoff Pleiss, Yu Sun, and Kilian Q. Weinberger. On Calibration of Modern Neural Networks. *ICML*, 2017.

[Gal2016] Yarin Gal and Zoubin Ghahramani. Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning. *ICML*, 2016.

[Kendall2017] Alex Kendall and Yarin Gal. What Uncertainties Do We Need in Bayesian Deep Learning for Computer Vision? *NeurIPS*, 2017.

[Lakshminarayanan2017] Balaji Lakshminarayanan, Alexander Pritzel, and Charles Blundell. Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles. *NeurIPS*, 2017.

[Saito2015] Takaya Saito and Marc Rehmsmeier. The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets. *PLOS ONE*, 2015.
