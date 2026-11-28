# BEACON: Bayesian Event Assessment for Conjunction Observation and Notification

## Abstract

Satellite conjunction assessment is a rare-event triage problem: operators must find the few conjunctions whose collision probability will end up high among many routine warnings. BEACON is a reproducible evaluation study of machine-learning triage on the public ESA Kelvins conjunction data message (CDM) dataset. Its main contribution is methodological. We show that a natural horizon construction leaks the label: when an event's last CDM is far from the time of closest approach (TCA), the "1-day", "2-day" and "3-day" input snapshot is the label CDM itself. In an earlier version of this study that was the case for 58%, 43% and 36% of high-risk events, and it inflated the reported results.

We redefine the task so that the label CDM can never be the input. The label is taken from the last CDM less than one day before TCA, as in the ESA challenge test protocol, and every input is at least one day before TCA. We then evaluate with 10 × 5 repeated stratified, event-level cross-validation, pooled out-of-fold metrics and Nadeau-Bengio corrected paired tests. Only 20 to 28 high-risk events (log10 Pc ≥ −5) remain per horizon. On pooled out-of-fold predictions, gradient boosting reaches a mean PR-AUC of 0.43, 0.40, 0.28 and 0.07 at the 1-day, 2-day, 3-day and earliest-CDM horizons. Ranking by the current CDM risk gives 0.34, 0.21, 0.13 and 0.05. None of these gains survives correction for multiple comparisons, and the current risk has the higher ROC-AUC and top-10% recall. With every risk proxy removed (probability, miss vector, Mahalanobis distance, covariances), the model is close to random (PR-AUC ≤ 0.011), so the learned signal is a re-weighting of risk information, not independent signal. Bootstrap-ensemble standard deviation escalates 91% to 94% of the same events as the ensemble mean and does not beat current-risk escalation, so we do not claim that uncertainty is a useful escalation signal. A pre-registered improvement phase also gave no gain: CDM-history trend features, a pooled-horizon model, and class weighting with inner-fold tuning. The honest conclusion is that, on this public dataset and with these models, a leakage-free evaluation finds no reliable improvement over the CDM's own risk estimate.

## 1. Introduction

Collision-avoidance decisions are high-consequence and are made under uncertainty. Truly high-risk conjunctions are rare, so the practical problem is triage. A small review budget should capture the events whose risk will turn out high, and the ranking produced should be trustworthy.

Machine-learning work on conjunction data often reports strong numbers. Because each conjunction event is a short time series of CDMs, and because labels are derived from the same series, it is easy to build an evaluation in which the model sees the answer. This paper started as a study of calibrated, uncertainty-aware triage. During review for arXiv submission, we found that our own horizon construction leaked the label. This version reports what remains once that is fixed.

Contributions:

1. **A leakage diagnosis and fix.** We show how "closest CDM at least *h* days before TCA" combined with a "final CDM" label makes the input and label rows identical for a large share of positives. We give a construction in which this is impossible, and a test that enforces it.
2. **A small-sample-aware evaluation protocol.** Repeated stratified, event-level k-fold with pooled out-of-fold metrics, corrected resampled t-tests [NadeauBengio2003; BouckaertFrank2004] and Holm correction [Holm1979].
3. **A full risk-proxy ablation.** Removing only the `risk` column leaves its proxies in place. We remove all of them.
4. **Negative results, reported in full.** We report every model variant we tried, including a pre-registered improvement phase that did not help.

BEACON is a research artifact. It is not an operational collision-avoidance system.

## 2. Research Questions

**RQ1.** After removing label leakage, do learned models rank future high-risk events better than the current CDM risk estimate?

**RQ2.** How does this change with the warning horizon?

**RQ3.** How much of any learned signal is independent of the CDM risk estimate and its proxies?

**RQ4.** Does bootstrap-ensemble uncertainty identify events for human review better than the mean prediction or the current risk?

**RQ5.** Do standard improvements (CDM-history features, pooling horizons, class weighting and tuning) change the answers?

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

We use the ESA Kelvins training set (`train_data.zip`, 162,634 CDMs, 13,154 events, 103 columns). The official test set was not used. Section 7.5 reports an ESA-protocol variant on the training data only.

### 4.1 The leak in the previous construction

Earlier versions of BEACON labelled each event by its final pre-TCA CDM and built the *h*-day input as "the closest CDM at least *h* days before TCA". When an event's last CDM is itself more than *h* days out, both rules select the same row, and the model is asked to predict the risk it is given as input. On the training data this was true for 58% (1d), 43% (2d) and 36% (3d) of high-risk events. Events with no CDM before the horizon also fell back to a later CDM, which leaks in the same direction. The PR-AUC values reported in versions up to v0.3.0-rc1 (0.81 at 1 day) are not valid.

### 4.2 Leakage-safe definition

- **Label CDM:** the last CDM with `time_to_tca` ≥ 0. It must be **less than 1 day** before TCA, as in the ESA test protocol. The 3,709 events whose last CDM is further out have no valid label and are excluded.
- **High-risk label:** label CDM log10 risk ≥ −5 (Section 7.5 also uses −6).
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

All numbers below come from `results/cv_summary.csv` and `results/cv_comparisons.csv`.

### 7.1 Ranking: learned models vs current risk (RQ1, RQ2)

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

GB's mean PR-AUC is above current risk at every horizon. The gap is consistent in direction at 2d and 3d, but only 2d is nominally significant, and nothing survives Holm correction. ROC-AUC tells a different story: current risk scores 0.985, 0.983, 0.989 and 0.940, against GB's 0.974, 0.925, 0.967 and 0.892. GB gains precision at the very top of the ranking, but it ranks some positives lower than current risk does. Current risk also has the higher top-10% recall (Section 7.3). The ensemble mean has the highest point estimate of PR-AUC at 1d (0.50). This comparison was not pre-registered, so we report it descriptively only. GB's Brier scores (0.0026, 0.0024, 0.0025, 0.0032) are only slightly below the constant-prevalence forecast (0.0031, 0.0029, 0.0026, 0.0031).

**Answer to RQ1 and RQ2.** There is a directional, horizon-dependent PR-AUC gain over current risk, largest at 2 to 3 days and negligible at the earliest CDM. It is not statistically reliable at this sample size, and it does not hold for ROC-AUC or top-10% recall.

### 7.2 Risk-proxy ablation (RQ3)

Removing only the `risk` column costs 0.06 to 0.13 PR-AUC (no difference is significant). The model recovers most of the information from `max_risk_estimate`, the miss vector and the covariances. Removing every risk proxy reduces PR-AUC to 0.006 to 0.011, about two to three times random. The gap is large and significant at 1d, 2d and 3d (Holm *p* ≤ 0.026), and the no-proxy model is significantly worse than current risk at the same horizons. Previous versions of this paper claimed that "non-risk features carry independent ranking signal". That claim came from the incomplete ablation and is withdrawn. Within this feature set, essentially all of the learned signal is risk information.

### 7.3 Uncertainty-aware escalation (RQ4)

Share of high-risk events captured when 10% of events are escalated (mean over repeats):

| Horizon | Random | Current risk | Ensemble mean | Ensemble SD | Combined rank |
| --- | ---: | ---: | ---: | ---: | ---: |
| `1d` | 11.4% | 96.4% | 95.4% | 94.6% | 95.4% |
| `2d` | 7.5% | 95.8% | 89.2% | 89.2% | 91.7% |
| `3d` | 9.0% | 100.0% | 95.0% | 95.0% | 98.5% |
| `early` | 10.4% | 82.1% | 77.5% | 77.5% | 82.1% |

![Escalating 10% of events](../figures/cv_escalation_10pct.png)

Ensemble SD is far above random, but it does not beat current-risk escalation at any horizon. It also does not beat the ensemble mean: the two are strongly correlated (Spearman ρ = 0.73 to 0.84), and 91% to 94% of the top-10% events are the same under both scores (`results/cv_mean_sd.csv`). None of the SD-vs-current or SD-vs-mean differences is significant. Earlier versions said uncertainty "captures 97.5% of high-risk events at 10% escalation". That was measured on leaky data, and the SD there behaved as a proxy for the predicted probability. Our answer to RQ4 is **no**: in this setting, bootstrap SD is mostly the mean probability under another name, and it adds nothing as an escalation signal.

### 7.4 Improvement phase (RQ5)

| Horizon | GB (reference) | GB + history | GB + history, weighted/tuned | Pooled-horizon GB + history | Combined escalation, recall@10% |
| --- | ---: | ---: | ---: | ---: | ---: |
| `1d` | 0.429 | 0.414 | 0.390 | 0.307 | 95.4% (current 96.4%) |
| `2d` | 0.402 | 0.380 | 0.174 | 0.219 | 91.7% (95.8%) |
| `3d` | 0.278 | 0.259 | 0.173 | 0.137 | 98.5% (100%) |
| `early` | 0.069 | 0.069 | 0.044 | 0.042 | 82.1% (82.1%) |

PR-AUC unless stated otherwise. No improvement variant beats GB or current risk after correction. Every variant has a lower point estimate than GB at every horizon.

- **History features** change little. At `early` they are constant (only one CDM is available), so that model is identical to GB.
- **Weighting and tuning** hurts. The inner folds hold about 15 positives, so model selection is mostly noise. The selected configuration varied from fold to fold (`results/cv_tuned_params.csv`), and balanced class weights lowered ROC-AUC.
- **Pooling horizons** hurts in the pre-registered form. After seeing this, we found a confound. On the pooled training set (more than 10,000 rows), scikit-learn's default `early_stopping="auto"` silently holds out 10% of rows for early stopping, which the per-horizon models never do. A post-hoc refit with early stopping disabled (`src/cv_posthoc.py`, same folds) raises pooled PR-AUC to 0.347, 0.266, 0.171 and 0.057. That is still below per-horizon GB at every horizon, though not significantly (Holm *p* = 1.0), and about equal to current risk. Pooling does not help either way.
- **The combined escalation score** stays within one to four events of current risk and never exceeds it.

### 7.5 ESA-protocol variant

The ESA challenge scored events whose last CDM is less than 1 day before TCA, used inputs at least 2 days before TCA, and set the high-risk threshold at log10 Pc ≥ −6 [Uriot2020]. Our `2d` horizon already matches the first two rules. We reran the same 10 × 5 CV at the −6 threshold on the training data. The official test set was not available, so this is not a leaderboard comparison.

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

## 8. Discussion

**The leak was the result.** The headline gains in earlier versions came mostly from evaluating events whose input was their own label. Once that is removed, the problem is much harder, and the CDM's own risk estimate is a strong baseline. The ESA challenge found the same: a "latest risk" forecast was hard to beat [Uriot2020].

**The learned signal is risk information.** Gradient boosting can re-weight the risk estimate with its own inputs (bounds, miss vector, covariances). That may explain the directional PR-AUC gains at 2 to 3 days. Without those inputs, nothing useful is left. A defensible framing is therefore "learned re-ranking of risk information", not "additional predictive features".

**Uncertainty claims need a mean baseline.** An SD score escalates almost the same events as the mean probability. Any claim that uncertainty helps human review has to beat both the mean probability and current risk, and here it beats neither.

**Small samples need corrected tests.** With 20 to 28 positives, ten repeats of a 70/15/15 split (the protocol used before) give test folds of about four positives, and naive standard deviations across overlapping splits understate the uncertainty. Pooled out-of-fold metrics and corrected tests are the minimum needed.

## 9. Limitations

- Only 20 to 28 high-risk events per horizon at −5 (67 at −6, 2d). All conclusions have wide uncertainty.
- Only the public ESA training set was used. There is no official test-set evaluation and no external validation.
- The label is the last CDM's risk estimate, not a ground-truth collision outcome.
- The label window (< 1 day) removes 28% of events, including some high-risk ones whose last CDM was earlier. The remaining events are not a random sample.
- Only one model family (gradient-boosted trees) was evaluated in the primary protocol. Results from the logistic regression, random forest, Bayesian logistic and calibration scripts are produced on single 70/15/15 splits for the artifact and viewer only. They have too few test positives to support claims, and the paper makes none from them.
- The research viewer's uncertainty volumes and display geometry are visual aids. They are not orbital covariance, and no result in this paper depends on them.

## 10. Conclusion

On the public ESA CDM dataset, a leakage-free, small-sample-aware evaluation finds no reliable improvement of gradient-boosted triage over the CDM's own risk estimate. It finds no independent signal outside risk proxies, and no escalation value in bootstrap uncertainty beyond the mean prediction. Standard improvements did not change this. The main contribution of BEACON is the evaluation itself: how to construct horizons so the label cannot leak, how to ablate risk fully, and how to test differences honestly with very few positives.

Future work that could change these conclusions includes evaluation on the official test set and on additional CDM sources, sequence models of the full CDM history [Pinto2020; Acciarini2021], and regression of final risk (the ESA task) rather than classification at a threshold.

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
