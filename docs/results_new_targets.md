# Results: regression and risk-direction targets

Protocol: `docs/protocol_new_targets.md` (committed before the run).
Code: `src/new_targets_eval.py` (pre-registered), `src/new_targets_posthoc.py`
(post-hoc, labelled). Raw numbers: `results/nt_*.csv`.

Setup: ESA Kelvins train data, leakage-free snapshots, 8,891 events, 10 x 5
event-level CV. All risks clipped to [-10, 0]. Numbers below are means over
10 repeats of pooled out-of-fold metrics. "Holm p" is the Nadeau-Bengio
corrected test, Holm-adjusted within the family.

## Summary

| Question | Answer |
|---|---|
| Does ML beat persistence at predicting the final risk of **high-risk** events (ESA MSE_HR)? | **No. It is much worse** (e.g. 1d: 1.06 vs 0.17), at every horizon, significant. |
| Does ML beat persistence on MAE over all events? | Yes, at every horizon, but mostly by predicting that low risks decay to the floor. A constant per-horizon correction gets part of the way too. |
| Do CDM-history (trend) features help? | **No**, on any target or horizon. |
| Can ML predict that risk will **rise**? | Not usefully. PR-AUC 0.02 to 0.10 against base rates of about 0.6 to 1.3%, and Brier skill below zero. Only the "early" horizon passes the pre-registered rule, and only against a baseline that has no information there. |
| Can ML predict that risk will **fall**? | Yes, clearly better than the current risk level alone (post-hoc comparison), including among elevated events. This is the one promising lead, and it needs confirming on independent data. |

## R: regression of final log-risk

| horizon | MSE_HR persistence | MSE_HR gb_delta_hist | MAE persistence | MAE persistence_bias | MAE gb_delta_hist |
|---|---|---|---|---|---|
| 1d | **0.172** | 1.059 | 0.166 | 0.163 | **0.133** |
| 2d | **0.311** | 1.254 | 0.358 | 0.328 | **0.181** |
| 3d | **0.295** | 1.363 | 0.586 | 0.495 | **0.201** |
| early | **0.600** | 1.222 | 1.208 | 0.804 | **0.244** |

All differences shown against persistence are Holm p < 0.01, with 10 of 10
repeats agreeing. Under the pre-registered decision rule, ML "adds value" on
R2 (MAE) and is significantly worse on R1 (MSE_HR). The two primary metrics
disagree, and the one that matters operationally is R1.

Why: about 99% of events end near the floor, so a squared-error model learns
"risk decays". For events that do end at >= -6, the GB regressor predicts
at or below -6 for 88% (1d) to 100% (3d) of them, against 16 to 32% for
persistence (`results/nt_posthoc_hr_shrinkage.csv`). It effectively predicts
that every high-risk event goes away. That matches the ESA Kelvins finding
that persistence is very hard to beat on MSE_HR.

* `gb_delta_hist` vs `gb_delta` (does history help?): no difference at any
  horizon (|ΔMAE| ≤ 0.001, Holm p = 1).
* `trend_extrap` (extrapolating the recent slope) is much worse than
  persistence: risk trends do not continue linearly.

## D: direction of risk change

Pre-registered (baseline = momentum, the recent risk slope):

| target | horizon | positives | momentum | gb_dir | gb_dir_hist | Holm p (hist vs momentum) |
|---|---|---|---|---|---|---|
| rise (> +0.5 dec) | 1d | 53 | 0.020 | 0.075 | 0.065 | 1.00 |
| rise | 2d | 62 | 0.013 | 0.025 | 0.025 | 1.00 |
| rise | 3d | 61 | 0.018 | 0.022 | 0.026 | 1.00 |
| rise | early | 115 | 0.013 | 0.036 | 0.036 | **0.029** |
| rise_1 (> +1 dec) | all | 31 to 71 | 0.008 to 0.016 | 0.015 to 0.019 | 0.016 to 0.021 | ≥ 0.68 |
| rise, current ≥ -7 | all | 8 to 22 | 0.011 to 0.049 | 0.016 to 0.082 | 0.019 to 0.088 | 1.00 |
| fall (< -0.5 dec) | 1d / 2d / 3d / early | 460 / 961 / 1470 / 3470 | 0.05 / 0.09 / 0.14 / 0.39 | 0.79 / 0.90 / 0.95 / 0.98 | 0.79 / 0.89 / 0.95 / 0.98 | < 0.001 |

(Values are PR-AUC.) The single pre-registered "win" for `rise` (early) is
against momentum where momentum is undefined (one CDM, slope = 0), and the
absolute PR-AUC is 0.036. Brier skill scores for `rise` are ≤ 0, so the
probabilities are worse than predicting the base rate. **Rise is not
predictable from these data in any operationally useful way.**

The `fall` win over momentum is real but uninformative, because momentum
was the wrong baseline for falls.

### Post-hoc (not pre-registered; hypothesis-generating)

GB vs ranking by current risk level (`results/nt_posthoc_dir_vs_current_risk.csv`):

| target | 1d | 2d | 3d | early |
|---|---|---|---|---|
| fall: gb_dir_hist / current_risk | 0.79 / 0.61 | 0.89 / 0.79 | 0.95 / 0.88 | 0.98 / 0.93 |
| Holm p | < 0.001 | < 0.001 | < 0.001 | < 0.001 |

Among elevated events (current ≥ -7), which is the population an operator watches
(`results/nt_posthoc_fall_subgroup.csv`):

| horizon | n | fall rate | gb PR-AUC | current-risk PR-AUC | Holm p |
|---|---|---|---|---|---|
| 1d | 437 | 0.58 | **0.82** | 0.66 | < 0.001 |
| 2d | 615 | 0.78 | **0.91** | 0.84 | 0.001 |
| 3d | 862 | 0.87 | **0.96** | 0.91 | < 0.001 |
| early | 1942 | 0.92 | **0.98** | 0.94 | < 0.001 |

Interpretation: of the events that currently look risky, GB separates those
that will de-escalate from those that will not better than the risk number
alone. Operationally, this is "which alerts can probably wait". The flip
side is the same as the regression failure: the model is good at saying
risk goes away, and bad at saying when it does not. Caveats:

* Post-hoc, chosen after seeing that momentum was a poor fall baseline.
* The baseline is a single score. A fairer baseline is a small model on
  (current risk, time to TCA, miss distance), which has not been run.
* A missed "does not fall" event is the costly error. PR-AUC on the fall
  class does not measure that directly.
* Same data the protocol was tuned on. It needs confirming on the ESA test
  set with released labels (`docs/data_sources.md`) under a new protocol
  written before that data is opened.

## Bottom line for the paper

The honest headline is still negative for the targets people usually care
about. ML does not improve final-risk prediction for high-risk events, does
not predict escalation, and CDM-history features add nothing. One post-hoc
lead is worth a confirmatory test: predicting
**de-escalation** of currently elevated events.
