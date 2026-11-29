# Protocol: sequence features and cost-sensitive objectives (CV only)

Committed before the round-2 metrics were computed. Scope: directions not
covered by PR 5 (`docs/protocol_methods.md`): CDM-history sequence features,
cost-sensitive class weighting, and a learning-to-rank objective.

## Data and evaluation (unchanged)

* Leakage-free snapshots (`data/processed/horizon_snapshots.parquet`), labels
  `final_risk >= -5` (primary) and `>= -6` (ESA threshold, secondary).
* Same 10x5 event-level folds as `src/cv_eval.py` (seeds 42..51). The `gb`
  and `current_risk` columns must reproduce `results/cv_fold_metrics.csv`
  exactly.
* Primary metric: fold-level PR-AUC (mean over 50 folds), with pooled-OOF
  PR-AUC per repeat reported alongside. Secondary: top-10% recall.
* Tests: Nadeau-Bengio corrected t-test on the 50 fold differences, Holm
  correction across every candidate x reference x horizon comparison of a
  metric within a threshold.
* **The ESA held-out test labels are not read in this work.** They have
  already been used twice (PR 3 pre-registered, PR 5 exploratory). Any
  further use needs the author's explicit decision.

## Sequence features (`seq_*`)

Computed from every CDM with `time_to_tca >=` the snapshot CDM's
`time_to_tca` (asserted per row): count, max/min/mean/std of log-risk, mean
of the last three, OLS slope over the full history, linear extrapolation of
log-risk to TCA, number of up/down moves, fraction at the -30 floor, current
and minimum log10 miss distance and its slope.

## Round 1 (`results/ms_*`, run first, all reported)

`lr_risk, lr_traj, gb_mono, gb_seq, gb_aux, gb_reg, gb_reg_strong, blend,
blend_aux` as documented in `src/method_search.py`. `gb_mono`, `gb_aux`,
`gb_reg`, `lr_traj` and `blend_aux` overlap PR 5's candidates and are kept
only as replications. Disclosure: one smoke repeat (5 folds) of round 1 was
seen before this protocol was written; it showed `gb_seq` ahead of `gb` at
2d/3d.

## Round 2 candidates (fixed here, no tuning on test folds)

| name | definition |
| --- | --- |
| `gb_cw10` | `gb` with positive sample weight 10 (cost-sensitive) |
| `gb_seq_cw10` | `gb_seq` with positive sample weight 10 |
| `gb_seq_strong` | `gb_seq` with min leaf 40, L2 1.0, 15 leaves |
| `lgb_rank` | LightGBM `lambdarank` on base + seq features, one query per training fold, 150 trees, lr 0.05, 31 leaves |
| `lr_seq` | L2 logistic regression (C=1) on the risk-only sequence features + time to TCA |
| `blend_seq` | mean percentile rank of `current_risk` and `gb_seq` |

## Decision rule

A candidate "helps" only if it beats `gb` **and** `current_risk` on
fold-level PR-AUC at a horizon with Holm-adjusted p < 0.05, without losing
more than 0.05 top-10% recall to `current_risk`. Anything else is reported
as directional. No candidate is promoted to the held-out test from this
work alone.
