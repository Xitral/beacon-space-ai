# BEACON Project Summary

## One-line summary

BEACON is a reproducible trustworthy-AI research artifact for calibrated, uncertainty-aware satellite conjunction triage using public CDM data.

## Problem

Satellite operators must prioritize a very small number of potentially high-risk conjunction events from a much larger stream of routine warnings. Because high-risk events are rare, ordinary accuracy is not a meaningful success metric.

## Approach

BEACON evaluates rare-event triage across early, 3-day, 2-day, and 1-day prediction horizons. The project uses leakage-safe event-level splits and compares learned models against direct current-risk ranking.

The pipeline includes:

- event-level horizon preprocessing
- current-risk baseline
- logistic regression, random forest, and gradient boosting
- sigmoid calibration
- Bayesian logistic regression
- bootstrap gradient boosting uncertainty
- human-review escalation analysis
- repeated split robustness evaluation
- current-risk feature ablation

## Key result

Earlier results were inflated by label leakage: for many high-risk events, the horizon input CDM was the label CDM. On the leakage-safe task (10 x 5 repeated stratified CV, 20 to 28 high-risk events per horizon), gradient boosting has a higher mean PR-AUC than current-risk ranking (1d 0.43 vs 0.34), but no gap is significant after correction. Removing all risk proxies leaves near-random ranking, and bootstrap uncertainty does not beat ensemble-mean or current-risk escalation. See `paper/main.md`.

## Why it matters

BEACON demonstrates how a high-consequence rare-event ML system should be evaluated:

- split by event to avoid leakage
- emphasize PR-AUC and top-K recall instead of accuracy
- report calibration and uncertainty
- compare against realistic domain baselines
- ablate dominant domain features
- repeat event-level splits to reduce single-split sensitivity
- state limitations clearly

## Limitations

BEACON is a research prototype only. It uses public data, contains a small number of positive events, does not recommend maneuvers, has not been operationally validated, and uses a research-defined high-risk threshold.

## Best use

Use BEACON as a portfolio/research artifact demonstrating trustworthy AI evaluation, uncertainty-aware decision support, rare-event modeling, and space-domain ML methodology.
