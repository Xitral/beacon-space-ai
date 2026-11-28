# BEACON v0.3.0 Reviewer Summary

## One-sentence summary

BEACON is a reproducible research artifact that shows how label leakage inflates conjunction-triage results. On a leakage-safe evaluation, it finds no reliable improvement of gradient-boosted triage over the CDM's own risk estimate. It also includes an interactive 3D viewer for research-only inspection.

## Problem

Satellite conjunction assessment is a rare-event decision-support problem. Most conjunction warnings are routine, but a very small number may deserve additional human review. Accuracy is not a useful primary metric because the positive class is extremely rare.

## What is new in this artifact

BEACON emphasizes research-validity rather than operational deployment:

1. Event-level train/validation/test splitting by `event_id` to prevent leakage across multiple CDM observations from the same conjunction.
2. Early-warning horizon snapshots at `early`, `3d`, `2d`, and `1d`.
3. Comparison against direct current-risk ranking as a strong domain baseline.
4. Probability calibration and rare-event ranking metrics.
5. Bootstrap predictive uncertainty tested against ensemble-mean and current-risk escalation baselines.
6. Leakage-safe horizons: the label CDM is the last CDM less than 1 day before TCA, every input is at least 1 day before TCA, and a test enforces it.
7. Repeated stratified 10 x 5 event-level CV with pooled out-of-fold metrics and Nadeau-Bengio corrected tests.
8. A full risk-proxy ablation (probability, miss vector, Mahalanobis distance, covariances).
9. Interactive 3D visual analytics viewer with uncertainty proxies, data-validity guardrails, display-scale warnings, and exportable research snapshots.

## Core results

Earlier versions reported strong gains that came from label leakage. For many high-risk events, the "1d/2d/3d" input CDM was the label CDM itself. On the leakage-safe task, with 10 x 5 repeated stratified CV and pooled out-of-fold PR-AUC:

| Horizon | High-risk events | GB PR-AUC | Current-risk PR-AUC | Holm-corrected *p* |
|---|---:|---:|---:|---:|
| `1d` | 28 | `0.429` | `0.340` | `1.00` |
| `2d` | 24 | `0.402` | `0.208` | `0.59` |
| `3d` | 20 | `0.278` | `0.128` | `1.00` |
| `early` | 28 | `0.069` | `0.049` | `1.00` |

- GB is directionally better than current risk, but no gap is significant after correction, and current risk has the higher ROC-AUC and top-10% recall.
- With every risk proxy removed, GB falls to PR-AUC of about 0.01, so the learned signal is re-weighted risk information.
- Bootstrap-SD escalation does not beat ensemble-mean or current-risk escalation. The paper no longer claims that uncertainty is a useful escalation signal.
- Pre-registered improvements (CDM-history features, a pooled-horizon model, class weighting and tuning) did not help.

## Viewer contribution

The viewer is a research-only visual analytics interface. It helps inspect selected conjunction triage cases across horizons, showing:

- target and secondary path overlays,
- displayed separation,
- model probability,
- predictive uncertainty,
- uncertainty proxy volumes,
- geometry mode and source/fallback guardrails,
- display scale and original-distance preservation,
- screenshot/JSON/HTML research exports.

The viewer is not an operational propagator. If absolute target/secondary positions are unavailable, it uses relative-state, miss-distance, or deterministic reference-orbit approximations for interpretability.

## Limitations

- Raw data is not redistributed.
- The number of high-risk events is small.
- The results use public challenge data and are not externally operationally validated.
- The main learned models include the CDM current-risk feature.
- Bootstrap uncertainty is Bayesian-inspired, not fully Bayesian.
- Viewer uncertainty volumes are probability-space visual proxies, not orbital covariance ellipsoids.
- Viewer geometry is for interpretation and communication only.
- BEACON does not recommend maneuvers.

## Reproduction

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Run tests:

```bash
python -m pytest -q
```

Run the full pipeline:

```bash
python src/run_all.py
```

Run the viewer:

```bash
python src/export_orbit_viewer.py
cd viewer
python -m http.server 8000
```

Then open `http://localhost:8000`, hard refresh, and run:

```javascript
runBeaconViewerSmokeTest()
```

See `REPRODUCIBILITY.md` and `docs/viewer_demo_checklist.md` for full details.

## Recommended reviewer lens

BEACON should be reviewed as a research artifact for trustworthy evaluation and visual analytics, not as an operational space-safety product.

The key evaluation question is:

```text
Does the artifact make rare-event conjunction triage more reproducible, leakage-aware, uncertainty-aware, and inspectable?
```
