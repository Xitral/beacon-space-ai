# BEACON Reproducibility Guide

This guide defines the expected environment, commands, outputs, and validation steps for reproducing the BEACON research artifact.

## Artifact scope

BEACON is a research prototype for calibrated, uncertainty-aware satellite conjunction triage using public conjunction data message data. It is not an operational orbit propagator or operational decision system.

The v0.3.0 release-candidate scope includes:

- leakage-safe event-level preprocessing,
- horizon snapshot construction for `early`, `3d`, `2d`, and `1d`,
- rare-event ranking and calibration baselines,
- Bayesian logistic and bootstrap uncertainty experiments,
- leakage-safe label and horizon definition (label CDM can never be the input),
- primary repeated stratified k-fold evaluation with corrected paired tests (`src/cv_eval.py`),
- repeated event-level split robustness,
- full risk-proxy feature ablation,
- 3D visual analytics viewer export,
- viewer validity guardrails,
- screenshot/JSON/HTML export mode,
- browser smoke-test helper for the viewer.

## Environment

Recommended environment:

```text
Python: 3.10
OS: Windows 11, macOS, or Linux
Browser for viewer: current Chrome or Edge
LaTeX: MiKTeX, TeX Live, or equivalent if building paper/main.pdf locally
```

Install Python dependencies from the repository root:

```bash
python -m pip install -r requirements.txt
```

## Data requirements

Raw data is not committed to this repository.

Place the public ESA Spacecraft Collision Avoidance Challenge training file in:

```text
data/raw/
```

The preprocessing script searches for a `.csv` or `.zip` file whose name contains `train`, such as:

```text
data/raw/train_data.csv
data/raw/train_data.zip
```

The training file must contain at least:

```text
event_id
time_to_tca
risk
```

A raw test file is optional. If a file whose name contains `test` is present, `src/inspect_data.py` will inspect it and write train/test column-comparison summaries. If it is absent, inspection continues with training data only.

## Fast validation

Run the test suite from the repository root:

```bash
python -m pytest -q
```

Expected result:

```text
all tests pass
```

The tests cover preprocessing behavior, event-level split leakage, feature exclusion, rare-event metrics, viewer export schema, optional raw test inspection, consolidated viewer scripts, and viewer export/smoke-test contracts.

## Full pipeline reproduction

Run the full pipeline from the repository root:

```bash
python src/run_all.py
```

The full pipeline performs inspection, preprocessing, horizon diagnostics, model training, calibration, Bayesian logistic baseline, bootstrap uncertainty, repeated split robustness, current-risk ablation, figure generation, and viewer data export.

For faster local iteration, repeated split parameters can be reduced:

```bash
python src/run_all.py --repeated-n-splits 3 --repeated-n-bootstraps 3 --risk-ablation-n-splits 3
```

The published-result ranges below correspond to the full settings rather than reduced local-iteration settings.

## Expected core outputs

A successful full run should produce these core outputs:

```text
data/processed/event_labels.csv
data/processed/horizon_snapshots.parquet
results/horizon_coverage.csv
results/horizon_post_tca_diagnostics.csv
results/baseline_metrics.csv
results/calibration_metrics.csv
results/bayesian_logistic_metrics.csv
results/uncertainty_metrics.csv
results/repeated_split_summary.csv
results/repeated_split_escalation_summary.csv
results/risk_ablation_summary.csv
results/cv_summary.csv
results/cv_comparisons.csv
results/cv_esa_summary.csv
figures/cv_pr_auc_by_horizon.png
figures/cv_escalation_10pct.png
figures/repeated_split_pr_auc.png
figures/repeated_split_top5_recall.png
figures/repeated_split_escalation_10pct.png
figures/risk_ablation_pr_auc.png
figures/risk_ablation_top5_recall.png
viewer/data/conjunction_events.json
```

`src/run_all.py` prints a pipeline output summary and reports missing files if any expected output was not created.

## Expected published-result ranges

The primary results come from `src/cv_eval.py` (10 x 5 repeated stratified event-level CV, pooled out-of-fold metrics) on the leakage-safe task definition. The label is the last CDM less than 1 day before TCA, and every input is at least 1 day before TCA. With the same data and full settings, expect pooled PR-AUC close to:

| Horizon | High-risk events | Current-risk PR-AUC | GB PR-AUC (mean over repeats) | GB without risk proxies |
|---|---:|---:|---:|---:|
| `1d` | 28 | `0.340` | about `0.43` | about `0.01` |
| `2d` | 24 | `0.208` | about `0.40` | about `0.01` |
| `3d` | 20 | `0.128` | about `0.28` | about `0.01` |
| `early` | 28 | `0.049` | about `0.07` | about `0.01` |

The qualitative findings that should reproduce:

- the GB-over-current-risk PR-AUC gap is positive but not significant after Nadeau-Bengio correction and Holm adjustment (`results/cv_comparisons.csv`),
- removing all risk proxies leaves near-random ranking,
- bootstrap-SD escalation does not beat ensemble-mean or current-risk escalation,
- none of the pre-registered improvement variants beats the GB baseline.

Versions up to `v0.3.0-rc1` reported a 1d PR-AUC of about `0.806`. Those numbers came from a horizon construction that leaked the label and are not valid.

The single-split scripts (`train_models.py`, `calibrate_models.py`, `bayesian_logistic.py`, `uncertainty.py`) and the 70/15/15 repeated-holdout scripts (`repeated_splits.py`, `risk_ablation.py`) still run and feed the viewer. Their test splits contain only about 4 high-risk events, so the paper makes no claims from them.

The primary CV takes about 90 minutes on 4 CPU cores. Use `python src/cv_eval.py --n-repeats 2 --skip-improvement` for a quick check.

## Viewer reproduction

Generate viewer data:

```bash
python src/export_orbit_viewer.py
```

Serve the viewer locally:

```bash
cd viewer
python -m http.server 8000
```

Open:

```text
http://localhost:8000
```

Hard refresh the browser, then open DevTools Console and run:

```javascript
runBeaconViewerSmokeTest()
```

Expected result:

```javascript
{ pass: true, failed: [], results: [...] }
```

See `docs/viewer_demo_checklist.md` for the manual demo/export QA sequence.

## Paper build

From the repository root:

```bash
cd paper
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

Expected output:

```text
paper/main.pdf
```

If `pdflatex` is not available, install MiKTeX or TeX Live and reopen the terminal before retrying.

## Known nondeterminism and caveats

- Some model outputs can vary slightly with platform, library versions, and stochastic training.
- The dataset is not redistributed, so exact reproduction requires the same public raw data files.
- Viewer geometry is an interpretability aid and may use fallback/reference-orbit geometry when absolute position columns are unavailable.
- Uncertainty volumes are probability-space visual proxies derived from predictive standard deviation and forecast horizon; they are not physical covariance ellipsoids.
- Small separations may be display-scaled for visibility, but the original `relative_distance_km` is preserved in exported data.
- The artifact has not been operationally validated and must not be used for real operational decisions.

## Release-candidate validation record

`docs/release_validation_v0.3.0.md` records release-candidate evidence for:

- commit SHA,
- test command and result,
- full pipeline command and result,
- paper build result,
- viewer smoke-test result,
- PNG/JSON/HTML export result,
- unresolved caveats.

## Regression and risk-direction targets

Pre-registered protocol: `docs/protocol_new_targets.md`. After `python src/preprocess.py`:

```bash
PYTHONWARNINGS=ignore python src/new_targets_eval.py   # ~12 min on 4 cores
python src/new_targets_posthoc.py                      # post-hoc checks, labelled
```

Outputs `results/nt_*.csv`; write-up in `docs/results_new_targets.md`.
Data sources review: `docs/data_sources.md`.
