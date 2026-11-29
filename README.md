# BEACON

[![CI](https://github.com/Xitral/beacon-space-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/Xitral/beacon-space-ai/actions/workflows/ci.yml)
[![LaTeX Paper](https://github.com/Xitral/beacon-space-ai/actions/workflows/latex.yml/badge.svg)](https://github.com/Xitral/beacon-space-ai/actions/workflows/latex.yml)
[![Version DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21209794.svg)](https://doi.org/10.5281/zenodo.21209794)
[![Concept DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21209119.svg)](https://doi.org/10.5281/zenodo.21209119)
![Python](https://img.shields.io/badge/python-3.10-blue)
![License](https://img.shields.io/badge/license-Apache--2.0-green)
![Status](https://img.shields.io/badge/status-research%20prototype-orange)
![Release Candidate](https://img.shields.io/badge/release%20candidate-v0.3.0--rc1-purple)

**BEACON (Bayesian Event Assessment for Conjunction Observation and Notification)** is a reproducible research project for calibrated, uncertainty-aware satellite conjunction triage using public CDM data.

BEACON is a research prototype only, not an operational system.

**Current development version:** `v0.3.0-rc1`. The latest archived reproducible artifact is `v0.2.2`; `v0.3.0-rc1` is a release candidate and does not yet have a final Zenodo version DOI.

## Citation and Archived Release

```text
Version DOI: 10.5281/zenodo.21209794
Concept DOI: 10.5281/zenodo.21209119
Archived version: v0.2.2
Current release candidate: v0.3.0-rc1
Repository: https://github.com/Xitral/beacon-space-ai
```

Use the version DOI to cite the exact v0.2.2 artifact used for reproducibility. Use the concept DOI to cite the overall BEACON archive across versions. If you use BEACON, also cite the original public dataset provider.

## License

BEACON source code on the current `main` branch is released under the Apache License 2.0. See [LICENSE](LICENSE) for details.

Licensing note: BEACON versions prior to `v0.3.0-rc1`, including the archived `v0.2.2` Zenodo version DOI listed above, were released under the MIT License. Beginning with `v0.3.0-rc1` and future releases, BEACON source code is released under the Apache License 2.0.

Documentation, figures, research materials, and demo scenarios are licensed under CC BY 4.0 unless otherwise noted. BEACON names, logos, and brand assets are not open-licensed unless explicitly marked.

## Research Focus

BEACON evaluates rare-event conjunction triage on the public ESA CDM dataset, with leakage-safe horizons, repeated stratified cross-validation, corrected paired tests, a full risk-proxy ablation, uncertainty-escalation baselines, and an interactive viewer for research-only inspection.

## Current Findings

**Headline: the standard horizon construction leaks the label.** If the input is "the closest CDM at least h days before TCA" and the label comes from the final CDM, then for 58%, 43% and 36% of high-risk events (1d / 2d / 3d) the input CDM *is* the label CDM. Under identical 10 x 5 CV this inflates 1-day PR-AUC from 0.43 to 0.62 for gradient boosting, from 0.50 to 0.75 for the bootstrap ensemble, and from 0.34 to 0.50 for current-risk ranking (`results/leakage_impact.csv`). Versions up to `v0.3.0-rc1`, including the archived `v0.2.2`, used that construction, and their results (for example a 1d PR-AUC of 0.81) are withdrawn.

This repository provides:

- a **leakage-free benchmark definition**: the label is the last CDM less than 1 day before TCA (ESA test protocol), every input is at least 1 day before TCA, and there is no fallback;
- a **regression test**, `assert_no_label_leakage`, that runs on every build, plus `src/legacy_protocol.py`, which reproduces the leak for auditing;
- an **honest re-evaluation** on the benchmark.

On the leakage-safe task (20 to 28 high-risk events per horizon, 10 x 5 repeated stratified CV):

- Gradient boosting has a higher mean PR-AUC than ranking by current CDM risk (1d 0.43 vs 0.34, 2d 0.40 vs 0.21, 3d 0.28 vs 0.13, early 0.07 vs 0.05). No gap is significant after Nadeau-Bengio correction and Holm adjustment, and current risk has the higher ROC-AUC and top-10% recall.
- With every risk proxy removed, the model is close to random. There is no evidence of predictive signal independent of the risk estimate.
- Bootstrap-ensemble uncertainty does not beat ensemble-mean or current-risk escalation.
- CDM-history features, a pooled-horizon model, and class weighting with tuning did not improve results.

On the ESA held-out test labels (Zenodo 10.5281/zenodo.4463683, evaluated once under the pre-registered `docs/protocol_confirm_test.md`, `src/confirm_test.py`):

- Current risk significantly beats gradient boosting at the -5 threshold. The 2d PR-AUC is 0.55 vs 0.31 (paired-bootstrap CI of the difference [-0.39, -0.09]). At ESA's own -6 threshold, GB is directionally ahead at every horizon, but only the earliest-CDM gap excludes zero, and that one is uncorrected. The ranking depends on the threshold, and neither method wins reliably.
- The one confirmed positive result is narrow. Among elevated events (current risk at least -7), a CDM-history model ranks future de-escalation well above chance: 2d PR-AUC 0.74 against a 0.49 base rate, and +0.28 [0.21, 0.35] over current risk. Within that subgroup, current risk is itself below chance, so this is not a win over a strong baseline.

See `paper/main.md` for the full analysis, including every variant tried.

## Reproducibility

```bash
python -m pip install -r requirements.txt
python src/run_all.py
python -m pytest -q
```

The primary evaluation is `src/cv_eval.py` (about 90 minutes on 4 cores). Its outputs are `results/cv_*.csv`.

Raw challenge data is not committed to the repository. See `data/README.md` for expected filenames and required columns.

## Documentation

- `REPRODUCIBILITY.md` defines the environment, commands, expected outputs, expected metric ranges, viewer checks, paper build steps, and caveats.
- `docs/release_validation_v0.3.0.md` records the current release-candidate validation status.
- `docs/release_notes_v0.3.0.md` contains draft release notes.
- `docs/reviewer_summary_v0.3.0.md` provides a short reviewer-facing summary.
- `docs/viewer_demo_checklist.md` provides manual viewer QA and export validation steps.

## Paper

The manuscript source is available in `paper/main.md` and `paper/main.tex`.
