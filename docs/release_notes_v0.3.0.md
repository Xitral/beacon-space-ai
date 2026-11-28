# BEACON v0.3.0 Release Notes Draft

Status: release candidate draft. These notes describe the v0.3.0 candidate; final archival status is tracked in `docs/release_validation_v0.3.0.md`.

## Summary

BEACON v0.3.0 turns the project from a modeling-only research artifact into a more complete uncertainty-aware visual analytics system for research-only satellite conjunction triage.

This release candidate adds viewer runtime consolidation, research-validity guardrails, exportable research snapshots, stronger test coverage, full-pipeline viewer export, reproducibility documentation, and paper framing for the interactive visual analytics contribution.

BEACON remains a research prototype. It is not an operational collision-avoidance system, orbit propagator, or maneuver recommendation system.

## Highlights

### Research pipeline

- Added explicit `scipy` dependency for Bayesian logistic regression.
- Added `src/export_orbit_viewer.py` to the full `src/run_all.py` pipeline.
- Added `viewer/data/conjunction_events.json` to expected full-pipeline outputs.
- Made optional raw test-data inspection non-blocking.
- Clarified raw training/test data expectations in `data/README.md`.

### Viewer and visual analytics

- Consolidated replaced viewer hotfix behavior into named runtime modules.
- Added scientifically explicit uncertainty-proxy visualization.
- Added screenshot/export mode with PNG, JSON, and HTML research snapshots.
- Added research-validity guardrails for data source, geometry mode, display scale, fallback/sample data, and non-operational constraints.
- Removed duplicate export controls and standardized on the `Screenshot / Export Mode` card.
- Added WebGL drawing-buffer preservation for more reliable PNG export.
- Added browser-console smoke test helper through `runBeaconViewerSmokeTest()`.
- Added viewer demo/export checklist.

### Tests

- Added event-level split leakage contract tests.
- Added feature exclusion / leakage metadata tests.
- Added rare-event metric contract tests.
- Added orbit viewer export schema tests.
- Added viewer static contract tests for runtime modules and export helpers.
- Added optional raw test-data inspection tests.

### Paper and documentation

- Added visual analytics framing to the abstract, research questions, methods, discussion, limitations, and conclusion.
- Added a formal interactive visual analytics viewer section to Markdown and LaTeX paper sources.
- Added `REPRODUCIBILITY.md`.
- Added `docs/release_validation_v0.3.0.md`.
- Added `docs/release_notes_v0.3.0.md`.

## Research framing

Public summary framing:

```text
BEACON combines leakage-safe rare-event ML evaluation, uncertainty-aware human-review escalation, and an interactive 3D visual analytics viewer for research-only model-grounded conjunction triage inspection.
```

The strongest supported claims are:

- After fixing label leakage, gradient boosting is directionally, but not significantly, better than current-risk ranking in PR-AUC, and current risk is better in ROC-AUC and top-10% recall.
- Without risk proxies, learned models are close to random.
- On the ESA held-out test labels (one pre-registered evaluation), current risk beats GB at -5 (2d PR-AUC 0.55 vs 0.31). Among elevated events, a CDM-history model ranks de-escalation well above chance (2d PR-AUC 0.74 against a 0.49 base rate).
- Bootstrap-SD escalation does not beat ensemble-mean or current-risk escalation.
- The viewer supports research inspection by exposing horizon evolution, uncertainty proxies, geometry provenance, display scaling, and non-operational guardrails.

## Unsupported claims

The current artifact does not support claims that:

- BEACON is operationally validated.
- BEACON recommends maneuvers.
- BEACON predicts collisions for operational use.
- Viewer uncertainty volumes are physical covariance ellipsoids.
- Display-scaled separations are true physical separations.
- Machine learning replaces CDM current risk.
- Learned models reliably outperform current-risk ranking (earlier figures came from label leakage).
- Bootstrap uncertainty is a useful escalation signal beyond the mean prediction.
- Non-risk CDM features carry independent predictive signal.

## Validation status

Final v0.3.0 archival validation covers:

- `docs/release_validation_v0.3.0.md` release record completion.
- `python -m pytest -q` test results.
- `python src/run_all.py` full-settings pipeline results.
- `paper/main.pdf` build result.
- `runBeaconViewerSmokeTest()` browser result.
- PNG/JSON/HTML snapshot export checks.
- README, paper, reproducibility guide, and changelog version consistency.

## Citation / DOI note

The current `CITATION.cff` remains aligned with the archived v0.2.2 Zenodo version DOI. A final v0.3.0 archive would require a new Zenodo version DOI and corresponding updates to:

- `CITATION.cff`,
- README DOI/version text,
- release notes,
- paper artifact availability section if needed.

The concept DOI should remain the same across versions.
