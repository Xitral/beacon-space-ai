# Zenodo v0.3.0 record (draft, not published)

Create this from the existing BEACON record with **New version**, so that it
keeps the concept DOI `10.5281/zenodo.21209119`. Upload the GitHub release
archive for tag `v0.3.0`.

## Metadata

| Field | Value |
| --- | --- |
| Resource type | Software |
| Title | BEACON v0.3.0: leakage-free benchmark and re-evaluation for conjunction risk triage on the ESA CDM dataset |
| Creators | Polk, Zander |
| Version | 0.3.0 |
| License | Apache-2.0 (the README says v0.3.0-rc1 and later are Apache 2.0; `CITATION.cff` still says MIT, so fix that before tagging) |
| Keywords | label leakage; satellite conjunction assessment; conjunction data messages; rare events; benchmark; reproducibility; ESA Kelvins |
| Related identifier | is new version of `10.5281/zenodo.21209794` (v0.2.2) |
| Related identifier | references `10.5281/zenodo.4463683` (ESA Collision Avoidance Challenge dataset) |
| Related identifier | is supplement to the arXiv preprint (add the ID once it is announced) |

## Description

BEACON v0.3.0 corrects a label leak in all earlier versions, including the
archived v0.2.2 (10.5281/zenodo.21209794), and replaces their results.

**What was wrong.** Versions up to v0.3.0-rc1 built each h-day input as "the
closest CDM at least h days before TCA" and took the label from the event's
final CDM. When an event's last CDM was itself h days out, the input was the
label. This happened for 58%, 43% and 36% of high-risk training events at
1, 2 and 3 days. Events that never reached a horizon also fell back to a later
CDM. The reported 1-day PR-AUC of 0.81 in earlier versions is withdrawn.

**What this version provides.**

- A leakage-free task definition. The label is the last pre-TCA CDM under
  1 day before TCA, every input is at least 1 day before TCA, and there is no
  fallback.
- `assert_no_label_leakage`, which runs on every build. Tests also check that
  the rebuilt legacy construction does leak.
- A measured leak impact under identical CV. At 1 day, GB PR-AUC falls from
  0.62 to 0.43 and current-risk PR-AUC from 0.50 to 0.34.
- A re-evaluation with 10x5 repeated stratified event-level CV, pooled
  out-of-fold metrics, Nadeau-Bengio corrected tests with Holm adjustment, and
  a full risk-proxy ablation.
- A single pre-registered evaluation on the ESA held-out test labels.

**Main results.**

- Gradient boosting is not significantly better than ranking by the CDM's own
  risk estimate.
- On the held-out test labels, current risk is significantly better at the -5
  threshold (2-day PR-AUC 0.55 vs 0.31). At ESA's -6 threshold GB is
  directionally ahead, so neither method wins reliably.
- Without risk proxies, the models are near random.
- Bootstrap uncertainty adds nothing over the mean prediction for escalation.
- The one confirmed positive result is narrow: among elevated events, a
  CDM-history model ranks future de-escalation well above chance.

The ESA raw data is not redistributed. See `data/README.md`.

BEACON is a research artifact, not an operational collision-avoidance
system.

## Release checklist (you)

1. Merge the PR, then bump `CITATION.cff` (version 0.3.0, date, license
   Apache-2.0, abstract) and move the CHANGELOG "Unreleased" section to
   `v0.3.0`.
2. Tag `v0.3.0` and create the GitHub release. The Zenodo GitHub integration
   archives it automatically, or you can upload the archive by hand with
   **New version**.
3. Paste the metadata and description above and publish.
4. Put the new version DOI into `README.md` and `CITATION.cff`.
