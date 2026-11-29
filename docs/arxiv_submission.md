# arXiv submission sheet (draft, not submitted)

Build the source bundle with `tools/make_arxiv_bundle.sh`. It writes
`dist/beacon_arxiv_source.tar.gz` and test-compiles it the way arXiv does
(pdflatex with the shipped `.bbl`).

| Field | Value |
| --- | --- |
| Title | Label Leakage in Horizon-Based Conjunction Risk Prediction: A Leakage-Free Benchmark and Re-evaluation on the ESA CDM Dataset |
| Authors | Zander Polk |
| Primary category | cs.LG (Machine Learning) |
| Cross-list | astro-ph.IM (Instrumentation and Methods for Astrophysics) |
| Comments | 14 pages, 2 figures, 10 tables. Code and leakage regression test: https://github.com/Xitral/beacon-space-ai |
| License | CC BY 4.0 (recommended; matches the ESA dataset's license) |
| Journal-ref / DOI | leave blank |
| Report number | leave blank |

## Abstract (plain text, under arXiv's 1,920-character limit)

```
Machine-learning studies of satellite conjunction triage on the public ESA Kelvins conjunction data message (CDM) dataset commonly take the closest CDM at least h days before closest approach as the input and the event's final CDM as the label. We show that this construction leaks the label: when an event's last CDM is itself at least h days out, input and label are the same message, which is the case for 58%, 43% and 36% of high-risk training events at 1, 2 and 3 days. Under identical 10x5 repeated stratified cross-validation, the leak inflates 1-day PR-AUC from 0.43 to 0.62 for gradient boosting and from 0.34 to 0.50 for the CDM's own risk estimate. We release a leakage-free benchmark definition (label from the last CDM under 1 day before TCA, inputs at least 1 day out, no fallback), a regression test that enforces it, and a re-evaluation with pooled out-of-fold metrics, Nadeau-Bengio corrected tests and a full risk-proxy ablation. On the leakage-free task, gradient boosting is directionally but not significantly better than current-risk ranking, is near random without risk proxies, and bootstrap uncertainty adds nothing over the mean prediction for escalation; a pre-registered improvement phase gave no gain. In a single pre-registered evaluation on the ESA held-out test labels, current risk significantly outperforms gradient boosting at the -5 threshold (2-day PR-AUC 0.55 vs 0.31), while at ESA's -6 threshold gradient boosting is directionally ahead, so neither method wins reliably. The one confirmed positive result is narrow: among elevated events, a CDM-history model ranks future de-escalation well above chance.
```

## Before you submit (things only you can do)

1. If this is your first cs.LG submission, arXiv may ask for an endorsement.
   Request one from an established cs.LG author.
2. Upload `dist/beacon_arxiv_source.tar.gz` as the source, not the PDF.
3. Check the generated PDF preview, especially the tables in Sections 7.6
   and 7.7.
4. After it is announced, add the arXiv ID to `README.md`, `CITATION.cff` and
   the Zenodo record's related identifiers.
