# Additional conjunction / CDM data: what exists and what is usable

Checked 2026-11-28. Licence statements are quoted from the source pages.
Nothing below has been downloaded into this repository.

## Recommendation

1. **Add now: ESA Collision Avoidance Challenge dataset on Zenodo**
   (DOI [10.5281/zenodo.4463683](https://zenodo.org/records/4463683), CC BY 4.0).
   The record says "the labels that were kept private during the competition,
   are also released". That gives an independent, labelled test set: 2,167
   events and 24,484 CDMs, hand-picked to over-represent high-risk events, per
   the Kelvins data page. It is the right place to confirm or kill the
   de-escalation lead in `docs/results_new_targets.md`, with a new protocol
   committed before the test labels are opened. Licence: attribution only, so
   redistribution and publication are fine. Acknowledge ESA and the US Space
   Surveillance Network. Caveat: I could not list the 221 MB zip's contents
   from here, because zenodo.org is blocked from this sandbox. Verify that the test
   labels and final CDMs are in it before planning around it.
2. **Use as a simulator, not as evidence: Kessler** (`pip install kessler`,
   v1.0.1, FDL Europe / ESA). It has CDM I/O and a probabilistic generative model
   of CDM sequences (Acciarini et al. 2020; Pinto et al. 2020). It is useful for
   stress-testing the pipeline and for pre-training. Synthetic results must not
   be reported as real-world performance. Licence is **ambiguous**: PyPI
   metadata says BSD, but the README says GPL-3.0 ("Get in touch with the
   authors for other licensing options"). Check the repository LICENSE file
   before vendoring code. Calling it as a separate tool to generate data is
   unaffected either way.
3. **Not worth it for this project now: Space-Track `cdm_public`.** It needs a
   free account. Per the API description, it returns only TCA, minimum range,
   Pc, object IDs, types and RCS. It has **no covariance and no state vectors**, so
   most of BEACON's features are missing. It is rate-limited (3 queries/day for
   all conjunctions). Full CDMs with covariance need elevated (operator) access.
   The Space-Track user agreement governs redistribution, and I have not verified its
   text. Assume raw records cannot be republished and only aggregate results
   can. Possible later use: a Pc-only persistence / direction study on recent
   data. It cannot extend the current feature set.
4. **Not usable: TraCSS (US Office of Space Commerce).** CDMs go only to
   registered owner/operators (for their own spacecraft) and national
   governments. Licence: "use, reproduce internally, and modify ... to support
   spaceflight safety, but not for further dissemination". Only derived
   products that cannot be reverse-engineered may be shared. Raw CDMs are not
   in the CC0 open tier. That rules it out for an open research dataset unless
   a partner operator runs the analysis in-house.
5. **Not available: operator / agency archives.** NASA CARA (Mashiku et al.,
   AMOS 2025: more than 450k CDMs from 2015 to 2018), Slingshot/OneWeb (Olson et al., AMOS
   2024: about 590k events), and TÜBİTAK UZAY (arXiv:2609.13191: 1,075 events) all use
   proprietary data with no release, DOI or licence. They are usable only through
   a data-sharing agreement.

## Bottom line

The only legally clean, real, labelled data worth adding is the ESA Zenodo
release, specifically its test labels. More volume of real CDMs with covariance does not
exist publicly. Getting it means partnering with an operator.

## Sources

* https://zenodo.org/records/4463683
* https://kelvins.esa.int/collision-avoidance-challenge/data/
* https://kelvins.esa.int/collision-avoidance-challenge/rules/
* https://pypi.org/project/kessler/
* https://space.commerce.gov/wp-content/uploads/2025/03/2-TraCSS-User-Agreement-and-Data-Use-Terms_03062025.pdf
* https://space.commerce.gov/wp-content/uploads/2025/08/TraCSS-Data-and-Information-Policy-and-User-Agreement-08132025-2.pdf
* https://apis.io/apis/spacetrack/spacetrack-conjunction-data-api/ (third-party API catalogue; Space-Track's own docs not read)
* https://amostech.com/TechnicalPapers/2025/ConjunctionRPO/Mashiku.pdf
* https://amostech.com/TechnicalPapers/2024/Conjunction-RPO/Olson.pdf
* https://arxiv.org/html/2609.13191
