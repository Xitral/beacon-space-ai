# Results: alternative methods for the high-risk task

Protocol: `docs/protocol_methods.md`, committed before any of these metrics.
Code: `src/methods_eval.py` (`PYTHONPATH=src python src/methods_eval.py --heldout`,
about 9 min on 4 cores). Outputs: `results/methods_*.csv`.

The folds and seeds are the same as in the main benchmark. The two reference
rows (`current_risk`, `gb`) reproduce `results/cv_summary.csv` exactly.

## Cross-validation (10 × 5, label ≥ −5)

Pooled out-of-fold PR-AUC, mean over 10 repeats:

| Method | 1d | 2d | 3d | early |
| --- | ---: | ---: | ---: | ---: |
| current_risk (ref.) | 0.340 | 0.208 | 0.128 | 0.049 |
| gb (ref.) | 0.429 | 0.402 | 0.278 | 0.069 |
| **blend** (rank mean of current risk and gb_aux6) | **0.458** | 0.396 | **0.291** | **0.137** |
| gb_mono (monotone in risk, max_risk_estimate) | 0.403 | **0.407** | 0.274 | 0.077 |
| gb_reg (regress clipped final risk) | 0.253 | 0.311 | 0.072 | 0.043 |
| gb_aux6 (trained on −6 labels) | 0.230 | 0.264 | 0.142 | 0.080 |
| logit_small (7 physics features) | 0.196 | 0.205 | 0.134 | 0.076 |
| risk_tiebreak | 0.340 | 0.208 | 0.128 | 0.049 |
| max_risk (ESA max Pc) | 0.077 | 0.055 | 0.047 | 0.028 |

* **No candidate meets the pre-registered bar.** None beats both references
  at any horizon after Holm correction over 56 tests. The smallest Holm p
  for a positive difference is 0.32 (gb_mono vs current risk at 2d).
* **blend** has the best mean over horizons (0.320), the pre-registered
  selection rule. It beats current risk in 10 of 10 repeats at every
  horizon and gb in 7, 4, 5 and 10 of 10. It also keeps current risk's
  ROC-AUC (0.98 against GB's 0.93 at 2d) and almost all of its top-10%
  recall (93.8% vs 95.8% at 2d, against GB's 86.2%).
* **gb_mono** behaves like GB: monotone constraints neither help nor hurt.
* **Negative results:**
  * **max_risk** is far worse than current risk. The maximum-Pc bound
    ranks dilution-region events that never become high-risk.
  * **risk_tiebreak** gives the same result as current risk. Ties at the
    −30 floor hold no positives.
  * **gb_aux6** (−6 labels as training targets) and **gb_reg** both lose
    to GB. More positives at a looser threshold do not transfer to −5.
  * **logit_small** matches current risk and adds nothing.

## Held-out ESA test labels (exploratory second look)

This is a second use of the test labels, after `docs/protocol_confirm_test.md`,
so it is exploratory. Only the pre-selected candidate (blend) was evaluated.

| Horizon | Pos. | blend | current risk | gb | blend − current [95% CI] | blend − gb [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2d | 52 | 0.477 | 0.548 | 0.308 | −0.07 [−0.17, 0.04] | +0.17 [0.06, 0.29] |
| 3d | 46 | 0.447 | 0.400 | 0.361 | +0.05 [−0.11, 0.18] | +0.09 [−0.05, 0.22] |
| early | 52 | 0.251 | 0.230 | 0.110 | +0.02 [−0.05, 0.11] | +0.14 [0.06, 0.24] |

On held-out data, blend significantly beats GB at 2d and early. It is not
distinguishable from current risk at any horizon. GB alone, by contrast,
loses to current risk at −5 (Section 7.7 of the paper).

## Interpretation

The blend does not beat the CDM's own risk estimate. It is, however, the
only learned score that never significantly loses to current risk, in CV or
on held-out labels, while keeping GB's CV PR-AUC advantage. If the paper
recommends anything learned, it should be this rank blend rather than GB
alone. That recommendation is directional and exploratory, because it is
not significant after correction.
