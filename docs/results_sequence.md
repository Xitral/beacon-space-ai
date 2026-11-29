# Results: sequence features, cost-sensitive and rank objectives (CV only)

Protocol: `docs/protocol_sequence.md` (committed and pushed before round 2
was run). Script: `src/method_search.py` (`--round 2`). Outputs:
`results/ms2_*` (label >= -5) and `results/ms2_esa_*` (label >= -6);
round 1 alone in `results/ms_*` / `results/ms_esa_*` (identical values for
shared variants). **No held-out test data was read.**

Sanity check: `gb` and `current_risk` reproduce `results/cv_fold_metrics.csv`
fold-for-fold (max abs. difference 0.0), so the folds are the same as the
paper's primary CV.

## Verdict

**No candidate meets the pre-registered bar** (beat `gb` *and*
`current_risk` on fold-level PR-AUC after Holm, without losing > 0.05 top-10%
recall). Against `gb`, no candidate is significant at any horizon or
threshold; the only Holm-significant differences vs `gb` are losses
(`gb_reg`).

What is directionally useful:

* **`lgb_rank`** (LightGBM LambdaRank on snapshot + sequence features) is
  the most consistent: best or tied-best PR-AUC at every horizon at -6
  (+0.04 to +0.05 over `gb` at 1d/2d/3d), +0.07 over `gb` at 1d at -5, and it
  recovers almost all of current risk's top-10% recall that `gb` gives up
  (2d 0.95 vs gb 0.88; 3d 0.99 vs 0.90; early 0.82 vs 0.68 at -5). At -6
  early it beats current risk after Holm (p_holm = 0.007), but so does
  plain `gb` there, so that is not new.
* **Sequence features** (`gb_seq`) add +0.01 to +0.03 PR-AUC over `gb`,
  never significant. They cannot help at `early` (a single CDM), where
  `gb_seq == gb` by construction.
* **Stronger fixed regularisation** (`gb_reg_strong`, `gb_seq_strong`)
  raises 1d PR-AUC by about +0.05 at -5 and restores recall, with mixed
  2d/3d effects. Consistent with the earlier finding that the reference GB
  is somewhat over-fitted with ~25 positives.
* **Cost-sensitive weighting** (positive weight 10) does not help: −0.02 to
  −0.04 vs `gb` at -5, ~0 at -6.
* **Simple models** (`lr_risk`, `lr_seq`, `lr_traj`) only match current
  risk at 1d-3d; small gains at `early`.

Fold-level gains of the best candidate vs the current reference numbers
(`gb`, fold-mean PR-AUC):

| threshold | horizon | gb | lgb_rank | diff | Holm p |
|---|---|---|---|---|---|
| -5 | 1d | 0.517 | 0.587 | +0.070 | 1.00 |
| -5 | 2d | 0.479 | 0.478 | −0.001 | 1.00 |
| -5 | 3d | 0.356 | 0.367 | +0.011 | 1.00 |
| -5 | early | 0.112 | 0.125 | +0.013 | 1.00 |
| -6 | 1d | 0.496 | 0.538 | +0.042 | 1.00 |
| -6 | 2d | 0.295 | 0.341 | +0.045 | 1.00 |
| -6 | 3d | 0.194 | 0.237 | +0.043 | 1.00 |
| -6 | early | 0.201 | 0.202 | +0.001 | 1.00 |

Holm is across all 15 candidates vs `gb` and 16 vs `current_risk` at 4 horizons per
metric and threshold (124 tests), which is deliberately conservative given
the size of the search.

## Full tables

### Label `final_risk >= -5`: fold-mean PR-AUC (top-10% recall)

| variant | 1d | 2d | 3d | early |
|---|---|---|---|---|
| `current_risk` | 0.423 (0.96) | 0.278 (0.96) | 0.199 (1.00) | 0.074 (0.82) |
| `gb` | 0.517 (0.95) | 0.479 (0.88) | 0.356 (0.90) | 0.112 (0.68) |
| `gb_seq` | 0.526 (0.96) | 0.487 (0.91) | 0.385 (0.92) | 0.112 (0.68) |
| `gb_seq_strong` | 0.572 (0.96) | 0.458 (0.95) | 0.411 (1.00) | 0.113 (0.80) |
| `lgb_rank` | 0.587 (0.95) | 0.478 (0.95) | 0.367 (0.99) | 0.125 (0.82) |
| `blend_seq` | 0.561 (0.96) | 0.499 (0.94) | 0.343 (0.97) | 0.127 (0.79) |
| `gb_cw10` | 0.494 (0.93) | 0.435 (0.91) | 0.313 (0.96) | 0.097 (0.73) |
| `gb_seq_cw10` | 0.526 (0.95) | 0.453 (0.93) | 0.359 (0.99) | 0.097 (0.73) |
| `lr_seq` | 0.417 (0.96) | 0.297 (0.96) | 0.187 (1.00) | 0.126 (0.86) |
| `gb_reg_strong` | 0.570 (0.96) | 0.468 (0.92) | 0.328 (0.98) | 0.113 (0.80) |
| `gb_mono` | 0.499 (0.95) | 0.500 (0.89) | 0.372 (0.94) | 0.110 (0.76) |
| `lr_risk` | 0.415 (0.96) | 0.274 (0.96) | 0.183 (0.95) | 0.115 (0.79) |

### Label `final_risk >= -6`: fold-mean PR-AUC (top-10% recall)

| variant | 1d | 2d | 3d | early |
|---|---|---|---|---|
| `current_risk` | 0.399 (0.97) | 0.215 (0.91) | 0.135 (0.86) | 0.073 (0.64) |
| `gb` | 0.496 (0.95) | 0.295 (0.84) | 0.194 (0.80) | 0.201 (0.70) |
| `gb_seq` | 0.517 (0.96) | 0.313 (0.84) | 0.213 (0.80) | 0.201 (0.70) |
| `gb_seq_strong` | 0.524 (0.97) | 0.323 (0.87) | 0.208 (0.83) | 0.201 (0.71) |
| `lgb_rank` | 0.538 (0.95) | 0.341 (0.86) | 0.237 (0.83) | 0.202 (0.72) |
| `blend_seq` | 0.506 (0.97) | 0.341 (0.87) | 0.235 (0.86) | 0.155 (0.75) |
| `gb_cw10` | 0.501 (0.95) | 0.293 (0.84) | 0.206 (0.81) | 0.190 (0.70) |
| `gb_seq_cw10` | 0.533 (0.96) | 0.307 (0.83) | 0.204 (0.82) | 0.190 (0.70) |
| `lr_seq` | 0.374 (0.97) | 0.220 (0.88) | 0.127 (0.81) | 0.175 (0.61) |
| `gb_reg_strong` | 0.509 (0.95) | 0.313 (0.87) | 0.200 (0.83) | 0.201 (0.71) |
| `gb_mono` | 0.475 (0.96) | 0.304 (0.86) | 0.192 (0.80) | 0.210 (0.70) |
| `lr_risk` | 0.401 (0.98) | 0.220 (0.89) | 0.133 (0.85) | 0.178 (0.57) |

Round-1-only variants not shown above (`gb_aux`, `gb_reg`, `lr_traj`,
`blend`, `blend_aux`) duplicate PR 5's candidates; see
`results/ms2_fold_metrics.csv`. Their results agree with PR 5: training on
the lower threshold alone and regressing final risk both hurt.

## Caveats

* Fold-level PR-AUC on ~5 positives per fold is noisy; pooled-OOF numbers
  (`*_repeat_metrics.csv`) give the same ordering with lower absolute
  values.
* `lgb_rank` adds a new dependency (`lightgbm`) and was run with fixed
  hyper-parameters; any held-out evaluation of it would be the third use of
  the ESA test labels and should be labelled exploratory.
* research-guard `audit.py eval` flags `masked_stratum_win`: at -6,
  `lgb_rank` and `gb_seq_strong` beat `gb` in all four horizons while the
  verdict retains the baseline. That is accurate and is the reason they are
  called "directional" above rather than dropped. The four horizons share
  events, so 4/4 is not an independent sign test, and the `early` margin
  for `lgb_rank` is +0.001. The flag does not change the verdict; it is the
  argument for treating `lgb_rank` as the one candidate worth a future
  pre-registered confirmation on new data.
