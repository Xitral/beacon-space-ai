"""Post-hoc (NOT pre-registered) checks on new_targets_eval.py output.

Added after seeing results, see docs/protocol_new_targets.md "Deviations":
1. For `fall`, the pre-registered momentum baseline turned out to be a poor
   baseline (fall is mostly explained by the current risk level), so GB is
   also compared with the `current_risk` score.
2. Share of high-risk (final >= -6) events whose GB prediction sits at or
   below -6, explaining the mse_hr result.
"""
import numpy as np
import pandas as pd

from cv_eval import holm, nadeau_bengio_ttest

f = pd.read_csv("results/nt_dir_fold_metrics.csv")
rows = []
for target in ["fall", "rise", "rise_1", "rise_sub"]:
    for h in ["early", "3d", "2d", "1d"]:
        b = f[(f.target == target) & (f.horizon == h)].pivot_table(
            index=["repeat", "fold"], columns="variant", values="pr_auc"
        )
        d = (b["gb_dir_hist"] - b["current_risk"]).to_numpy()
        t, p = nadeau_bengio_ttest(d, 0.25)
        rows.append(dict(target=target, horizon=h, gb_dir_hist=b["gb_dir_hist"].mean(),
                         current_risk=b["current_risk"].mean(), fold_mean_diff=np.nanmean(d), nb_p=p))
out = pd.DataFrame(rows)
out["nb_p_holm"] = holm(out["nb_p"])
out.to_csv("results/nt_posthoc_dir_vs_current_risk.csv", index=False)
print(out.round(4).to_string(index=False))

pred = pd.read_parquet("results/nt_predictions.parquet")
hr = pred[pred.final_risk >= -6]
s = hr.groupby("horizon").apply(lambda g: pd.Series({
    "n_hr_rows": len(g),
    "gb_hist_pred_le_-6": float((g.reg_gb_delta_hist <= -6).mean()),
    "persistence_le_-6": float((g.reg_persistence <= -6).mean()),
    "gb_hist_mean_pred": float(g.reg_gb_delta_hist.mean()),
    "persistence_mean_pred": float(g.reg_persistence.mean()),
    "true_mean": float(g.final_risk.mean()),
}))
s.to_csv("results/nt_posthoc_hr_shrinkage.csv")
print(s.round(3).to_string())

# 3. `fall` restricted to elevated events (current_c >= -7): of the events an
#    operator is watching, can GB tell which will de-escalate?
from sklearn.metrics import average_precision_score

sub = pred[pred.in_subgroup]
rows = []
for (h, r, fo), g in sub.groupby(["horizon", "repeat", "fold"]):
    if g.y_fall.sum() == 0 or g.y_fall.sum() == len(g):
        continue
    rows.append(dict(horizon=h, repeat=r, fold=fo, n=len(g), pos=int(g.y_fall.sum()),
                     gb=average_precision_score(g.y_fall, g.fall_gb_dir_hist),
                     cur=average_precision_score(g.y_fall, g.fall_current_risk)))
fs = pd.DataFrame(rows)
res = []
for h, g in fs.groupby("horizon"):
    t, p = nadeau_bengio_ttest((g.gb - g.cur).to_numpy(), 0.25)
    pooled = sub[sub.horizon == h].groupby("repeat").apply(lambda x: pd.Series({
        "gb": average_precision_score(x.y_fall, x.fall_gb_dir_hist),
        "cur": average_precision_score(x.y_fall, x.fall_current_risk),
        "base_rate": x.y_fall.mean(), "n": len(x)})).mean()
    res.append(dict(horizon=h, n=int(pooled.n), fall_rate=pooled.base_rate, gb_pr_auc=pooled.gb,
                    current_risk_pr_auc=pooled.cur, nb_p=p))
res = pd.DataFrame(res)
res["nb_p_holm"] = holm(res["nb_p"])
res.to_csv("results/nt_posthoc_fall_subgroup.csv", index=False)
print(res.round(4).to_string(index=False))
