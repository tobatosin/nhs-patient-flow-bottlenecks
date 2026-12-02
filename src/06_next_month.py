"""Step 6 (RQ3): do the indicators improve next-month prediction?

Target: whether a trust is in the worst 25% of trusts for the outcome in a given month.

Publication lags. Every input is lagged to the month in which it would actually have been
published, so the model only sees information available at the time of the prediction:
  * last published outcome: t-2
  * workforce (staff, sickness): t-5 (sickness t-6 in the conservative setting)
  * Staff Survey work pressure: from the month after publication (t-1)
  * bed occupancy (KH03) and attendances per bed: t-5
  * Discharge Ready Date measures: t-2 (t-3 in the conservative setting)
  * attendances relative to earlier level: t-2

Models (all include season and benchmark group / region):
  N0 - baseline: last published outcome + season + context
  N1 - N0 plus all workforce, capacity and demand indicators, added jointly

Training: March 2024 (or April 2024) to June 2025. Test: July 2025 to June 2026.
The flagging threshold is set from time-ordered validation blocks inside the training period
(80% recall). Gains of N1 over N0 use 1,000 trust-level bootstrap resamples.

Outputs: results/nextmonth_results.csv, results/nextmonth_gains.csv
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score as ap, roc_auc_score as auc

from config import RESULTS, OUTCOMES, TEST_WINDOW, SEED
from data_prep import load
from models_common import make_model, thr_for_recall, at_thr, CTX

t = load()
t["m"] = pd.PeriodIndex(t.month, freq="M")
INDICATORS = ["log_fte", "sickness", "fte_change", "work_pressure", "occupancy", "same_day", "delay",
              "att_per_bed", "att_vs_past"]


def build(drd_lag, sick_lag=5):
    """Trust-month modelling table with every input shifted by its publication lag."""
    g = t.groupby("org_code")
    lag = lambda c, k: g[c].shift(k)
    d = t[["org_code", "month", "benchmark_group", "region"]].copy()
    month_of_year = t.m.dt.month
    d["sin"] = np.sin(2 * np.pi * month_of_year / 12)   # season, as a smooth cycle
    d["cos"] = np.cos(2 * np.pi * month_of_year / 12)
    for c in OUTCOMES.values():
        # target: worst 25% of trusts in this month
        d["y_" + c] = t.groupby("month")[c].transform(lambda s: (s >= s.quantile(.75)).astype(float)).where(t[c].notna())
        d["last_" + c] = lag(c, 2)
    d["log_fte"] = lag("log_fte", 5)
    d["sickness"] = lag("sickness_rate_pct", sick_lag)
    d["fte_change"] = lag("fte_change_12m_pct", 5)
    d["work_pressure"] = lag("work_pressure", 1)
    d["occupancy"] = lag("ga_occupancy_pct", 5)
    d["same_day"] = lag("pct_same_day", drd_lag)
    d["delay"] = lag("avg_delay_days", drd_lag)
    d["att_per_bed"] = lag("log_attend_per_bed", 5)
    d["att_vs_past"] = lag("attend_vs_past", 2)
    return d


def time_ordered_threshold(tr, y, num, alg):
    """Choose the 80%-recall threshold on 4 later blocks of training months, each predicted by a model
    trained only on earlier months. Returns the threshold and the validation predictions."""
    months = sorted(tr.month.unique())
    blocks = np.array_split(months, 5)
    ys, ps = [], []
    for b in range(1, 5):
        fit = tr[tr.month < blocks[b][0]]
        ev = tr[tr.month.isin(blocks[b])]
        mdl = make_model(alg, num).fit(fit[num + CTX], fit[y])
        ys.append(ev[y].values)
        ps.append(mdl.predict_proba(ev[num + CTX])[:, 1])
    yo, po = np.concatenate(ys), np.concatenate(ps)
    return thr_for_recall(yo, po), yo, po


def run(drd_lag, sick_lag, train_start, n_boot=1000):
    d = build(drd_lag, sick_lag)
    tr_m = (d.month >= train_start) & (d.month <= "2025-06")
    te_m = (d.month >= TEST_WINDOW[0]) & (d.month <= TEST_WINDOW[1])
    rows, preds = [], {}
    for oname, c in OUTCOMES.items():
        y = "y_" + c
        base = ["last_" + c, "sin", "cos"]
        for mname, num in [("N0", base), ("N1", base + INDICATORS)]:
            for alg in ["logistic", "boosting"]:
                tr, te = d[tr_m & d[y].notna()], d[te_m & d[y].notna()]
                thr, *_ = time_ordered_threshold(tr, y, num, alg)
                p = make_model(alg, num).fit(tr[num + CTX], tr[y]).predict_proba(te[num + CTX])[:, 1]
                preds[(oname, mname, alg)] = pd.DataFrame({"org": te.org_code.values, "y": te[y].values, "p": p})
                rows.append(dict(drd_lag=f"t-{drd_lag}", sick_lag=f"t-{sick_lag}", train_start=train_start,
                                 outcome=oname, model=mname, algorithm=alg, n_test=len(te),
                                 pr_auc=ap(te[y], p), roc_auc=auc(te[y], p), **at_thr(te[y], p, thr)))
    # Bootstrap the N1 - N0 gain, resampling trusts (all of a trust's months together)
    rng = np.random.default_rng(SEED)
    gains = []
    for oname in OUTCOMES:
        for alg in ["logistic", "boosting"]:
            a, b = preds[(oname, "N0", alg)], preds[(oname, "N1", alg)]
            orgs = a.org.unique()
            idx = {o: np.where(a.org.values == o)[0] for o in orgs}
            gpr, groc = [], []
            for _ in range(n_boot):
                s = np.concatenate([idx[o] for o in rng.choice(orgs, len(orgs))])
                if a.y.values[s].min() == a.y.values[s].max():
                    continue
                gpr.append(ap(b.y.values[s], b.p.values[s]) - ap(a.y.values[s], a.p.values[s]))
                groc.append(auc(b.y.values[s], b.p.values[s]) - auc(a.y.values[s], a.p.values[s]))
            gains.append(dict(drd_lag=f"t-{drd_lag}", sick_lag=f"t-{sick_lag}", train_start=train_start,
                              outcome=oname, algorithm=alg,
                              gain_pr_auc=ap(b.y, b.p) - ap(a.y, a.p),
                              pr_ci=f"{np.percentile(gpr, 2.5):+.3f} to {np.percentile(gpr, 97.5):+.3f}",
                              gain_roc_auc=auc(b.y, b.p) - auc(a.y, a.p),
                              roc_ci=f"{np.percentile(groc, 2.5):+.3f} to {np.percentile(groc, 97.5):+.3f}"))
    return pd.DataFrame(rows), pd.DataFrame(gains)


if __name__ == "__main__":
    R, G = [], []
    # Two publication-lag settings: assumed lags, and the conservative lags confirmed by the release-date audit
    for drd_lag, sick_lag, start in [(2, 5, "2024-03"), (3, 6, "2024-04")]:
        r, g = run(drd_lag, sick_lag, start)
        R.append(r)
        G.append(g)
    R, G = pd.concat(R), pd.concat(G)
    R.to_csv(RESULTS / "nextmonth_results.csv", index=False)
    G.to_csv(RESULTS / "nextmonth_gains.csv", index=False)
    pd.set_option("display.width", 250)
    print(R.round(3).to_string(index=False))
    print(G.round(3).to_string(index=False))
