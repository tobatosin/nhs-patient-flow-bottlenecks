"""Step 5 (RQ2): which indicator groups help identify trusts at persistent risk?

Design (one row per trust, 119 trusts):
  * Inputs  - each indicator averaged over October 2023 to September 2024.
  * Target  - "persistent risk": the trust is in the worst 25% of trusts for the outcome in at least
              half of the months from February 2025 to June 2026 (with data for at least 80% of them).
              The gap between the windows means the inputs could have been published before the target.
  * Models  - M0 context only (benchmark group and region); M1 + workforce; M2 + capacity;
              M3 + demand; M4 all three; and M4 with each group removed in turn.
  * Methods - logistic regression and gradient boosting; stratified 5-fold cross-validation repeated
              10 times; the flagging threshold is chosen inside each training fold (inner 3-fold CV)
              to reach 70%, 80% or 90% recall.
  * Uncertainty - gains in PR-AUC and ROC-AUC over M0 with 2,000 trust-level bootstrap resamples.
  * Robustness  - five alternative target definitions (5 repeats).

Outputs: results/persistent_results.csv, persistent_gains.csv, persistent_pooled.csv, persistent_probabilities.csv
Runtime: up to about an hour on a laptop (92 cross-validated model runs plus bootstraps).
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score as ap, roc_auc_score as auc
from sklearn.model_selection import StratifiedKFold

from config import RESULTS, INPUT_WINDOW, TARGET_WINDOW, OUTCOMES, SEED
from data_prep import load
from models_common import make_model, thr_for_recall, CTX

t = load()

# ---- Trust-level inputs (averaged over the input window) ------------------
inp = t[(t.month >= INPUT_WINDOW[0]) & (t.month <= INPUT_WINDOW[1])]
X = inp.groupby("org_code").agg(
    benchmark_group=("benchmark_group", "first"), region=("region", "first"),
    log_fte=("log_fte", "mean"), sickness=("sickness_rate_pct", "mean"),
    work_pressure=("work_pressure", "mean"), fte_change=("fte_change_12m_pct", "mean"),
    occupancy=("ga_occupancy_pct", "mean"), same_day=("pct_same_day", "mean"), delay=("avg_delay_days", "mean"),
    att_per_bed=("log_attend_per_bed", "mean"), att_mean=("attend_type1", "mean"), att_sd=("attend_type1", "std"))
X["att_cv"] = X.att_sd / X.att_mean          # month-to-month variation in attendances
X = X.drop(columns=["att_mean", "att_sd"])

WORKFORCE = ["log_fte", "sickness", "work_pressure", "fte_change"]
CAPACITY = ["occupancy", "same_day", "delay"]
DEMAND = ["att_per_bed", "att_cv"]
MODELS = {
    "M0 baseline": [], "M1 +workforce": WORKFORCE, "M2 +capacity": CAPACITY, "M3 +demand": DEMAND,
    "M4 all three": WORKFORCE + CAPACITY + DEMAND,
    "M4 − workforce": CAPACITY + DEMAND, "M4 − capacity": WORKFORCE + DEMAND, "M4 − demand": WORKFORCE + CAPACITY,
}

# ---- Target ---------------------------------------------------------------
w = t[(t.month >= TARGET_WINDOW[0]) & (t.month <= TARGET_WINDOW[1])]


def target(col, cut=.25, persist=.5, mode="monthly"):
    """1 if the trust is persistently among the worst-performing trusts, else 0."""
    if mode == "average":
        m = w.groupby("org_code")[col].mean()
        return (m >= m.quantile(1 - cut)).astype(int).reindex(X.index)
    worst = w.groupby("month")[col].transform(lambda s: (s >= s.quantile(1 - cut)).astype(float)).where(w[col].notna())
    g = pd.DataFrame({"o": w.org_code, "f": worst}).groupby("o").f
    return ((g.mean() >= persist) & (g.count() >= .8 * w.month.nunique())).astype(int).reindex(X.index)


TARGETS = {
    "Main (worst 25%, ≥50% of months)": dict(),
    "Persistence ≥40% of months": dict(persist=.4),
    "Persistence ≥60% of months": dict(persist=.6),
    "Worst 20% each month": dict(cut=.20),
    "Worst 33% each month": dict(cut=1 / 3),
    "Worst 25% on average rate": dict(mode="average"),
}


# ---- Cross-validation -----------------------------------------------------
def cv(y, num, alg, repeats=10, targets=(.8,)):
    """Repeated stratified 5-fold CV. Returns per-repeat metrics and the averaged out-of-fold probabilities."""
    out, P = [], np.zeros(len(y))
    for r in range(repeats):
        skf = StratifiedKFold(5, shuffle=True, random_state=SEED + r)
        oof = np.zeros(len(y))
        thr = {tg: np.zeros(len(y)) for tg in targets}
        for tr, te in skf.split(X, y):
            Xtr, ytr = X.iloc[tr], y.iloc[tr]
            # Inner CV on the training trusts only, to choose the threshold without touching the test fold
            inner = np.zeros(len(tr))
            for itr, ite in StratifiedKFold(3, shuffle=True, random_state=SEED + r).split(Xtr, ytr):
                m = make_model(alg, num).fit(Xtr.iloc[itr][num + CTX], ytr.iloc[itr])
                inner[ite] = m.predict_proba(Xtr.iloc[ite][num + CTX])[:, 1]
            m = make_model(alg, num).fit(Xtr[num + CTX], ytr)
            oof[te] = m.predict_proba(X.iloc[te][num + CTX])[:, 1]
            for tg in targets:
                thr[tg][te] = thr_for_recall(ytr.values, inner, tg)
        P += oof / repeats
        yy = y.values
        for tg in targets:
            f = oof >= thr[tg]
            tp, fp = (f & (yy == 1)).sum(), (f & (yy == 0)).sum()
            out.append(dict(repeat=r, target=tg, pr_auc=ap(yy, oof), roc_auc=auc(yy, oof), recall=tp / yy.sum(),
                            precision=tp / max(tp + fp, 1), flagged=tp + fp, missed=yy.sum() - tp, false_alarms=fp))
    return pd.DataFrame(out), P


def boot(y, pa, pb, n=2000):
    """95% bootstrap intervals (resampling trusts) for the PR-AUC and ROC-AUC gain of model b over model a."""
    rng = np.random.default_rng(SEED)
    gp, gr, yv = [], [], y.values
    for _ in range(n):
        s = rng.integers(0, len(yv), len(yv))
        if yv[s].min() == yv[s].max():
            continue
        gp.append(ap(yv[s], pb[s]) - ap(yv[s], pa[s]))
        gr.append(auc(yv[s], pb[s]) - auc(yv[s], pa[s]))
    return np.percentile(gp, [2.5, 97.5]), np.percentile(gr, [2.5, 97.5])


def job(args):
    tname, oname, alg, mname, reps = args
    y = target(OUTCOMES[oname], **TARGETS[tname])
    r, probs = cv(y, MODELS[mname], alg, repeats=reps, targets=(.7, .8, .9))
    return tname, oname, alg, mname, r, probs, y


MAIN = "Main (worst 25%, ≥50% of months)"
JOBS = [(MAIN, o, a, m, 10) for o in OUTCOMES for a in ["logistic", "boosting"] for m in MODELS]
JOBS += [(tn, o, a, m, 5) for tn in list(TARGETS)[1:] for o in OUTCOMES for a in ["logistic", "boosting"]
         for m in ["M0 baseline", "M1 +workforce", "M4 all three"]]

if __name__ == "__main__":
    print("Trusts:", len(X), "| at persistent risk:",
          {o: int(target(c).sum()) for o, c in OUTCOMES.items()})
    with ProcessPoolExecutor(2) as ex:
        res = list(ex.map(job, JOBS))

    rows, probs, ys = [], {}, {}
    for tname, o, a, m, r, P, y in res:
        probs[(tname, o, a, m)] = P
        ys[(tname, o)] = y
        r["f1"] = 2 * r.precision * r.recall / (r.precision + r.recall).replace(0, np.nan)
        for tg, s in r.groupby("target"):
            rows.append(dict(target_def=tname, outcome=o, algorithm=a, model=m, recall_target=tg,
                             positives=int(y.sum()), pr_auc=s.pr_auc.mean(), pr_auc_sd=s.pr_auc.std(),
                             roc_auc=s.roc_auc.mean(), roc_auc_sd=s.roc_auc.std(), recall=s.recall.mean(),
                             precision=s.precision.mean(), f1=s.f1.mean(), flagged=s.flagged.mean(),
                             correct=(s.flagged - s.false_alarms).mean(), false_alarms=s.false_alarms.mean(),
                             missed=s.missed.mean()))
    pd.DataFrame(rows).to_csv(RESULTS / "persistent_results.csv", index=False)

    gains = []
    for (tname, o, a, m), P in probs.items():
        y = ys[(tname, o)]
        if m == "M0 baseline":
            continue
        if m.startswith("M4 −"):   # unique contribution: full model vs full model without one group
            base, comp, label = P, probs[(tname, o, a, "M4 all three")], "Unique: " + m.replace("M4 − ", "")
        else:                      # gain over the context-only baseline
            base, comp, label = probs[(tname, o, a, "M0 baseline")], P, m
        (pl, ph), (rl, rh) = boot(y, base, comp)
        gains.append(dict(target_def=tname, outcome=o, algorithm=a, model=label,
                          pr_auc_pooled=ap(y, comp), gain_pr=ap(y, comp) - ap(y, base), pr_lo=pl, pr_hi=ph,
                          roc_auc_pooled=auc(y, comp), gain_roc=auc(y, comp) - auc(y, base), roc_lo=rl, roc_hi=rh))
    pd.DataFrame(gains).to_csv(RESULTS / "persistent_gains.csv", index=False)

    pd.DataFrame([dict(target_def=k[0], outcome=k[1], algorithm=k[2], model=k[3],
                       pr_auc_pooled=ap(ys[k[:2]], v), roc_auc_pooled=auc(ys[k[:2]], v))
                  for k, v in probs.items()]).to_csv(RESULTS / "persistent_pooled.csv", index=False)

    # Cross-validated probabilities for each trust (main target) - used by the dashboard
    pr = pd.DataFrame({f"{o} | {a} | {m}": v for (tn, o, a, m), v in probs.items() if tn == MAIN}, index=X.index)
    for o in OUTCOMES:
        pr[f"{o} | observed"] = ys[(MAIN, o)]
    pr.to_csv(RESULTS / "persistent_probabilities.csv")
    print("done:", len(rows), "result rows")
