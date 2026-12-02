"""Step 4: regression diagnostics for the RQ1 models.

Checks:
  * Multicollinearity - variance inflation factors (VIF), between trusts with the controls and
    within trusts on two-way demeaned indicators.
  * Model specification - Ramsey's RESET test; refits on a logit (handovers) and rank scale.
  * Influence - Cook's distance (cut-off 4/n) and a refit without the influential trusts.
  * Correlated pair - staff per attendance and attendances per bed removed in turn.
  * Leave-one-trust-out - every model refitted 118 times, leaving out one trust each time.

Outputs (results/diagnostics/): vif.csv, influence.csv, alternative_fits.csv, scale_checks.csv,
loo_raw.csv, loo_summary.csv
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from config import RESULTS
from data_prep import load, add_regression_columns, BETWEEN_X, WITHIN_X, LABELS, effect

OUTDIR = RESULTS / "diagnostics"
OUTDIR.mkdir(exist_ok=True)
t = add_regression_columns(load())
OUT = {"log_trolley": "Trolley waits", "handover_pct_over30": "Handover delays"}
Z = 1.96


def vif(X):
    """VIF for each column: 1 / (1 - R^2) from regressing it on all the others."""
    X = X.values.astype(float)
    out = []
    for j in range(X.shape[1]):
        y = X[:, j]
        Zm = np.column_stack([np.ones(len(y)), np.delete(X, j, 1)])
        u = y - Zm @ np.linalg.lstsq(Zm, y, rcond=None)[0]
        out.append(1 / (u @ u / ((y - y.mean()) @ (y - y.mean()))))
    return out


def hc1(y, X):
    """OLS with HC1 robust standard errors. Returns coefficients, SEs, residuals, fitted values, (X'X)^-1."""
    Xv, yv = X.values.astype(float), y.values.astype(float)
    n, k = Xv.shape
    XtXi = np.linalg.pinv(Xv.T @ Xv)
    b = XtXi @ Xv.T @ yv
    u = yv - Xv @ b
    V = XtXi @ (Xv.T * u ** 2) @ Xv @ XtXi * n / (n - k)
    return pd.Series(b, X.columns), pd.Series(np.sqrt(np.diag(V)), X.columns), u, Xv @ b, XtXi


def pval(b, se):
    return 2 * stats.norm.sf(abs(b / se))


def design(d):
    """Indicators plus benchmark-group and region dummies (first category dropped) and a constant."""
    D = pd.concat([pd.get_dummies(d.benchmark_group, prefix="bg", drop_first=True, dtype=float),
                   pd.get_dummies(d.region, prefix="rg", drop_first=True, dtype=float)], axis=1)
    X = pd.concat([d[BETWEEN_X], D], axis=1)
    X.insert(0, "const", 1.0)
    return X


def reset(y, X):
    """Ramsey RESET: do squared and cubed fitted values add explanatory power? Returns F and p."""
    f = X.values @ np.linalg.lstsq(X.values, y.values, rcond=None)[0]
    u = y.values - f
    n, k = X.shape
    X2 = np.column_stack([X.values, f ** 2, f ** 3])
    u2 = y.values - X2 @ np.linalg.lstsq(X2, y.values, rcond=None)[0]
    F = ((u @ u - u2 @ u2) / 2) / (u2 @ u2 / (n - k - 2))
    return F, stats.f.sf(F, 2, n - k - 2)


a = t.groupby("org_code").agg({**{c: "mean" for c in BETWEEN_X + list(OUT)},
                                "benchmark_group": "first", "region": "first", "org_name": "first"})
rows_vif, rows_inf, rows_loo, rows_alt, rows_scale = [], [], [], [], []

# ---- Between trusts -------------------------------------------------------
for o, oname in OUT.items():
    d = a.dropna(subset=BETWEEN_X + [o]).copy()
    X = design(d)
    for x, v in zip(BETWEEN_X, vif(X.drop(columns="const"))):
        rows_vif.append(dict(model="Between trusts", outcome=oname, measure=LABELS[x], vif=v))

    b, se, u, fit, XtXi = hc1(d[o], X)
    n, k = X.shape
    h = np.einsum("ij,jk,ik->i", X.values, XtXi, X.values)          # leverage
    cook = u ** 2 / (k * (u @ u / (n - k))) * h / (1 - h) ** 2       # Cook's distance
    d["cook"] = cook
    F, pR = reset(d[o], X)
    inf = d[d.cook > 4 / n].sort_values("cook", ascending=False)
    rows_inf.append(dict(outcome=oname, n=n, reset_F=F, reset_p=pR, n_cook_gt_4n=len(inf), max_cook=d.cook.max(),
                         influential=", ".join(f"{r.org_name} ({r.cook:.2f})" for _, r in inf.head(6).iterrows())))

    # Refit without influential trusts
    keep = d.cook <= 4 / n
    Xk = X[keep].loc[:, X[keep].std() > 0].assign(const=1.0)
    bk, sek, *_ = hc1(d[o][keep], Xk)
    for x in BETWEEN_X:
        rows_alt.append(dict(outcome=oname, check="Influential trusts removed (Cook > 4/n)", measure=LABELS[x],
                             effect_full=effect(o, b[x]), p_full=pval(b[x], se[x]), effect=effect(o, bk[x]),
                             lo=effect(o, bk[x] - Z * sek[x]), hi=effect(o, bk[x] + Z * sek[x]),
                             p=pval(bk[x], sek[x]), n=int(keep.sum())))
    # Drop one of the correlated pair
    for drop in ["log_fte_z", "log_attend_per_bed_z"]:
        bd, sed, *_ = hc1(d[o], X.drop(columns=drop))
        for x in ["log_fte_z", "log_attend_per_bed_z", "work_pressure_z"]:
            if x != drop:
                rows_alt.append(dict(outcome=oname, check=f"Without {LABELS[drop].lower()}", measure=LABELS[x],
                                     effect_full=effect(o, b[x]), p_full=pval(b[x], se[x]), effect=effect(o, bd[x]),
                                     lo=effect(o, bd[x] - Z * sed[x]), hi=effect(o, bd[x] + Z * sed[x]),
                                     p=pval(bd[x], sed[x]), n=n))
    # Leave one trust out
    for trust in d.index:
        m = d.index != trust
        Xm = X[m].loc[:, (X[m] != 0).any()]
        bl, sel, *_ = hc1(d[o][m], Xm)
        for x in BETWEEN_X:
            rows_loo.append(dict(model="Between trusts", outcome=oname, trust=trust, measure=LABELS[x],
                                 effect=effect(o, bl[x]), p=pval(bl[x], sel[x])))

# Alternative scales: logit for the bounded handover percentage, ranks for both outcomes
a["logit_handover"] = np.log((a.handover_pct_over30 / 100) / (1 - a.handover_pct_over30 / 100))
for o, label in [("logit_handover", "Handover delays, logit scale")] + [(o, OUT[o] + ", rank scale") for o in OUT]:
    d = a.dropna(subset=BETWEEN_X + [o.replace("logit_handover", "handover_pct_over30")]).copy()
    y = d[o] if o == "logit_handover" else d[o].rank(pct=True) * 100
    X = design(d).loc[:, lambda df: (df != 0).any()]
    F, pR = reset(y, X)
    b, se, *_ = hc1(y, X)
    for x in BETWEEN_X:
        rows_scale.append(dict(model=label, reset_F=F, reset_p=pR, measure=LABELS[x], coef=b[x], p=pval(b[x], se[x])))

# ---- Within trusts --------------------------------------------------------
for o, oname in OUT.items():
    d = t.dropna(subset=[o] + WITHIN_X).copy()
    W = d[WITHIN_X].copy()
    for _ in range(50):  # two-way demeaning (trust and month) by alternating projections
        W = W - W.groupby(d.org_code).transform("mean")
        W = W - W.groupby(d.month).transform("mean")
    for x, v in zip(WITHIN_X, vif(W)):
        rows_vif.append(dict(model="Within trusts", outcome=oname, measure=LABELS[x], vif=v))
    f = o + " ~ " + " + ".join(WITHIN_X) + " + C(org_code) + C(month)"
    for trust in d.org_code.unique():
        dd = d[d.org_code != trust]
        r = smf.ols(f, data=dd).fit(cov_type="cluster", cov_kwds={"groups": dd.org_code})
        for x in WITHIN_X:
            rows_loo.append(dict(model="Within trusts", outcome=oname, trust=trust, measure=LABELS[x],
                                 effect=effect(o, r.params[x]), p=r.pvalues[x]))
    print("finished leave-one-trust-out, within trusts:", oname, flush=True)

pd.DataFrame(rows_vif).to_csv(OUTDIR / "vif.csv", index=False)
pd.DataFrame(rows_inf).to_csv(OUTDIR / "influence.csv", index=False)
pd.DataFrame(rows_alt).to_csv(OUTDIR / "alternative_fits.csv", index=False)
pd.DataFrame(rows_scale).to_csv(OUTDIR / "scale_checks.csv", index=False)
L = pd.DataFrame(rows_loo)
L.to_csv(OUTDIR / "loo_raw.csv", index=False)
S = L.groupby(["model", "outcome", "measure"]).agg(
    min_eff=("effect", "min"), max_eff=("effect", "max"),
    n_sig=("p", lambda p: (p < .05).sum()), n_fits=("p", "size"), max_p=("p", "max")).reset_index()
S.to_csv(OUTDIR / "loo_summary.csv", index=False)
pd.set_option("display.width", 200)
print(pd.DataFrame(rows_inf).drop(columns="influential").round(3).to_string(index=False))
print(S.round(3).to_string(index=False))
