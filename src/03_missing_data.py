"""Step 3: missing data - who is excluded from the within-trust model, and does it change the results?

The within-trust regression uses complete cases only. Most gaps are in the Discharge Ready Date
measures, concentrated in the early months. This script:
  1. compares excluded and included trust-months on measures that are almost always recorded
     (standardised differences; |d| > 0.1 is a meaningful imbalance, Austin 2009);
  2. re-runs the within-trust model four ways:
       A. complete cases (main analysis)
       B. without the two discharge measures (recovers most excluded months)
       C. well-reported months only (at least 90% of trusts with discharge data)
       D. multiple imputation by chained equations, 20 imputations, pooled with Rubin's rules

Outputs: results/missing_balance.csv, results/missing_data_sensitivity.csv
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge

from config import RESULTS
from data_prep import load, add_regression_columns, WITHIN_X, LABELS

t = add_regression_columns(load())
OUTCOMES = ["log_trolley", "handover_pct_over30"]

# ---- 1. How much is excluded, and do excluded months look different? -----
t["complete_case"] = t[OUTCOMES + WITHIN_X].notna().all(axis=1)
print(f"Complete cases: {t.complete_case.sum():,} of {len(t):,}")
by_month = t.groupby("month").agg(discharge_available=("avg_delay_days", lambda s: s.notna().mean() * 100))

rows = []
for c, label in {"trolley12h_per_1000_adm": "12-hour trolley waits per 1,000 adm.",
                 "handover_pct_over30": "Handovers > 30 min (%)",
                 "attend_type1": "Type 1 A&E attendances", "ga_available": "G&A beds available",
                 "ga_occupancy_pct": "Bed occupancy (%)", "sickness_rate_pct": "Sickness absence (%)",
                 "work_pressure": "Staff Survey work pressure"}.items():
    inc, exc = t.loc[t.complete_case, c].dropna(), t.loc[~t.complete_case, c].dropna()
    pooled_sd = np.sqrt((inc.var() + exc.var()) / 2)
    rows.append({"Measure": label, "Included (median)": inc.median(), "Excluded (median)": exc.median(),
                 "Std. difference": (exc.mean() - inc.mean()) / pooled_sd,
                 "Mann-Whitney p": stats.mannwhitneyu(inc, exc).pvalue})
pd.DataFrame(rows).to_csv(RESULTS / "missing_balance.csv", index=False)


# ---- 2. Sensitivity analyses ----------------------------------------------
def fit_within(data, outcome, xvars):
    """Trust and month fixed effects, standard errors clustered by trust."""
    d = data.dropna(subset=[outcome] + xvars)
    formula = outcome + " ~ " + " + ".join(xvars) + " + C(org_code) + C(month)"
    res = smf.ols(formula, data=d).fit(cov_type="cluster", cov_kwds={"groups": d.org_code})
    return res, len(d), d.org_code.nunique()


def tidy(res, xvars, n, n_trusts, label, outcome):
    ci = res.conf_int().loc[xvars]
    return pd.DataFrame({"Analysis": label, "Outcome": outcome, "Measure": xvars,
                         "Coefficient": res.params[xvars].values, "Low": ci[0].values, "High": ci[1].values,
                         "p-value": res.pvalues[xvars].values, "N": n, "Trusts": n_trusts})


discharge_x = ["pct_same_day_z", "avg_delay_days_z"]
good_months = by_month.index[by_month.discharge_available >= 90]
sens = []
for outcome in OUTCOMES:
    no_dis = [x for x in WITHIN_X if x not in discharge_x]
    for label, data, xvars in [("A. Complete cases", t, WITHIN_X),
                               ("B. Without discharge measures", t, no_dis),
                               ("C. Well-reported months only", t[t.month.isin(good_months)], WITHIN_X)]:
        res, n, k = fit_within(data, outcome, xvars)
        sens.append(tidy(res, xvars, n, k, label, outcome))

# D. Multiple imputation. The imputation model includes both outcomes, the month and each trust's
# average size, so imputed values reflect what is known about that trust and time. Outcomes are
# used to inform the imputation but are never replaced. (For the prediction models, imputation is
# instead fitted inside the training data only, to avoid leakage.)
M = 20
raw_x = [c[:-2] for c in WITHIN_X]
aux = pd.DataFrame(index=t.index)
aux["month_index"] = pd.factorize(t.month, sort=True)[0]
aux["trust_mean_attend"] = t.groupby("org_code").attend_type1.transform("mean")
aux["trust_mean_beds"] = t.groupby("org_code").ga_available.transform("mean")
imp_cols = OUTCOMES + raw_x
imp_frame = pd.concat([t[imp_cols], aux], axis=1)

fits = {o: [] for o in OUTCOMES}
for m in range(M):
    imputer = IterativeImputer(estimator=BayesianRidge(), sample_posterior=True, max_iter=20, random_state=m)
    filled = pd.DataFrame(imputer.fit_transform(imp_frame), columns=imp_frame.columns, index=t.index)
    d = t[["org_code", "month"]].copy()
    for c in imp_cols:
        d[c] = t[c] if c in OUTCOMES else filled[c]
    d["pct_same_day"] = d["pct_same_day"].clip(0, 100)
    d["avg_delay_days"] = d["avg_delay_days"].clip(lower=0)
    for c in raw_x:  # same scaling as the main analysis
        d[c + "_z"] = (d[c] - t[c].mean()) / t[c].std()
    for outcome in OUTCOMES:
        res, n, k = fit_within(d, outcome, WITHIN_X)
        fits[outcome].append((res.params[WITHIN_X], res.bse[WITHIN_X] ** 2, n, k))

for outcome, results in fits.items():  # Rubin's rules
    Q = pd.concat([r[0] for r in results], axis=1)
    U = pd.concat([r[1] for r in results], axis=1)
    qbar, ubar, b = Q.mean(axis=1), U.mean(axis=1), Q.var(axis=1, ddof=1)
    se = np.sqrt(ubar + (1 + 1 / M) * b)
    r_ = (1 + 1 / M) * b / ubar
    df = (M - 1) * (1 + 1 / r_) ** 2
    tcrit = stats.t.ppf(.975, df)
    p = 2 * stats.t.sf(np.abs(qbar / se), df)
    sens.append(pd.DataFrame({"Analysis": "D. Multiple imputation (m=20)", "Outcome": outcome, "Measure": WITHIN_X,
                              "Coefficient": qbar.values, "Low": (qbar - tcrit * se).values,
                              "High": (qbar + tcrit * se).values, "p-value": p, "N": results[0][2],
                              "Trusts": results[0][3]}))

sens = pd.concat(sens, ignore_index=True)
sens["Measure label"] = sens.Measure.map(LABELS)
sens.to_csv(RESULTS / "missing_data_sensitivity.csv", index=False)
print(sens.pivot_table(index=["Outcome", "Measure label"], columns="Analysis", values="p-value").round(3))
