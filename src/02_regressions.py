"""Step 2 (RQ1): how are workforce, capacity and demand indicators associated with the outcomes?

Two models per outcome, with all seven indicators entered together (each standardised, so effects
are per standard deviation):
  * Between trusts - each trust's averages over the whole period, controlling for benchmark group
    and region; heteroskedasticity-robust (HC1) standard errors.
  * Within trusts  - trust-month data with trust and month fixed effects, so each trust is compared
    with itself; standard errors clustered by trust; complete cases only.

Trolley waits are modelled on the log(1 + rate) scale and reported as % change; handover delays are
reported in percentage points.

Output: results/rq1_regressions.csv
"""
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from config import RESULTS
from data_prep import load, add_regression_columns, BETWEEN_X, WITHIN_X, LABELS, GROUP, effect

t = add_regression_columns(load())
OUT = {"log_trolley": "Trolley waits", "handover_pct_over30": "Handover delays"}
z = stats.norm.ppf(.975)
rows = []

# ---- Between trusts -------------------------------------------------------
a = t.groupby("org_code").agg({**{c: "mean" for c in BETWEEN_X + list(OUT)},
                                "benchmark_group": "first", "region": "first"})
for o, oname in OUT.items():
    d = a.dropna(subset=BETWEEN_X + [o])
    formula = f"{o} ~ " + " + ".join(BETWEEN_X) + " + C(benchmark_group) + C(region)"
    res = smf.ols(formula, data=d).fit(cov_type="HC1")
    for x in BETWEEN_X:
        b, se = res.params[x], res.bse[x]
        rows.append(dict(model="Between trusts", outcome=oname, group=GROUP[LABELS[x]], measure=LABELS[x],
                         coef=b, effect=effect(o, b), lo=effect(o, b - z * se), hi=effect(o, b + z * se),
                         p=res.pvalues[x], n=len(d), r2=res.rsquared))

# ---- Within trusts (two-way fixed effects) --------------------------------
for o, oname in OUT.items():
    d = t.dropna(subset=[o] + WITHIN_X)
    formula = f"{o} ~ " + " + ".join(WITHIN_X) + " + C(org_code) + C(month)"
    res = smf.ols(formula, data=d).fit(cov_type="cluster", cov_kwds={"groups": d.org_code})
    ci = res.conf_int()
    for x in WITHIN_X:
        b = res.params[x]
        rows.append(dict(model="Within trusts", outcome=oname, group=GROUP[LABELS[x]], measure=LABELS[x],
                         coef=b, effect=effect(o, b), lo=effect(o, ci.loc[x, 0]), hi=effect(o, ci.loc[x, 1]),
                         p=res.pvalues[x], n=len(d), r2=float("nan")))

R = pd.DataFrame(rows)
R.to_csv(RESULTS / "rq1_regressions.csv", index=False)
pd.set_option("display.width", 200)
print(R[["model", "outcome", "measure", "effect", "lo", "hi", "p", "n"]].round(3).to_string(index=False))
