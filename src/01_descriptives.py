"""Step 1: describe the data.

Outputs (results/):
  trend_by_month.csv   - monthly 25th, 50th and 75th percentiles of both outcomes
  descriptives.csv     - availability, median and interquartile range of every measure
  spearman_inputs.csv  - correlations between the trust-level indicators (input window)
"""
import pandas as pd

from config import RESULTS, INPUT_WINDOW
from data_prep import load

t = load()
print(f"Rows {len(t):,} | trusts {t.org_code.nunique()} | months {t.month.nunique()}")

# Monthly trend of the two outcomes across trusts
m = t.groupby("month")[["trolley12h_per_1000_adm", "handover_pct_over30"]].quantile([.25, .5, .75]).unstack()
m.columns = [f"{a}_{b}" for a, b in m.columns]
m.to_csv(RESULTS / "trend_by_month.csv")

# Availability and distribution of each measure
t["attend_per_bed"] = t.attend_type1 / t.ga_available
labels = {
    "fte_per_1k_attend": "Staff per 1,000 type 1 attendances",
    "sickness_rate_pct": "Sickness absence (%)",
    "work_pressure": "Work-pressure score",
    "fte_change_12m_pct": "Staff change over 12 months (%)",
    "ga_occupancy_pct": "G&A bed occupancy (%)",
    "pct_same_day": "Discharged on ready day (%)",
    "avg_delay_days": "Average discharge delay (days)",
    "attend_per_bed": "Type 1 attendances per G&A bed",
    "attend_vs_past": "Attendances vs earlier level (%)",
    "trolley12h_per_1000_adm": "12-hour trolley waits per 1,000 admissions",
    "handover_pct_over30": "Handovers over 30 minutes (%)",
}
rows = []
for c, label in labels.items():
    s = t[c]
    rows.append(dict(Measure=label, Available=f"{s.notna().mean() * 100:.1f}",
                     Median=s.median(), Q1=s.quantile(.25), Q3=s.quantile(.75)))
D = pd.DataFrame(rows)
D.to_csv(RESULTS / "descriptives.csv", index=False)
print(D.round(2).to_string(index=False))

# Spearman correlations between trust-level indicators averaged over the input window
inp = t[(t.month >= INPUT_WINDOW[0]) & (t.month <= INPUT_WINDOW[1])]
cols = ["log_fte", "sickness_rate_pct", "work_pressure", "fte_change_12m_pct", "ga_occupancy_pct",
        "pct_same_day", "avg_delay_days", "log_attend_per_bed"]
X = inp.groupby("org_code")[cols].mean()
X["att_cv"] = inp.groupby("org_code").attend_type1.std() / inp.groupby("org_code").attend_type1.mean()
C = X.corr(method="spearman")
C.to_csv(RESULTS / "spearman_inputs.csv")
print(C.round(2).to_string())
