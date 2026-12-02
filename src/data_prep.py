"""Load and merge the three processed files into one trust-month table.

Each row is one acute NHS trust in one month (119 trusts, October 2023 to June 2026, 3,927 rows).
Implausible values are set to missing (never to zero), and bed or discharge values that were
flagged as reporting errors or as unacceptable submissions are removed.
"""
import numpy as np
import pandas as pd

from config import DATA


def load():
    """Return the cleaned trust-month table used by every analysis script."""
    base = pd.read_csv(DATA / "trust_month_panel.csv")
    beds = pd.read_csv(DATA / "beds_kh03.csv")
    drd = pd.read_csv(DATA / "discharge_ready_date.csv")

    # Bed data (quarterly KH03): quarters with reporting errors, or quarters that were filled by
    # interpolation, are set back to missing. Interpolation can use later quarters that would not
    # have been published at prediction time, so keeping them would leak future information.
    bad = beds.reporting_error.astype(str).eq("True") | beds.occupancy_filled.astype(str).eq("True")
    beds.loc[bad, ["ga_available", "ga_occupied", "ga_occupancy_pct"]] = np.nan

    # Discharge Ready Date data: NHS England only publishes a trust's figures when the submission is
    # judged acceptable; anything else is treated as missing.
    drd.loc[~drd.acceptable.astype(str).eq("True"), ["pct_same_day", "avg_delay_days"]] = np.nan

    t = base.merge(beds[["org_code", "month", "ga_available", "ga_occupancy_pct"]],
                   on=["org_code", "month"], how="left", validate="one_to_one")
    t = t.merge(drd[["org_code", "month", "pct_same_day", "avg_delay_days"]],
                on=["org_code", "month"], how="left", validate="one_to_one")

    # Implausible values -> missing
    for c in ["fte_total", "attend_type1", "ga_available", "fte_per_1k_attend"]:
        t.loc[t[c] <= 0, c] = np.nan
    for c in ["ga_occupancy_pct", "pct_same_day", "handover_pct_over30"]:
        t.loc[~t[c].between(0, 100), c] = np.nan
    for c in ["sickness_rate_pct", "avg_delay_days", "trolley12h_per_1000_adm"]:
        t.loc[t[c] < 0, c] = np.nan

    # Handover reporting gaps (months with far fewer recorded handovers than usual) are excluded.
    t.loc[t.handover_data_gap.astype(str).eq("True"), "handover_pct_over30"] = np.nan

    t = t.sort_values(["org_code", "month"]).reset_index(drop=True)

    # Derived measures
    t["log_fte"] = np.log(t.fte_per_1k_attend)                       # staff per 1,000 type 1 attendances (log)
    t["log_attend_per_bed"] = np.log(t.attend_type1 / t.ga_available)  # demand relative to bed base (log)
    # Attendances relative to the trust's own earlier months (uses past months only, so no leakage)
    t["attend_vs_past"] = 100 * (
        t.attend_type1
        / t.groupby("org_code").attend_type1.transform(lambda s: s.shift(1).expanding().mean())
        - 1
    )
    return t


def add_regression_columns(t):
    """Add the log trolley outcome and standardised (mean 0, SD 1) versions of each indicator."""
    t = t.copy()
    t["log_trolley"] = np.log1p(t.trolley12h_per_1000_adm)
    for c in ["log_fte", "sickness_rate_pct", "work_pressure", "log_attend_per_bed",
              "ga_occupancy_pct", "pct_same_day", "avg_delay_days", "attend_vs_past"]:
        t[c + "_z"] = (t[c] - t[c].mean()) / t[c].std()
    return t


# Indicators entered in the regressions (standardised)
BETWEEN_X = ["log_fte_z", "sickness_rate_pct_z", "work_pressure_z", "log_attend_per_bed_z",
             "ga_occupancy_pct_z", "pct_same_day_z", "avg_delay_days_z"]
# Within trusts, demand enters as attendances relative to the trust's earlier level,
# because attendances per bed barely change within a trust.
WITHIN_X = ["log_fte_z", "sickness_rate_pct_z", "work_pressure_z", "ga_occupancy_pct_z",
            "pct_same_day_z", "avg_delay_days_z", "attend_vs_past_z"]

LABELS = {
    "log_fte_z": "Staff per attendance", "sickness_rate_pct_z": "Sickness absence",
    "work_pressure_z": "Work-pressure score", "log_attend_per_bed_z": "Attendances per bed",
    "ga_occupancy_pct_z": "Bed occupancy", "pct_same_day_z": "Discharged on ready day",
    "avg_delay_days_z": "Average discharge delay", "attend_vs_past_z": "Attendances vs earlier level",
}
GROUP = {
    "Staff per attendance": "Workforce", "Sickness absence": "Workforce", "Work-pressure score": "Workforce",
    "Attendances per bed": "Demand", "Attendances vs earlier level": "Demand",
    "Bed occupancy": "Capacity", "Discharged on ready day": "Capacity", "Average discharge delay": "Capacity",
}


def effect(outcome, v):
    """Convert a coefficient to a readable effect: % change for log trolley waits, percentage points for handovers."""
    return 100 * (np.exp(v) - 1) if outcome == "log_trolley" else v


if __name__ == "__main__":
    t = load()
    print(f"Rows: {len(t):,} | trusts: {t.org_code.nunique()} | months: {t.month.nunique()}")
