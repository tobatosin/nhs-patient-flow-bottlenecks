# Data

Three cleaned files, all keyed by `org_code` (NHS trust code) and `month` (YYYY-MM).
They cover 119 English acute trusts with a type 1 emergency department, October 2023 to June 2026.

| File | Rows | Contents |
|---|---|---|
| `processed/trust_month_panel.csv` | 3,927 | A&E, trolley waits, ambulance handovers, workforce, sickness absence and Staff Survey measures for each trust and month |
| `processed/beds_kh03.csv` | 5,082 | Quarterly KH03 general and acute beds, applied to each month of the quarter, with reporting-error flags |
| `processed/discharge_ready_date.csv` | 5,676 | Monthly Discharge Ready Date measures, with NHS England's "acceptable submission" flag |

## Main columns

| Column | Meaning |
|---|---|
| `trolley12h_per_1000_adm` | 12-hour waits from decision to admit per 1,000 emergency admissions via A&E (outcome) |
| `handover_pct_over30` | % of ambulance handovers at ED with a known time that took over 30 minutes (outcome) |
| `fte_per_1k_attend` | Full-time-equivalent staff per 1,000 type 1 A&E attendances |
| `sickness_rate_pct` | Sickness absence rate (%) |
| `work_pressure` | NHS Staff Survey work-pressure score (higher = staff report less pressure) |
| `fte_change_12m_pct` | % change in staff numbers on the same month a year earlier |
| `attend_type1` | Type 1 A&E attendances |
| `ga_available`, `ga_occupancy_pct` | General and acute beds available, and bed occupancy (%) |
| `pct_same_day`, `avg_delay_days` | % discharged on the day they were ready, and average discharge delay (days) |
| `benchmark_group`, `region` | Trust type and NHS England region (context variables) |

## How the sample was defined

Start: acute trusts with a type 1 A&E department → exclude specialist trusts without trolley-wait
or handover data → exclude Isle of Wight NHS Trust (no ambulance handover data in any month)
→ **119 trusts**. Trusts that merged during the period were combined with their successor across
the whole period, summing counts before calculating rates.

## Cleaning rules (applied in `src/data_prep.py`)

- Zero or negative counts, percentages outside 0–100 and negative rates are set to missing, never to zero.
- Bed quarters with reporting errors, or that had been filled by interpolation, are set to missing.
- Discharge figures are used only where NHS England judged the submission acceptable.
- Five trust-months with a handover reporting gap (one trust) are excluded from the handover outcome.
- The Staff Survey score is carried forward from its publication month until the next survey.

## Sources

All published by NHS England (some formerly by NHS Digital) under the
[Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/):
A&E Attendances and Emergency Admissions; Ambulance handovers at ED by NHS trust (management
information); NHS Workforce Statistics; NHS Sickness Absence Rates; NHS Staff Survey; Bed
Availability and Occupancy (KH03); Discharge Delays (Acute): Discharge Ready Date.
