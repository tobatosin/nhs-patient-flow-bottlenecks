# Predicting NHS Patient Flow Bottlenecks

**A comparison of workforce pressure, hospital capacity and emergency demand across 119 English acute trusts**

MSc Data Science project, University of Wolverhampton (2026) · Oluwatosin Oluwatoba

![Power BI dashboard – overview page](dashboard/screenshots/01_overview.png)

## What this project asks

Ambulance handover delays and 12-hour "trolley waits" in A&E are two of the clearest signs of
patient-flow problems in the NHS. This project combines seven public NHS England datasets to ask
which kind of pressure is most closely linked to them:

| Research question | Approach |
|---|---|
| **RQ1** How are workforce, capacity and demand indicators associated with the two outcomes? | Between-trust and within-trust (fixed-effects) regression |
| **RQ2** Which indicator groups help identify trusts at *persistent* risk? | Cross-validated classification, comparing indicator groups against a context-only baseline |
| **RQ3** Do the indicators improve *next-month* prediction? | Time-split classification with publication lags enforced |

## Data

A monthly panel of **119 acute trusts, October 2023 to June 2026 (3,927 trust-months)** built from:

| Dataset | Frequency | Measures used |
|---|---|---|
| A&E Attendances and Emergency Admissions | Monthly | Type 1 attendances, emergency admissions, 12-hour waits from decision to admit |
| Ambulance handovers at ED (management information) | Monthly | % of handovers over 30 minutes |
| NHS Workforce Statistics | Monthly | Full-time-equivalent staff |
| NHS Sickness Absence Rates | Monthly | Sickness absence rate |
| NHS Staff Survey | Annual | Work-pressure score |
| Bed Availability and Occupancy (KH03) | Quarterly | General and acute beds available and occupied |
| Discharge Delays (Acute): Discharge Ready Date | Monthly | % discharged on the ready day, average discharge delay |

All sources are published by NHS England under the Open Government Licence. The cleaned, merged
files are in [`data/processed/`](data/processed); see [`data/README.md`](data/README.md) for the
columns and the cleaning rules.

## Key findings

- **Staff-reported work pressure was the strongest correlate of both outcomes between trusts.**
  One standard deviation better on the Staff Survey work-pressure score was associated with about
  **59% fewer trolley waits** (95% CI 44% to 71%) and **5.5 percentage points fewer handovers over
  30 minutes** (95% CI 3.0 to 8.0). Both results held in all 118 leave-one-trust-out refits and when the three specialist paediatric trusts were excluded.
- **Within trusts, month-to-month changes mattered differently.** Higher sickness absence
  (+2.0 points per SD, p = 0.019) and higher bed occupancy (+1.3 points per SD, p = 0.031) were
  associated with worse handover performance; no within-trust indicator was significantly linked to
  trolley waits.
- **Persistent risk (RQ2):** adding the workforce group gave the most consistent improvement in
  identifying trusts persistently at risk of handover delays (PR-AUC 0.39 → 0.48 with logistic
  regression), but the bootstrap intervals include zero, so the gain is uncertain.
- **Next-month prediction (RQ3):** a baseline of last published outcome, season and context already
  reached ROC-AUC 0.93–0.96. Adding the three indicator groups jointly gave no reliable improvement.
- **Threshold drift:** handover recall with a fixed probability threshold fell to about 0.5 in the
  test year because performance improved across the whole sector. Flagging a fixed share of trusts
  each month restored recall to about 0.8 (a post hoc check).

![Regression effects](figures/regression_effects.png)

These are associations in observational data, not causal effects.

## Methods highlights

- **No information leakage.** Every input in the prediction models is lagged to the month it would
  actually have been published (for example, discharge data at t-2 or t-3, workforce data at t-5),
  and all imputation and scaling happens inside the training folds.
- **Regression diagnostics:** variance inflation factors, Ramsey RESET tests (with logit and rank
  scale refits), Cook's distance and leave-one-trust-out refits.
- **Missing data:** complete-case results compared with three sensitivity analyses, including
  multiple imputation by chained equations (20 imputations, Rubin's rules).
- **Model evaluation:** repeated stratified cross-validation, PR-AUC and ROC-AUC, recall-targeted
  thresholds chosen inside the training data, and trust-level bootstrap intervals for gains.

## Power BI dashboard

Six pages: overview, trust profile (any trust against its peer group and England), persistent
risk, associations with 95% confidence intervals, data coverage and limitations, and next-month
prediction. See [`dashboard/`](dashboard) for the `.pbix` file, a PDF export and screenshots.

| Trust profile | Next-month prediction |
|---|---|
| ![Trust profile](dashboard/screenshots/02_trust_profile.png) | ![Next-month prediction](dashboard/screenshots/06_next_month_prediction.png) |

## Repository structure

```
data/processed/        cleaned, merged NHS data (inputs to every script)
src/
  config.py            paths, study windows and outcome names
  data_prep.py         loads and cleans the trust-month table
  models_common.py     scikit-learn pipelines and threshold helpers
  01_descriptives.py   trends, descriptive statistics and correlations
  02_regressions.py    RQ1 between- and within-trust regressions
  03_missing_data.py   missing-data checks and sensitivity analyses
  04_diagnostics.py    VIF, RESET, Cook's distance, leave-one-trust-out
  05_persistent_risk.py  RQ2 persistent-risk models
  06_next_month.py     RQ3 next-month models with publication lags
  07_recall_drift.py   post hoc threshold-drift check
results/               output tables written by the scripts
figures/               charts used in the write-up
dashboard/             Power BI file, PDF export and screenshots
```

## How to run

Requires Python 3.10 or later.

```bash
git clone https://github.com/tobatosin/nhs-patient-flow-bottlenecks.git
cd nhs-patient-flow-bottlenecks
pip install -r requirements.txt
cd src
python 01_descriptives.py
python 02_regressions.py
python 03_missing_data.py
python 04_diagnostics.py       # a few minutes (236 leave-one-trust-out refits)
python 05_persistent_risk.py   # the slowest step: up to about an hour
python 06_next_month.py
python 07_recall_drift.py
```

Each script writes its tables to `results/`. The results already in the repository were produced
with the code as committed.

## Limitations

- Observational, trust-level data: results describe associations between organisations, not effects
  on individual patients.
- Bed occupancy is quarterly and the Staff Survey annual, so they add little month-to-month
  information.
- Discharge Ready Date data are incomplete in the early months.
- Only 27–32 trusts are at persistent risk, so the RQ2 estimates are uncertain.
- The fixed-share recall check was post hoc and needs validation on a later period.

## Author

**Oluwatosin Oluwatoba** – MSc Data Science, University of Wolverhampton
[LinkedIn](https://www.linkedin.com/in/oluwatosin-oluwatoba-951034283/) · [GitHub](https://github.com/tobatosin)

Code: MIT licence. Data: contains public sector information licensed under the
[Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).
