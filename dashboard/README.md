# Power BI dashboard

- `NHS_Patient_Flow.pbix` – the report (open with Power BI Desktop, free from Microsoft). The data
  are stored inside the file, so all pages work without refreshing. To refresh, point the Power
  Query sources at your own copies of the CSV files.
- `NHS_Patient_Flow_dashboard.pdf` – a PDF export of all six pages.
- `screenshots/` – one image per page.

| Page | What it shows |
|---|---|
| Overview | Monthly median trolley waits and handover delays, by region and benchmark group |
| Trust profile | Any trust compared with its peer-group and England medians on each indicator |
| Persistent risk | Observed persistent-risk status and cross-validated predicted probabilities for each trust |
| Associations | Regression effects per SD with 95% confidence intervals, by model and outcome |
| About the data | Coverage of the discharge data by region and month, sources and limitations |
| Next-month prediction | Baseline vs indicator models: ROC-AUC, PR-AUC, recall and precision with a fixed threshold and a fixed share flagged |
