"""Step 7 (post hoc check): why did handover recall fall in the test year?

The next-month target is relative (worst 25% of trusts each month) but the inputs are absolute
rates. When handover delays improved across the whole sector, predicted probabilities fell, so a
probability threshold learned in worse months flagged fewer trusts and missed at-risk ones.

This script compares, in the test year (conservative lags, training from April 2024):
  * fixed threshold  - flag every trust-month above the threshold chosen in validation
  * fixed share      - each month, flag the same share of trusts as were flagged in validation

This check was added after the test results had been seen (post hoc), so it would need independent
validation on a later period before being used operationally.

Output: results/recall_drift.csv
"""
import importlib

import numpy as np
import pandas as pd

from config import RESULTS, OUTCOMES, TEST_WINDOW
from models_common import make_model, CTX

nm = importlib.import_module("06_next_month")   # reuse the lagged table and threshold logic
d = nm.build(drd_lag=3, sick_lag=6)
tr_m = (d.month >= "2024-04") & (d.month <= "2025-06")
te_m = (d.month >= TEST_WINDOW[0]) & (d.month <= TEST_WINDOW[1])

rows = []
for oname, c in OUTCOMES.items():
    y = "y_" + c
    base = ["last_" + c, "sin", "cos"]
    for mname, num in [("N0", base), ("N1", base + nm.INDICATORS)]:
        for alg in ["logistic", "boosting"]:
            tr, te = d[tr_m & d[y].notna()], d[te_m & d[y].notna()].copy()
            thr, yo, po = nm.time_ordered_threshold(tr, y, num, alg)
            val_share = (po >= thr).mean()
            te["p"] = make_model(alg, num).fit(tr[num + CTX], tr[y]).predict_proba(te[num + CTX])[:, 1]

            fixed = te.p >= thr
            rank = te.groupby("month").p.rank(ascending=False, pct=True)
            share = rank <= val_share
            hit = te[y] == 1
            rows.append(dict(outcome=oname, model=mname, algorithm=alg,
                             val_flag_share=val_share, test_flag_share=fixed.mean(),
                             recall_fixed=(fixed & hit).sum() / hit.sum(),
                             precision_fixed=(fixed & hit).sum() / max(fixed.sum(), 1),
                             recall_fixed_share=(share & hit).sum() / hit.sum(),
                             precision_fixed_share=(share & hit).sum() / share.sum()))

R = pd.DataFrame(rows)
R.to_csv(RESULTS / "recall_drift.csv", index=False)
print(R.round(3).to_string(index=False))
