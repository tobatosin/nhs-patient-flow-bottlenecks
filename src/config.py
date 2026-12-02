"""Shared settings: file locations, study windows and outcome names."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

# The two patient-flow outcomes (display name -> column in the trust-month table)
OUTCOMES = {
    "Trolley waits": "trolley12h_per_1000_adm",   # 12-hour waits from decision to admit per 1,000 emergency admissions
    "Handover delays": "handover_pct_over30",     # % of ambulance handovers taking over 30 minutes
}

# Persistent-risk task (RQ2): inputs averaged over the first year, outcome measured in a later window,
# with a publication gap in between so no input could have been influenced by the outcome period.
INPUT_WINDOW = ("2023-10", "2024-09")
TARGET_WINDOW = ("2025-02", "2026-06")

# Next-month task (RQ3): train on earlier months, test on the final year.
TEST_WINDOW = ("2025-07", "2026-06")

SEED = 42
