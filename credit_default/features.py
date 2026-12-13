"""Feature engineering shared by training and serving (one implementation, so they cannot drift apart).

Row-wise only: every engineered value depends on the same customer's own fields, so scoring one customer at
serving time gives exactly the value the model saw in training. Nothing here is fitted on data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TARGET = "next_month_default"
PAY_STATUS = ["pay_0", "pay_2", "pay_3", "pay_4", "pay_5", "pay_6"]
BILLS = [f"Bill_amt{i}" for i in range(1, 7)]
PAYMENTS = [f"pay_amt{i}" for i in range(1, 7)]
# Fields a caller must supply. Order matches the training file (minus the id and the target).
RAW_COLUMNS = ["marriage", "sex", "education", "LIMIT_BAL", "age"] + PAY_STATUS + BILLS + PAYMENTS
ENGINEERED = ["AVG_Bill_amt", "PAY_TO_BILL_ratio", "utilization_factor", "delinquency_streak"]
FEATURE_COLUMNS = RAW_COLUMNS + ENGINEERED


def max_consecutive_lates(row) -> int:
    """Longest run of consecutive months with a positive repayment-status code (a late payment)."""
    streak = best = 0
    for val in row:
        if val > 0:
            streak += 1
            best = max(best, streak)
        else:
            streak = 0
    return best


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Clean and engineer the model's input frame from raw customer fields.

    * ``education`` codes above 4 are merged into 4 ("other"), as in the original notebook.
    * ``age`` that is not numeric becomes missing (the model handles missing values natively).
    * Infinities from the ratio features are turned into missing values.
    """
    X = raw[RAW_COLUMNS].copy()
    X["age"] = pd.to_numeric(X["age"], errors="coerce")
    X["education"] = X["education"].apply(lambda v: 4 if v > 4 else v)
    X["AVG_Bill_amt"] = X[BILLS].mean(axis=1)
    X["PAY_TO_BILL_ratio"] = X[PAYMENTS].sum(axis=1) / (X[BILLS].sum(axis=1) + 1)
    X["utilization_factor"] = X["AVG_Bill_amt"] / (X["LIMIT_BAL"] + 1)
    X["delinquency_streak"] = X[PAY_STATUS].apply(max_consecutive_lates, axis=1)
    X = X.replace([np.inf, -np.inf], np.nan)
    return X[FEATURE_COLUMNS]
