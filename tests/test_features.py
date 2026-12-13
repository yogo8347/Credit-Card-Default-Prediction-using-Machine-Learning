import numpy as np
import pandas as pd

from credit_default.features import FEATURE_COLUMNS, RAW_COLUMNS, build_features, max_consecutive_lates


def row(**over):
    base = dict(marriage=1, sex=0, education=2, LIMIT_BAL=100000, age=40, pay_0=0, pay_2=0, pay_3=0, pay_4=0, pay_5=0, pay_6=0,
                **{f"Bill_amt{i}": 10000.0 for i in range(1, 7)}, **{f"pay_amt{i}": 1000.0 for i in range(1, 7)})
    base.update(over)
    return pd.DataFrame([base])


def test_streak_counts_longest_consecutive_run():
    assert max_consecutive_lates([0, 2, 1, 0, 3]) == 2
    assert max_consecutive_lates([-1, 0, 0]) == 0
    assert max_consecutive_lates([1, 1, 1, 1, 1, 1]) == 6


def test_engineered_values_by_hand():
    X = build_features(row(pay_0=2, pay_2=1, pay_3=0, pay_4=1))
    assert X.loc[0, "AVG_Bill_amt"] == 10000.0
    assert abs(X.loc[0, "PAY_TO_BILL_ratio"] - 6000 / 60001) < 1e-12
    assert abs(X.loc[0, "utilization_factor"] - 10000 / 100001) < 1e-12
    assert X.loc[0, "delinquency_streak"] == 2              # pay_0, pay_2 late; pay_3 breaks it; pay_4 alone is 1


def test_education_codes_above_four_are_merged_and_bad_age_is_missing():
    X = build_features(row(education=6, age="n/a"))
    assert X.loc[0, "education"] == 4 and np.isnan(X.loc[0, "age"])


def test_column_order_is_fixed_regardless_of_input_order():
    r = row()[RAW_COLUMNS[::-1]]
    assert list(build_features(r).columns) == FEATURE_COLUMNS


def _original_load_logic(df):
    """Verbatim snapshot of the feature code in honest_evaluation.load() before it was moved into the package."""
    df = df.drop(columns=["Customer_ID", "next_month_default"], errors="ignore").copy()
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df["education"] = df["education"].apply(lambda x: 4 if x > 4 else x)
    bill = [f"Bill_amt{i}" for i in range(1, 7)]
    pay = [f"pay_amt{i}" for i in range(1, 7)]
    df["AVG_Bill_amt"] = df[bill].mean(axis=1)
    df["PAY_TO_BILL_ratio"] = df[pay].sum(axis=1) / (df[bill].sum(axis=1) + 1)
    df["utilization_factor"] = df["AVG_Bill_amt"] / (df["LIMIT_BAL"] + 1)
    status = [f"pay_{i}" for i in [0, 2, 3, 4, 5, 6]]
    df["delinquency_streak"] = df[status].apply(max_consecutive_lates, axis=1)
    return df.replace([np.inf, -np.inf], np.nan)


def test_features_identical_to_the_original_training_code(raw):
    sample = raw.sample(2000, random_state=1)
    old = _original_load_logic(sample)
    new = build_features(sample)
    assert list(new.columns) == list(old.columns)
    pd.testing.assert_frame_equal(new, old[new.columns], check_dtype=False)
