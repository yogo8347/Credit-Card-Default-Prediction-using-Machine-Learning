"""Leak-free evaluation of the credit card default models.

Why this file exists
--------------------
The final evaluation cells of 22324028_main.ipynb (cells 105-115) apply SMOTE to the
whole dataset *before* the train/test split. The test set then contains synthetic
customers interpolated from training customers, and it is 50% defaulters while the
real data is about 19% defaulters. The thresholds in cells 111 and 117 are also tuned
on that same test set. Both make the reported scores optimistic.

This script evaluates the same kind of models (same cleaning, same engineered
features) the standard way:

  * 5-fold stratified cross-validation on the ORIGINAL data (about 19% defaulters);
  * imputation and SMOTE are fitted on the training part of each fold only;
  * the decision threshold is chosen on a validation slice of the training part,
    never on the fold being scored;
  * every metric is computed on untouched, naturally distributed held-out rows.

Run:  python honest_evaluation.py            (leak-free results)
      python honest_evaluation.py --compare  (also shows the SMOTE-before-split numbers)
"""
import argparse
import warnings

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (average_precision_score, fbeta_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
SEED = 42
DATA = "train_dataset_final1.csv"


def max_consecutive_lates(row):
    streak = best = 0
    for val in row:
        if val > 0:
            streak += 1
            best = max(best, streak)
        else:
            streak = 0
    return best


def load():
    """Same cleaning and row-wise features as notebook cells 100-107."""
    df = pd.read_csv(DATA)
    df = df.drop(columns=["Customer_ID"], errors="ignore")
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df["education"] = df["education"].apply(lambda x: 4 if x > 4 else x)
    y = df["next_month_default"].astype(int)
    X = df.drop(columns=["next_month_default"])
    bill = [f"Bill_amt{i}" for i in range(1, 7)]
    pay = [f"pay_amt{i}" for i in range(1, 7)]
    X["AVG_Bill_amt"] = X[bill].mean(axis=1)
    X["PAY_TO_BILL_ratio"] = X[pay].sum(axis=1) / (X[bill].sum(axis=1) + 1)
    X["utilization_factor"] = X["AVG_Bill_amt"] / (X["LIMIT_BAL"] + 1)
    status = [f"pay_{i}" for i in [0, 2, 3, 4, 5, 6]]
    X["delinquency_streak"] = X[status].apply(max_consecutive_lates, axis=1)
    X = X.replace([np.inf, -np.inf], np.nan)
    return X, y


def models():
    return {
        "Random Forest": lambda: RandomForestClassifier(
            n_estimators=100, class_weight="balanced", random_state=SEED, n_jobs=-1),
        "XGBoost": lambda: XGBClassifier(
            eval_metric="logloss", random_state=SEED, n_jobs=-1),
        "LightGBM": lambda: LGBMClassifier(
            class_weight="balanced", random_state=SEED, n_jobs=-1, verbose=-1),
    }


def make_pipe(make_model):
    return Pipeline([("impute", SimpleImputer(strategy="mean")),
                     ("smote", SMOTE(random_state=SEED)),
                     ("model", make_model())])


def best_f2_threshold(y_true, proba):
    grid = np.linspace(0.05, 0.95, 91)
    scores = [fbeta_score(y_true, proba >= t, beta=2) for t in grid]
    return grid[int(np.argmax(scores))]


def report(y_true, proba, thr):
    pred = (proba >= thr).astype(int)
    return {
        "ROC-AUC": roc_auc_score(y_true, proba),
        "PR-AUC": average_precision_score(y_true, proba),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Recall": recall_score(y_true, pred, zero_division=0),
        "F2": fbeta_score(y_true, pred, beta=2, zero_division=0),
    }


def cross_validate(X, y, make_model):
    rows_050, rows_tuned = [], []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y):
        Xtr, ytr, Xte, yte = X.iloc[tr], y.iloc[tr], X.iloc[te], y.iloc[te]
        # threshold chosen on a validation slice of the TRAINING part only
        Xa, Xv, ya, yv = train_test_split(Xtr, ytr, test_size=0.2, stratify=ytr,
                                          random_state=SEED)
        thr = best_f2_threshold(yv, make_pipe(make_model).fit(Xa, ya).predict_proba(Xv)[:, 1])
        proba = make_pipe(make_model).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
        rows_050.append(report(yte, proba, 0.5))
        rows_tuned.append(report(yte, proba, thr))
    return pd.DataFrame(rows_050).mean(), pd.DataFrame(rows_tuned).mean()


def leaky_baseline(X, y):
    """What the notebook's final cells do: SMOTE everything, then split."""
    Xi = pd.DataFrame(SimpleImputer(strategy="mean").fit_transform(X), columns=X.columns)
    Xs, ys = SMOTE(random_state=SEED).fit_resample(Xi, y)
    Xtr, Xte, ytr, yte = train_test_split(Xs, ys, test_size=0.2, stratify=ys,
                                          random_state=SEED)
    rf = models()["Random Forest"]().fit(Xtr, ytr)
    proba = rf.predict_proba(Xte)[:, 1]
    out = report(yte, proba, 0.5)
    out["test default rate"] = float(yte.mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare", action="store_true",
                    help="also run the SMOTE-before-split evaluation for comparison")
    args = ap.parse_args()

    X, y = load()
    print(f"rows={len(X)}  default rate={y.mean():.3f}  features={X.shape[1]}")
    print("Baseline (always predict 'no default'): accuracy "
          f"{1 - y.mean():.3f}, ROC-AUC 0.500\n")

    fixed, tuned = {}, {}
    for name, make_model in models().items():
        fixed[name], tuned[name] = cross_validate(X, y, make_model)
    print("5-fold CV, threshold 0.50 (mean over folds, natural ~19% default rate):")
    print(pd.DataFrame(fixed).T.round(4).to_string())
    print("\n5-fold CV, F2-tuned threshold (chosen on training data only):")
    print(pd.DataFrame(tuned).T.round(4).to_string())

    if args.compare:
        print("\nFor comparison, Random Forest evaluated the notebook's way "
              "(SMOTE whole dataset, then split, threshold 0.50):")
        print(pd.Series(leaky_baseline(X, y)).round(4).to_string())


if __name__ == "__main__":
    main()
