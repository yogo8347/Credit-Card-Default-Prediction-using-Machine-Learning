# Model card: credit card default scoring service

## What it does
Estimates the probability that a credit-card customer defaults on next month's payment, from the customer's
demographics, credit limit, six months of repayment status, bills and payments.

## Model
LightGBM gradient-boosted trees, wrapped in isotonic probability calibration (5-fold), trained by
`python -m credit_default.train`. The decision threshold maximises F2 (recall weighted above precision) on
**training-only out-of-fold predictions**. The shipped model is refit on all labelled rows; the metrics reported in
`model/metadata.json` come from a stratified 20% hold-out the model never saw, with the threshold fixed beforehand.
No SMOTE is used (`honest_evaluation.py` shows it adds nothing for tree models here).

## Data
`train_dataset_final1.csv`: 25,247 customers, about 19% defaulters. Features: `credit_default/features.py`
(the same code is used for evaluation, training and serving, with a test that it matches the original notebook
logic exactly).

## Measured performance (20% hold-out, 5,050 customers, natural 19% default rate)
| ROC-AUC | PR-AUC | Brier | Threshold | Precision | Recall | F2 | Share flagged |
|---|---|---|---|---|---|---|---|
| 0.792 | 0.536 | 0.119 | 0.13 | 0.326 | 0.779 | 0.609 | 45.5% |

The F2 threshold deliberately favours catching defaulters (recall 78%) at the cost of precision (33%): it flags
almost half of all customers, so a flagged customer is not necessarily high risk (a customer with probability
0.16 is flagged). Use `default_probability` for ranking, or pick the threshold from your own review capacity and
cost of a missed default. These numbers equal those printed by `tune_model.py` on the same split.

## Intended use
Ranking and triage of accounts for review. A `flagged` customer is one whose probability is at or above the
threshold; it is a prompt for a human or a rules engine, not an automated adverse decision.

## Not suitable for
* Automated lending decisions without human review or an adverse-action process; credit decisions are regulated.
* Populations unlike the training data (the data are a historical, single-market credit-card sample).
* Using `sex`, `marriage` or `age` as decision inputs where law prohibits it. These columns are inputs to the model
  because they exist in the original data; **remove them (and re-evaluate) before any real-world use**, and audit
  outcomes across groups first. This repository has not done a fairness audit.

## Known limits
* Probabilities are calibrated on the training distribution (about 19% base rate); they drift if the real default
  rate differs. Monitor the average predicted probability against realised defaults and retrain on drift.
* No concept-drift, latency or load testing has been done beyond the unit and container smoke tests.
* `model/credit_default_model.joblib` is a pickle: only load artifacts you built yourself.

## Reproducibility
Seeded (42). `metadata.json` records the data SHA-256, package versions, parameters, threshold and metrics.
