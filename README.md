# 💳 Credit Card Default Prediction using Machine Learning

![Python](https://img.shields.io/badge/Python-3.x-blue)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Classification-green)
![Status](https://img.shields.io/badge/Project-Completed-brightgreen)
![License](https://img.shields.io/badge/License-Academic-lightgrey)

## 📌 Overview

Credit default prediction is a critical problem in financial risk management. Banks and financial institutions need reliable models to identify customers who may fail to repay credit in order to reduce financial losses.

This project develops a **machine learning pipeline to predict credit card default risk** using customer demographic information, billing behavior, and payment history.

The workflow includes:

* Data preprocessing
* Exploratory Data Analysis (EDA)
* Feature engineering
* Handling class imbalance using **SMOTE**
* Training multiple machine learning models
* Model evaluation and comparison
* Selection of the best-performing model

The **Random Forest classifier** achieved the best overall performance.

---

## 🎯 Problem Statement

The objective is to build a predictive model that can classify whether a customer will **default on their credit card payment in the upcoming month** based on their historical financial behavior and demographic attributes.

This helps financial institutions:

* Detect high-risk customers early
* Reduce credit losses
* Improve credit approval decisions
* Maintain a balanced risk strategy

---

## ⚙️ Project Workflow

```
Data Collection
      ↓
Data Preprocessing
      ↓
Exploratory Data Analysis
      ↓
Feature Engineering
      ↓
Handling Class Imbalance (SMOTE)
      ↓
Model Training
      ↓
Model Evaluation
      ↓
Best Model Selection
```

---

## 📊 Exploratory Data Analysis

EDA was performed to understand customer behavior and financial patterns.

Key variables analyzed:

* Credit limit
* Age distribution
* Payment history
* Billing amounts
* Repayment amounts
* Education and marital status

### Key Insights

* Payment delays are the strongest signal: correlation with default is +0.31 for the latest month's payment status and +0.38 for the delinquency streak
* Credit utilization: the highest-utilization quartile defaults most (26%, versus 13-19% for the other quartiles)
* Repayment behavior: customers who repay a small share of their bill default more (25% in the lowest payment-to-bill quartile, 13% in the highest)
* Age: default rates are lowest for customers in their 30s (17%) and highest for the oldest group (25% for ages 60+); age has almost no linear correlation with default (r = 0.02)

---

## 🧠 Feature Engineering

Several derived features were created to improve model performance:

| Feature               | Description                          |
| --------------------- | ------------------------------------ |
| Utilization Ratio     | Average bill amount / credit limit   |
| Payment-to-Bill Ratio | Repayment relative to billing        |
| Delinquency Streak    | Longest sequence of delayed payments |
| Avg Monthly Bill      | Average billing amount               |
| Monthly Payment Ratio | Payment behavior over time           |

These features capture **financial behavior patterns more effectively than raw data**.

---

## 🤖 Machine Learning Models Used

The following classification algorithms were trained and evaluated:

* Logistic Regression
* Decision Tree
* Random Forest
* Gradient Boosting
* XGBoost
* AdaBoost
* LightGBM
* K-Nearest Neighbors
* Support Vector Classifier
* Naive Bayes

---

## 📈 Model Evaluation

Models were evaluated using multiple performance metrics:

* Accuracy
* Precision
* Recall
* F1 Score
* **F2 Score**
* ROC-AUC

The **F2 Score** was emphasized because it prioritizes **recall**, which is important in credit risk modeling to avoid missing true defaulters.

---

## 🏆 Final Model Performance

### 1. As evaluated in the notebook (split first, test set left at the natural 19% default rate)

The notebook's final cells (106-117) split the original rows 80/20 first, fit the imputer and SMOTE on the training part only, and choose thresholds on a validation slice of the training data. The 5,050 test customers are never resampled or used for tuning. Results on that test set:

| Model | ROC-AUC | F2 at validation-chosen threshold | F2 at fixed threshold 0.50 |
| ----- | ------- | --------------------------------- | -------------------------- |
| LightGBM | 0.780 | 0.603 | not run |
| Random Forest | 0.777 | 0.602 | 0.398 |
| XGBoost | 0.761 | 0.598 | 0.387 |
| Logistic Regression | 0.763 | 0.584 | not run |
| Gradient Boosting | 0.784 | not run | 0.405 |
| AdaBoost | 0.772 | not run | 0.441 |
| Decision Tree | 0.613 | 0.387 | not run |

> **History.** An earlier version of the notebook applied SMOTE to the *whole* dataset before the split, which made the test set 50% synthetic-heavy defaulters and tuned thresholds on it. That version reported ROC-AUC 0.9595, precision 0.934, recall 0.874 and F2 0.885 for Random Forest. Those numbers were inflated by the leak and are not expected real-world performance; the table above replaces them.

### 2. Leak-free evaluation (`honest_evaluation.py`)

The script uses the same cleaning and engineered features but evaluates the standard way:
5-fold stratified cross-validation on the original data (about 19% defaulters), imputation and SMOTE
fitted on the training part of each fold only, the threshold chosen on a validation slice of the
training part, and every metric computed on untouched, naturally distributed rows. Mean over 5 folds:

| Model         | ROC-AUC | PR-AUC | Precision @0.5 | Recall @0.5 | F2 @0.5 | Precision (tuned) | Recall (tuned) | F2 (tuned) |
| ------------- | ------- | ------ | -------------- | ----------- | ------- | ----------------- | -------------- | ---------- |
| Random Forest | 0.773   | 0.497  | 0.596          | 0.372       | 0.403   | 0.276             | 0.849          | 0.598      |
| XGBoost       | 0.763   | 0.495  | 0.605          | 0.349       | 0.381   | 0.279             | 0.827          | 0.594      |
| LightGBM      | 0.778   | 0.518  | 0.635          | 0.342       | 0.376   | 0.285             | 0.839          | 0.603      |

* "Tuned" means the threshold that maximises F2 on held-out *training* data, which buys recall (about 0.84) at the price of precision (about 0.28).
* Always predicting "no default" is already 81% accurate, so accuracy alone says little here.
* The three models are within about 0.015 ROC-AUC of each other; the differences are small.
* Reproduce with `python honest_evaluation.py` (add `--compare` to also see the SMOTE-before-split numbers, which reproduces the old inflated figures: ROC-AUC 0.959, precision 0.935, recall 0.873, F2 0.884).

### 3. Tuned and calibrated LightGBM (`tune_model.py`)

Hyper-parameters were searched with 5-fold CV on 80% of the original rows (scored by PR-AUC, 40 random trials), the winner was probability-calibrated (isotonic), and the F2 threshold was chosen on out-of-fold training predictions. The remaining 20% of rows (5,050 customers, natural 19% default rate) were scored once:

| Model | ROC-AUC | PR-AUC | Precision | Recall | F2 |
|---|---|---|---|---|---|
| Untuned LightGBM, threshold 0.50 | 0.776 | 0.521 | 0.429 | 0.609 | 0.562 |
| Tuned + calibrated, threshold 0.50 | 0.792 | 0.536 | 0.669 | 0.347 | 0.384 |
| Tuned + calibrated, tuned threshold (0.13) | 0.792 | 0.536 | 0.326 | 0.779 | 0.609 |

* Tuning gives a small, real gain (+0.016 ROC-AUC, +0.015 PR-AUC). Choosing a recall-oriented threshold lifts F2 from 0.56 to 0.61, at the cost of precision (about one in three flagged customers actually defaults).
* The best configuration was heavily regularised (500 trees, learning rate 0.01, L2 = 20, 50% column sampling), which suggests the signal is limited rather than the models under-fitting.
* Reproduce with `python tune_model.py` (about 10 minutes; `--trials` sets the search size). Numbers come from one split, so treat differences in the third decimal as noise.

---

## 💼 Business Impact

The model can assist financial institutions in:

* Identifying high-risk customers
* Improving credit scoring systems
* Reducing financial losses
* Optimizing loan approval strategies

The comparison table in the notebook uses the default classification threshold of 0.5. For a recall-focused use, a lower threshold (chosen on training data, not on the test set) catches far more defaulters at the cost of many more false alarms; see the table above.

---

## 🛠 Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-Learn
* XGBoost
* LightGBM
* Imbalanced-Learn (SMOTE)

---

## ▶️ Run it

1. `pip install -r requirements.txt`
2. Open `22324028_main.ipynb` in Jupyter or Colab and run all cells. The notebook reads `train_dataset_final1.csv` and `validate_dataset_final.csv` from the same folder, so keep it in the repository root.
3. For the leak-free evaluation described above, run `python honest_evaluation.py` (about 5 minutes; add `--compare` to also reproduce the SMOTE-before-split numbers).
4. The notebook writes `random_forest_feature_importance.csv`, `xgboost_feature_importance.csv` and `submission_final_rf.csv` next to the notebook.
5. `sweetviz` and `ydata-profiling` are only used for the optional automated EDA reports and can be skipped if you remove those cells.

---

## 📁 Project Structure

```
credit-default-prediction/

├── 22324028_main.ipynb               # Main notebook (EDA, models, evaluation)
├── honest_evaluation.py              # Leak-free cross-validated evaluation
├── tune_model.py                     # Leak-free LightGBM tuning + calibration
├── Final_dataset_22324025.csv        # Full cleaned dataset
├── train_dataset_final1.csv          # Training split
├── validate_dataset_final.csv        # Validation split
└── README.md
```

---


## Serving the model (production-ready package)

The notebook and scripts above are for analysis. The `credit_default/` package turns the final model into a
tested, containerised scoring service.

```bash
pip install -r requirements-serving.txt
python -m credit_default.train --data train_dataset_final1.csv --out model   # writes model/ + metadata.json
uvicorn credit_default.api:app --port 8000
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | `ok`, or `degraded` with the reason if the model failed to load (the process stays up) |
| `GET /model` | version, parameters, threshold, hold-out metrics, training-data hash |
| `POST /predict` | one customer in, calibrated default probability and `flagged` out |
| `POST /predict/batch` | up to 1,000 customers |

Inputs are validated (ranges, no unknown fields, optional `age`); bad input gets HTTP 422 and is never scored.
Interactive docs are at `/docs`. Docker: `docker build -t credit-default . && docker run -p 8000:8000 credit-default`
(the image trains the model at build time, so no binary model sits in git).

Tests and lint run in CI (`.github/workflows/ci.yml`): `pip install -r requirements-serving.txt -r requirements-dev.txt && pytest tests -q`.
See [MODEL_CARD.md](MODEL_CARD.md) for intended use and limits, including a note that sex, marital status and
age should be removed and re-evaluated before any real-world use.

## License

Released under the [MIT License](LICENSE).
