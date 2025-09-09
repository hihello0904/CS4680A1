# CS4680 Assignment 1 - Andy Quach

## Insurance Charges (Regression)

## Problem Identification
Goal: Predict a patient’s insurance charges (continuous dollar amount).  
Target: `charges`  
Features: `age`, `bmi`, `children`, `sex`, `smoker`, `region`

## Data
Source: `insurance.csv` (provided). Basic checks performed for schema and missing values.

## Models & Training
Preprocessing via a scikit-learn Pipeline:
- Numeric (age, bmi, children) → StandardScaler
- Categorical (sex, smoker, region) → OneHotEncoder(handle_unknown="ignore")

Models (trained on 80% split, tested on 20%):
1. LinearRegression (OLS)
2. Ridge with α = 10.0 (L2 regularization)

---

## Model Evaluation

Test performance (held-out set)

| Model            | RMSE ($) | MAE ($) | R^2    |
|------------------|---------:|--------:|:-----:|
| LinearRegression |  5,796.28| 4,181.19| 0.784 |
| Ridge (α=10)     |  5,821.59| 4,238.82| 0.782 |

Comparison & Suitability
- Both models perform very similarly; LinearRegression is slightly better (lower RMSE/MAE, higher R^2).
- The small gap suggests limited overfitting and little gain from L2 shrinkage with the current features.
- For this problem—predicting a continuous cost with a modest set of features—LinearRegression is appropriate, simple, and interpretable.
- Ridge remains a solid alternative if we expand features (especially correlated ones), add polynomial/interaction terms, or observe train–test divergence.

---

## How to Run
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -U pip
pip install pandas scikit-learn
python a1.py