# Weather-Based Climate Risk Prediction

Predicting whether the **next day** will be a "climate risk day" — marked by extreme heat, extreme cold, heavy precipitation, or high wind — using 85+ years of daily weather station observations.

## Problem

Given today's weather conditions and recent history, can we flag tomorrow as a climate risk day *before* it happens? This is framed as a binary classification problem with a strict time-series discipline: no information from the future is allowed to leak into training.

## Dataset

- **31,697 daily records** from LaGuardia Airport, NY (1939–2026)
- Source: NOAA daily station observations
- Features: temperature (max/min), precipitation, snow, wind, and derived calendar features

## Approach

1. **Data cleaning** — dropped constant columns and columns missing in >80% of rows; standardized column names.
2. **Feature engineering** — lag features (1/3/7/14-day), rolling mean/std/max windows, cyclical month and day-of-year encodings, and daily temperature range. All features are computed only from information available on or before the current day.
3. **Time-based split** — chronological split (train: 1940–2019, test: 2020–2026), *not* a random split, so the test period is genuinely in the future relative to training. Risk thresholds and missing-value fills are computed from the training period only, to avoid leakage.
4. **Model selection** — benchmarked 9 classifiers (Logistic Regression, Decision Tree, Random Forest, Extra Trees, Gradient Boosting, HistGradientBoosting, XGBoost, LightGBM, CatBoost), then tuned the top candidates with `RandomizedSearchCV` using `TimeSeriesSplit` cross-validation to avoid leaking future folds into past ones.
5. **Evaluation** — compared every model on Accuracy, Precision, Recall, F1, ROC-AUC, and PR-AUC on the held-out 2020–2026 test period, then inspected feature importance and SHAP values for the selected model.

## Why these design choices

- **Why a chronological split instead of random?** Weather is autocorrelated in time — a random split would let the model "see the future" through nearby dates in the training set, inflating performance in a way that wouldn't hold up in real deployment.
- **Why ROC-AUC/F1 over raw accuracy?** Climate risk days are the minority class. A model that always predicts "no risk" would score high accuracy while being useless — F1 and ROC-AUC better reflect how well the model separates risk from non-risk days.
- **Why TimeSeriesSplit for tuning?** Standard k-fold cross-validation shuffles data, which — again — leaks future information into past folds during hyperparameter search.

## Results (final model: tuned LightGBM, test period 2020–2026)

| Metric | Score |
|---|---:|
| Accuracy | 0.609 |
| Precision | 0.304 |
| Recall | 0.665 |
| F1 Score | 0.417 |
| ROC-AUC | 0.676 |
| PR-AUC | 0.389 |

The model was selected for its balance of recall and ROC-AUC — for a risk-flagging use case, catching more true risk days (higher recall) is generally preferable to a model that stays quiet and misses them, even at some cost to precision.

**Top features by importance:** TMAX, TMIN, YEAR, day-of-year (cyclical), temperature range, wind speed (AWND), and 7-day rolling statistics — confirming that both current conditions and short-term trends drive next-day risk.

## Tech Stack

Python · Pandas · NumPy · Scikit-learn · XGBoost · LightGBM · CatBoost · SHAP · Matplotlib/Seaborn

## Project Structure

```
├── L_Weather.ipynb        # full pipeline: cleaning → features → modeling → evaluation
├── models/                # saved model + feature list (joblib)
└── README.md
```

## Author

Swaroop Sutar — [LinkedIn](https://linkedin.com/in/swaroop-sutar-5a)
