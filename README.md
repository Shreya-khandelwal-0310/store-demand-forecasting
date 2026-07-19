# Multi-Series Forecasting for Retail Demand Optimization

Forecasting daily sales for 50 items across 10 stores (Kaggle's
[Store Item Demand Forecasting Challenge](https://www.kaggle.com/competitions/demand-forecasting-kernels-only)),
predicting 3 months (90 days) ahead.

## Problem

- **Input:** 5 years of daily `sales` per `(store, item)` pair.
- **Output:** predicted `sales` for every `(store, item)` pair for the
  90 days immediately after the training period ends.
- **Metric:** SMAPE (Symmetric Mean Absolute Percentage Error).
- **Key challenge:** the series share structure (overall seasonality,
  trend) but also have very different individual scales, so the model
  needs to learn both shared and series-specific patterns, and the
  forecast horizon is far enough out that naive lag features run dry.

## Approach

1. **EDA** (`notebooks/01_eda.ipynb`) — confirm strong weekly and yearly
   seasonality, a gentle upward trend across the 5 years, and large
   scale differences between store/item combinations.
2. **Feature engineering** (`src/features.py`)
   - Calendar features (month/day-of-week/day-of-year, cyclically encoded)
   - Per-series lag features (7/14/28/90/365 days back)
   - Per-series rolling mean/std (7/28/90-day windows), computed with a
     1-day shift so nothing leaks the current/future day
   - Static per-(store, item) and per-(store, item, day-of-week)
     historical averages, computed only from training rows
3. **Model** — LightGBM gradient boosted trees. Chosen over ARIMA
   (doesn't share information across series, and doesn't handle 500
   series efficiently) and a plain neural net (more tuning for
   similar or worse results on a dataset this size). Boosted trees also
   make feature importance easy to inspect for the write-up.
4. **Validation** — the real test set is a **future 90-day window**, so
   validating with random k-fold would leak information and produce an
   overly optimistic score. Instead, the last 90 days of the training
   data are held out as a pseudo-test set and everything before that is
   used for training (`src/train.py`).
5. **Forecasting** — because lag features for day 2+ of the horizon
   depend on values that don't exist yet, predictions are generated
   **recursively**: predict one day, append it to the history, use that
   extended history to build lag features for the next day, and repeat
   for all 90 days (`src/predict.py`).

## Repo structure

```
.
├── data/                  # train.csv, test.csv, sample_submission.csv (not committed)
├── notebooks/
│   └── 01_eda.ipynb       # exploratory analysis
├── src/
│   ├── features.py        # feature engineering
│   ├── train.py            # trains LightGBM, reports validation SMAPE
│   └── predict.py          # recursive forecasting -> submission.csv
├── outputs/                 # trained model, submission.csv, feature importance
├── requirements.txt
└── README.md
```

## How to run

```bash
pip install -r requirements.txt

# 1. Download data from Kaggle and place train.csv / test.csv / sample_submission.csv in data/

# 2. Train
python src/train.py --data_dir data --out_dir outputs

# 3. Generate submission
python src/predict.py --data_dir data --out_dir outputs
# -> outputs/submission.csv
```

## Results

| Model                        | Validation SMAPE (last 90 days) |
|-------------------------------|----------------------------------|
| Naive (last year's same day)  | ~20-ish baseline, fill in after running |
| LightGBM (this repo)          | fill in after running `train.py` |

*(Fill this table in with your actual numbers once you run the
pipeline on the downloaded data — that's expected in the write-up.)*

## Possible extensions

- Try LightGBM's native quantile loss for prediction intervals, not
  just point forecasts.
- Compare against Facebook Prophet or a simple seasonal-naive baseline
  to quantify how much the ML model actually buys you.
- Ensemble LightGBM with a per-series exponential smoothing model.
