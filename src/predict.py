"""
Generate the final submission for the Store Item Demand Forecasting Challenge.

Why recursive forecasting?
---------------------------
test.csv asks for 90 days into the future, per store/item. Features
like lag_7 or roll_mean_28 need actual past sales values -- which
don't exist yet for day 2, 3, ... of the forecast horizon. So we:
  1. Predict day 1 of the horizon using real historical lags.
  2. Append that prediction to the sales history as if it were real.
  3. Recompute lags/rolling features for day 2 using the (now extended)
     history, which includes yesterday's prediction.
  4. Repeat for all 90 days.

Performance note
-----------------
History per (store, item) series is kept as a plain Python list in a
dict, not filtered out of a growing pandas DataFrame each iteration.
Filtering a 900k+ row DataFrame 45,000 times (500 series x 90 days)
is what made earlier versions of this script hang -- this version
does O(1) list access/append instead, so it runs in well under a
minute on the real dataset.

Usage
-----
    python src/predict.py --data_dir data --out_dir outputs
"""

import argparse
import os
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from features import FEATURE_COLUMNS, add_datetime_features, add_store_item_stats


def main(data_dir: str, out_dir: str):
    train = pd.read_csv(os.path.join(data_dir, "train.csv"))
    test = pd.read_csv(os.path.join(data_dir, "test.csv"))
    train["date"] = pd.to_datetime(train["date"])
    test["date"] = pd.to_datetime(test["date"])

    model = lgb.Booster(model_file=os.path.join(out_dir, "lgb_model.txt"))

    # Static per-series stats computed from the FULL training set
    stats_source = add_datetime_features(train)

    # Build history as {(store, item): [sales values in chronological order]}
    # -- O(1) append, O(1) slicing, no repeated DataFrame filtering.
    print("Building history lookup...")
    train_sorted = train.sort_values(["store", "item", "date"])
    history = {
        key: list(g["sales"].values)
        for key, g in train_sorted.groupby(["store", "item"])
    }

    test_sorted = test.sort_values(["date", "store", "item"])
    test_dates = sorted(test["date"].unique())
    all_preds = []

    start = time.time()
    for i, current_date in enumerate(test_dates, 1):
        day_rows = test_sorted[test_sorted["date"] == current_date].copy()
        day_rows = add_datetime_features(day_rows)
        day_rows = add_store_item_stats(stats_source, day_rows)

        # Build feature rows as plain dicts (fast) instead of mutating
        # pandas Series in place (slow -- triggers reindexing each time).
        records = []
        for row in day_rows.itertuples(index=False):
            key = (row.store, row.item)
            series = history[key]
            rec = row._asdict()

            for lag in (7, 14, 28, 90, 365):
                rec[f"lag_{lag}"] = series[-lag] if len(series) >= lag else np.nan

            for window in (7, 28, 90):
                window_vals = series[-window:] if len(series) >= window else series
                if len(window_vals):
                    rec[f"roll_mean_{window}"] = float(np.mean(window_vals))
                    rec[f"roll_std_{window}"] = float(np.std(window_vals)) if len(window_vals) > 1 else 0.0
                else:
                    rec[f"roll_mean_{window}"] = np.nan
                    rec[f"roll_std_{window}"] = np.nan

            records.append(rec)

        day_feat = pd.DataFrame.from_records(records)
        X = day_feat[FEATURE_COLUMNS].astype(float)
        preds = np.clip(model.predict(X), 0, None)
        day_feat["sales"] = preds

        all_preds.append(day_feat[["id", "store", "item", "sales"]])

        # Append today's predictions to history for tomorrow's lags
        for row, pred in zip(day_feat.itertuples(index=False), preds):
            history[(row.store, row.item)].append(pred)

        if i % 10 == 0 or i == len(test_dates):
            elapsed = time.time() - start
            print(f"  Day {i}/{len(test_dates)} done ({elapsed:.1f}s elapsed)")

    result = pd.concat(all_preds, ignore_index=True)
    submission = result[["id", "sales"]].sort_values("id")
    submission["id"] = submission["id"].astype(int)

    out_path = os.path.join(out_dir, "submission.csv")
    submission.to_csv(out_path, index=False)
    print(f"\nSubmission saved to {out_path}")
    print(submission.head())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--out_dir", default="outputs")
    args = parser.parse_args()
    main(args.data_dir, args.out_dir)
