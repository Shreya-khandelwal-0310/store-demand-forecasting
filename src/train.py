"""
Train a LightGBM model for the Store Item Demand Forecasting Challenge.

Validation strategy
--------------------
The competition's public/private test split is TIME-BASED (a future
3-month window), so k-fold CV would be misleading -- it would let the
model "see" surrounding days and give an unrealistically good score.

Instead we hold out the LAST 3 months of the training data as a
pseudo-test set (mirrors test.csv's horizon exactly) and train on
everything before that. Once we're happy with the model, we retrain
on 100% of the data for the real submission (see predict.py).

Usage
-----
    python src/train.py --data_dir data --out_dir outputs
"""

import argparse
import os

import lightgbm as lgb
import numpy as np
import pandas as pd

from features import FEATURE_COLUMNS, add_store_item_stats, build_features


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = (np.abs(y_true) + np.abs(y_pred))
    diff = np.abs(y_true - y_pred)
    # SMAPE = 0 when both actual and predicted are 0 (per competition rules)
    smape_vals = np.where(denom == 0, 0.0, 2.0 * diff / denom)
    return 100.0 * np.mean(smape_vals)


def load_train(data_dir: str) -> pd.DataFrame:
    df = pd.read_csv(os.path.join(data_dir, "train.csv"))
    df["date"] = pd.to_datetime(df["date"])
    return df


def main(data_dir: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)

    raw = load_train(data_dir)
    df = build_features(raw, is_train=True)

    # Test.csv covers 90 days after train ends -> hold out the last 90 days
    cutoff = df["date"].max() - pd.Timedelta(days=90)
    train_part = df[df["date"] <= cutoff].copy()
    valid_part = df[df["date"] > cutoff].copy()

    # Store/item stats must be computed from train_part ONLY (no leakage)
    train_part = add_store_item_stats(train_part, train_part)
    valid_part = add_store_item_stats(train_part, valid_part)

    train_part = train_part.dropna(subset=FEATURE_COLUMNS + ["sales"])

    X_train, y_train = train_part[FEATURE_COLUMNS], train_part["sales"]
    X_valid, y_valid = valid_part[FEATURE_COLUMNS], valid_part["sales"]

    model = lgb.LGBMRegressor(
        objective="regression",
        n_estimators=3000,
        learning_rate=0.03,
        num_leaves=128,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_samples=20,
        random_state=42,
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_valid, y_valid)],
        eval_metric="mae",
        callbacks=[lgb.early_stopping(100), lgb.log_evaluation(100)],
    )

    valid_preds = np.clip(model.predict(X_valid), 0, None)
    score = smape(y_valid.values, valid_preds)
    print(f"\nValidation SMAPE (last 90 days held out): {score:.4f}")

    model.booster_.save_model(os.path.join(out_dir, "lgb_model.txt"))
    print(f"Model saved to {out_dir}/lgb_model.txt")

    importances = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)
    importances.to_csv(os.path.join(out_dir, "feature_importance.csv"), index=False)
    print("\nTop 10 features:")
    print(importances.head(10).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--out_dir", default="outputs")
    args = parser.parse_args()
    main(args.data_dir, args.out_dir)
