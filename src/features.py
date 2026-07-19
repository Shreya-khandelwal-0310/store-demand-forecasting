"""
Feature engineering for the Store Item Demand Forecasting Challenge.

Design notes
------------
- The target (sales) has strong weekly seasonality, yearly seasonality,
  and a slow upward trend across the 5 years of data.
- Store/item pairs differ hugely in scale, so per-series lag/rolling
  features (grouped by store+item) matter more than global ones.
- Because the real test set is a FUTURE 3-month window, we must not
  create leaky features (e.g. a rolling mean that uses future rows).
  All lag/rolling features below only look backward in time.
"""

import numpy as np
import pandas as pd


def add_datetime_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])

    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day
    df["dayofweek"] = df["date"].dt.dayofweek
    df["dayofyear"] = df["date"].dt.dayofyear
    df["weekofyear"] = df["date"].dt.isocalendar().week.astype(int)
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
    df["is_month_start"] = df["date"].dt.is_month_start.astype(int)
    df["is_month_end"] = df["date"].dt.is_month_end.astype(int)

    # Cyclical encodings so the model understands Dec -> Jan wraps around
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    df["dow_sin"] = np.sin(2 * np.pi * df["dayofweek"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["dayofweek"] / 7)
    df["doy_sin"] = np.sin(2 * np.pi * df["dayofyear"] / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * df["dayofyear"] / 365.25)

    return df


def add_lag_and_rolling_features(
    df: pd.DataFrame,
    lags=(7, 14, 28, 90, 365),
    rolling_windows=(7, 28, 90),
) -> pd.DataFrame:
    """
    All features are computed per (store, item) series and shifted so
    that no row ever sees its own or a future day's sales.
    """
    df = df.sort_values(["store", "item", "date"]).copy()
    grp = df.groupby(["store", "item"])["sales"]

    for lag in lags:
        df[f"lag_{lag}"] = grp.shift(lag)

    # Shift by 1 first so rolling windows never include the current day
    shifted = grp.shift(1)
    for window in rolling_windows:
        df[f"roll_mean_{window}"] = (
            shifted.groupby([df["store"], df["item"]])
            .rolling(window)
            .mean()
            .reset_index(level=[0, 1], drop=True)
        )
        df[f"roll_std_{window}"] = (
            shifted.groupby([df["store"], df["item"]])
            .rolling(window)
            .std()
            .reset_index(level=[0, 1], drop=True)
        )

    return df


def add_store_item_stats(train_df: pd.DataFrame, target_df: pd.DataFrame) -> pd.DataFrame:
    """
    Static aggregate stats per store/item/month computed ONLY from
    training rows, then merged onto target_df (train or test).
    Captures 'this item at this store historically sells more on average'.
    """
    stats = (
        train_df.groupby(["store", "item"])["sales"]
        .agg(store_item_mean="mean", store_item_std="std", store_item_median="median")
        .reset_index()
    )
    target_df = target_df.merge(stats, on=["store", "item"], how="left")

    dow_stats = (
        train_df.groupby(["store", "item", "dayofweek"])["sales"]
        .mean()
        .reset_index()
        .rename(columns={"sales": "store_item_dow_mean"})
    )
    target_df = target_df.merge(dow_stats, on=["store", "item", "dayofweek"], how="left")

    return target_df


def build_features(df: pd.DataFrame, is_train: bool = True) -> pd.DataFrame:
    df = add_datetime_features(df)
    if is_train:
        df = add_lag_and_rolling_features(df)
    return df


FEATURE_COLUMNS = [
    "store", "item",
    "year", "month", "day", "dayofweek", "dayofyear", "weekofyear",
    "is_weekend", "is_month_start", "is_month_end",
    "month_sin", "month_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos",
    "lag_7", "lag_14", "lag_28", "lag_90", "lag_365",
    "roll_mean_7", "roll_mean_28", "roll_mean_90",
    "roll_std_7", "roll_std_28", "roll_std_90",
    "store_item_mean", "store_item_std", "store_item_median",
    "store_item_dow_mean",
]
