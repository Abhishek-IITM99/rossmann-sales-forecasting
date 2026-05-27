"""Feature engineering for time series forecasting."""

import pandas as pd
import numpy as np


def create_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Calendar-based features from DatetimeIndex."""
    df = df.copy()
    df['day_of_week'] = df.index.dayofweek
    df['day_of_month'] = df.index.day
    df['month'] = df.index.month
    df['week_of_year'] = df.index.isocalendar().week.astype(int)
    df['quarter'] = df.index.quarter
    df['is_weekend'] = (df.index.dayofweek >= 5).astype(int)
    df['is_month_start'] = df.index.is_month_start.astype(int)
    df['is_month_end'] = df.index.is_month_end.astype(int)
    return df


def create_lag_features(df: pd.DataFrame, target: str = 'Sales',
                        lags: list = None) -> pd.DataFrame:
    """Lag features — past values of the target."""
    if lags is None:
        lags = [1, 7, 14, 28]
    df = df.copy()
    for lag in lags:
        df[f'{target}_lag_{lag}'] = df[target].shift(lag)
    return df


def create_rolling_features(df: pd.DataFrame, target: str = 'Sales',
                            windows: list = None) -> pd.DataFrame:
    """Rolling mean and std — shifted by 1 to avoid leakage."""
    if windows is None:
        windows = [7, 14, 30]
    df = df.copy()
    for w in windows:
        df[f'rolling_mean_{w}'] = df[target].shift(1).rolling(w).mean()
        df[f'rolling_std_{w}'] = df[target].shift(1).rolling(w).std()
    return df


def build_features(df: pd.DataFrame, target: str = 'Sales') -> pd.DataFrame:
    """Full feature pipeline: time + lag + rolling. Drops NaN rows."""
    df = create_time_features(df)
    df = create_lag_features(df, target)
    df = create_rolling_features(df, target)
    return df.dropna()
