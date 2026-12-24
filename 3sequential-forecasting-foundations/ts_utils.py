"""
ts_utils.py
-----------
Reusable helper module for a time series forecasting project covering the
foundations of sequential data.

Contains:
    - data loading
    - lag / rolling feature engineering
    - walk-forward (expanding window) cross-validation split generator
    - naive baseline forecasters
    - forecasting evaluation metrics (MAE, RMSE, MAPE, sMAPE, MASE)

Keeping this logic in a module (instead of inline in the notebook) mirrors
how a real forecasting codebase would separate reusable utilities from the
analysis/reporting notebook that calls them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_daily_min_temperatures(path: str) -> pd.Series:
    """Load the daily minimum temperatures dataset as a clean pandas Series.

    The source file is the classic "Daily minimum temperatures in Melbourne,
    Australia, 1981-1990" dataset (10 years, one observation per day).

    Parameters
    ----------
    path : str
        Path to the CSV file with columns ``Date, Temp``.

    Returns
    -------
    pd.Series
        Series of daily minimum temperature (°C), indexed by DatetimeIndex
        with an explicit daily frequency, sorted chronologically.
    """
    df = pd.read_csv(path, parse_dates=["Date"])
    df = df.sort_values("Date").drop_duplicates(subset="Date")
    series = df.set_index("Date")["Temp"].astype(float)
    series = series.asfreq("D")  # make the daily frequency explicit
    # A handful of days may be missing in the raw file; forward-fill is a
    # reasonable, leakage-safe choice since it only uses past information.
    series = series.ffill()
    series.name = "min_temp_c"
    return series


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

def make_supervised_frame(
    series: pd.Series,
    lags: list[int],
    rolling_windows: list[int] | None = None,
    horizon: int = 1,
) -> pd.DataFrame:
    """Turn a univariate time series into a supervised-learning table.

    Builds lag features ``lag_{k}`` for each ``k`` in ``lags`` and, optionally,
    rolling-mean/rolling-std features computed strictly over *past* values
    (via ``shift(1)`` before rolling), plus calendar features. The target
    column ``target`` is the value ``horizon`` steps ahead of the current row.

    Every feature is constructed using only information available at or
    before time ``t`` (shift-then-roll), and the target is placed at
    ``t + horizon`` -- this is what prevents target/feature leakage.

    Parameters
    ----------
    series : pd.Series
        Input time series, indexed by DatetimeIndex.
    lags : list[int]
        Lag orders to include as features (e.g. ``[1, 2, 3, 7, 14]``).
    rolling_windows : list[int], optional
        Window sizes for rolling mean/std features (computed on the
        lag-1 shifted series so they never see the current value).
    horizon : int
        Forecast horizon in steps ahead. ``horizon=1`` predicts the very
        next observation; ``horizon=7`` predicts 7 steps ahead, etc.

    Returns
    -------
    pd.DataFrame
        Feature/target table with rows containing NaNs (from lag/rolling
        warm-up or from shifting the target) dropped.
    """
    if rolling_windows is None:
        rolling_windows = []

    frame = pd.DataFrame(index=series.index)

    for lag in lags:
        frame[f"lag_{lag}"] = series.shift(lag)

    base_for_rolling = series.shift(1)  # never include t itself
    for window in rolling_windows:
        frame[f"roll_mean_{window}"] = base_for_rolling.rolling(window).mean()
        frame[f"roll_std_{window}"] = base_for_rolling.rolling(window).std()

    # Calendar features -- known ahead of time, so they are always safe to use.
    frame["day_of_year"] = series.index.dayofyear
    frame["month"] = series.index.month
    frame["day_of_week"] = series.index.dayofweek
    frame["sin_doy"] = np.sin(2 * np.pi * frame["day_of_year"] / 365.25)
    frame["cos_doy"] = np.cos(2 * np.pi * frame["day_of_year"] / 365.25)

    frame["target"] = series.shift(-horizon)

    return frame.dropna()


# ---------------------------------------------------------------------------
# Walk-forward validation
# ---------------------------------------------------------------------------

def walk_forward_splits(
    n_samples: int,
    initial_train_size: int,
    test_size: int,
    step: int | None = None,
):
    """Yield (train_idx, test_idx) index arrays for expanding-window,
    walk-forward validation.

    This is the time-series-safe analogue of k-fold CV: at every fold the
    training window only contains observations that occurred *before* the
    test window, and the training window grows (expands) as we move forward
    in time. This avoids the classic mistake of shuffling/random-splitting a
    sequential dataset, which would let the model "see the future".

    Parameters
    ----------
    n_samples : int
        Total number of rows in the (already feature-engineered) dataset.
    initial_train_size : int
        Number of samples in the first training window.
    test_size : int
        Number of samples in each test fold.
    step : int, optional
        Number of samples to advance the window between folds. Defaults to
        ``test_size`` (i.e. non-overlapping, contiguous test folds).

    Yields
    ------
    (np.ndarray, np.ndarray)
        Integer positional indices for the train and test rows of each fold.
    """
    if step is None:
        step = test_size

    start_test = initial_train_size
    while start_test + test_size <= n_samples:
        train_idx = np.arange(0, start_test)
        test_idx = np.arange(start_test, start_test + test_size)
        yield train_idx, test_idx
        start_test += step


# ---------------------------------------------------------------------------
# Naive baselines
# ---------------------------------------------------------------------------

def naive_last_value_forecast(series: pd.Series, horizon: int) -> pd.Series:
    """Persistence ("naive") baseline, indexed by *anchor* time ``t``.

    Predicts that the value ``horizon`` steps ahead equals the value right
    now: y_hat[t + h] = y[t]. Returned as a series aligned on ``t`` (the
    same anchor index used by ``make_supervised_frame``'s features), so the
    value at position ``t`` in the returned series is the prediction for
    the target ``horizon`` steps after ``t``.
    """
    return series.rename(f"naive_h{horizon}")


def seasonal_naive_forecast(series: pd.Series, season_length: int, horizon: int) -> pd.Series:
    """Seasonal-naive baseline, indexed by *anchor* time ``t``.

    Predicts that the value ``horizon`` steps ahead repeats the value from
    one full season earlier: y_hat[t + h] = y[t + h - season_length].
    Rearranged in terms of the anchor index ``t``, this is
    y[t - (season_length - horizon)], i.e. ``series.shift(season_length - horizon)``.
    Requires ``season_length >= horizon``.
    """
    shift_amount = season_length - horizon
    return series.shift(shift_amount).rename(f"seasonal_naive_h{horizon}")


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8) -> float:
    return float(np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + eps))) * 100)


def smape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8) -> float:
    numerator = np.abs(y_true - y_pred)
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2 + eps
    return float(np.mean(numerator / denominator) * 100)


def mase(y_true: np.ndarray, y_pred: np.ndarray, y_train: np.ndarray, seasonality: int = 1) -> float:
    """Mean Absolute Scaled Error.

    Scales the forecast MAE by the in-sample MAE of a naive (or seasonal
    naive, if ``seasonality`` > 1) forecast on the *training* set. A MASE
    below 1 means the model beats the naive baseline; above 1 means it's
    worse. This is generally preferred over MAPE because it is well-defined
    even when the series can be zero and it directly benchmarks against a
    naive baseline rather than reporting an unscaled percentage error.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_train = np.asarray(y_train)

    naive_errors = np.abs(y_train[seasonality:] - y_train[:-seasonality])
    scale = np.mean(naive_errors)
    if scale == 0:
        scale = 1e-8
    return float(np.mean(np.abs(y_true - y_pred)) / scale)


def evaluate_all(y_true: np.ndarray, y_pred: np.ndarray, y_train: np.ndarray, seasonality: int = 1) -> dict:
    """Convenience wrapper computing the full metric suite at once."""
    return {
        "MAE": mae(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "MAPE": mape(y_true, y_pred),
        "sMAPE": smape(y_true, y_pred),
        "MASE": mase(y_true, y_pred, y_train, seasonality=seasonality),
    }
