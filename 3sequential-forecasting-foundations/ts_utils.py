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

import warnings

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
    rolling-mean/rolling-std features over the days before ``t``, plus
    calendar features. The current value is always included as ``lag_0``: it
    is already known when the forecast is made, and it is the most useful
    input at short horizons. The target column ``target`` is the value
    ``horizon`` steps ahead of the current row.

    Every feature is constructed using only information available at or
    before time ``t``, and the target is placed at ``t + horizon`` -- this is
    what prevents target/feature leakage.

    Parameters
    ----------
    series : pd.Series
        Input time series, indexed by DatetimeIndex.
    lags : list[int]
        Lag orders to include as features (e.g. ``[1, 2, 3, 7, 14]``), in
        addition to ``lag_0``.
    rolling_windows : list[int], optional
        Window sizes for rolling mean/std features (computed on the
        lag-1 shifted series, i.e. ending the day before ``t``).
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

    if horizon < 1 or any(lag < 0 for lag in lags):
        raise ValueError("horizon must be at least 1 and lags must not be negative")

    frame = pd.DataFrame(index=series.index)

    for lag in [0] + [lag for lag in lags if lag != 0]:
        frame[f"lag_{lag}"] = series.shift(lag)

    base_for_rolling = series.shift(1)  # window ends at t - 1; t itself is lag_0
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
    *,
    horizon: int,
):
    """Yield (train_idx, test_idx) index arrays for expanding-window,
    walk-forward validation.

    This is the time-series-safe analogue of k-fold CV: at every fold the
    training window only contains observations that occurred *before* the
    test window, and the training window grows (expands) as we move forward
    in time. This avoids the classic mistake of shuffling/random-splitting a
    sequential dataset, which would let the model "see the future".

    A row's target is only observed ``horizon`` steps after the row itself,
    so the last ``horizon - 1`` rows before each test fold are left out of
    training: their targets are not known yet at the first test row.

    Parameters
    ----------
    n_samples : int
        Total number of rows in the (already feature-engineered) dataset.
    initial_train_size : int
        Position of the first test row, i.e. the number of samples before the
        first test fold (including the ``horizon - 1`` rows left out).
    test_size : int
        Number of samples in each test fold.
    step : int, optional
        Number of samples to advance the window between folds. Defaults to
        ``test_size`` (i.e. non-overlapping, contiguous test folds).
    horizon : int
        Forecast horizon the dataset's target was built with.

    Yields
    ------
    (np.ndarray, np.ndarray)
        Integer positional indices for the train and test rows of each fold.
    """
    if step is None:
        step = test_size

    start_test = initial_train_size
    while start_test + test_size <= n_samples:
        train_idx = np.arange(0, start_test - (horizon - 1))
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

    Predicts that the value ``horizon`` steps ahead repeats the most recent
    value already observed at ``t`` from the same point in the season. When
    ``horizon <= season_length`` that is one full season earlier,
    y_hat[t + h] = y[t + h - season_length]; for longer horizons it goes back
    as many seasons as needed, so it never uses a value from after ``t``.
    """
    shift_amount = (-horizon) % season_length
    return series.shift(shift_amount).rename(f"seasonal_naive_h{horizon}")


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def _as_arrays(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    """Convert to plain arrays, so that values are compared by position (two
    pandas Series would be matched by index label instead)."""
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"y_true and y_pred have different shapes: {y_true.shape} and {y_pred.shape}")
    return y_true, y_pred


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true, y_pred = _as_arrays(y_true, y_pred)
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true, y_pred = _as_arrays(y_true, y_pred)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Percentage Error. A percentage of zero is undefined, so
    rows whose true value is 0 are left out, with a warning."""
    y_true, y_pred = _as_arrays(y_true, y_pred)
    nonzero = y_true != 0
    if not nonzero.all():
        warnings.warn(f"MAPE ignores {(~nonzero).sum()} row(s) with a true value of 0", stacklevel=2)
    if not nonzero.any():
        return float("nan")
    return float(np.mean(np.abs((y_true - y_pred)[nonzero] / y_true[nonzero])) * 100)


def smape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8) -> float:
    y_true, y_pred = _as_arrays(y_true, y_pred)
    numerator = np.abs(y_true - y_pred)
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2 + eps
    return float(np.mean(numerator / denominator) * 100)


def mase(y_true: np.ndarray, y_pred: np.ndarray, y_train: np.ndarray, seasonality: int = 1) -> float:
    """Mean Absolute Scaled Error.

    Scales the forecast MAE by the in-sample MAE of a naive (or seasonal
    naive, if ``seasonality`` > 1) forecast on the *training* set. A MASE
    below 1 means the error is smaller than that in-sample, ``seasonality``-step
    naive error. It does not by itself show that the model beats a naive
    forecast on the *test* set or at a longer horizon; compare their scores
    for that. This is generally preferred over MAPE because it is well-defined
    even when the series can be zero and it directly benchmarks against a
    naive baseline rather than reporting an unscaled percentage error.
    """
    y_true, y_pred = _as_arrays(y_true, y_pred)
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
