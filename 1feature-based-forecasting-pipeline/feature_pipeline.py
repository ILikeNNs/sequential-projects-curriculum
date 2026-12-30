"""
feature_pipeline.py
--------------------
Reusable helper module for a production-style, feature-based forecasting
pipeline: data loading, leakage-safe feature engineering (lags, rolling
statistics, calendar/Fourier features, recency features, temporally-safe
target encoding), a temporal cross-validation backtest wrapper built on
`sklearn.model_selection.TimeSeriesSplit`, prediction-interval helpers
(quantile regression coverage + split conformal), and evaluation metrics.

Every feature-generating function follows the same rule used throughout: a
feature attached to row `t` may only depend on information available at or
before `t`. Forecasts are assumed to be made at the end of day `t`, so day
`t`'s own values (lag 0) are known and allowed; anything from `t + 1` on is
not. Rolling/expanding statistics are always computed on a series
shifted by at least one step before the window is applied, and target
encodings use only *past* target values relative to each row.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_bike_sharing(path: str) -> pd.DataFrame:
    """Load the UCI bike-sharing daily dataset.

    Drops `casual` and `registered` (their sum is exactly `cnt`, the target
    -- keeping either would be pure target leakage) and `instant` (a row
    counter with no forecasting meaning). Returns a DataFrame indexed by
    date with explicit daily frequency.
    """
    df = pd.read_csv(path, parse_dates=["dteday"])
    df = df.sort_values("dteday").drop(columns=["instant", "casual", "registered"])
    df = df.set_index("dteday")
    df = df.asfreq("D")
    df.index.name = "date"
    return df


# ---------------------------------------------------------------------------
# Lag / rolling features (leakage-safe: rolling always computed on shift(1))
# ---------------------------------------------------------------------------

def add_lag_features(df: pd.DataFrame, target_col: str, lags: list[int]) -> pd.DataFrame:
    """Add `<target_col>_lag_<k>` for each `k` in `lags`. Lag 0 is the row's own
    value: safe when the prediction target lies at least one step ahead.
    """
    if any(lag < 0 for lag in lags):
        raise ValueError("negative lags would use future values")
    df = df.copy()
    for lag in lags:
        df[f"{target_col}_lag_{lag}"] = df[target_col].shift(lag)
    return df


def add_rolling_features(df: pd.DataFrame, target_col: str, windows: list[int]) -> pd.DataFrame:
    df = df.copy()
    base = df[target_col].shift(1)  # window ends the day before; the row's own value is lag 0
    for window in windows:
        df[f"{target_col}_roll_mean_{window}"] = base.rolling(window).mean()
        df[f"{target_col}_roll_std_{window}"] = base.rolling(window).std()
    return df


# ---------------------------------------------------------------------------
# Calendar / Fourier features (safe: the calendar is known arbitrarily far in advance)
# ---------------------------------------------------------------------------

def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    idx = df.index
    df["cal_dayofweek"] = idx.dayofweek
    df["cal_is_weekend"] = (idx.dayofweek >= 5).astype(int)
    df["cal_month"] = idx.month
    df["cal_dayofyear"] = idx.dayofyear
    df["cal_year"] = idx.year
    df["cal_sin_week"] = np.sin(2 * np.pi * idx.dayofweek / 7)
    df["cal_cos_week"] = np.cos(2 * np.pi * idx.dayofweek / 7)
    df["cal_sin_year"] = np.sin(2 * np.pi * idx.dayofyear / 365.25)
    df["cal_cos_year"] = np.cos(2 * np.pi * idx.dayofyear / 365.25)
    return df


# ---------------------------------------------------------------------------
# Recency features ("time since last event" / "time until next event")
# ---------------------------------------------------------------------------

def add_recency_features(df: pd.DataFrame, event_col: str) -> pd.DataFrame:
    """Add `days_since_<event_col>` and `days_until_next_<event_col>`.

    `days_since` is leakage-safe by construction (it only looks backward).
    `days_until_next` looks forward in calendar time, which is safe *only*
    because the event calendar (e.g. public holidays) is known arbitrarily
    far in advance -- unlike the target itself, it is not something that has
    to be forecast.
    """
    df = df.copy()
    is_event = df[event_col].astype(bool).values
    n = len(df)

    days_since = np.full(n, np.nan)
    last_seen = None
    for i in range(n):
        if last_seen is not None:
            days_since[i] = i - last_seen
        if is_event[i]:
            last_seen = i

    days_until = np.full(n, np.nan)
    next_seen = None
    for i in range(n - 1, -1, -1):
        if next_seen is not None:
            days_until[i] = next_seen - i
        if is_event[i]:
            next_seen = i

    df[f"days_since_{event_col}"] = days_since
    df[f"days_until_next_{event_col}"] = days_until
    return df


# ---------------------------------------------------------------------------
# Temporally-safe target encoding
# ---------------------------------------------------------------------------

def temporal_target_encode(df: pd.DataFrame, cat_col: str, target_col: str, min_periods: int = 5) -> pd.Series:
    """Encode a categorical column as the expanding mean of the target within
    each category, using only *strictly past* rows relative to each row.

    Naively encoding a category with `groupby(cat).target.mean()` computed
    over the whole dataset leaks the current (and future) row's own target
    value into its own feature. The safe version shifts the target by 1
    step before computing each category's expanding mean, so the encoding
    at row `t` only reflects what was already known at `t`. Categories with
    fewer than `min_periods` prior observations return NaN (to be imputed
    with the global expanding mean, computed the same leakage-safe way).
    """
    shifted_target = df[target_col].shift(1)
    grouped = shifted_target.groupby(df[cat_col])
    encoded = grouped.expanding(min_periods=min_periods).mean().droplevel(0).reindex(df.index)
    global_fallback = shifted_target.expanding(min_periods=1).mean()
    return encoded.fillna(global_fallback).rename(f"{cat_col}_target_enc")


# ---------------------------------------------------------------------------
# Seasonal-naive baseline (reference floor)
# ---------------------------------------------------------------------------

def seasonal_naive_forecast(series: pd.Series, season: int, horizon: int) -> pd.Series:
    """Seasonal-naive baseline, indexed by *anchor* time `t` (matching the
    alignment used by `build_direct_frame`): the value at the returned
    series' position `t` is the prediction for the target `horizon` steps
    after `t`, defined as the most recent observation that falls on the
    same point in the seasonal cycle. For a weekly season (`season=7`) this
    is "the count on the same day of the week, from the most recent
    occurrence at or before `t`" -- which reduces to `shift((-horizon) % season)`.
    """
    shift_amount = (-horizon) % season
    return series.shift(shift_amount).rename(f"seasonal_naive_h{horizon}")


# ---------------------------------------------------------------------------
# Supervised frame construction (direct multi-horizon forecasting)
# ---------------------------------------------------------------------------

def build_direct_frame(df: pd.DataFrame, feature_cols: list[str], target_col: str, horizon: int) -> pd.DataFrame:
    """Build a feature/target table for direct h-step-ahead forecasting:
    target at row `t` is `target_col` observed `horizon` steps after `t`.
    """
    frame = df[feature_cols].copy()
    frame["target"] = df[target_col].shift(-horizon)
    return frame.dropna()


# ---------------------------------------------------------------------------
# Temporal cross-validation backtest (off-the-shelf split generator: sklearn TimeSeriesSplit)
# ---------------------------------------------------------------------------

def backtest_direct_model(
    frame: pd.DataFrame, model_factory, n_splits: int, test_size: int, horizon: int
) -> pd.DataFrame:
    """Walk-forward backtest of a direct-forecasting regressor.

    `model_factory()` must return a fresh, unfitted sklearn-compatible
    regressor. A new model is fit from scratch on each fold's training rows
    of `frame` (all columns except `target`) and evaluated on that fold's
    held-out rows, using `sklearn.model_selection.TimeSeriesSplit` to
    generate expanding-window, chronologically ordered folds.

    `horizon` must be the one `frame` was built with. The target of row `t`
    is only observed at `t + horizon`, so the last `horizon - 1` rows before
    each test block are left out of training: their targets would not be
    known yet when the block's first forecast is made.
    """
    X = frame.drop(columns="target")
    y = frame["target"]
    splitter = TimeSeriesSplit(n_splits=n_splits, test_size=test_size, gap=horizon - 1)

    rows = []
    for fold_id, (train_idx, test_idx) in enumerate(splitter.split(frame)):
        model = model_factory()
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        preds = model.predict(X.iloc[test_idx])
        for step, (idx, true_val, pred_val) in enumerate(
            zip(frame.index[test_idx], y.iloc[test_idx].values, preds), start=1
        ):
            rows.append({"fold": fold_id, "step_in_fold": step, "date": idx, "y_true": true_val, "y_pred": pred_val})
    return pd.DataFrame(rows)


def make_forecast_origins(index: pd.DatetimeIndex, n_origins: int, spacing: int, max_horizon: int) -> pd.DatetimeIndex:
    """Forecast origins (last observed day before a forecast starts), `spacing`
    days apart, ending at the last date that still has `max_horizon` observed
    days after it. Pick a `spacing` that is not a multiple of the seasonal
    period, otherwise every step ahead always lands on the same weekday.
    """
    last = len(index) - 1 - max_horizon
    positions = [last - i * spacing for i in range(n_origins)][::-1]
    if positions[0] < 0:
        raise ValueError("not enough history for the requested origins")
    return index[positions]


def backtest_direct_at_origins(
    df: pd.DataFrame, feature_cols: list[str], model_factory, target_col: str, origins: pd.DatetimeIndex, horizon: int
) -> pd.DataFrame:
    """Backtest a direct `horizon`-step model from explicit forecast origins.

    At each origin the model is fit only on rows whose *target* was already
    observed by then (row date + horizon <= origin), then makes one forecast
    from the origin's own features.
    """
    frame = build_direct_frame(df, feature_cols, target_col, horizon)
    X, y = frame.drop(columns="target"), frame["target"]
    rows = []
    for origin in origins:
        known = frame.index <= origin - pd.Timedelta(days=horizon)
        model = model_factory()
        model.fit(X[known], y[known])
        rows.append({
            "origin": origin, "step": horizon, "date": origin + pd.Timedelta(days=horizon),
            "y_true": y.loc[origin], "y_pred": model.predict(X.loc[[origin]])[0],
        })
    return pd.DataFrame(rows)


def backtest_recursive_model(
    df: pd.DataFrame,
    feature_builder,
    model_factory,
    target_col: str,
    origins: pd.DatetimeIndex,
    horizon: int,
    carry_forward_cols: list[str],
) -> pd.DataFrame:
    """Backtest a *recursive* 1-step forecaster rolled out `horizon` steps
    ahead from each forecast origin.

    `feature_builder(history_df)` must return a 1-step-ahead supervised
    frame (same feature set every step) built only from `history_df`. At
    each origin, a single 1-step model is fit once on the history up to and
    including the origin; forecasting then proceeds by predicting step 1,
    appending that prediction as if it were the observed value, rebuilding
    features on the extended history, predicting step 2, and so on.

    `carry_forward_cols` are inputs that cannot be known ahead of time (e.g.
    weather): in the simulated future they are held at their value on the
    origin day. Any other raw column the builder reads is taken from `df`
    and must be known in advance (e.g. the holiday calendar).
    """
    rows = []
    for origin in origins:
        history = df.loc[:origin].copy()

        # dropna: lag/rolling warm-up rows and the final shift(-1) row (whose
        # 1-step-ahead target falls outside history) are expected and must be
        # excluded from training; the per-step prediction call below
        # deliberately keeps its last row even though its target is NaN.
        one_step_frame = feature_builder(history).dropna()
        model = model_factory()
        model.fit(one_step_frame.drop(columns="target"), one_step_frame["target"])

        last_known = {col: df.loc[origin, col] for col in carry_forward_cols}
        for step in range(1, horizon + 1):
            date = origin + pd.Timedelta(days=step)
            # the 1-step model maps features at row t to the target at t+1, so
            # the forecast for `date` comes from the last row of history (the
            # day before `date`), not from a row for `date` itself.
            x_next = feature_builder(history).drop(columns="target").iloc[[-1]]
            pred_val = model.predict(x_next)[0]
            rows.append({
                "origin": origin, "step": step, "date": date,
                "y_true": df.loc[date, target_col], "y_pred": pred_val,
            })

            # append the *prediction* (not the true value) to history before
            # generating features for the next step -- this is what makes
            # the forecast recursive rather than a sequence of 1-step oracle forecasts.
            next_row = df.loc[[date]].assign(**{target_col: pred_val, **last_known})
            history = pd.concat([history, next_row])
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Prediction intervals
# ---------------------------------------------------------------------------

def split_conformal_interval(calibration_residuals: np.ndarray, alpha: float) -> float:
    """Split conformal prediction margin: the (1 - alpha) empirical quantile
    of absolute calibration-set residuals. Adding/subtracting this margin
    from a point forecast gives a (1 - alpha)-coverage interval with a
    finite-sample marginal coverage guarantee, under the sole assumption
    that calibration and test residuals are exchangeable -- no distributional
    assumption on the residuals themselves is required (unlike quantile
    regression's implicit assumption that the fitted quantile function is
    correct).
    """
    abs_resid = np.abs(calibration_residuals)
    return float(np.quantile(abs_resid, 1 - alpha))


def empirical_coverage(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    y_true = np.asarray(y_true)
    return float(np.mean((y_true >= lower) & (y_true <= upper)))


# ---------------------------------------------------------------------------
# Metrics (off-the-shelf where available: sklearn.metrics; hand-written only
# for sMAPE and MASE, which sklearn does not provide)
# ---------------------------------------------------------------------------

def smape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    numerator = np.abs(y_true - y_pred)
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2 + eps
    return float(np.mean(numerator / denominator) * 100)


def mase(y_true: np.ndarray, y_pred: np.ndarray, y_train: np.ndarray, seasonality: int = 1) -> float:
    y_true, y_pred, y_train = np.asarray(y_true), np.asarray(y_pred), np.asarray(y_train)
    naive_errors = np.abs(y_train[seasonality:] - y_train[:-seasonality])
    scale = np.mean(naive_errors)
    if scale == 0:
        scale = 1e-8
    return float(mean_absolute_error(y_true, y_pred) / scale)


def evaluate(y_true: np.ndarray, y_pred: np.ndarray, y_train_for_scale: np.ndarray, seasonality: int = 7) -> dict:
    """All metrics at once. `y_train_for_scale` sets the MASE scale: pass only
    observations known by the first forecast date, so the scale does not
    depend on test data.
    """
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": mean_squared_error(y_true, y_pred) ** 0.5,
        "MAPE": mean_absolute_percentage_error(y_true, y_pred) * 100,
        "sMAPE": smape(y_true, y_pred),
        "MASE": mase(y_true, y_pred, y_train_for_scale, seasonality=seasonality),
    }
