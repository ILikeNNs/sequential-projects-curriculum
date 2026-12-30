"""
ts_diagnostics.py
------------------
Reusable helper module for a classical statistical time series forecasting
project: data loading, stationarity/autocorrelation diagnostics, a
walk-forward backtesting wrapper, and evaluation metrics.

Wherever a reliable off-the-shelf implementation exists in numpy / pandas /
scipy / scikit-learn / statsmodels, this module calls into that
implementation directly rather than re-deriving it -- the functions here are
thin, leakage-safe glue around those library primitives, not reimplementations
of them.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
from sklearn.model_selection import TimeSeriesSplit
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.stattools import durbin_watson
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.stattools import adfuller, kpss


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_airline_passengers(path: str) -> pd.Series:
    """Load the classic monthly international airline passengers dataset.

    Parameters
    ----------
    path : str
        Path to the CSV file with columns ``Month`` (``YYYY-MM``) and
        ``Passengers`` (monthly totals, in thousands).

    Returns
    -------
    pd.Series
        Series of monthly passenger totals, indexed by a monthly
        ``PeriodIndex``-derived ``DatetimeIndex`` with explicit month-start
        frequency, sorted chronologically.
    """
    df = pd.read_csv(path)
    df["Month"] = pd.to_datetime(df["Month"], format="%Y-%m")
    df = df.sort_values("Month")
    series = df.set_index("Month")["Passengers"].astype(float)
    series = series.asfreq("MS")
    series.name = "passengers"
    return series


# ---------------------------------------------------------------------------
# Stationarity diagnostics (off-the-shelf: statsmodels + scipy)
# ---------------------------------------------------------------------------

def stationarity_report(series: pd.Series) -> pd.DataFrame:
    """Run the two standard stationarity hypothesis tests and summarize them.

    - **ADF** (Augmented Dickey-Fuller, ``statsmodels.tsa.stattools.adfuller``):
      null hypothesis is that the series has a unit root (is *non-stationary*).
      A small p-value rejects the null, i.e. supports stationarity.
    - **KPSS** (``statsmodels.tsa.stattools.kpss``): null hypothesis is that
      the series *is* stationary. A small p-value rejects the null, i.e.
      supports non-stationarity.

    Running both is standard practice because they test opposite null
    hypotheses, so they can disagree in informative ways. If neither null is
    rejected, the data are not informative enough to decide. If both are
    rejected, the series fits neither description well (e.g. because of a
    structural break).

    The KPSS p-value comes from a lookup table covering only 0.01 to 0.10, so
    a value at either end is a bound, not an exact number; ``p_value_note``
    says so when that happens.

    Returns
    -------
    pd.DataFrame
        One row per test with statistic, p-value, a note when the p-value is
        only a bound, and a plain-language verdict.
    """
    adf_stat, adf_p, *_ = adfuller(series.dropna(), autolag="AIC")
    with warnings.catch_warnings():
        # raised when the p-value is outside the lookup table; reported in p_value_note
        warnings.simplefilter("ignore", InterpolationWarning)
        kpss_stat, kpss_p, *_ = kpss(series.dropna(), regression="c", nlags="auto")
    kpss_note = "or less" if kpss_p <= 0.01 else "or more" if kpss_p >= 0.10 else ""

    return pd.DataFrame(
        [
            {
                "test": "ADF (H0: unit root / non-stationary)",
                "statistic": adf_stat,
                "p_value": adf_p,
                "p_value_note": "",
                "verdict": "stationary" if adf_p < 0.05 else "non-stationary",
            },
            {
                "test": "KPSS (H0: stationary)",
                "statistic": kpss_stat,
                "p_value": kpss_p,
                "p_value_note": kpss_note,
                "verdict": "stationary" if kpss_p >= 0.05 else "non-stationary",
            },
        ]
    )


def boxcox_transform(series: pd.Series) -> tuple[pd.Series, float]:
    """Apply a Box-Cox variance-stabilizing transform (``scipy.stats.boxcox``).

    Returns the transformed series and the fitted lambda parameter (lambda=0
    corresponds to a plain log transform).
    """
    values, lmbda = scipy_stats.boxcox(series.values)
    return pd.Series(values, index=series.index, name=f"{series.name}_boxcox"), lmbda


# ---------------------------------------------------------------------------
# Residual diagnostics (off-the-shelf: statsmodels)
# ---------------------------------------------------------------------------

def residual_diagnostics(residuals: np.ndarray, lags: int = 20, n_arma_params: int = 0) -> dict:
    """Summarize residual autocorrelation diagnostics for a fitted model.

    - **Ljung-Box test** (``statsmodels.stats.diagnostic.acorr_ljungbox``):
      tests whether a batch of autocorrelations is jointly significantly
      different from zero. Null hypothesis: residuals are white noise (no
      leftover autocorrelation). A well-specified model
      should *fail to reject* this null, i.e. have a large p-value.
      For ARIMA-type models pass ``n_arma_params`` (p + q + P + Q): fitting
      those terms already removes some autocorrelation, and without the
      correction the test is too lenient.
    - **Durbin-Watson statistic** (``statsmodels.stats.stattools.durbin_watson``):
      close to 2.0 indicates no first-order autocorrelation in the
      residuals; notably below 2 indicates positive autocorrelation
      (a sign the model is under-fitting temporal structure).
    """
    residuals = np.asarray(residuals)
    residuals = residuals[~np.isnan(residuals)]
    ljung_box = acorr_ljungbox(residuals, lags=[lags], model_df=n_arma_params).iloc[0]
    lb_stat, lb_p = ljung_box["lb_stat"], ljung_box["lb_pvalue"]
    dw = durbin_watson(residuals)
    return {
        "ljung_box_stat": float(lb_stat),
        "ljung_box_p": float(lb_p),
        "ljung_box_verdict": "white noise (good)" if lb_p >= 0.05 else "residual autocorrelation remains",
        "durbin_watson": float(dw),
    }


# ---------------------------------------------------------------------------
# Walk-forward backtesting (off-the-shelf split generator: sklearn TimeSeriesSplit)
# ---------------------------------------------------------------------------

def backtest_forecaster(series: pd.Series, fit_predict_fn, n_splits: int, test_size: int) -> pd.DataFrame:
    """Walk-forward backtest of a statistical forecaster using
    ``sklearn.model_selection.TimeSeriesSplit`` to generate expanding-window,
    chronologically ordered train/test folds (test folds never precede their
    training data, and folds never overlap).

    Parameters
    ----------
    series : pd.Series
        Full time series (chronologically ordered).
    fit_predict_fn : callable
        ``fit_predict_fn(train_series, horizon) -> np.ndarray`` of length
        ``horizon``; fits a model on ``train_series`` only and returns its
        out-of-sample forecast for the next ``horizon`` steps.
    n_splits : int
        Number of walk-forward folds requested from ``TimeSeriesSplit``.
    test_size : int
        Number of forecast steps per fold.

    Returns
    -------
    pd.DataFrame
        One row per (fold, step-ahead) with true value, forecast, and the
        1-indexed step-ahead horizon within that fold.
    """
    splitter = TimeSeriesSplit(n_splits=n_splits, test_size=test_size)
    rows = []
    for fold_id, (train_idx, test_idx) in enumerate(splitter.split(series)):
        train_series = series.iloc[train_idx]
        y_true = series.iloc[test_idx]
        y_pred = np.asarray(fit_predict_fn(train_series, len(test_idx)))
        if y_pred.shape != (len(test_idx),):
            raise ValueError(f"expected {len(test_idx)} forecasts in fold {fold_id}, got shape {y_pred.shape}")
        for step, (ts, true_val, pred_val) in enumerate(zip(y_true.index, y_true.values, y_pred), start=1):
            rows.append(
                {
                    "fold": fold_id,
                    "step_ahead": step,
                    "date": ts,
                    "y_true": true_val,
                    "y_pred": pred_val,
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Metrics (off-the-shelf where available: sklearn.metrics; hand-written only
# for MASE and sMAPE, which sklearn does not provide)
# ---------------------------------------------------------------------------

def smape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    numerator = np.abs(y_true - y_pred)
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2 + eps
    return float(np.mean(numerator / denominator) * 100)


def mase(y_true: np.ndarray, y_pred: np.ndarray, y_train: np.ndarray, seasonality: int = 1) -> float:
    """Mean Absolute Scaled Error, scaled by the in-sample seasonal-naive MAE."""
    y_true, y_pred, y_train = np.asarray(y_true), np.asarray(y_pred), np.asarray(y_train)
    naive_errors = np.abs(y_train[seasonality:] - y_train[:-seasonality])
    scale = np.mean(naive_errors)
    if scale == 0:
        scale = 1e-8
    return float(mean_absolute_error(y_true, y_pred) / scale)


def evaluate_backtest(backtest_df: pd.DataFrame, y_train_for_scale: np.ndarray, seasonality: int = 12) -> dict:
    """Aggregate metrics over an entire backtest result table (all folds/steps pooled).

    ``y_train_for_scale`` sets the MASE scale. Pass only observations from
    before the first test fold, so the scale does not depend on test data.
    """
    y_true = backtest_df["y_true"].values
    y_pred = backtest_df["y_pred"].values
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": mean_squared_error(y_true, y_pred) ** 0.5,
        "MAPE": mean_absolute_percentage_error(y_true, y_pred) * 100,
        "sMAPE": smape(y_true, y_pred),
        "MASE": mase(y_true, y_pred, y_train_for_scale, seasonality=seasonality),
    }
