"""
benchmark_lib.py
----------------
Reusable helper module for a deep time series forecasting benchmark: hourly
data loading with an explicit missingness policy, rolling-origin window
construction, a statistical baseline (seasonal naive, robust STL + AR), a
feature-based direct multi-horizon model (quantile gradient boosting), four
PyTorch quantile forecasters (LSTM, TCN, N-BEATS, PatchTST-style
Transformer), a shared training loop, prediction intervals calibrated on
validation data, and evaluation metrics (point + probabilistic).

Conventions used throughout:
  * A forecast *origin* `p` is the integer position of the last observed
    hour. Every model may only use rows `<= p` of the target series; the
    targets are rows `p+1 ... p+horizon`. Calendar covariates (hour, weekday,
    holiday, working day) are *known future* inputs and may be read for the
    target rows as well -- the calendar is known arbitrarily far in advance.
  * Every learned model forecasts the 0.1 / 0.5 / 0.9 quantiles of
    `log1p(count)`. Quantiles commute with monotone transforms, so
    `expm1(quantile)` is exactly the same quantile in count space -- the
    log transform costs nothing for probabilistic forecasts (unlike a mean
    forecast, which would need a retransformation bias correction).
"""

from __future__ import annotations

import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.forecasting.stl import STLForecast
from torch.utils.data import TensorDataset

QUANTILES = (0.1, 0.5, 0.9)
LOOKBACK = 168  # one week of hourly history
HORIZON = 24    # one day ahead


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seed(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Data loading and missingness policy
# ---------------------------------------------------------------------------

def load_bike_sharing_hourly(path: str, long_gap_hours: int = 3) -> pd.DataFrame:
    """Load the UCI bike-sharing hourly dataset onto a complete hourly grid.

    The raw file has no row at all for some hours. Two distinct missingness
    mechanisms are present, and they are handled differently:

    * **Short gaps** (runs shorter than `long_gap_hours`, almost all between
      midnight and 6 am): the smallest recorded count in the file is 1, so an
      absent hour means *no rentals were logged* -- the true value is 0, and
      it is filled with 0 and treated as a genuine observation.
    * **Long gaps** (`>= long_gap_hours`, e.g. 36 h during Hurricane Sandy):
      system outages where true demand is unknown. Model *inputs* are filled
      with the value from the same hour one week earlier (seasonal
      imputation, so a shut-down does not masquerade as a demand collapse),
      flagged in `imputed`, and excluded from every loss and metric via
      `eval_mask`.

    `casual` and `registered` are dropped (they sum exactly to `cnt`, the
    target), and weather columns are dropped too: they are realized, not
    forecast, weather, so using them for future hours would assume a perfect
    weather forecast. Holiday / working-day flags are date-level calendar
    facts and are filled for missing hours from the rest of their date.
    """
    raw = pd.read_csv(path, parse_dates=["dteday"])
    raw["timestamp"] = raw["dteday"] + pd.to_timedelta(raw["hr"], unit="h")
    daily_calendar = raw.groupby("dteday")[["holiday", "workingday"]].first()

    grid = pd.date_range(raw["timestamp"].min(), raw["timestamp"].max(), freq="h", name="timestamp")
    df = raw.set_index("timestamp")[["cnt"]].astype(float).reindex(grid)

    missing = df["cnt"].isna()
    run_id = (missing != missing.shift()).cumsum()
    run_len = missing.groupby(run_id).transform("size")
    df["was_missing"] = missing
    df["long_gap"] = missing & (run_len >= long_gap_hours)

    df.loc[missing & ~df["long_gap"], "cnt"] = 0.0
    week = pd.Timedelta(hours=168)
    for ts in df.index[df["long_gap"]]:  # chronological, so chained gaps resolve correctly
        df.at[ts, "cnt"] = df.at[ts - week, "cnt"] if ts - week >= df.index[0] else 0.0

    df["imputed"] = df["long_gap"].astype(float)
    df["eval_mask"] = (~df["long_gap"]).astype(float)
    calendar = daily_calendar.reindex(df.index.normalize())
    df["holiday"] = calendar["holiday"].to_numpy()
    df["workingday"] = calendar["workingday"].to_numpy()
    df["hour"] = df.index.hour
    df["dayofweek"] = df.index.dayofweek
    return df


def gap_summary(df: pd.DataFrame) -> pd.DataFrame:
    """One row per run of originally-missing hours: start, length, and type."""
    missing = df["was_missing"]
    run_id = (missing != missing.shift()).cumsum()
    runs = df[missing].groupby(run_id[missing]).agg(
        start=("hour", lambda s: s.index[0]), hours=("hour", "size"), long_gap=("long_gap", "first")
    )
    return runs.reset_index(drop=True)


def calendar_covariates(df: pd.DataFrame) -> np.ndarray:
    """Known-future covariates, one row per hour: cyclic hour-of-day and
    day-of-week encodings plus the working-day and holiday flags."""
    hour = df["hour"].to_numpy()
    dow = df["dayofweek"].to_numpy()
    return np.column_stack([
        np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
        np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7),
        df["workingday"].to_numpy(), df["holiday"].to_numpy(),
    ]).astype(np.float32)


# ---------------------------------------------------------------------------
# Rolling origins and window tensors
# ---------------------------------------------------------------------------

def origin_positions(index: pd.DatetimeIndex, first: str, last: str, every_hours: int = 1) -> np.ndarray:
    """Integer positions of forecast origins from `first` to `last`
    (inclusive), one every `every_hours` hours."""
    stamps = pd.date_range(first, last, freq=f"{every_hours}h")
    positions = index.get_indexer(stamps)
    if (positions < 0).any():
        raise ValueError(f"origins outside the data: {first} to {last} (data: {index[0]} to {index[-1]})")
    return positions


def _require_history(origins: np.ndarray, hours: int) -> None:
    """Fail if an origin has fewer than `hours` observed hours up to and
    including itself. Without this check, numpy would read the missing rows
    from the *end* of the series, which is the future."""
    if np.min(origins) + 1 < hours:
        raise ValueError(f"every origin needs {hours} hours of history, but the first has {np.min(origins) + 1}")


def build_window_tensors(
    log_y: np.ndarray, past_cov: np.ndarray, future_cov: np.ndarray, eval_mask: np.ndarray,
    origins: np.ndarray, lookback: int = LOOKBACK, horizon: int = HORIZON,
) -> TensorDataset:
    """Slice every origin's lookback window and target window at once.

    Returns a TensorDataset of `(y_past [N, L], past_cov [N, L, Cp],
    future_cov [N, H, Cf], y_future [N, H], target_mask [N, H])`. The only
    rows read from `log_y` / `past_cov` are `<= origin`; `future_cov` (the
    calendar) is the only thing read for target rows.
    """
    past_idx = origins[:, None] + np.arange(-lookback + 1, 1)
    future_idx = origins[:, None] + np.arange(1, horizon + 1)
    assert past_idx.min() >= 0 and future_idx.max() < len(log_y), "origin too close to series edge"
    return TensorDataset(
        torch.tensor(log_y[past_idx], dtype=torch.float32),
        torch.tensor(past_cov[past_idx], dtype=torch.float32),
        torch.tensor(future_cov[future_idx], dtype=torch.float32),
        torch.tensor(log_y[future_idx], dtype=torch.float32),
        torch.tensor(eval_mask[future_idx], dtype=torch.float32),
    )


def target_matrix(values: np.ndarray, origins: np.ndarray, horizon: int = HORIZON) -> np.ndarray:
    """`values[origin + h]` for h = 1..horizon, as an [N, H] matrix."""
    return values[origins[:, None] + np.arange(1, horizon + 1)]


# ---------------------------------------------------------------------------
# Statistical baselines
# ---------------------------------------------------------------------------

def seasonal_naive_forecast(y: np.ndarray, origins: np.ndarray, horizon: int = HORIZON, season: int = 168) -> np.ndarray:
    """Same hour one season (week) earlier. Valid for horizon <= season,
    since every value it reads is then at or before the origin."""
    assert horizon <= season
    _require_history(origins, season)
    return y[origins[:, None] + np.arange(1, horizon + 1) - season]


def _stl_ar_single(history: np.ndarray, horizon: int, period: int, ar_lags: int, outer_iter: int, robust: bool) -> np.ndarray:
    model = STLForecast(history, AutoReg, model_kwargs=dict(lags=ar_lags, trend="c"), period=period, robust=robust)
    return np.asarray(model.fit(outer_iter=outer_iter if robust else 0).forecast(horizon))


def stl_ar_forecast(
    log_y: np.ndarray, origins: np.ndarray, horizon: int = HORIZON, window: int = 8 * 168,
    period: int = 168, ar_lags: int = 2, outer_iter: int = 2, robust: bool = True, n_jobs: int = 4,
) -> np.ndarray:
    """Robust STL decomposition (weekly period) + AR model on the
    seasonally-adjusted series, refit from scratch at every origin on the
    trailing `window` hours of `log1p(count)`.

    statsmodels' `STLForecast` forecasts the seasonal component by repeating
    its last cycle, and forecasts the trend + remainder with the AR model.
    `robust=True` down-weights outliers (holidays, storms) when estimating
    the seasonal shape, in `outer_iter` rounds. The defaults were compared on
    the validation period (see the notebook). Origins are independent, so
    they are fit in parallel.
    """
    _require_history(origins, window)
    forecasts = Parallel(n_jobs=n_jobs)(
        delayed(_stl_ar_single)(log_y[p - window + 1 : p + 1], horizon, period, ar_lags, outer_iter, robust) for p in origins
    )
    return np.vstack(forecasts)


# ---------------------------------------------------------------------------
# Feature-based direct multi-horizon model (horizon as a feature)
# ---------------------------------------------------------------------------

def build_direct_features(df: pd.DataFrame, log_y: np.ndarray, origins: np.ndarray, horizon: int = HORIZON) -> pd.DataFrame:
    """One row per (origin, horizon) pair, for a single global model that
    takes the horizon `h` as an input feature.

    For target hour `t = p + h` (`1 <= h <= 24`), the lags `t-24`, `t-48`,
    `t-168`, `t-336` are all `<= p`, so they are safe for every horizon.
    Level features (`last_obs`, `mean_24h`, `mean_168h`) are anchored at the
    origin, and calendar features are read at the target hour (known future).
    """
    _require_history(origins, 336)
    n = len(origins)
    h = np.tile(np.arange(1, horizon + 1), n)
    p = np.repeat(origins, horizon)
    t = p + h
    cumsum = np.concatenate([[0.0], np.cumsum(log_y)])
    imputed_cumsum = np.concatenate([[0.0], np.cumsum(df["imputed"].to_numpy())])
    return pd.DataFrame({
        "horizon": h,
        "hour": df["hour"].to_numpy()[t],
        "dayofweek": df["dayofweek"].to_numpy()[t],
        "workingday": df["workingday"].to_numpy()[t],
        "holiday": df["holiday"].to_numpy()[t],
        "lag_24": log_y[t - 24],
        "lag_48": log_y[t - 48],
        "lag_168": log_y[t - 168],
        "lag_336": log_y[t - 336],
        "last_obs": log_y[p],
        "mean_24h": (cumsum[p + 1] - cumsum[p + 1 - 24]) / 24,
        "mean_168h": (cumsum[p + 1] - cumsum[p + 1 - 168]) / 168,
        "imputed_frac_168h": (imputed_cumsum[p + 1] - imputed_cumsum[p + 1 - 168]) / 168,
    })


def fit_quantile_gbm(X: pd.DataFrame, y: np.ndarray, sample_weight: np.ndarray, quantiles=QUANTILES, **gbm_kwargs) -> dict:
    """Fit one `HistGradientBoostingRegressor(loss="quantile")` per quantile.
    Rows whose target falls in a long gap get weight 0 (masked loss)."""
    params = dict(max_iter=300, learning_rate=0.06, max_leaf_nodes=63, min_samples_leaf=40, early_stopping=False, random_state=0)
    params.update(gbm_kwargs)
    models = {}
    for q in quantiles:
        models[q] = HistGradientBoostingRegressor(loss="quantile", quantile=q, **params).fit(X, y, sample_weight=sample_weight)
    return models


def predict_quantile_gbm(models: dict, X: pd.DataFrame, horizon: int = HORIZON) -> np.ndarray:
    """[N, H, Q] log-space quantiles; independently fit quantile models can
    cross, so each row's quantiles are sorted (a standard post-hoc fix)."""
    preds = np.stack([models[q].predict(X) for q in sorted(models)], axis=-1)
    return np.sort(preds, axis=-1).reshape(-1, horizon, len(models))


# ---------------------------------------------------------------------------
# Deep quantile forecasters
# ---------------------------------------------------------------------------

def quantile_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, quantiles=QUANTILES) -> torch.Tensor:
    """Pinball loss averaged over quantiles and *unmasked* target hours.
    pred: [B, H, Q]; target, mask: [B, H]."""
    q = torch.tensor(quantiles, dtype=pred.dtype, device=pred.device)
    diff = target.unsqueeze(-1) - pred
    loss = torch.maximum(q * diff, (q - 1) * diff).mean(-1)
    return (loss * mask).sum() / mask.sum().clamp_min(1.0)


class QuantileHead(nn.Module):
    """MLP mapping a representation to non-crossing 0.1/0.5/0.9 quantiles:
    the median is predicted directly and the outer quantiles as the median
    minus/plus a softplus-positive offset, so q0.1 <= q0.5 <= q0.9 always."""

    def __init__(self, in_dim: int, horizon: int = HORIZON, hidden: int = 256, dropout: float = 0.1):
        super().__init__()
        self.horizon = horizon
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, horizon * 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw = self.net(x).view(-1, self.horizon, 3)
        median = raw[..., 1]
        return torch.stack([median - F.softplus(raw[..., 0]), median, median + F.softplus(raw[..., 2])], dim=-1)


class InstanceNormForecaster(nn.Module):
    """Base class: per-window instance normalization (as in RevIN / PatchTST).

    Each lookback window of `log1p(count)` is standardized by its own mean
    and std before entering the network, and the network's output is
    de-standardized with the same statistics. The network therefore models
    *shape* relative to the recent level, which moves a lot in this series
    (seasons and year-over-year growth).

    Setting `fixed_stats = (mean, std)` on a model replaces the per-window
    statistics with those constants, to test what the normalization is worth.
    """

    fixed_stats: tuple[float, float] | None = None

    def forward(self, y_past, past_cov, future_cov):
        if self.fixed_stats is not None:
            mean, std = (torch.full_like(y_past[:, :1], value) for value in self.fixed_stats)
        else:
            mean = y_past.mean(dim=1, keepdim=True)
            std = y_past.std(dim=1, keepdim=True).clamp_min(1e-3)
        out = self.forward_normalized((y_past - mean) / std, past_cov, future_cov)
        return out * std.unsqueeze(-1) + mean.unsqueeze(-1)

    def forward_normalized(self, z, past_cov, future_cov):
        raise NotImplementedError


class LSTMForecaster(InstanceNormForecaster):
    """Encoder LSTM over the lookback window (target + past covariates); its
    final hidden state is concatenated with the flattened known-future
    calendar and decoded to all 24 horizons at once (direct, not recursive)."""

    def __init__(self, n_past_cov: int, n_future_cov: int, hidden: int = 32, num_layers: int = 1, dropout: float = 0.1, horizon: int = HORIZON):
        super().__init__()
        self.lstm = nn.LSTM(1 + n_past_cov, hidden, num_layers=num_layers, batch_first=True,
                            dropout=dropout if num_layers > 1 else 0.0)  # inter-layer dropout only exists with >1 layer
        self.head = QuantileHead(hidden + horizon * n_future_cov, horizon, dropout=dropout)

    def forward_normalized(self, z, past_cov, future_cov):
        _, (h, _) = self.lstm(torch.cat([z.unsqueeze(-1), past_cov], dim=-1))
        return self.head(torch.cat([h[-1], future_cov.flatten(1)], dim=-1))


class CausalConv1d(nn.Conv1d):
    """1-D convolution padded on the left only, so output step `t` depends
    on inputs `<= t` (causal), with optional dilation."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int = 1):
        super().__init__(in_channels, out_channels, kernel_size, dilation=dilation)
        self.left_pad = (kernel_size - 1) * dilation

    def forward(self, x):
        return super().forward(F.pad(x, (self.left_pad, 0)))


class TemporalBlock(nn.Module):
    """TCN residual block: two dilated causal convolutions + residual path."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            CausalConv1d(in_channels, out_channels, kernel_size, dilation), nn.ReLU(), nn.Dropout(dropout),
            CausalConv1d(out_channels, out_channels, kernel_size, dilation), nn.ReLU(), nn.Dropout(dropout),
        )
        self.residual = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x):
        return F.relu(self.net(x) + self.residual(x))


def tcn_receptive_field(kernel_size: int, n_levels: int) -> int:
    """Receptive field of a stack of TemporalBlocks with dilations
    1, 2, 4, ..., 2**(n_levels-1) and two convolutions per block."""
    return 1 + 2 * (kernel_size - 1) * (2 ** n_levels - 1)


class TCNForecaster(InstanceNormForecaster):
    """Temporal convolutional network: stacked dilated causal residual
    blocks over the lookback window; the representation at the last time
    step (which sees the whole receptive field) feeds the quantile head
    together with the known-future calendar. Unlike the LSTM, every time
    step is computed in parallel."""

    def __init__(self, n_past_cov: int, n_future_cov: int, channels: int = 24, kernel_size: int = 2, n_levels: int = 7, dropout: float = 0.1, horizon: int = HORIZON):
        super().__init__()
        blocks, in_ch = [], 1 + n_past_cov
        for level in range(n_levels):
            blocks.append(TemporalBlock(in_ch, channels, kernel_size, 2 ** level, dropout))
            in_ch = channels
        self.tcn = nn.Sequential(*blocks)
        self.receptive_field = tcn_receptive_field(kernel_size, n_levels)
        self.head = QuantileHead(channels + horizon * n_future_cov, horizon, dropout=dropout)

    def forward_normalized(self, z, past_cov, future_cov):
        x = torch.cat([z.unsqueeze(-1), past_cov], dim=-1).transpose(1, 2)  # [B, C, L]
        rep = self.tcn(x)[:, :, -1]
        return self.head(torch.cat([rep, future_cov.flatten(1)], dim=-1))


class NBeatsBlock(nn.Module):
    def __init__(self, lookback: int, horizon: int, width: int, n_layers: int, n_quantiles: int):
        super().__init__()
        layers, in_dim = [], lookback
        for _ in range(n_layers):
            layers += [nn.Linear(in_dim, width), nn.ReLU()]
            in_dim = width
        self.fc = nn.Sequential(*layers)
        self.backcast = nn.Linear(width, lookback)
        self.forecast = nn.Linear(width, horizon * n_quantiles)

    def forward(self, x):
        h = self.fc(x)
        return self.backcast(h), self.forecast(h)


class NBeatsForecaster(InstanceNormForecaster):
    """Generic N-BEATS (Oreshkin et al., 2020): a stack of fully-connected
    blocks with *doubly residual* connections -- each block explains part of
    the input window (backcast, subtracted from what the next block sees)
    and contributes a partial forecast (summed across blocks).

    Deliberately kept *univariate*, as in the original paper: it sees only
    the target history and ignores every covariate, including holidays.
    """

    def __init__(self, lookback: int = LOOKBACK, horizon: int = HORIZON, n_blocks: int = 4, width: int = 256, n_layers: int = 4):
        super().__init__()
        self.horizon = horizon
        self.blocks = nn.ModuleList(NBeatsBlock(lookback, horizon, width, n_layers, 3) for _ in range(n_blocks))

    def forward_normalized(self, z, past_cov, future_cov):
        residual, forecast = z, 0.0
        for block in self.blocks:
            backcast, block_forecast = block(residual)
            residual = residual - backcast
            forecast = forecast + block_forecast
        raw = forecast.view(-1, self.horizon, 3)
        median = raw[..., 1]
        return torch.stack([median - F.softplus(raw[..., 0]), median, median + F.softplus(raw[..., 2])], dim=-1)


class PatchTSTForecaster(InstanceNormForecaster):
    """PatchTST-style Transformer (Nie et al., 2023): the target history is
    cut into overlapping patches (here 24 h long, stride 12 h -> 13 tokens),
    each patch is linearly embedded as one token, and a Transformer encoder
    attends over patches rather than individual hours. Patching shortens the
    attention sequence ~13x versus per-hour tokens and gives each token local
    semantic content (a day-shaped segment). The flattened encoder output is
    concatenated with the known-future calendar before the quantile head.
    """

    def __init__(self, n_future_cov: int, lookback: int = LOOKBACK, horizon: int = HORIZON, patch_len: int = 24, stride: int = 12,
                 d_model: int = 64, n_heads: int = 4, n_layers: int = 2, dim_feedforward: int = 128, dropout: float = 0.1):
        super().__init__()
        self.patch_len, self.stride = patch_len, stride
        self.n_patches = (lookback - patch_len) // stride + 1
        self.embed = nn.Linear(patch_len, d_model)
        self.pos = nn.Parameter(torch.randn(1, self.n_patches, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.head = QuantileHead(self.n_patches * d_model + horizon * n_future_cov, horizon, dropout=dropout)

    def forward_normalized(self, z, past_cov, future_cov):
        patches = z.unfold(1, self.patch_len, self.stride)  # [B, n_patches, patch_len]
        tokens = self.encoder(self.embed(patches) + self.pos)
        return self.head(torch.cat([tokens.flatten(1), future_cov.flatten(1)], dim=-1))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Training / inference
# ---------------------------------------------------------------------------

def _run_epoch(model, loader, device, optimizer=None) -> float:
    model.train(optimizer is not None)
    total, weight = 0.0, 0.0
    with torch.set_grad_enabled(optimizer is not None):
        for y_past, past_cov, future_cov, y_future, mask in loader:
            y_past, past_cov, future_cov = y_past.to(device), past_cov.to(device), future_cov.to(device)
            y_future, mask = y_future.to(device), mask.to(device)
            loss = quantile_loss(model(y_past, past_cov, future_cov), y_future, mask)
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            n = mask.sum().item()
            total += loss.item() * n
            weight += n
    return total / max(weight, 1.0)


def train_forecaster(model, train_loader, val_loader, device, max_epochs: int = 40, lr: float = 1e-3,
                     weight_decay: float = 1e-4, patience: int = 6, verbose: bool = True) -> dict:
    """AdamW + masked pinball loss, early stopping on validation loss; the
    best-validation weights are restored before returning."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    history = {"train_loss": [], "val_loss": []}
    best_loss, best_state, best_epoch, bad_epochs = float("inf"), None, 0, 0
    start = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        history["train_loss"].append(_run_epoch(model, train_loader, device, optimizer))
        history["val_loss"].append(_run_epoch(model, val_loader, device))
        if history["val_loss"][-1] < best_loss - 1e-5:
            best_loss, best_epoch, bad_epochs = history["val_loss"][-1], epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
        if verbose and (epoch == 1 or epoch % 5 == 0):
            print(f"  epoch {epoch:3d}  train {history['train_loss'][-1]:.4f}  val {history['val_loss'][-1]:.4f}")
        if bad_epochs >= patience:
            break
    if best_state is None:
        raise RuntimeError("training failed: the validation loss was never a finite number")
    model.load_state_dict(best_state)
    history["best_epoch"] = best_epoch  # the epoch whose weights were restored
    history["epochs_run"] = len(history["val_loss"])
    history["train_seconds"] = time.perf_counter() - start
    return history


@torch.no_grad()
def predict_quantiles(model, dataset: TensorDataset, device, batch_size: int = 1024) -> np.ndarray:
    """[N, H, Q] log-space quantile forecasts for every window in `dataset`."""
    model.eval()
    y_past, past_cov, future_cov = dataset.tensors[:3]
    out = []
    for i in range(0, len(y_past), batch_size):
        sl = slice(i, i + batch_size)
        out.append(model(y_past[sl].to(device), past_cov[sl].to(device), future_cov[sl].to(device)).cpu())
    return torch.cat(out).numpy()


# ---------------------------------------------------------------------------
# Prediction intervals calibrated on validation data
# ---------------------------------------------------------------------------

def fit_residual_quantiles(log_true: np.ndarray, log_pred: np.ndarray, mask: np.ndarray, quantiles=QUANTILES) -> np.ndarray:
    """Per-horizon empirical quantiles of calibration-set residuals
    `log1p(y) - log1p(y_hat)` -> an [H, Q] offset table (split-conformal-
    style, but asymmetric). Residuals are taken in log space, so the
    resulting intervals are multiplicative: wide at the evening peak, narrow
    at 4 am. The 0.5 offset is fixed at 0 so the point forecast itself is
    left exactly as the model produced it -- only the band is added."""
    resid = np.where(mask > 0, log_true - log_pred, np.nan)
    offsets = np.stack([np.nanquantile(resid, q, axis=0) for q in quantiles], axis=-1)
    offsets[:, list(quantiles).index(0.5)] = 0.0
    return offsets


def apply_residual_quantiles(log_pred: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    return log_pred[..., None] + offsets[None, :, :]


def recalibrate_quantiles(
    log_q: np.ndarray, cal_log_q: np.ndarray, cal_log_true: np.ndarray, cal_mask: np.ndarray, quantiles=QUANTILES,
) -> np.ndarray:
    """Correct a quantile model whose outer quantiles are too narrow or too
    wide, using data it was not trained on (as in conformalized quantile
    regression). Each outer quantile is shifted by one constant, chosen so
    that on the calibration set the right share of outcomes falls below it.
    The median is left alone, so point accuracy does not change.
    log_q: [N, H, Q] to correct; cal_*: the same model on the calibration set."""
    keep = cal_mask > 0
    shifted = log_q.copy()
    for j, q in enumerate(quantiles):
        if q != 0.5:
            shifted[..., j] += np.quantile((cal_log_true - cal_log_q[..., j])[keep], q)
    return np.sort(shifted, axis=-1)


# ---------------------------------------------------------------------------
# Metrics (point metrics via sklearn.metrics; WAPE, MASE, pinball and
# interval metrics hand-written)
# ---------------------------------------------------------------------------

def mase_scale(y_train: np.ndarray, mask: np.ndarray, season: int = 168) -> float:
    """In-sample MAE of the weekly seasonal-naive forecast on the training
    period: the denominator of MASE. Pairs that involve a filled-in outage
    hour (`mask` 0) are left out, as in every other metric."""
    keep = (mask[season:] > 0) & (mask[:-season] > 0)
    return float(np.mean(np.abs(y_train[season:] - y_train[:-season])[keep]))


def to_counts(log_quantiles: np.ndarray) -> np.ndarray:
    return np.clip(np.expm1(log_quantiles), 0.0, None)


def evaluate_forecast(y_true: np.ndarray, q_pred: np.ndarray, mask: np.ndarray, scale: float, quantiles=QUANTILES) -> dict:
    """Point metrics on the median plus interval / probabilistic metrics.
    y_true, mask: [N, H] counts; q_pred: [N, H, Q] counts."""
    keep = mask > 0
    yt = y_true[keep]
    qp = q_pred[keep]
    median = qp[:, list(quantiles).index(0.5)]
    lo, hi = qp[:, 0], qp[:, -1]
    diff = yt[:, None] - qp
    q = np.asarray(quantiles)
    pinball = np.maximum(q * diff, (q - 1) * diff).mean()
    return {
        "MAE": mean_absolute_error(yt, median),
        "RMSE": mean_squared_error(yt, median) ** 0.5,
        "WAPE_%": 100 * np.abs(yt - median).sum() / yt.sum(),
        "MASE": mean_absolute_error(yt, median) / scale,
        "pinball": pinball,
        f"coverage_{int(round(100 * (quantiles[-1] - quantiles[0])))}%": 100 * np.mean((yt >= lo) & (yt <= hi)),
        "mean_width": np.mean(hi - lo),
    }


def metrics_by_horizon(y_true: np.ndarray, q_pred: np.ndarray, mask: np.ndarray, quantiles=QUANTILES) -> pd.DataFrame:
    """MAE (of the median) and interval coverage for each horizon step."""
    med = q_pred[..., list(quantiles).index(0.5)]
    m = mask > 0
    rows = []
    for h in range(y_true.shape[1]):
        k = m[:, h]
        yt = y_true[k, h]
        rows.append({
            "horizon": h + 1,
            "MAE": np.mean(np.abs(yt - med[k, h])),
            "coverage": 100 * np.mean((yt >= q_pred[k, h, 0]) & (yt <= q_pred[k, h, -1])),
        })
    return pd.DataFrame(rows).set_index("horizon")
