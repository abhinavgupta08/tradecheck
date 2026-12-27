"""Pure technical indicator helpers operating strictly on closed candles.

Timestamp convention:
    Every candle `timestamp` is its START time (IST).
    A candle of length `tf` minutes stamped at `ts` closes at `ts + tf minutes`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def filter_closed_candles(
    df: pd.DataFrame,
    as_of: pd.Timestamp,
    timeframe_minutes: int = 1,
) -> pd.DataFrame:
    """Return only candles strictly closed at or before `as_of`."""
    if df.empty:
        return df.copy()
    close_times = df["timestamp"] + pd.Timedelta(minutes=timeframe_minutes)
    return df.loc[close_times <= as_of].sort_values("timestamp").reset_index(drop=True)


def compute_ema(series: pd.Series, period: int) -> pd.Series:
    """Exponential Moving Average returning NaN until `period` values exist."""
    if series.empty:
        return series.astype(float)
    return series.astype(float).ewm(span=period, adjust=False, min_periods=period).mean()


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's RSI(period) returning NaN until `period + 1` closes exist."""
    if series.empty:
        return series.astype(float)

    values = series.astype(float)
    delta = values.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()

    rsi = pd.Series(np.nan, index=series.index, dtype=float)
    valid = avg_gain.notna() & avg_loss.notna()
    zero_both = valid & (avg_gain == 0.0) & (avg_loss == 0.0)
    zero_loss = valid & (avg_loss == 0.0) & (avg_gain > 0.0)
    zero_gain = valid & (avg_gain == 0.0) & (avg_loss > 0.0)
    normal = valid & (avg_gain > 0.0) & (avg_loss > 0.0)

    rsi.loc[zero_both] = 50.0
    rsi.loc[zero_loss] = 100.0
    rsi.loc[zero_gain] = 0.0
    rs = avg_gain.loc[normal] / avg_loss.loc[normal]
    rsi.loc[normal] = 100.0 - (100.0 / (1.0 + rs))
    return rsi


def compute_session_vwap(df: pd.DataFrame, volume_col: str = "volume") -> pd.Series:
    """Compute cumulative intraday VWAP resetting at each calendar date.

    Uses typical price (high + low + close) / 3 weighted by `volume_col`.
    Returns NaN when inputs are missing or cumulative volume is zero.
    """
    if df.empty:
        return pd.Series(dtype=float)

    tp = (df["high"].astype(float) + df["low"].astype(float) + df["close"].astype(float)) / 3.0
    vol = df[volume_col].astype(float)
    dates = df["timestamp"].dt.date

    pv = tp * vol
    # Track nulls so a NaN bar invalidates only that bar cleanly
    cum_pv = pv.groupby(dates).cumsum()
    cum_vol = vol.groupby(dates).cumsum()

    vwap = pd.Series(np.nan, index=df.index, dtype=float)
    valid = cum_vol.notna() & (cum_vol > 0) & cum_pv.notna()
    vwap.loc[valid] = cum_pv.loc[valid] / cum_vol.loc[valid]
    return vwap


def resample_complete_bars(
    df_1m: pd.DataFrame,
    timeframe_minutes: int = 5,
    has_volume: bool = True,
    market_open: str = "09:15",
    as_of: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Aggregate closed 1m candles into strictly COMPLETE higher-timeframe bars.

    A 5m bar is kept ONLY if:
      1. All 5 constituent 1m candles are present (no missing bars / gaps).
      2. Its close time (`bucket_start + timeframe_minutes`) <= `as_of` (when provided).
    """
    cols = ["timestamp", "open", "high", "low", "close"] + (["volume"] if has_volume else [])
    if df_1m.empty:
        return pd.DataFrame(columns=cols)

    work = df_1m.copy()
    if as_of is not None:
        work = filter_closed_candles(work, as_of, timeframe_minutes=1)
    if work.empty:
        return pd.DataFrame(columns=cols)

    # Align buckets cleanly to market_open (e.g. 09:15, 09:20, 09:25...)
    work = work.drop_duplicates(subset=["timestamp"]).sort_values("timestamp")
    freq = f"{timeframe_minutes}min"
    indexed = work.set_index("timestamp")

    agg_map: dict[str, str | tuple[str, str]] = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "_count": ("close", "size"),
    }
    if has_volume:
        agg_map["volume"] = "sum"

    # Compute resampled frame explicitly (Timedelta offset requires HH:MM:SS format)
    hh, mm = [int(p) for p in market_open.split(":")[:2]]
    offset_td = pd.Timedelta(hours=hh, minutes=mm)
    resampler = indexed.resample(freq, origin="start_day", offset=offset_td, closed="left", label="left")
    out = pd.DataFrame(
        {
            "open": resampler["open"].first(),
            "high": resampler["high"].max(),
            "low": resampler["low"].min(),
            "close": resampler["close"].last(),
            "bar_count": resampler["close"].size(),
        }
    )
    if has_volume:
        out["volume"] = resampler["volume"].sum(min_count=timeframe_minutes)

    out = out.reset_index()
    # Keep only complete bars with non-null OHLC (and non-null volume if required)
    keep = out["bar_count"] == timeframe_minutes
    keep &= out[["open", "high", "low", "close"]].notna().all(axis=1)
    if has_volume:
        keep &= out["volume"].notna()
    if as_of is not None:
        keep &= (out["timestamp"] + pd.Timedelta(minutes=timeframe_minutes)) <= as_of

    out = out.loc[keep].drop(columns=["bar_count"]).sort_values("timestamp").reset_index(drop=True)
    return out


def compute_volume_ratio(
    futures_1m: pd.DataFrame,
    period: int = 20,
    exclude_current: bool = True,
) -> tuple[pd.Series, pd.Series]:
    """Compute rolling futures volume average and current-to-average ratio.

    When `exclude_current=True`, compares the current closed bar's volume against
    the average of the PRIOR `period` closed bars (so spikes do not dilute themselves).
    """
    if futures_1m.empty:
        empty = pd.Series(dtype=float)
        return empty, empty

    vol = futures_1m["volume"].astype(float)
    base = vol.shift(1) if exclude_current else vol
    avg_vol = base.rolling(window=period, min_periods=period).mean()

    ratio = pd.Series(np.nan, index=futures_1m.index, dtype=float)
    valid = avg_vol.notna() & (avg_vol > 0) & vol.notna()
    ratio.loc[valid] = vol.loc[valid] / avg_vol.loc[valid]
    return avg_vol, ratio


def compute_opening_range(
    df_1m: pd.DataFrame,
    trading_date: object,
    or_start: str = "09:15",
    or_end: str = "09:30",
) -> tuple[float | None, float | None, bool, int]:
    """Compute opening range high/low for `trading_date` using [or_start, or_end).

    Returns (orh, orl, is_complete, bar_count).
    """
    if df_1m.empty:
        return None, None, False, 0

    t_start = pd.Timestamp(or_start).time()
    t_end = pd.Timestamp(or_end).time()
    expected_bars = int(
        (pd.Timestamp(f"2000-01-01 {or_end}") - pd.Timestamp(f"2000-01-01 {or_start}")).total_seconds() // 60
    )

    same_day = df_1m["timestamp"].dt.date == trading_date
    times = df_1m["timestamp"].dt.time
    or_df = df_1m.loc[same_day & (times >= t_start) & (times < t_end)].drop_duplicates(subset=["timestamp"])

    bar_count = len(or_df)
    if bar_count == 0 or or_df[["high", "low"]].isna().any().any():
        return None, None, False, bar_count

    orh = float(or_df["high"].max())
    orl = float(or_df["low"].min())
    is_complete = bar_count >= expected_bars
    return orh, orl, is_complete, bar_count


def enrich_1m_and_5m_indicators(
    index_1m_closed: pd.DataFrame,
    futures_1m_closed: pd.DataFrame,
    cfg: dict,
    as_of: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build enriched 1m and 5m frames with VWAP, EMA9, EMA21, RSI(14), and volume ratio.

    IMPORTANT: All calculations use strictly closed candles up to `as_of`.
    VWAP always comes from futures volume (index has no volume).
    """
    ind_cfg = cfg["indicators"]
    market_open = cfg["session"]["market_open"]
    tf_min = int(ind_cfg["direction_timeframe_minutes"])
    ema_fast = int(ind_cfg["ema_fast"])
    ema_slow = int(ind_cfg["ema_slow"])
    rsi_period = int(ind_cfg["rsi_period"])
    vol_period = int(ind_cfg["volume_sma_period"])
    vol_excl = bool(ind_cfg.get("volume_sma_exclude_current", True))

    fut_1m = futures_1m_closed.copy()
    if as_of is not None:
        fut_1m = filter_closed_candles(fut_1m, as_of, timeframe_minutes=1)
    if not fut_1m.empty:
        fut_1m["vwap"] = compute_session_vwap(fut_1m, volume_col="volume")
        fut_1m["ema_fast"] = compute_ema(fut_1m["close"], ema_fast)
        fut_1m["ema_slow"] = compute_ema(fut_1m["close"], ema_slow)
        avg_v, ratio_v = compute_volume_ratio(fut_1m, period=vol_period, exclude_current=vol_excl)
        fut_1m["vol_avg"] = avg_v
        fut_1m["vol_ratio"] = ratio_v

    fut_5m = resample_complete_bars(
        fut_1m,
        timeframe_minutes=tf_min,
        has_volume=True,
        market_open=market_open,
        as_of=as_of,
    )
    if not fut_5m.empty:
        fut_5m["ema_fast"] = compute_ema(fut_5m["close"], ema_fast)
        fut_5m["ema_slow"] = compute_ema(fut_5m["close"], ema_slow)
        fut_5m["rsi"] = compute_rsi(fut_5m["close"], rsi_period)
        # Attach exact cumulative 1m futures VWAP as of each closed 5m bar's close time
        if not fut_1m.empty:
            vwap_lookup = fut_1m[["timestamp", "vwap"]].copy()
            vwap_lookup["bar_close"] = vwap_lookup["timestamp"] + pd.Timedelta(minutes=1)
            fut_5m["bar_close"] = fut_5m["timestamp"] + pd.Timedelta(minutes=tf_min)
            fut_5m = fut_5m.merge(
                vwap_lookup[["bar_close", "vwap"]],
                on="bar_close",
                how="left",
            ).drop(columns=["bar_close"])
        else:
            fut_5m["vwap"] = np.nan

    return fut_1m, fut_5m
