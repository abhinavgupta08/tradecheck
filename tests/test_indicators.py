"""Unit tests for technical indicators and resampling completeness."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.indicators import (
    compute_ema,
    compute_opening_range,
    compute_rsi,
    compute_session_vwap,
    compute_volume_ratio,
    filter_closed_candles,
    resample_complete_bars,
)


def _make_1m_df(timestamps: pd.DatetimeIndex, closes: np.ndarray, volumes: np.ndarray | None = None) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": closes,
            "high": closes + 1.0,
            "low": closes - 1.0,
            "close": closes,
        }
    )
    if volumes is not None:
        df["volume"] = volumes
    return df


def test_filter_closed_candles_excludes_forming_bar():
    ts = pd.date_range("2026-12-24 09:15", periods=5, freq="1min", tz="Asia/Kolkata")
    df = _make_1m_df(ts, np.arange(100.0, 105.0))
    # At 09:18:00, candles 09:15, 09:16, 09:17 are closed (close at 09:16, 09:17, 09:18).
    # Candle 09:18 closes at 09:19:00 so it must NOT be included!
    closed = filter_closed_candles(df, pd.Timestamp("2026-12-24 09:18", tz="Asia/Kolkata"), 1)
    assert len(closed) == 3
    assert list(closed["timestamp"].dt.strftime("%H:%M")) == ["09:15", "09:16", "09:17"]


def test_ema_requires_min_periods():
    s = pd.Series([10.0, 11.0, 12.0, 13.0, 14.0])
    ema = compute_ema(s, period=4)
    assert ema.iloc[:3].isna().all()
    assert pd.notna(ema.iloc[3])
    assert ema.iloc[4] > ema.iloc[3]


def test_rsi_bounds_and_flat_series():
    up = pd.Series(np.arange(100.0, 130.0))
    dn = pd.Series(np.arange(130.0, 100.0, -1.0))
    flat = pd.Series(np.full(25, 100.0))

    assert compute_rsi(up, 14).iloc[-1] == pytest.approx(100.0)
    assert compute_rsi(dn, 14).iloc[-1] == pytest.approx(0.0)
    assert compute_rsi(flat, 14).iloc[-1] == pytest.approx(50.0)
    assert compute_rsi(up, 14).iloc[:13].isna().all()


def test_vwap_resets_each_trading_day():
    ts1 = pd.date_range("2026-12-23 09:15", periods=5, freq="1min", tz="Asia/Kolkata")
    ts2 = pd.date_range("2026-12-24 09:15", periods=5, freq="1min", tz="Asia/Kolkata")
    ts = ts1.append(ts2)
    closes = np.concatenate([np.full(5, 100.0), np.full(5, 200.0)])
    vols = np.full(10, 1000.0)
    df = _make_1m_df(ts, closes, vols)
    vwap = compute_session_vwap(df)
    # Day 1 typical price == 100, Day 2 resets cleanly to 200!
    assert vwap.iloc[4] == pytest.approx(100.0)
    assert vwap.iloc[5] == pytest.approx(200.0)
    assert vwap.iloc[9] == pytest.approx(200.0)


def test_resample_complete_bars_drops_incomplete_and_gap_bars():
    ts = pd.date_range("2026-12-24 09:15", periods=13, freq="1min", tz="Asia/Kolkata")
    # Drop 09:22 so the 09:20-09:24 bucket has only 4 bars
    ts = ts.delete(7)
    df = _make_1m_df(ts, np.arange(100.0, 100.0 + len(ts)), np.full(len(ts), 500.0))
    bars_5m = resample_complete_bars(
        df,
        timeframe_minutes=5,
        has_volume=True,
        market_open="09:15",
        as_of=pd.Timestamp("2026-12-24 09:28", tz="Asia/Kolkata"),
    )
    # Only 09:15 bucket is complete (5 bars). 09:20 is missing 09:22; 09:25 is still forming (3 bars).
    assert len(bars_5m) == 1
    assert bars_5m.iloc[0]["timestamp"].strftime("%H:%M") == "09:15"
    assert bars_5m.iloc[0]["volume"] == pytest.approx(2500.0)


def test_volume_ratio_excludes_current_bar_by_default():
    ts = pd.date_range("2026-12-24 09:15", periods=21, freq="1min", tz="Asia/Kolkata")
    vols = np.array([100.0] * 20 + [200.0])
    df = _make_1m_df(ts, np.full(21, 100.0), vols)
    avg, ratio = compute_volume_ratio(df, period=20, exclude_current=True)
    assert avg.iloc[19:].iloc[0] is np.nan or pd.isna(avg.iloc[19])
    assert avg.iloc[20] == pytest.approx(100.0)
    assert ratio.iloc[20] == pytest.approx(2.0)


def test_opening_range_complete_and_incomplete():
    ts = pd.date_range("2026-12-24 09:15", periods=15, freq="1min", tz="Asia/Kolkata")
    closes = np.linspace(24500.0, 24520.0, 15)
    df = _make_1m_df(ts, closes)
    orh, orl, complete, count = compute_opening_range(df, ts[0].date(), "09:15", "09:30")
    assert complete is True
    assert count == 15
    assert orh == pytest.approx(24521.0)
    assert orl == pytest.approx(24499.0)

    orh2, orl2, complete2, count2 = compute_opening_range(df.iloc[:-2], ts[0].date(), "09:15", "09:30")
    assert complete2 is False
    assert count2 == 13
    assert orh2 is not None and orl2 is not None
