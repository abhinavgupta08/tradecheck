"""Unit tests specifically guarding against look-ahead bias."""

from __future__ import annotations

from dataclasses import replace

import pandas as pd

from src.config import load_config
from src.data import SampleData
from src.strategy import evaluate_signal


def test_truncating_future_candles_produces_identical_signal_and_values():
    cfg = load_config()
    full_ds = SampleData().load_dataset("NIFTY", "call_signal", cfg)
    as_of = pd.Timestamp("2026-12-24 09:42", tz="Asia/Kolkata")

    # Truncate strictly to bars that closed by `as_of` (timestamp < as_of)
    trunc_ds = replace(
        full_ds,
        index_candles=full_ds.index_candles.loc[full_ds.index_candles["timestamp"] < as_of].copy(),
        futures_candles=full_ds.futures_candles.loc[full_ds.futures_candles["timestamp"] < as_of].copy(),
        option_chain=full_ds.option_chain.loc[full_ds.option_chain["timestamp"] < as_of].copy(),
        vix_candles=full_ds.vix_candles.loc[full_ds.vix_candles["timestamp"] < as_of].copy(),
    )

    res_full = evaluate_signal(full_ds, as_of, cfg)
    res_trunc = evaluate_signal(trunc_ds, as_of, cfg)

    assert res_full.signal == res_trunc.signal
    assert res_full.snapshot == res_trunc.snapshot
    assert [(c.passed, c.actual) for c in res_full.call_checks] == [
        (c.passed, c.actual) for c in res_trunc.call_checks
    ]
    assert [(c.passed, c.actual) for c in res_full.put_checks] == [
        (c.passed, c.actual) for c in res_trunc.put_checks
    ]


def test_wildly_perturbing_future_candles_never_alters_past_signal():
    cfg = load_config()
    ds = SampleData().load_dataset("NIFTY", "call_signal", cfg)
    as_of = pd.Timestamp("2026-12-24 09:40", tz="Asia/Kolkata")
    base = evaluate_signal(ds, as_of, cfg)

    # Corrupt every candle whose close time > as_of (including the forming 09:40 bar!)
    idx_mod = ds.index_candles.copy()
    fut_mod = ds.futures_candles.copy()
    opt_mod = ds.option_chain.copy()
    vix_mod = ds.vix_candles.copy()

    idx_mod.loc[idx_mod["timestamp"] >= as_of, ["open", "high", "low", "close"]] *= 2.0
    fut_mod.loc[fut_mod["timestamp"] >= as_of, ["open", "high", "low", "close"]] *= 0.5
    fut_mod.loc[fut_mod["timestamp"] >= as_of, "volume"] *= 50.0
    opt_mod.loc[opt_mod["timestamp"] >= as_of, ["open", "high", "low", "close", "oi"]] *= 10.0
    vix_mod.loc[vix_mod["timestamp"] >= as_of, "close"] = 99.0

    perturbed = replace(
        ds,
        index_candles=idx_mod,
        futures_candles=fut_mod,
        option_chain=opt_mod,
        vix_candles=vix_mod,
    )
    after = evaluate_signal(perturbed, as_of, cfg)

    assert after.signal == base.signal
    assert after.snapshot == base.snapshot
    assert after.latest_closed_5m == base.latest_closed_5m
    assert after.latest_closed_1m == base.latest_closed_1m


def test_forming_5m_candle_is_never_used():
    cfg = load_config()
    ds = SampleData().load_dataset("NIFTY", "call_signal", cfg)
    # At 09:38:00, the 09:35-09:39 5m bar is still FORMING; latest complete 5m bar MUST be 09:30!
    res = evaluate_signal(ds, pd.Timestamp("2026-12-24 09:38", tz="Asia/Kolkata"), cfg)
    assert res.latest_closed_5m.strftime("%H:%M") == "09:30"
    # At 09:40:00, the 09:35-09:39 5m bar JUST closed!
    res2 = evaluate_signal(ds, pd.Timestamp("2026-12-24 09:40", tz="Asia/Kolkata"), cfg)
    assert res2.latest_closed_5m.strftime("%H:%M") == "09:35"
