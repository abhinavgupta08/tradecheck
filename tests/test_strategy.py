"""Unit tests for all 9 CALL/PUT strategy conditions, missing/stale data, and expiry."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.data import SampleData
from src.strategy import (
    SignalTracker,
    evaluate_signal,
    evaluate_signal_expiry,
    pick_default_expiry,
    select_strikes,
)


def _find_signal_time(dataset, cfg, target_signal: str, strike_mode: str = "ATM") -> pd.Timestamp | None:
    trading_date = dataset.index_candles["timestamp"].max().date()
    ts_list = sorted(
        dataset.index_candles.loc[
            (dataset.index_candles["timestamp"].dt.date == trading_date)
            & (dataset.index_candles["timestamp"].dt.time >= pd.Timestamp("09:30").time())
            & (dataset.index_candles["timestamp"].dt.time <= pd.Timestamp("10:30").time()),
            "timestamp",
        ].unique()
    )
    for ts in ts_list:
        as_of = pd.Timestamp(ts) + pd.Timedelta(minutes=1)
        res = evaluate_signal(dataset, as_of, cfg, strike_mode=strike_mode)
        if res.signal == target_signal:
            return as_of
    return None


@pytest.mark.parametrize("symbol", ["NIFTY", "SENSEX"])
def test_call_scenario_produces_call_signal(symbol):
    cfg = load_config()
    ds = SampleData().load_dataset(symbol, "call_signal", cfg)
    hit = _find_signal_time(ds, cfg, "CALL")
    assert hit is not None, f"Expected a CALL signal in {symbol} call_signal scenario"
    res = evaluate_signal(ds, hit, cfg)
    assert res.signal == "CALL"
    assert all(ch.passed for ch in res.call_checks)
    assert res.trade_plan is not None
    assert res.trade_plan.risk_breakdown.total_max_loss_inr <= cfg["risk"]["max_loss_per_trade_inr"]
    assert res.trade_plan.entry_low < res.trade_plan.signal_option_close < res.trade_plan.entry_high


@pytest.mark.parametrize("symbol", ["NIFTY", "SENSEX"])
def test_put_scenario_produces_put_signal(symbol):
    cfg = load_config()
    ds = SampleData().load_dataset(symbol, "put_signal", cfg)
    hit = _find_signal_time(ds, cfg, "PUT")
    assert hit is not None, f"Expected a PUT signal in {symbol} put_signal scenario"
    res = evaluate_signal(ds, hit, cfg)
    assert res.signal == "PUT"
    assert all(ch.passed for ch in res.put_checks)
    assert res.trade_plan is not None
    assert res.trade_plan.option_type == "PE"


def test_sideways_scenario_no_trade():
    cfg = load_config()
    ds = SampleData().load_dataset("NIFTY", "sideways", cfg)
    assert _find_signal_time(ds, cfg, "CALL") is None
    assert _find_signal_time(ds, cfg, "PUT") is None


def test_missing_data_scenario_forces_no_trade_with_reasons():
    cfg = load_config()
    ds = SampleData().load_dataset("NIFTY", "missing_data", cfg)
    as_of = pd.Timestamp("2026-12-24 09:40", tz="Asia/Kolkata")
    res = evaluate_signal(ds, as_of, cfg)
    assert res.signal == "NO TRADE"
    assert len(res.data_issues) > 0
    assert res.trade_plan is None


def test_each_call_condition_independently_blocks_signal():
    cfg = load_config()
    ds = SampleData().load_dataset("NIFTY", "call_signal", cfg)
    hit = _find_signal_time(ds, cfg, "CALL")
    assert hit is not None
    bar_ts = hit - pd.Timedelta(minutes=1)

    # Check 1: 5m Close <= VWAP blocks CALL
    low_fut_vwap = ds.futures_candles.copy()
    # Raise earlier same-day futures high/low/volume massively so VWAP sits well above latest 5m close
    day_mask = low_fut_vwap["timestamp"] >= pd.Timestamp("2026-12-24 09:15", tz="Asia/Kolkata")
    early_mask = day_mask & (low_fut_vwap["timestamp"] < bar_ts - pd.Timedelta(minutes=10))
    low_fut_vwap.loc[early_mask, ["open", "high", "low", "close"]] += 500.0
    low_fut_vwap.loc[early_mask, "volume"] *= 50.0
    res_c1 = evaluate_signal(replace(ds, futures_candles=low_fut_vwap), hit, cfg)
    assert res_c1.signal == "NO TRADE"
    assert res_c1.call_checks[0].passed is False

    # Check 2: 5m EMA9 <= EMA21 blocks CALL
    down_fut = ds.futures_candles.copy()
    # Drop recent closed 5m bars sharply so EMA9 falls below EMA21
    recent_mask = down_fut["timestamp"] >= (hit - pd.Timedelta(minutes=45))
    recent_mask &= down_fut["timestamp"] < hit
    down_fut.loc[recent_mask, ["open", "high", "low", "close"]] -= 800.0
    res_c2 = evaluate_signal(replace(ds, futures_candles=down_fut), hit, cfg)
    assert res_c2.signal == "NO TRADE"
    assert res_c2.call_checks[1].passed is False

    # Check 4: 1m Close <= ORH blocks CALL
    below_or = ds.index_candles.copy()
    below_or.loc[below_or["timestamp"] == bar_ts, ["open", "high", "low", "close"]] -= 150.0
    res_c4 = evaluate_signal(replace(ds, index_candles=below_or), hit, cfg)
    assert res_c4.signal == "NO TRADE"
    assert res_c4.call_checks[3].passed is False

    # Check 8: India VIX >= limit blocks CALL
    bad_vix = ds.vix_candles.copy()
    bad_vix.loc[bad_vix["timestamp"] == bar_ts, "close"] = 25.0
    res_vix = evaluate_signal(replace(ds, vix_candles=bad_vix), hit, cfg)
    assert res_vix.signal == "NO TRADE"
    assert res_vix.call_checks[7].passed is False

    # Check 5: Low futures volume on breakout candle blocks CALL
    bad_fut = ds.futures_candles.copy()
    bad_fut.loc[bad_fut["timestamp"] == bar_ts, "volume"] = 500.0
    res_vol = evaluate_signal(replace(ds, futures_candles=bad_fut), hit, cfg)
    assert res_vol.signal == "NO TRADE"
    assert res_vol.call_checks[4].passed is False

    # Check 6: Falling Call OI vs 5m ago blocks CALL
    base_res = evaluate_signal(ds, hit, cfg)
    ce_strike = base_res.trade_plan.strike
    bad_opt = ds.option_chain.copy()
    m_now = (bad_opt["timestamp"] == bar_ts) & (bad_opt["strike"] == ce_strike) & (bad_opt["option_type"] == "CE")
    bad_opt.loc[m_now, "oi"] = 1000.0
    res_c6 = evaluate_signal(replace(ds, option_chain=bad_opt), hit, cfg)
    assert res_c6.signal == "NO TRADE"
    assert res_c6.call_checks[5].passed is False

    # Check 7: Falling Put OI at ATM-1 blocks CALL
    atm = base_res.trade_plan.atm_strike
    step = cfg["instruments"]["NIFTY"]["strike_step"]
    bad_opt2 = ds.option_chain.copy()
    m_pe_dn = (bad_opt2["timestamp"] == bar_ts) & (bad_opt2["strike"] == atm - step) & (bad_opt2["option_type"] == "PE")
    bad_opt2.loc[m_pe_dn, "oi"] = 1000.0
    res_c7 = evaluate_signal(replace(ds, option_chain=bad_opt2), hit, cfg)
    assert res_c7.signal == "NO TRADE"
    assert res_c7.call_checks[6].passed is False

    # Check 3: Overbought RSI ceiling via config blocks CALL
    tight_cfg = load_config()
    tight_cfg["strategy"]["rsi_call_max"] = 50.1
    res_rsi = evaluate_signal(ds, hit, tight_cfg)
    assert res_rsi.signal == "NO TRADE"
    assert res_rsi.call_checks[2].passed is False

    # Check 9: Risk limit reached blocks CALL
    res_risk = evaluate_signal(ds, hit, cfg, trades_today=3)
    assert res_risk.signal == "NO TRADE"
    assert res_risk.call_checks[8].passed is False

    # Check 9: Daily loss cap reached blocks CALL
    res_dl = evaluate_signal(ds, hit, cfg, realized_pnl_today=-2000.0)
    assert res_dl.signal == "NO TRADE"
    assert res_dl.call_checks[8].passed is False


def test_stale_data_forces_no_trade():
    cfg = load_config()
    ds = SampleData().load_dataset("NIFTY", "call_signal", cfg)
    # Truncate index so at 10:30 the latest bar is > 2 minutes stale
    cutoff = pd.Timestamp("2026-12-24 10:20", tz="Asia/Kolkata")
    stale_idx = ds.index_candles.loc[ds.index_candles["timestamp"] <= cutoff].copy()
    res = evaluate_signal(replace(ds, index_candles=stale_idx), pd.Timestamp("2026-12-24 10:30", tz="Asia/Kolkata"), cfg)
    assert res.signal == "NO TRADE"
    assert any("stale" in msg.lower() for msg in res.data_issues)


def test_strike_selection_atm_and_itm1():
    assert select_strikes(24518.0, 50, "CALL", "ATM") == (24500, 24500)
    assert select_strikes(24518.0, 50, "CALL", "ITM1") == (24500, 24450)
    assert select_strikes(24518.0, 50, "PUT", "ITM1") == (24500, 24550)


def test_signal_expiry_beyond_entry_range():
    cfg = load_config()
    ds = SampleData().load_dataset("NIFTY", "call_signal", cfg)
    hit = _find_signal_time(ds, cfg, "CALL")
    plan = evaluate_signal(ds, hit, cfg).trade_plan
    status_ok, _ = evaluate_signal_expiry(plan, plan.signal_option_close, hit.to_pydatetime(), cfg)
    status_hi, _ = evaluate_signal_expiry(plan, plan.entry_high + 1.0, hit.to_pydatetime(), cfg)
    status_lo, _ = evaluate_signal_expiry(plan, plan.entry_low - 1.0, hit.to_pydatetime(), cfg)
    assert status_ok == "ACTIVE"
    assert status_hi == "EXPIRED"
    assert status_lo == "EXPIRED"


def test_realized_loss_1990_blocks_signal_in_strategy():
    cfg = load_config()
    ds = SampleData().load_dataset("NIFTY", "call_signal", cfg)
    hit = _find_signal_time(ds, cfg, "CALL")
    assert hit is not None
    # Losing Rs 1,990 already leaves only Rs 10 remaining daily budget -> Check 9 MUST block!
    res = evaluate_signal(ds, hit, cfg, realized_pnl_today=-1990.0)
    assert res.signal == "NO TRADE"
    assert res.call_checks[8].passed is False
    assert "projected daily loss" in res.call_checks[8].detail.lower()


def test_signal_tracker_locks_first_signal_and_suppresses_until_failure():
    cfg = load_config()
    ds = SampleData().load_dataset("NIFTY", "call_signal", cfg)
    hit = _find_signal_time(ds, cfg, "CALL")
    assert hit is not None

    tracker = SignalTracker()
    # 1) First valid bar locks the CALL signal
    r0 = tracker.step(ds, hit, cfg)
    assert r0.signal == "CALL"
    assert r0.signal_status == "ACTIVE"
    locked_plan = r0.trade_plan
    assert locked_plan is not None

    # Hold the locked strike's option close inside [entry_low, entry_high] on t1 so we test ACTIVE freeze
    t1 = hit + pd.Timedelta(minutes=1)
    bar_t1 = t1 - pd.Timedelta(minutes=1)
    opt_hold = ds.option_chain.copy()
    m_t1 = (
        (opt_hold["timestamp"] == bar_t1)
        & (opt_hold["strike"] == locked_plan.strike)
        & (opt_hold["option_type"] == locked_plan.option_type)
    )
    # Keep slightly above signal close but within entry_high so raw check 6 stays true & signal remains ACTIVE
    opt_hold.loc[m_t1, "close"] = round(min(locked_plan.entry_high - 0.10, locked_plan.signal_option_close + 0.25), 2)
    ds_hold = replace(ds, option_chain=opt_hold)

    # 2) Next bar: strike, entry range, and signal time remain FROZEN
    r1 = tracker.step(ds_hold, t1, cfg)
    assert r1.signal == "CALL"
    assert r1.signal_status == "ACTIVE"
    assert r1.trade_plan.strike == locked_plan.strike
    assert r1.trade_plan.entry_low == locked_plan.entry_low
    assert r1.trade_plan.entry_high == locked_plan.entry_high
    assert r1.trade_plan.signal_time == locked_plan.signal_time

    # 3) On t2, option close moves above entry_high while raw conditions stay TRUE -> EXPIRED, no chasing!
    t2 = hit + pd.Timedelta(minutes=2)
    bar_t2 = t2 - pd.Timedelta(minutes=1)
    opt_break = opt_hold.copy()
    m_t2 = (
        (opt_break["timestamp"] == bar_t2)
        & (opt_break["strike"] == locked_plan.strike)
        & (opt_break["option_type"] == locked_plan.option_type)
    )
    opt_break.loc[m_t2, "close"] = round(locked_plan.entry_high + 1.5, 2)
    ds_break = replace(ds, option_chain=opt_break)

    r_exp = tracker.step(ds_break, t2, cfg)
    assert r_exp.signal == "NO TRADE"
    assert r_exp.signal_status == "EXPIRED"
    assert r_exp.trade_plan is not None
    assert r_exp.trade_plan.signal_time == locked_plan.signal_time

    # 4) Next bar with raw CALL conditions STILL TRUE -> suppressed (cooldown until conditions fail once!)
    t3 = hit + pd.Timedelta(minutes=3)
    raw_t3 = evaluate_signal(ds_break, t3, cfg)
    assert raw_t3.signal == "CALL"  # confirm raw truly passes here
    r_sup = tracker.step(ds_break, t3, cfg)
    assert r_sup.signal == "NO TRADE"
    assert r_sup.signal_status == "EXPIRED"

    # 5) Inject ONE failure bar (high VIX), which clears cooldown
    t4 = hit + pd.Timedelta(minutes=4)
    vix_fail = ds_break.vix_candles.copy()
    vix_fail.loc[vix_fail["timestamp"] == (t4 - pd.Timedelta(minutes=1)), "close"] = 30.0
    r_fail = tracker.step(replace(ds_break, vix_candles=vix_fail), t4, cfg)
    assert r_fail.signal == "NO TRADE"
    assert tracker.cooldown_direction is None


def test_missing_expiry_column_or_selected_expiry_forces_no_trade():
    cfg = load_config()
    ds = SampleData().load_dataset("NIFTY", "call_signal", cfg)
    hit = _find_signal_time(ds, cfg, "CALL")
    assert hit is not None

    # Drop expiry column completely -> NO TRADE
    no_exp_df = ds.option_chain.drop(columns=["expiry"])
    res_col = evaluate_signal(replace(ds, option_chain=no_exp_df), hit, cfg)
    assert res_col.signal == "NO TRADE"
    assert any("expiry" in m.lower() for m in res_col.data_issues)

    # Ask for an expiry not present in the option chain -> NO TRADE
    res_miss = evaluate_signal(ds, hit, cfg, selected_expiry="2099-01-01")
    assert res_miss.signal == "NO TRADE"
    assert any("2099-01-01" in m for m in res_miss.data_issues)


def test_multiple_expiries_are_never_mixed():
    cfg = load_config()
    ds = SampleData().load_dataset("NIFTY", "call_signal", cfg)
    hit = _find_signal_time(ds, cfg, "CALL")
    assert hit is not None
    near_exp = sorted(ds.option_chain["expiry"].unique())[0]

    # Add a second far-week expiry with wildly different premiums & OI
    far_opt = ds.option_chain.copy()
    far_opt["expiry"] = "2099-12-31"
    far_opt["close"] = far_opt["close"] + 500.0
    far_opt["oi"] = 1.0
    mixed_ds = replace(ds, option_chain=pd.concat([ds.option_chain, far_opt], ignore_index=True))

    base = evaluate_signal(ds, hit, cfg, selected_expiry=near_exp)
    filtered = evaluate_signal(mixed_ds, hit, cfg, selected_expiry=near_exp)
    assert filtered.signal == base.signal == "CALL"
    assert filtered.selected_expiry == near_exp
    assert filtered.trade_plan.expiry == near_exp
    assert filtered.trade_plan.signal_option_close == base.trade_plan.signal_option_close


def test_pick_default_expiry_uses_earliest_on_or_after_eval_date():
    expiries = ["2026-12-17", "2026-12-24", "2026-12-31"]
    assert pick_default_expiry(expiries, pd.Timestamp("2026-12-24").date()) == "2026-12-24"
    assert pick_default_expiry(expiries, pd.Timestamp("2026-12-25").date()) == "2026-12-31"
    assert pick_default_expiry(expiries, pd.Timestamp("2027-01-05").date()) is None
    assert pick_default_expiry([], pd.Timestamp("2026-12-24").date()) is None
