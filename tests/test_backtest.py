"""Unit tests for candle-by-candle backtesting, same-candle stop rule, and CSV export."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from src.backtest import compute_max_drawdown, run_backtest
from src.config import load_config
from src.data import SampleData
from src.models import OpenPosition
from src.strategy import check_exit_alert

IST = ZoneInfo("Asia/Kolkata")


def test_same_candle_stop_and_target_assumes_stop():
    cfg = load_config()
    pos = OpenPosition(
        symbol="NIFTY",
        direction="CALL",
        option_type="CE",
        strike=24500,
        strike_mode="ATM",
        entry_time=datetime(2026, 12, 24, 9, 40, tzinfo=IST),
        entry_price=95.0,
        entry_fill_price=95.0,
        lots=1,
        lot_size=65,
        quantity=65,
        stop_price=83.6,
        target_price=117.8,
        signal_time=datetime(2026, 12, 24, 9, 39, tzinfo=IST),
        entry_low=94.5,
        entry_high=96.4,
    )
    # Candle hits BOTH stop (low 80 <= 83.6) and target (high 122 >= 117.8)
    both_bar = pd.Series({"open": 95.0, "high": 122.0, "low": 80.0, "close": 100.0})
    alert = check_exit_alert(pos, both_bar, None, datetime(2026, 12, 24, 9, 41, tzinfo=IST), cfg)
    assert alert is not None
    assert alert.reason == "STOP"
    assert alert.option_price == pos.stop_price


def test_exit_alert_5m_ema_reversal_and_time_exit():
    cfg = load_config()
    pos = OpenPosition(
        symbol="NIFTY",
        direction="CALL",
        option_type="CE",
        strike=24500,
        strike_mode="ATM",
        entry_time=datetime(2026, 12, 24, 9, 40, tzinfo=IST),
        entry_price=95.0,
        entry_fill_price=95.0,
        lots=1,
        lot_size=65,
        quantity=65,
        stop_price=83.6,
        target_price=117.8,
        signal_time=datetime(2026, 12, 24, 9, 39, tzinfo=IST),
        entry_low=94.5,
        entry_high=96.4,
    )
    normal_bar = pd.Series({"open": 96.0, "high": 98.0, "low": 94.0, "close": 97.0})
    # EMA9 < EMA21 triggers EMA_REVERSAL for CALL
    rev_5m = pd.Series({"ema_fast": 24490.0, "ema_slow": 24510.0})
    alert_rev = check_exit_alert(pos, normal_bar, rev_5m, datetime(2026, 12, 24, 10, 15, tzinfo=IST), cfg)
    assert alert_rev is not None and alert_rev.reason == "EMA_REVERSAL"

    # 15:10 triggers TIME_EXIT
    ok_5m = pd.Series({"ema_fast": 24520.0, "ema_slow": 24510.0})
    alert_time = check_exit_alert(pos, normal_bar, ok_5m, datetime(2026, 12, 24, 15, 10, tzinfo=IST), cfg)
    assert alert_time is not None and alert_time.reason == "TIME_EXIT"


def test_compute_max_drawdown():
    assert compute_max_drawdown([0.0, 1000.0, 600.0, 200.0, 1200.0, 900.0]) == 800.0
    assert compute_max_drawdown([0.0, -500.0, -1000.0]) == 1000.0
    assert compute_max_drawdown([0.0, 500.0, 1000.0]) == 0.0


def test_backtest_scenarios_and_csv_export(tmp_path: Path):
    cfg = load_config()

    ds_call = SampleData().load_dataset("NIFTY", "call_signal", cfg)
    bt_call = run_backtest(ds_call, cfg, save_csv=True, csv_output_dir=tmp_path)
    assert bt_call.total_trades >= 1
    assert bt_call.win_rate_pct is not None
    assert bt_call.csv_path is not None and Path(bt_call.csv_path).exists()
    df_csv = pd.read_csv(bt_call.csv_path)
    assert len(df_csv) == bt_call.total_trades
    assert bt_call.net_pnl_inr == round(bt_call.gross_pnl_inr - bt_call.total_charges_inr - bt_call.total_slippage_inr, 2)

    ds_side = SampleData().load_dataset("NIFTY", "sideways", cfg)
    bt_side = run_backtest(ds_side, cfg, save_csv=True, csv_output_dir=tmp_path)
    assert bt_side.total_trades == 0
    assert bt_side.win_rate_pct is None
    assert bt_side.net_pnl_inr == 0.0

    ds_miss = SampleData().load_dataset("NIFTY", "missing_data", cfg)
    bt_miss = run_backtest(ds_miss, cfg, save_csv=False)
    assert bt_miss.total_trades == 0


def test_stop_loss_hit_scenario_records_stop_and_drawdown():
    cfg = load_config()
    ds = SampleData().load_dataset("NIFTY", "stop_loss_hit", cfg)
    bt = run_backtest(ds, cfg, save_csv=False)
    assert bt.total_trades >= 1
    assert bt.exit_reason_counts.get("STOP", 0) >= 1
    assert bt.net_pnl_inr < 0.0
    assert bt.max_drawdown_inr > 0.0
    # Worst-case trade loss should stay near or within the Rs 1000 cap (+ tiny open gap tolerance if any)
    assert all(t.net_pnl_inr >= -1150.0 for t in bt.trades)


def test_exit_alert_target_and_put_ema_reversal():
    cfg = load_config()
    put_pos = OpenPosition(
        symbol="NIFTY",
        direction="PUT",
        option_type="PE",
        strike=24500,
        strike_mode="ATM",
        entry_time=datetime(2026, 12, 24, 9, 40, tzinfo=IST),
        entry_price=95.0,
        entry_fill_price=95.0,
        lots=1,
        lot_size=65,
        quantity=65,
        stop_price=83.6,
        target_price=117.8,
        signal_time=datetime(2026, 12, 24, 9, 39, tzinfo=IST),
        entry_low=94.5,
        entry_high=96.4,
    )
    target_bar = pd.Series({"open": 100.0, "high": 120.0, "low": 99.0, "close": 119.0})
    alert_t = check_exit_alert(put_pos, target_bar, None, datetime(2026, 12, 24, 9, 45, tzinfo=IST), cfg)
    assert alert_t is not None and alert_t.reason == "TARGET" and alert_t.option_price == 117.8

    flat_bar = pd.Series({"open": 95.0, "high": 97.0, "low": 93.0, "close": 96.0})
    bull_5m = pd.Series({"ema_fast": 24520.0, "ema_slow": 24500.0})
    alert_rev = check_exit_alert(put_pos, flat_bar, bull_5m, datetime(2026, 12, 24, 9, 50, tzinfo=IST), cfg)
    assert alert_rev is not None and alert_rev.reason == "EMA_REVERSAL"


def test_multiday_backtest_resets_daily_state():
    from dataclasses import replace

    cfg = load_config()
    ds_call = SampleData().load_dataset("NIFTY", "call_signal", cfg)
    ds_put = SampleData().load_dataset("NIFTY", "put_signal", cfg)

    # Build a clean 4-day dataset:
    #   Day 1 (2026-12-23): neutral warmup
    #   Day 2 (2026-12-24): call_signal  -> expects 1 CALL trade
    #   Day 3 (2026-12-25): neutral warmup (from put_signal warmup)
    #   Day 4 (2026-12-26): put_signal   -> expects 1 PUT trade
    shift_2d = pd.Timedelta(days=2)

    def _shift_df(df: pd.DataFrame, td: pd.Timedelta) -> pd.DataFrame:
        out = df.copy()
        out["timestamp"] = out["timestamp"] + td
        return out

    def _concat(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
        return pd.concat([a, _shift_df(b, shift_2d)], ignore_index=True).sort_values("timestamp").reset_index(drop=True)

    ds_4day = replace(
        ds_call,
        index_candles=_concat(ds_call.index_candles, ds_put.index_candles),
        futures_candles=_concat(ds_call.futures_candles, ds_put.futures_candles),
        option_chain=_concat(ds_call.option_chain, ds_put.option_chain),
        vix_candles=_concat(ds_call.vix_candles, ds_put.vix_candles),
    )

    bt_single = run_backtest(ds_4day, cfg, save_csv=False, replay_all_days=False)
    bt_multi = run_backtest(ds_4day, cfg, save_csv=False, replay_all_days=True)
    assert bt_single.total_trades == 1
    assert bt_single.trades[0].direction == "PUT"
    assert bt_multi.total_trades == 2
    assert {t.direction for t in bt_multi.trades} == {"CALL", "PUT"}


def test_gap_down_below_stop_exits_at_open_price():
    cfg = load_config()
    pos = OpenPosition(
        symbol="NIFTY",
        direction="CALL",
        option_type="CE",
        strike=24500,
        strike_mode="ATM",
        entry_time=datetime(2026, 12, 24, 9, 40, tzinfo=IST),
        entry_price=95.0,
        entry_fill_price=95.0,
        lots=1,
        lot_size=65,
        quantity=65,
        stop_price=83.6,
        target_price=117.8,
        signal_time=datetime(2026, 12, 24, 9, 39, tzinfo=IST),
        entry_low=94.5,
        entry_high=96.4,
    )
    # Candle gaps down below stop at OPEN (78.0 < 83.6) even though high later hits target!
    gap_bar = pd.Series({"open": 78.0, "high": 120.0, "low": 76.0, "close": 85.0})
    alert = check_exit_alert(pos, gap_bar, None, datetime(2026, 12, 24, 9, 41, tzinfo=IST), cfg)
    assert alert is not None
    assert alert.reason == "STOP"
    assert alert.option_price == 78.0
    assert "gap down" in alert.detail.lower()


def test_backtest_gap_down_fills_exit_at_open_not_stop():
    from dataclasses import replace

    cfg = load_config()
    ds = SampleData().load_dataset("NIFTY", "stop_loss_hit", cfg)
    # First run normally to find exact entry bar & stop price
    base_bt = run_backtest(ds, cfg, save_csv=False)
    assert base_bt.total_trades == 1
    first = base_bt.trades[0]

    # Force a severe gap down on the bar immediately AFTER entry bar
    gap_bar_ts = pd.Timestamp(first.entry_time) + pd.Timedelta(minutes=1)
    gap_open = round(first.stop_price - 7.5, 2)
    opt_mod = ds.option_chain.copy()
    mask = (
        (opt_mod["timestamp"] == gap_bar_ts)
        & (opt_mod["strike"] == first.strike)
        & (opt_mod["option_type"] == first.option_type)
    )
    opt_mod.loc[mask, "open"] = gap_open
    opt_mod.loc[mask, "low"] = gap_open - 1.0
    opt_mod.loc[mask, "high"] = first.stop_price + 2.0
    opt_mod.loc[mask, "close"] = gap_open + 0.5

    gap_bt = run_backtest(replace(ds, option_chain=opt_mod), cfg, save_csv=False)
    assert gap_bt.total_trades >= 1
    t0 = gap_bt.trades[0]
    assert t0.exit_reason == "STOP"
    assert t0.exit_price == gap_open
    assert t0.net_pnl_inr < first.net_pnl_inr


def test_multiday_backtest_picks_expiry_per_trading_day():
    from dataclasses import replace

    cfg = load_config()
    ds_call = SampleData().load_dataset("NIFTY", "call_signal", cfg)
    ds_put = SampleData().load_dataset("NIFTY", "put_signal", cfg)
    shift_2d = pd.Timedelta(days=2)

    # Days 1-2 (2026-12-23..24) use expiry 2026-12-24; days 3-4 (2026-12-25..26) use expiry 2026-12-31
    opt_call = ds_call.option_chain.copy()
    opt_call["expiry"] = "2026-12-24"

    opt_put_new = ds_put.option_chain.copy()
    opt_put_new["timestamp"] = opt_put_new["timestamp"] + shift_2d
    opt_put_new["expiry"] = "2026-12-31"

    # Also drop stale/expired 2026-12-24 junk rows into day 4 to prove day 4 ignores expired contract
    opt_put_stale = opt_put_new.copy()
    opt_put_stale["expiry"] = "2026-12-24"
    opt_put_stale["close"] = 999.0
    opt_put_stale["oi"] = 1.0

    def _concat_shift(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
        bs = b.copy()
        bs["timestamp"] = bs["timestamp"] + shift_2d
        return pd.concat([a, bs], ignore_index=True).sort_values("timestamp").reset_index(drop=True)

    ds_4day = replace(
        ds_call,
        index_candles=_concat_shift(ds_call.index_candles, ds_put.index_candles),
        futures_candles=_concat_shift(ds_call.futures_candles, ds_put.futures_candles),
        option_chain=pd.concat([opt_call, opt_put_new, opt_put_stale], ignore_index=True).sort_values("timestamp").reset_index(drop=True),
        vix_candles=_concat_shift(ds_call.vix_candles, ds_put.vix_candles),
    )

    # Even if caller passes a single fixed selected_expiry="2026-12-24", multi-day mode picks per day
    bt = run_backtest(ds_4day, cfg, save_csv=False, replay_all_days=True, selected_expiry="2026-12-24")
    assert bt.total_trades == 2
    by_dir = {t.direction: t.expiry for t in bt.trades}
    assert by_dir["CALL"] == "2026-12-24"
    assert by_dir["PUT"] == "2026-12-31"


def test_backtest_updates_signal_tracker_while_position_is_open(monkeypatch):
    import src.backtest as bt_mod

    cfg = load_config()
    ds = SampleData().load_dataset("NIFTY", "call_signal", cfg)
    orig_tracker_cls = bt_mod.SignalTracker
    call_times: list[pd.Timestamp] = []

    class SpyTracker(orig_tracker_cls):
        def step(self, *args, **kwargs):
            as_of = kwargs.get("as_of") if "as_of" in kwargs else args[1]
            call_times.append(pd.Timestamp(as_of))
            return super().step(*args, **kwargs)

    monkeypatch.setattr(bt_mod, "SignalTracker", SpyTracker)
    bt = run_backtest(ds, cfg, save_csv=False)
    assert bt.total_trades == 1
    trade = bt.trades[0]

    # Expect tracker.step was called on every bar during the open position interval too!
    during_open = [
        t for t in call_times if pd.Timestamp(trade.entry_time) < t < pd.Timestamp(trade.exit_time)
    ]
    assert len(during_open) >= 5, f"Expected tracker updates while position open, got {len(during_open)}"
    # And all 375 session bars were observed by the tracker (identical to dashboard)
    assert len(call_times) == 375


def test_backtest_counts_expired_signals_before_entry():
    from dataclasses import replace

    cfg = load_config()
    ds = SampleData().load_dataset("NIFTY", "call_signal", cfg)
    base_bt = run_backtest(ds, cfg, save_csv=False)
    assert base_bt.total_trades == 1
    first = base_bt.trades[0]

    # Push the entry bar's OPEN far above entry_high so the first queued signal expires before entry
    entry_bar_ts = pd.Timestamp(first.entry_time)
    opt_mod = ds.option_chain.copy()
    mask = (
        (opt_mod["timestamp"] == entry_bar_ts)
        & (opt_mod["strike"] == first.strike)
        & (opt_mod["option_type"] == first.option_type)
    )
    opt_mod.loc[mask, "open"] = round(first.entry_price * 1.15, 2)
    opt_mod.loc[mask, "high"] = round(first.entry_price * 1.16, 2)
    opt_mod.loc[mask, "close"] = round(first.entry_price * 1.15, 2)

    bt = run_backtest(replace(ds, option_chain=opt_mod), cfg, save_csv=False)
    assert bt.expired_signals >= 1
    # The expired first signal must never be filled
    assert all(t.signal_time != first.signal_time for t in bt.trades)
