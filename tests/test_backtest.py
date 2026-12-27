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
