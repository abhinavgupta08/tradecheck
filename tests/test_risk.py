"""Unit tests for risk limits, charges, slippage, and lot sizing."""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

from src.config import load_config
from src.risk import check_account_risk, estimate_round_trip_costs, evaluate_position_risk

IST = ZoneInfo("Asia/Kolkata")


def test_round_trip_costs_positive_and_monotonic():
    cfg = load_config()
    ch1, sl1 = estimate_round_trip_costs(95.0, 83.6, 65, cfg)
    ch2, sl2 = estimate_round_trip_costs(95.0, 83.6, 130, cfg)
    assert ch1 > 40.0  # at least round-trip brokerage
    assert sl1 > 0.0
    assert ch2 > ch1
    assert sl2 > sl1


def test_one_lot_exceeding_1000_inr_rejected():
    cfg = load_config()
    # NIFTY lot=65, entry=160, 12% stop=140.8 -> raw stop alone is 65 * 19.2 = 1248 > 1000!
    rb = evaluate_position_risk(160.0, 160.0 * 0.88, 65, cfg)
    assert rb.passed is False
    assert rb.lots == 0
    assert rb.one_lot_total_loss_inr > 1000.0
    assert "exceeds limit" in rb.reason


def test_affordable_lot_sized_within_1000_inr():
    cfg = load_config()
    # NIFTY lot=65, entry=90, 12% stop=79.2 -> raw=702 + charges + slippage <= 1000
    rb = evaluate_position_risk(90.0, 90.0 * 0.88, 65, cfg)
    assert rb.passed is True
    assert rb.lots == 1
    assert rb.quantity == 65
    assert rb.total_max_loss_inr <= 1000.0


def test_multiple_lots_when_small_premium():
    cfg = load_config()
    # SENSEX lot=20, entry=120, 12% stop=105.6 -> 1 lot raw=288 + costs ≈ 360; 2 lots ≈ 670 <= 1000
    rb = evaluate_position_risk(120.0, 120.0 * 0.88, 20, cfg)
    assert rb.passed is True
    assert rb.lots >= 2
    assert rb.total_max_loss_inr <= 1000.0


def test_account_risk_entry_window():
    cfg = load_config()
    ok_early, r_early = check_account_risk(datetime(2026, 12, 24, 9, 25, tzinfo=IST), 0, 0.0, 0, cfg)
    ok_valid, _ = check_account_risk(datetime(2026, 12, 24, 9, 30, tzinfo=IST), 0, 0.0, 0, cfg)
    ok_late, r_late = check_account_risk(datetime(2026, 12, 24, 14, 46, tzinfo=IST), 0, 0.0, 0, cfg)

    assert not ok_early and any("entry window" in r.lower() for r in r_early)
    assert ok_valid
    assert not ok_late and any("entry window" in r.lower() for r in r_late)


def test_account_risk_daily_loss_max_trades_and_open_position():
    cfg = load_config()
    t = datetime(2026, 12, 24, 10, 0, tzinfo=IST)

    ok_pos, r_pos = check_account_risk(t, 0, 0.0, 1, cfg)
    assert not ok_pos and any("open position" in r.lower() for r in r_pos)

    ok_trd, r_trd = check_account_risk(t, 3, 0.0, 0, cfg)
    assert not ok_trd and any("trade limit" in r.lower() for r in r_trd)

    ok_dl, r_dl = check_account_risk(t, 2, -2000.0, 0, cfg)
    assert not ok_dl and any("daily loss" in r.lower() for r in r_dl)
