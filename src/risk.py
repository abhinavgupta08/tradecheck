"""Risk management, transaction cost, slippage, and lot sizing calculations."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd

from src.models import RiskBreakdown


def estimate_slippage_per_unit(price: float, cfg: dict[str, Any]) -> float:
    """Estimated adverse slippage per unit for one side (buy or sell)."""
    costs = cfg["costs"]
    pct = float(costs["slippage_pct_per_side"])
    floor_inr = float(costs.get("min_slippage_per_unit_inr", 0.05))
    return max(price * pct, floor_inr)


def estimate_round_trip_costs(
    entry_price: float,
    exit_price: float,
    quantity: int,
    cfg: dict[str, Any],
) -> tuple[float, float]:
    """Return (charges_inr, slippage_inr) for a complete buy-then-sell option trade.

    Charges include:
      - Brokerage (2 orders: buy + sell)
      - STT on sell side
      - Exchange transaction charges on turnover
      - SEBI turnover charges
      - Stamp duty on buy side
      - GST on brokerage + exchange txn + SEBI
    """
    if quantity <= 0:
        return 0.0, 0.0

    costs = cfg["costs"]
    buy_val = entry_price * quantity
    sell_val = exit_price * quantity
    turnover = buy_val + sell_val

    brokerage = 2.0 * float(costs["brokerage_per_order_inr"])
    stt = sell_val * float(costs["stt_sell_pct"])
    exchange_txn = turnover * float(costs["exchange_txn_pct"])
    sebi = turnover * float(costs["sebi_charges_pct"])
    stamp_duty = buy_val * float(costs["stamp_duty_buy_pct"])
    gst = (brokerage + exchange_txn + sebi) * float(costs["gst_pct"])

    total_charges = brokerage + stt + exchange_txn + sebi + stamp_duty + gst

    slip_entry = estimate_slippage_per_unit(entry_price, cfg)
    slip_exit = estimate_slippage_per_unit(exit_price, cfg)
    total_slippage = (slip_entry + slip_exit) * quantity

    return round(total_charges, 2), round(total_slippage, 2)


def evaluate_position_risk(
    entry_ref_price: float,
    stop_price: float,
    lot_size: int,
    cfg: dict[str, Any],
) -> RiskBreakdown:
    """Compute maximum safe lot count keeping total worst-case loss <= max_loss_per_trade_inr.

    If even 1 lot exceeds the configured maximum loss (including charges & slippage),
    returns lots=0 and passed=False.
    """
    risk_cfg = cfg["risk"]
    max_loss_limit = float(risk_cfg["max_loss_per_trade_inr"])
    max_lots = int(risk_cfg.get("max_lots_per_trade", 5))

    if entry_ref_price <= 0 or stop_price < 0 or stop_price >= entry_ref_price or lot_size <= 0:
        return RiskBreakdown(
            lots=0,
            lot_size=lot_size,
            quantity=0,
            entry_ref_price=round(entry_ref_price, 2),
            stop_price=round(stop_price, 2),
            raw_stop_loss_inr=0.0,
            estimated_charges_inr=0.0,
            estimated_slippage_inr=0.0,
            total_max_loss_inr=0.0,
            one_lot_total_loss_inr=0.0,
            max_loss_limit_inr=max_loss_limit,
            passed=False,
            reason="Invalid entry/stop price or lot size for risk sizing.",
        )

    risk_per_unit = entry_ref_price - stop_price

    # Evaluate 1 lot first
    one_charges, one_slip = estimate_round_trip_costs(entry_ref_price, stop_price, lot_size, cfg)
    one_raw = round(risk_per_unit * lot_size, 2)
    one_total = round(one_raw + one_charges + one_slip, 2)

    if one_total > max_loss_limit:
        return RiskBreakdown(
            lots=0,
            lot_size=lot_size,
            quantity=0,
            entry_ref_price=round(entry_ref_price, 2),
            stop_price=round(stop_price, 2),
            raw_stop_loss_inr=one_raw,
            estimated_charges_inr=one_charges,
            estimated_slippage_inr=one_slip,
            total_max_loss_inr=one_total,
            one_lot_total_loss_inr=one_total,
            max_loss_limit_inr=max_loss_limit,
            passed=False,
            reason=(
                f"1 lot max loss Rs {one_total:,.2f} (stop Rs {one_raw:,.2f} + "
                f"charges Rs {one_charges:,.2f} + slippage Rs {one_slip:,.2f}) "
                f"exceeds limit Rs {max_loss_limit:,.2f}."
            ),
        )

    # Pick largest integer lots within both max_loss_limit and max_lots
    chosen_lots = 1
    chosen_raw = one_raw
    chosen_charges = one_charges
    chosen_slip = one_slip
    chosen_total = one_total

    for lots in range(2, max_lots + 1):
        qty = lots * lot_size
        raw = round(risk_per_unit * qty, 2)
        charges, slip = estimate_round_trip_costs(entry_ref_price, stop_price, qty, cfg)
        total = round(raw + charges + slip, 2)
        if total <= max_loss_limit:
            chosen_lots = lots
            chosen_raw = raw
            chosen_charges = charges
            chosen_slip = slip
            chosen_total = total
        else:
            break

    return RiskBreakdown(
        lots=chosen_lots,
        lot_size=lot_size,
        quantity=chosen_lots * lot_size,
        entry_ref_price=round(entry_ref_price, 2),
        stop_price=round(stop_price, 2),
        raw_stop_loss_inr=chosen_raw,
        estimated_charges_inr=chosen_charges,
        estimated_slippage_inr=chosen_slip,
        total_max_loss_inr=chosen_total,
        one_lot_total_loss_inr=one_total,
        max_loss_limit_inr=max_loss_limit,
        passed=True,
        reason=(
            f"{chosen_lots} lot(s) ({chosen_lots * lot_size} qty) fits within "
            f"Rs {max_loss_limit:,.2f} max loss (Rs {chosen_total:,.2f})."
        ),
    )


def check_account_risk(
    eval_time: datetime,
    trades_today: int,
    realized_pnl_today: float,
    open_positions: int,
    cfg: dict[str, Any],
    proposed_trade_max_loss_inr: float = 0.0,
) -> tuple[bool, list[str]]:
    """Verify session entry window, daily loss cap (including proposed trade), max trades/day, and single open position."""
    session = cfg["session"]
    risk = cfg["risk"]
    failures: list[str] = []

    t_now = eval_time.time()
    t_start = pd.Timestamp(session["entry_start"]).time()
    t_end = pd.Timestamp(session["entry_end"]).time()
    if not (t_start <= t_now <= t_end):
        failures.append(
            f"Outside entry window ({session['entry_start']}-{session['entry_end']}); current {t_now.strftime('%H:%M')}."
        )

    max_open = int(risk["max_open_positions"])
    if open_positions >= max_open:
        failures.append(f"Open position limit reached ({open_positions}/{max_open}).")

    max_trades = int(risk["max_trades_per_day"])
    if trades_today >= max_trades:
        failures.append(f"Daily trade limit reached ({trades_today}/{max_trades}).")

    max_daily_loss = float(risk["max_daily_loss_inr"])
    current_daily_loss = max(0.0, -realized_pnl_today)
    trade_risk = max(0.0, float(proposed_trade_max_loss_inr))
    projected_loss = round(current_daily_loss + trade_risk, 2)
    if current_daily_loss >= max_daily_loss:
        failures.append(
            f"Max daily loss reached (Rs {current_daily_loss:,.2f} / Rs {max_daily_loss:,.2f})."
        )
    elif trade_risk > 0.0 and projected_loss > max_daily_loss:
        failures.append(
            f"Projected daily loss Rs {projected_loss:,.2f} "
            f"(realized loss Rs {current_daily_loss:,.2f} + trade max loss Rs {trade_risk:,.2f}) "
            f"exceeds max daily loss Rs {max_daily_loss:,.2f}."
        )

    return len(failures) == 0, failures
