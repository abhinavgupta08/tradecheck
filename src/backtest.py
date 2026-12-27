"""Candle-by-candle backtest replay engine with strict no-look-ahead discipline.

Key rules:
  - Evaluates signals strictly at closed 1m bar boundaries (`as_of = ts + 1min`).
  - Applies configurable brokerage, statutory charges, and slippage on every trade.
  - If stop and target fall inside the same 1m candle, assumes STOP was hit first.
  - Respects max 1 open position, max 3 trades/day, max daily loss Rs 2000,
    entry window 09:30-14:45, and mandatory exit by 15:10.
  - Saves trade log CSV to the configured output directory.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.indicators import enrich_1m_and_5m_indicators, filter_closed_candles
from src.models import (
    BacktestResult,
    BacktestTrade,
    MarketDataset,
    OpenPosition,
    StrikeMode,
    TradePlan,
)
from src.risk import check_account_risk, estimate_round_trip_costs
from src.strategy import (
    SignalTracker,
    check_exit_alert,
    evaluate_signal_expiry,
    filter_option_chain_by_expiry,
)


def _option_bar_at(
    option_chain: pd.DataFrame,
    ts: pd.Timestamp,
    strike: int,
    option_type: str,
    expiry: str = "",
) -> pd.Series | None:
    mask = (
        (option_chain["timestamp"] == ts)
        & (option_chain["strike"] == strike)
        & (option_chain["option_type"] == option_type)
    )
    if expiry and "expiry" in option_chain.columns:
        mask &= option_chain["expiry"].astype(str).str.strip() == expiry
    sub = option_chain.loc[mask]
    if sub.empty:
        return None
    row = sub.iloc[-1]
    if pd.isna(row["open"]) or pd.isna(row["high"]) or pd.isna(row["low"]) or pd.isna(row["close"]):
        return None
    return row


def _close_position(
    trade_id: int,
    pos: OpenPosition,
    exit_time: pd.Timestamp,
    exit_price: float,
    exit_reason: str,
    cfg: dict[str, Any],
) -> BacktestTrade:
    gross_pnl = round((exit_price - pos.entry_fill_price) * pos.quantity, 2)
    charges, slippage = estimate_round_trip_costs(pos.entry_fill_price, exit_price, pos.quantity, cfg)
    net_pnl = round(gross_pnl - charges - slippage, 2)
    return BacktestTrade(
        trade_id=trade_id,
        symbol=pos.symbol,
        direction=pos.direction,
        option_type=pos.option_type,
        strike=pos.strike,
        strike_mode=pos.strike_mode,
        lots=pos.lots,
        quantity=pos.quantity,
        signal_time=pos.signal_time,
        entry_time=pos.entry_time,
        entry_price=round(pos.entry_fill_price, 2),
        exit_time=exit_time.to_pydatetime(),
        exit_price=round(exit_price, 2),
        stop_price=round(pos.stop_price, 2),
        target_price=round(pos.target_price, 2),
        exit_reason=exit_reason,
        gross_pnl_inr=gross_pnl,
        charges_inr=charges,
        slippage_inr=slippage,
        net_pnl_inr=net_pnl,
        expiry=pos.expiry,
    )


def compute_max_drawdown(equity_values: list[float]) -> float:
    """Compute maximum peak-to-trough drawdown (returned as a positive INR value)."""
    peak = 0.0
    max_dd = 0.0
    for val in equity_values:
        if val > peak:
            peak = val
        dd = peak - val
        if dd > max_dd:
            max_dd = dd
    return round(max_dd, 2)


def trades_to_dataframe(trades: list[BacktestTrade]) -> pd.DataFrame:
    """Convert a list of BacktestTrade objects to a clean DataFrame for CSV/UI."""
    cols = [
        "trade_id",
        "symbol",
        "expiry",
        "direction",
        "option_type",
        "strike",
        "strike_mode",
        "lots",
        "quantity",
        "signal_time",
        "entry_time",
        "entry_price",
        "exit_time",
        "exit_price",
        "stop_price",
        "target_price",
        "exit_reason",
        "gross_pnl_inr",
        "charges_inr",
        "slippage_inr",
        "net_pnl_inr",
    ]
    if not trades:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame([t.__dict__ for t in trades], columns=cols)


def run_backtest(
    dataset: MarketDataset,
    cfg: dict[str, Any],
    strike_mode: StrikeMode | None = None,
    save_csv: bool = True,
    csv_output_dir: str | Path | None = None,
    replay_all_days: bool = False,
    selected_expiry: str | None = None,
) -> BacktestResult:
    """Replay trading day(s) in `dataset` candle-by-candle.

    When `replay_all_days=False` (default), replays only the latest trading day
    (treating earlier days as indicator warmup).
    When `replay_all_days=True`, replays every trading day after the first warmup day
    (or all days if only 1 day exists), resetting daily limits at each session open.
    """
    mode: StrikeMode = strike_mode or cfg["strategy"]["default_strike_mode"]
    bt_cfg = cfg["backtest"]
    fill_mode = bt_cfg.get("entry_fill_mode", "next_open")
    enforce_range = bool(bt_cfg.get("enforce_entry_range_on_fill", True))
    session_open_t = pd.Timestamp(cfg["session"]["market_open"]).time()
    force_exit_t = pd.Timestamp(cfg["session"]["force_exit_time"]).time()

    if dataset.index_candles.empty:
        return BacktestResult(
            symbol=dataset.symbol,
            scenario=dataset.scenario,
            source_name=dataset.source_name,
            is_synthetic=dataset.is_synthetic,
            total_trades=0,
            wins=0,
            losses=0,
            win_rate_pct=None,
            gross_pnl_inr=0.0,
            total_charges_inr=0.0,
            total_slippage_inr=0.0,
            net_pnl_inr=0.0,
            max_drawdown_inr=0.0,
            trades=[],
            equity_curve=pd.DataFrame(columns=["timestamp", "equity_inr", "drawdown_inr"]),
            exit_reason_counts={},
            expired_signals=0,
            csv_path=None,
        )

    all_dates = sorted(dataset.index_candles["timestamp"].dt.date.unique())
    if replay_all_days and len(all_dates) > 1:
        replay_dates = all_dates[1:]  # keep first day strictly for EMA/RSI warmup
    else:
        replay_dates = [all_dates[-1]]

    trades: list[BacktestTrade] = []
    equity_rows: list[dict[str, object]] = []
    total_realized_pnl = 0.0
    peak_equity = 0.0
    expired_signals = 0

    for trading_date in replay_dates:
        day_timestamps = sorted(
            dataset.index_candles.loc[
                (dataset.index_candles["timestamp"].dt.date == trading_date)
                & (dataset.index_candles["timestamp"].dt.time >= session_open_t),
                "timestamp",
            ].unique()
        )
        if not day_timestamps:
            continue

        open_pos: OpenPosition | None = None
        pending_plan: TradePlan | None = None
        tracker = SignalTracker()
        last_queued_signal_time: object = None
        trades_today = 0
        realized_pnl_today = 0.0

        # In multi-day backtests, always choose the earliest expiry >= each trading_date separately
        day_expiry_arg = None if replay_all_days else selected_expiry
        day_opt_filtered, day_expiry, _ = filter_option_chain_by_expiry(
            dataset.option_chain, day_expiry_arg, trading_date
        )

        for bar_ts in day_timestamps:
            ts = pd.Timestamp(bar_ts)
            # Candle stamped at `ts` closes at `ts + 1min`
            as_of = ts + pd.Timedelta(minutes=1)

            # 1) Try to fill a pending signal from the previous closed bar at this bar's OPEN
            if open_pos is None and pending_plan is not None:
                opt_bar = _option_bar_at(
                    day_opt_filtered,
                    ts,
                    pending_plan.strike,
                    pending_plan.option_type,
                    expiry=pending_plan.expiry or (day_expiry or ""),
                )
                if opt_bar is None:
                    expired_signals += 1
                    pending_plan = None
                else:
                    fill_open = float(opt_bar["open"])
                    if enforce_range:
                        status, _ = evaluate_signal_expiry(pending_plan, fill_open, ts.to_pydatetime(), cfg)
                    else:
                        status = "ACTIVE"
                    # Re-check daily loss budget right before fill
                    budget_ok, _ = check_account_risk(
                        ts.to_pydatetime(),
                        trades_today=trades_today,
                        realized_pnl_today=realized_pnl_today,
                        open_positions=0,
                        cfg=cfg,
                        proposed_trade_max_loss_inr=pending_plan.risk_breakdown.total_max_loss_inr,
                    )
                    if status == "ACTIVE" and budget_ok and ts.time() < force_exit_t:
                        open_pos = OpenPosition(
                            symbol=pending_plan.symbol,
                            direction=pending_plan.direction,
                            option_type=pending_plan.option_type,
                            strike=pending_plan.strike,
                            strike_mode=pending_plan.strike_mode,
                            entry_time=ts.to_pydatetime(),
                            entry_price=pending_plan.signal_option_close,
                            entry_fill_price=fill_open,
                            lots=pending_plan.lots,
                            lot_size=pending_plan.lot_size,
                            quantity=pending_plan.quantity,
                            stop_price=pending_plan.stop_price,
                            target_price=pending_plan.target_price,
                            signal_time=pending_plan.signal_time,
                            entry_low=pending_plan.entry_low,
                            entry_high=pending_plan.entry_high,
                            expiry=pending_plan.expiry or (day_expiry or ""),
                        )
                        trades_today += 1
                        pending_plan = None
                    else:
                        if status == "EXPIRED" or ts.time() >= force_exit_t:
                            expired_signals += 1
                        pending_plan = None

            # 2) If a position is open, check exit alerts on this closed 1m bar (and latest closed 5m bar)
            if open_pos is not None:
                opt_bar = _option_bar_at(
                    day_opt_filtered,
                    ts,
                    open_pos.strike,
                    open_pos.option_type,
                    expiry=open_pos.expiry,
                )
                idx_closed = filter_closed_candles(dataset.index_candles, as_of, 1)
                fut_closed = filter_closed_candles(dataset.futures_candles, as_of, 1)
                _, fut_5m = enrich_1m_and_5m_indicators(idx_closed, fut_closed, cfg, as_of=as_of)
                latest_5m = fut_5m.iloc[-1] if not fut_5m.empty else None

                alert = check_exit_alert(open_pos, opt_bar, latest_5m, as_of.to_pydatetime(), cfg)
                if alert is not None:
                    trade = _close_position(
                        trade_id=len(trades) + 1,
                        pos=open_pos,
                        exit_time=as_of,
                        exit_price=alert.option_price,
                        exit_reason=alert.reason,
                        cfg=cfg,
                    )
                    trades.append(trade)
                    realized_pnl_today = round(realized_pnl_today + trade.net_pnl_inr, 2)
                    total_realized_pnl = round(total_realized_pnl + trade.net_pnl_inr, 2)
                    open_pos = None

            # 3) Always keep updating SignalTracker on every closed bar (matches dashboard),
            #    using open_positions=0 so an open trade doesn't artificially reset rule cooldown.
            #    Only queue/open a new trade when flat and no signal is already pending.
            sig = tracker.step(
                dataset=dataset,
                as_of=as_of,
                cfg=cfg,
                strike_mode=mode,
                trades_today=trades_today,
                realized_pnl_today=realized_pnl_today,
                open_positions=0,
                selected_expiry=day_expiry_arg,
            )
            if (
                open_pos is None
                and pending_plan is None
                and sig.signal in ("CALL", "PUT")
                and sig.signal_status == "ACTIVE"
                and sig.trade_plan is not None
                and sig.trade_plan.signal_time != last_queued_signal_time
            ):
                plan = sig.trade_plan
                last_queued_signal_time = plan.signal_time
                if fill_mode == "signal_close":
                    open_pos = OpenPosition(
                        symbol=plan.symbol,
                        direction=plan.direction,
                        option_type=plan.option_type,
                        strike=plan.strike,
                        strike_mode=plan.strike_mode,
                        entry_time=as_of.to_pydatetime(),
                        entry_price=plan.signal_option_close,
                        entry_fill_price=plan.signal_option_close,
                        lots=plan.lots,
                        lot_size=plan.lot_size,
                        quantity=plan.quantity,
                        stop_price=plan.stop_price,
                        target_price=plan.target_price,
                        signal_time=plan.signal_time,
                        entry_low=plan.entry_low,
                        entry_high=plan.entry_high,
                        expiry=plan.expiry,
                    )
                    trades_today += 1
                else:
                    pending_plan = plan

            peak_equity = max(peak_equity, total_realized_pnl)
            equity_rows.append(
                {
                    "timestamp": as_of,
                    "equity_inr": total_realized_pnl,
                    "drawdown_inr": round(peak_equity - total_realized_pnl, 2),
                }
            )

        # Count any queued signal that never filled before session end as expired
        if pending_plan is not None:
            expired_signals += 1
            pending_plan = None

        # Safety close if session ended before force_exit_time while position remained open
        if open_pos is not None:
            last_ts = pd.Timestamp(day_timestamps[-1])
            opt_bar = _option_bar_at(
                day_opt_filtered,
                last_ts,
                open_pos.strike,
                open_pos.option_type,
                expiry=open_pos.expiry,
            )
            exit_px = float(opt_bar["close"]) if opt_bar is not None else open_pos.entry_fill_price
            trade = _close_position(
                trade_id=len(trades) + 1,
                pos=open_pos,
                exit_time=last_ts + pd.Timedelta(minutes=1),
                exit_price=exit_px,
                exit_reason="TIME_EXIT",
                cfg=cfg,
            )
            trades.append(trade)
            realized_pnl_today = round(realized_pnl_today + trade.net_pnl_inr, 2)
            total_realized_pnl = round(total_realized_pnl + trade.net_pnl_inr, 2)
            if equity_rows:
                peak_equity = max(peak_equity, total_realized_pnl)
                equity_rows[-1]["equity_inr"] = total_realized_pnl
                equity_rows[-1]["drawdown_inr"] = round(peak_equity - total_realized_pnl, 2)

    total_trades = len(trades)
    wins = sum(1 for t in trades if t.net_pnl_inr > 0)
    losses = sum(1 for t in trades if t.net_pnl_inr <= 0)
    win_rate = round((wins / total_trades) * 100.0, 2) if total_trades > 0 else None
    gross_total = round(sum(t.gross_pnl_inr for t in trades), 2)
    charges_total = round(sum(t.charges_inr for t in trades), 2)
    slippage_total = round(sum(t.slippage_inr for t in trades), 2)
    net_total = round(sum(t.net_pnl_inr for t in trades), 2)

    equity_df = pd.DataFrame(equity_rows)
    # Use cumulative realized equity for drawdown
    cum_eq = [0.0]
    running = 0.0
    for t in trades:
        running += t.net_pnl_inr
        cum_eq.append(running)
    max_dd = compute_max_drawdown(cum_eq)

    exit_counts: dict[str, int] = {}
    for t in trades:
        exit_counts[t.exit_reason] = exit_counts.get(t.exit_reason, 0) + 1

    csv_path_str: str | None = None
    if save_csv:
        project_root = Path(__file__).resolve().parent.parent
        out_dir = Path(csv_output_dir) if csv_output_dir is not None else project_root / cfg["app"]["output_dir"]
        out_dir.mkdir(parents=True, exist_ok=True)
        safe_scenario = dataset.scenario.replace("/", "_").replace("\\", "_")
        csv_file = out_dir / f"backtest_{dataset.symbol}_{safe_scenario}_{mode}.csv"
        trades_to_dataframe(trades).to_csv(csv_file, index=False)
        csv_path_str = str(csv_file)

    return BacktestResult(
        symbol=dataset.symbol,
        scenario=dataset.scenario,
        source_name=dataset.source_name,
        is_synthetic=dataset.is_synthetic,
        total_trades=total_trades,
        wins=wins,
        losses=losses,
        win_rate_pct=win_rate,
        gross_pnl_inr=gross_total,
        total_charges_inr=charges_total,
        total_slippage_inr=slippage_total,
        net_pnl_inr=net_total,
        max_drawdown_inr=max_dd,
        trades=trades,
        equity_curve=equity_df,
        exit_reason_counts=exit_counts,
        expired_signals=expired_signals,
        csv_path=csv_path_str,
    )
