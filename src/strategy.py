"""Signal generation, trade plan builder, entry-range expiry, and exit alert engine.

HARD RULES enforced here:
  - Signals use ONLY closed candles at or before `as_of` (no look-ahead).
  - If any required data is missing, NaN, incomplete, or stale -> NO TRADE + reason.
  - All thresholds come strictly from `config.yaml`.
  - No order placement, modification, or cancellation logic exists anywhere.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime
from typing import Any, Literal

import pandas as pd

from src.config import get_instrument_config
from src.indicators import (
    compute_opening_range,
    enrich_1m_and_5m_indicators,
    filter_closed_candles,
)
from src.models import (
    CheckResult,
    ExitAlert,
    MarketDataset,
    OpenPosition,
    SignalResult,
    StrikeMode,
    TradePlan,
)
from src.risk import check_account_risk, evaluate_position_risk


def select_strikes(
    spot_close: float,
    strike_step: int,
    direction: Literal["CALL", "PUT"],
    strike_mode: StrikeMode = "ATM",
) -> tuple[int, int]:
    """Return (atm_strike, selected_trade_strike)."""
    atm = int(round(spot_close / strike_step) * strike_step)
    if strike_mode == "ATM":
        return atm, atm
    if direction == "CALL":
        return atm, atm - strike_step
    return atm, atm + strike_step


def _latest_option_bar(
    option_chain_closed: pd.DataFrame,
    strike: int,
    option_type: str,
    target_ts: pd.Timestamp,
) -> pd.Series | None:
    """Fetch exact closed 1m option row matching (timestamp, strike, option_type)."""
    sub = option_chain_closed.loc[
        (option_chain_closed["timestamp"] == target_ts)
        & (option_chain_closed["strike"] == strike)
        & (option_chain_closed["option_type"] == option_type)
    ]
    if sub.empty:
        return None
    row = sub.iloc[-1]
    if pd.isna(row["close"]) or pd.isna(row["oi"]):
        return None
    return row


def list_available_expiries(option_chain: pd.DataFrame) -> list[str]:
    """Return sorted non-empty ISO expiry strings found in option_chain."""
    if option_chain.empty or "expiry" not in option_chain.columns:
        return []
    vals = (
        option_chain["expiry"]
        .dropna()
        .astype(str)
        .str.strip()
    )
    vals = vals.loc[(vals != "") & (vals.str.lower() != "nan") & (vals.str.lower() != "none")]
    return sorted(vals.unique().tolist())


def pick_default_expiry(available_expiries: list[str], trading_date: object) -> str | None:
    """Return the earliest expiry on or after `trading_date`, or None if none exist."""
    if not available_expiries:
        return None
    trade_iso = trading_date.isoformat() if hasattr(trading_date, "isoformat") else str(trading_date)
    upcoming = sorted(e for e in available_expiries if e >= trade_iso)
    return upcoming[0] if upcoming else None


def filter_option_chain_by_expiry(
    option_chain: pd.DataFrame,
    selected_expiry: str | None,
    trading_date: object,
) -> tuple[pd.DataFrame, str | None, str | None]:
    """Filter option_chain strictly to a single expiry.

    Returns (filtered_df, active_expiry, error_reason).
    Never mixes rows from different expiries; returns error_reason if expiry is missing.
    """
    if option_chain.empty:
        return option_chain.copy(), selected_expiry, "No closed 1m option chain candles available."
    if "expiry" not in option_chain.columns:
        return option_chain.iloc[0:0].copy(), None, "Option chain is missing required 'expiry' column."

    norm = option_chain.copy()
    norm["expiry"] = norm["expiry"].where(norm["expiry"].notna(), "").astype(str).str.strip()
    norm["expiry"] = norm["expiry"].replace({"nan": "", "None": ""})

    available = sorted(e for e in norm["expiry"].unique().tolist() if e)
    if not available:
        return norm.iloc[0:0].copy(), None, "Option chain has no valid expiry values."

    if selected_expiry is not None:
        exp = str(selected_expiry).strip()
        if not exp:
            return norm.iloc[0:0].copy(), None, "Selected option expiry is empty/missing."
        sub = norm.loc[norm["expiry"] == exp].copy()
        if sub.empty:
            return sub, exp, f"Selected option expiry '{exp}' is missing from option chain."
        return sub, exp, None

    # Default cleanly to the earliest expiry on or after trading_date
    chosen = pick_default_expiry(available, trading_date)
    if chosen is None:
        trade_iso = trading_date.isoformat() if hasattr(trading_date, "isoformat") else str(trading_date)
        return norm.iloc[0:0].copy(), None, f"No option expiry on or after {trade_iso} found (available: {available})."
    return norm.loc[norm["expiry"] == chosen].copy(), chosen, None


def _build_trade_plan(
    symbol: str,
    direction: Literal["CALL", "PUT"],
    atm_strike: int,
    trade_strike: int,
    strike_mode: StrikeMode,
    option_close: float,
    signal_time: datetime,
    cfg: dict[str, Any],
    expiry: str = "",
) -> TradePlan:
    """Construct trade plan with entry range, 12% stop, 2R target, and risk-capped lots."""
    inst = get_instrument_config(cfg, symbol)
    tp = cfg["trade_plan"]

    below_pct = float(tp["entry_range_below_pct"])
    above_pct = float(tp["entry_range_above_pct"])
    stop_pct = float(tp["stop_loss_pct"])
    rr = float(tp["reward_risk_ratio"])
    ref_mode = tp.get("risk_reference_price", "entry_high")

    entry_low = round(option_close * (1.0 - below_pct), 2)
    entry_high = round(option_close * (1.0 + above_pct), 2)
    ref_price = entry_high if ref_mode == "entry_high" else option_close

    risk_per_unit = round(ref_price * stop_pct, 2)
    stop_price = round(max(0.05, ref_price - risk_per_unit), 2)
    reward_per_unit = round(risk_per_unit * rr, 2)
    target_price = round(ref_price + reward_per_unit, 2)

    lot_size = int(inst["lot_size"])
    risk_breakdown = evaluate_position_risk(ref_price, stop_price, lot_size, cfg)

    return TradePlan(
        symbol=symbol,
        direction=direction,
        option_type="CE" if direction == "CALL" else "PE",
        strike=trade_strike,
        strike_mode=strike_mode,
        atm_strike=atm_strike,
        entry_low=entry_low,
        entry_high=entry_high,
        signal_option_close=round(option_close, 2),
        stop_price=stop_price,
        target_price=target_price,
        risk_per_unit=risk_per_unit,
        reward_per_unit=reward_per_unit,
        reward_risk_ratio=rr,
        lots=risk_breakdown.lots,
        lot_size=lot_size,
        quantity=risk_breakdown.quantity,
        risk_breakdown=risk_breakdown,
        expiry_day=str(inst["expiry_day"]),
        force_exit_time=str(cfg["session"]["force_exit_time"]),
        signal_time=signal_time,
        expiry=expiry,
        status="ACTIVE" if risk_breakdown.passed else "NONE",
        status_reason=risk_breakdown.reason,
    )


def evaluate_signal_expiry(
    plan: TradePlan,
    current_option_price: float,
    current_time: datetime,
    cfg: dict[str, Any],
) -> tuple[str, str]:
    """Check whether an active signal's entry range or validity window has expired."""
    tp = cfg["trade_plan"]
    max_minutes = tp.get("signal_validity_minutes")
    if max_minutes is not None:
        elapsed_min = (current_time - plan.signal_time).total_seconds() / 60.0
        if elapsed_min > float(max_minutes):
            return "EXPIRED", f"Signal older than {max_minutes} min ({elapsed_min:.1f} min elapsed)."

    if current_option_price > plan.entry_high:
        return (
            "EXPIRED",
            f"Option price Rs {current_option_price:.2f} moved above entry range high Rs {plan.entry_high:.2f}.",
        )
    if tp.get("expire_below_entry_low", True) and current_option_price < plan.entry_low:
        return (
            "EXPIRED",
            f"Option price Rs {current_option_price:.2f} dropped below entry range low Rs {plan.entry_low:.2f}.",
        )
    return "ACTIVE", "Price within entry range."


def check_exit_alert(
    position: OpenPosition,
    option_bar: pd.Series | None,
    latest_5m_bar: pd.Series | None,
    eval_time: datetime,
    cfg: dict[str, Any],
) -> ExitAlert | None:
    """Evaluate exit alerts for an open position: STOP, TARGET, 5m EMA reversal, TIME_EXIT.

    If both STOP and TARGET occur inside the same 1m candle, assumes STOP was hit first.
    """
    session = cfg["session"]
    force_exit_t = pd.Timestamp(session["force_exit_time"]).time()
    conservative_stop = bool(cfg["backtest"].get("conservative_same_candle_stop", True))

    bar_open = float(option_bar["open"]) if option_bar is not None and pd.notna(option_bar.get("open")) else None
    bar_high = float(option_bar["high"]) if option_bar is not None and pd.notna(option_bar["high"]) else None
    bar_low = float(option_bar["low"]) if option_bar is not None and pd.notna(option_bar["low"]) else None
    bar_close = float(option_bar["close"]) if option_bar is not None and pd.notna(option_bar["close"]) else None

    if bar_high is not None and bar_low is not None:
        hit_stop = bar_low <= position.stop_price
        hit_target = bar_high >= position.target_price
        if hit_stop:
            is_gap_down = bar_open is not None and bar_open < position.stop_price
            stop_exit_px = round(bar_open, 2) if is_gap_down else position.stop_price
            if hit_target and not conservative_stop and not is_gap_down:
                return ExitAlert(
                    reason="TARGET",
                    triggered_at=eval_time,
                    option_price=position.target_price,
                    detail="Target reached inside 1m candle.",
                )
            if is_gap_down:
                detail = (
                    f"Gap down below stop: 1m open Rs {bar_open:.2f} < stop Rs {position.stop_price:.2f}; "
                    f"exiting at open Rs {stop_exit_px:.2f}."
                )
            elif hit_target:
                detail = "Both stop and target occurred in the same 1m candle; assuming STOP hit first."
            else:
                detail = f"1m low Rs {bar_low:.2f} touched/broke stop Rs {position.stop_price:.2f}."
            return ExitAlert(
                reason="STOP",
                triggered_at=eval_time,
                option_price=stop_exit_px,
                detail=detail,
            )
        if hit_target:
            return ExitAlert(
                reason="TARGET",
                triggered_at=eval_time,
                option_price=position.target_price,
                detail=f"1m high Rs {bar_high:.2f} reached target Rs {position.target_price:.2f}.",
            )

    # Mandatory time exit
    if eval_time.time() >= force_exit_t:
        px = bar_close if bar_close is not None else position.entry_fill_price
        return ExitAlert(
            reason="TIME_EXIT",
            triggered_at=eval_time,
            option_price=px,
            detail=f"Reached mandatory exit time {session['force_exit_time']} IST.",
        )

    # Closed 5m EMA reversal exit
    if cfg["strategy"].get("exit_on_5m_ema_reversal", True) and latest_5m_bar is not None:
        ema_f = latest_5m_bar.get("ema_fast")
        ema_s = latest_5m_bar.get("ema_slow")
        if pd.notna(ema_f) and pd.notna(ema_s):
            px = bar_close if bar_close is not None else position.entry_fill_price
            if position.direction == "CALL" and float(ema_f) < float(ema_s):
                return ExitAlert(
                    reason="EMA_REVERSAL",
                    triggered_at=eval_time,
                    option_price=px,
                    detail=f"Closed 5m EMA{cfg['indicators']['ema_fast']} ({ema_f:.2f}) fell below EMA{cfg['indicators']['ema_slow']} ({ema_s:.2f}).",
                )
            if position.direction == "PUT" and float(ema_f) > float(ema_s):
                return ExitAlert(
                    reason="EMA_REVERSAL",
                    triggered_at=eval_time,
                    option_price=px,
                    detail=f"Closed 5m EMA{cfg['indicators']['ema_fast']} ({ema_f:.2f}) rose above EMA{cfg['indicators']['ema_slow']} ({ema_s:.2f}).",
                )

    return None


def _in_rsi_band(value: float, low: float, high: float, inclusive: bool) -> bool:
    if inclusive:
        return low <= value <= high
    return low < value < high


def _fmt(val: float | None, digits: int = 2, suffix: str = "") -> str:
    if val is None or pd.isna(val):
        return "MISSING"
    return f"{val:,.{digits}f}{suffix}"


def evaluate_signal(
    dataset: MarketDataset,
    as_of: pd.Timestamp,
    cfg: dict[str, Any],
    strike_mode: StrikeMode | None = None,
    trades_today: int = 0,
    realized_pnl_today: float = 0.0,
    open_positions: int = 0,
    selected_expiry: str | None = None,
) -> SignalResult:
    """Evaluate all CALL and PUT rules strictly using closed candles up to `as_of`."""
    inst = get_instrument_config(cfg, dataset.symbol)
    step = int(inst["strike_step"])
    mode: StrikeMode = strike_mode or cfg["strategy"]["default_strike_mode"]
    strat = cfg["strategy"]
    ind_cfg = cfg["indicators"]
    session = cfg["session"]
    max_stale_sec = float(cfg["data"]["max_staleness_seconds"])
    lookback_min = int(strat["oi_lookback_minutes"])
    ema_fast_n = int(ind_cfg["ema_fast"])
    ema_slow_n = int(ind_cfg["ema_slow"])
    rsi_n = int(ind_cfg["rsi_period"])
    vol_n = int(ind_cfg["volume_sma_period"])
    min_vol_ratio = float(strat["min_volume_ratio"])
    max_vix = float(strat["max_vix"])
    rsi_inc = bool(strat.get("rsi_inclusive", True))

    as_of_ts = pd.Timestamp(as_of)
    if as_of_ts.tzinfo is None:
        as_of_ts = as_of_ts.tz_localize(cfg["app"]["timezone"])
    else:
        as_of_ts = as_of_ts.tz_convert(cfg["app"]["timezone"])

    # Strictly filter all feeds to closed candles only (zero look-ahead)
    idx_1m = filter_closed_candles(dataset.index_candles, as_of_ts, timeframe_minutes=1)
    fut_1m_raw = filter_closed_candles(dataset.futures_candles, as_of_ts, timeframe_minutes=1)
    opt_1m = filter_closed_candles(dataset.option_chain, as_of_ts, timeframe_minutes=1)
    vix_1m = filter_closed_candles(dataset.vix_candles, as_of_ts, timeframe_minutes=1)

    data_issues: list[str] = []

    if idx_1m.empty:
        data_issues.append("No closed 1m index candles available.")
    if fut_1m_raw.empty:
        data_issues.append("No closed 1m futures candles available.")
    if vix_1m.empty:
        data_issues.append("No closed India VIX data available.")

    # Strict single-expiry filtering on option chain (prevents mixing expiries)
    opt_1m, active_expiry, expiry_err = filter_option_chain_by_expiry(
        opt_1m,
        selected_expiry=selected_expiry,
        trading_date=as_of_ts.date(),
    )
    if expiry_err is not None:
        data_issues.append(expiry_err)

    # Stale timestamp checks
    latest_idx_ts = idx_1m["timestamp"].max() if not idx_1m.empty else None
    latest_fut_ts = fut_1m_raw["timestamp"].max() if not fut_1m_raw.empty else None
    latest_opt_ts = opt_1m["timestamp"].max() if not opt_1m.empty else None

    for label, ts in (("Index", latest_idx_ts), ("Futures", latest_fut_ts), ("Options", latest_opt_ts)):
        if ts is not None:
            close_ts = ts + pd.Timedelta(minutes=1)
            age_sec = (as_of_ts - close_ts).total_seconds()
            if age_sec > max_stale_sec:
                data_issues.append(
                    f"{label} data is stale: latest closed bar {ts.strftime('%H:%M')} is {age_sec:.0f}s old (limit {max_stale_sec:.0f}s)."
                )

    # Check alignment between index and futures latest bar
    target_ts = latest_idx_ts
    if latest_idx_ts is not None and latest_fut_ts is not None and latest_idx_ts != latest_fut_ts:
        data_issues.append(
            f"Index ({latest_idx_ts.strftime('%H:%M')}) and Futures ({latest_fut_ts.strftime('%H:%M')}) latest closed bars do not match."
        )
        target_ts = min(latest_idx_ts, latest_fut_ts)

    # Build enriched 1m and complete 5m indicators
    fut_1m, fut_5m = enrich_1m_and_5m_indicators(idx_1m, fut_1m_raw, cfg, as_of=as_of_ts)

    # Extract latest closed values safely
    trading_date = as_of_ts.date()
    latest_idx_bar = idx_1m.loc[idx_1m["timestamp"] == target_ts].iloc[-1] if (target_ts is not None and not idx_1m.loc[idx_1m["timestamp"] == target_ts].empty) else None
    latest_fut_bar = fut_1m.loc[fut_1m["timestamp"] == target_ts].iloc[-1] if (target_ts is not None and not fut_1m.loc[fut_1m["timestamp"] == target_ts].empty) else None
    latest_5m_bar = fut_5m.iloc[-1] if not fut_5m.empty else None
    latest_5m_ts = latest_5m_bar["timestamp"] if latest_5m_bar is not None else None

    # Validate 5m completeness & freshness (latest closed 5m bar must not be stale due to missing gap bars!)
    tf_min = int(ind_cfg["direction_timeframe_minutes"])
    expected_latest_5m_close = as_of_ts.floor(f"{tf_min}min")
    # Anchor floor relative to market_open (09:15 aligns with 5min grid since 15 % 5 == 0)
    if latest_5m_ts is None:
        data_issues.append("No complete closed 5m futures candles available.")
    else:
        bar_close_5m = latest_5m_ts + pd.Timedelta(minutes=tf_min)
        gap_min = (as_of_ts - bar_close_5m).total_seconds() / 60.0
        # Wait: a complete 5m bar closing at 09:35 is still fresh at 09:39 (gap = 4 min).
        # If gap >= 5 min, the expected 5m bar is missing (e.g., dropped 1m candles)!
        if gap_min >= tf_min and as_of_ts.time() > pd.Timestamp(session["opening_range_end"]).time():
            data_issues.append(
                f"Latest complete 5m candle ({latest_5m_ts.strftime('%H:%M')}) is missing recent bar(s) — gap of {gap_min:.1f} min."
            )

    # Opening range (index or futures per config)
    or_source_df = fut_1m if ind_cfg.get("opening_range_source", "index") == "futures" else idx_1m
    orh, orl, or_complete, or_count = compute_opening_range(
        or_source_df,
        trading_date=trading_date,
        or_start=session["opening_range_start"],
        or_end=session["opening_range_end"],
    )
    if not or_complete:
        data_issues.append(
            f"Opening range {session['opening_range_start']}-{session['opening_range_end']} incomplete ({or_count} bars)."
        )

    # Spot & strike calculation
    spot_close = float(latest_idx_bar["close"]) if latest_idx_bar is not None and pd.notna(latest_idx_bar["close"]) else None
    if spot_close is None:
        data_issues.append("Latest 1m index close is missing/NaN.")

    # Latest India VIX
    vix_row = vix_1m.loc[vix_1m["timestamp"] == target_ts] if target_ts is not None else pd.DataFrame()
    vix_val: float | None = None
    if vix_row.empty or pd.isna(vix_row.iloc[-1]["close"]):
        data_issues.append("India VIX value is missing/NaN for latest closed candle.")
    else:
        vix_val = float(vix_row.iloc[-1]["close"])

    # 5m indicator values
    c5_close = float(latest_5m_bar["close"]) if latest_5m_bar is not None and pd.notna(latest_5m_bar["close"]) else None
    c5_vwap = float(latest_5m_bar["vwap"]) if latest_5m_bar is not None and pd.notna(latest_5m_bar["vwap"]) else None
    c5_ema_f = float(latest_5m_bar["ema_fast"]) if latest_5m_bar is not None and pd.notna(latest_5m_bar["ema_fast"]) else None
    c5_ema_s = float(latest_5m_bar["ema_slow"]) if latest_5m_bar is not None and pd.notna(latest_5m_bar["ema_slow"]) else None
    c5_rsi = float(latest_5m_bar["rsi"]) if latest_5m_bar is not None and pd.notna(latest_5m_bar["rsi"]) else None

    if c5_ema_s is None:
        data_issues.append(
            f"Insufficient complete 5m bars for EMA{ema_slow_n} (have {len(fut_5m)} complete 5m bars)."
        )
    if c5_rsi is None:
        data_issues.append(
            f"Insufficient complete 5m bars for RSI({rsi_n}) (have {len(fut_5m)} complete 5m bars)."
        )
    if c5_vwap is None:
        data_issues.append("5m futures VWAP is missing/NaN (check futures volume).")

    # 1m futures volume values
    f1_vol = float(latest_fut_bar["volume"]) if latest_fut_bar is not None and pd.notna(latest_fut_bar["volume"]) else None
    f1_vol_avg = float(latest_fut_bar["vol_avg"]) if latest_fut_bar is not None and pd.notna(latest_fut_bar["vol_avg"]) else None
    f1_vol_ratio = float(latest_fut_bar["vol_ratio"]) if latest_fut_bar is not None and pd.notna(latest_fut_bar["vol_ratio"]) else None
    if f1_vol_ratio is None:
        data_issues.append(f"Insufficient 1m futures volume history for {vol_n}-bar average.")

    # Option lookups (now and `lookback_min` minutes ago)
    prev_ts = target_ts - pd.Timedelta(minutes=lookback_min) if target_ts is not None else None

    call_atm = call_strike = put_atm = put_strike = None
    ce_now = ce_prev = pe_now = pe_prev = None
    pe_atm_now = pe_atm_prev = pe_dn_now = pe_dn_prev = None
    ce_atm_now = ce_atm_prev = ce_up_now = ce_up_prev = None

    if spot_close is not None and target_ts is not None and prev_ts is not None:
        call_atm, call_strike = select_strikes(spot_close, step, "CALL", mode)
        put_atm, put_strike = select_strikes(spot_close, step, "PUT", mode)

        # Check 6 (CALL): selected CE strike premium & OI rising vs 5m ago
        ce_now = _latest_option_bar(opt_1m, call_strike, "CE", target_ts)
        ce_prev = _latest_option_bar(opt_1m, call_strike, "CE", prev_ts)
        # Check 7 (CALL): PE OI rising at ATM and ATM - step
        pe_atm_now = _latest_option_bar(opt_1m, call_atm, "PE", target_ts)
        pe_atm_prev = _latest_option_bar(opt_1m, call_atm, "PE", prev_ts)
        pe_dn_now = _latest_option_bar(opt_1m, call_atm - step, "PE", target_ts)
        pe_dn_prev = _latest_option_bar(opt_1m, call_atm - step, "PE", prev_ts)

        # Check 6 (PUT): selected PE strike premium & OI rising vs 5m ago
        pe_now = _latest_option_bar(opt_1m, put_strike, "PE", target_ts)
        pe_prev = _latest_option_bar(opt_1m, put_strike, "PE", prev_ts)
        # Check 7 (PUT): CE OI rising at ATM and ATM + step
        ce_atm_now = _latest_option_bar(opt_1m, put_atm, "CE", target_ts)
        ce_atm_prev = _latest_option_bar(opt_1m, put_atm, "CE", prev_ts)
        ce_up_now = _latest_option_bar(opt_1m, put_atm + step, "CE", target_ts)
        ce_up_prev = _latest_option_bar(opt_1m, put_atm + step, "CE", prev_ts)

        missing_opt_labels = []
        for label, row in (
            (f"{call_strike} CE (now)", ce_now),
            (f"{call_strike} CE (-{lookback_min}m)", ce_prev),
            (f"{call_atm} PE (now)", pe_atm_now),
            (f"{call_atm} PE (-{lookback_min}m)", pe_atm_prev),
            (f"{call_atm - step} PE (now)", pe_dn_now),
            (f"{call_atm - step} PE (-{lookback_min}m)", pe_dn_prev),
            (f"{put_strike} PE (now)", pe_now),
            (f"{put_strike} PE (-{lookback_min}m)", pe_prev),
            (f"{put_atm + step} CE (now)", ce_up_now),
            (f"{put_atm + step} CE (-{lookback_min}m)", ce_up_prev),
        ):
            if row is None:
                missing_opt_labels.append(label)
        if missing_opt_labels:
            data_issues.append("Missing option data: " + ", ".join(missing_opt_labels[:6]) + ("..." if len(missing_opt_labels) > 6 else ""))

    # Pre-build provisional trade plans to test 1-lot Rs 1000 cap AND remaining daily loss budget (Check 9)
    call_plan: TradePlan | None = None
    put_plan: TradePlan | None = None
    if ce_now is not None and call_atm is not None and call_strike is not None:
        call_plan = _build_trade_plan(
            dataset.symbol,
            "CALL",
            call_atm,
            call_strike,
            mode,
            float(ce_now["close"]),
            as_of_ts.to_pydatetime(),
            cfg,
            expiry=active_expiry or "",
        )
    if pe_now is not None and put_atm is not None and put_strike is not None:
        put_plan = _build_trade_plan(
            dataset.symbol,
            "PUT",
            put_atm,
            put_strike,
            mode,
            float(pe_now["close"]),
            as_of_ts.to_pydatetime(),
            cfg,
            expiry=active_expiry or "",
        )

    # Check account risk SEPARATELY for CALL and PUT including each proposed trade's max loss
    call_proposed_loss = call_plan.risk_breakdown.total_max_loss_inr if call_plan is not None else 0.0
    put_proposed_loss = put_plan.risk_breakdown.total_max_loss_inr if put_plan is not None else 0.0

    call_acct_ok, call_acct_failures = check_account_risk(
        as_of_ts.to_pydatetime(),
        trades_today=trades_today,
        realized_pnl_today=realized_pnl_today,
        open_positions=open_positions,
        cfg=cfg,
        proposed_trade_max_loss_inr=call_proposed_loss,
    )
    put_acct_ok, put_acct_failures = check_account_risk(
        as_of_ts.to_pydatetime(),
        trades_today=trades_today,
        realized_pnl_today=realized_pnl_today,
        open_positions=open_positions,
        cfg=cfg,
        proposed_trade_max_loss_inr=put_proposed_loss,
    )

    # --- CALL CHECKS (1-9) ---
    rsi_c_min, rsi_c_max = float(strat["rsi_call_min"]), float(strat["rsi_call_max"])
    rsi_p_min, rsi_p_max = float(strat["rsi_put_min"]), float(strat["rsi_put_max"])

    c1 = c5_close is not None and c5_vwap is not None and c5_close > c5_vwap
    c2 = c5_ema_f is not None and c5_ema_s is not None and c5_ema_f > c5_ema_s
    c3 = c5_rsi is not None and _in_rsi_band(c5_rsi, rsi_c_min, rsi_c_max, rsi_inc)
    c4 = spot_close is not None and orh is not None and or_complete and spot_close > orh
    c5 = f1_vol_ratio is not None and f1_vol_ratio >= min_vol_ratio
    c6 = (
        ce_now is not None
        and ce_prev is not None
        and float(ce_now["close"]) > float(ce_prev["close"])
        and float(ce_now["oi"]) > float(ce_prev["oi"])
    )
    c7 = (
        pe_atm_now is not None
        and pe_atm_prev is not None
        and pe_dn_now is not None
        and pe_dn_prev is not None
        and float(pe_atm_now["oi"]) > float(pe_atm_prev["oi"])
        and float(pe_dn_now["oi"]) > float(pe_dn_prev["oi"])
    )
    c8 = vix_val is not None and vix_val < max_vix
    call_risk_ok = call_acct_ok and (call_plan is not None and call_plan.risk_breakdown.passed)
    call_risk_msgs = list(call_acct_failures)
    if call_plan is None:
        call_risk_msgs.append("Missing CE premium for lot sizing.")
    elif not call_plan.risk_breakdown.passed:
        call_risk_msgs.append(call_plan.risk_breakdown.reason)

    call_checks = [
        CheckResult(1, "5m Close > VWAP", "CALL", c1, f"{_fmt(c5_close)} vs VWAP {_fmt(c5_vwap)}", "close > VWAP", "Uses 5m futures close vs futures VWAP"),
        CheckResult(2, f"5m EMA{ema_fast_n} > EMA{ema_slow_n}", "CALL", c2, f"{_fmt(c5_ema_f)} vs {_fmt(c5_ema_s)}", f"EMA{ema_fast_n} > EMA{ema_slow_n}"),
        CheckResult(3, f"5m RSI({rsi_n}) in {rsi_c_min:g}-{rsi_c_max:g}", "CALL", c3, _fmt(c5_rsi), f"{rsi_c_min:g} {'<=' if rsi_inc else '<'} RSI {'<=' if rsi_inc else '<'} {rsi_c_max:g}"),
        CheckResult(4, "1m Close > Opening Range High", "CALL", c4, f"{_fmt(spot_close)} vs ORH {_fmt(orh)}", "1m close > ORH", f"OR bars: {or_count}"),
        CheckResult(5, f"1m Futures Vol >= {min_vol_ratio:g}x avg", "CALL", c5, f"{_fmt(f1_vol_ratio, 2, 'x')} ({_fmt(f1_vol, 0)} / {_fmt(f1_vol_avg, 0)})", f">= {min_vol_ratio:g}x ({vol_n}-bar avg)"),
        CheckResult(
            6,
            f"Call prem & OI > {lookback_min}m ago",
            "CALL",
            c6,
            (
                f"Prem {_fmt(float(ce_now['close']) if ce_now is not None else None)} "
                f"(was {_fmt(float(ce_prev['close']) if ce_prev is not None else None)}), "
                f"OI {_fmt(float(ce_now['oi']) if ce_now is not None else None, 0)} "
                f"(was {_fmt(float(ce_prev['oi']) if ce_prev is not None else None, 0)})"
            ),
            f"Both higher than {lookback_min}m ago",
            f"Strike {call_strike} CE ({mode})" if call_strike else "Strike unavailable",
        ),
        CheckResult(
            7,
            "Put OI rising at ATM & ATM-1",
            "CALL",
            c7,
            (
                f"{call_atm} PE: {_fmt(float(pe_atm_now['oi']) - float(pe_atm_prev['oi']) if pe_atm_now is not None and pe_atm_prev is not None else None, 0)}, "
                f"{call_atm - step if call_atm else 'NA'} PE: {_fmt(float(pe_dn_now['oi']) - float(pe_dn_prev['oi']) if pe_dn_now is not None and pe_dn_prev is not None else None, 0)}"
            ),
            f"Both > 0 vs {lookback_min}m ago",
            "OI and volume clues (not buyer identity)",
        ),
        CheckResult(8, f"India VIX < {max_vix:g}", "CALL", c8, _fmt(vix_val), f"< {max_vix:g}"),
        CheckResult(
            9,
            "Risk check passes",
            "CALL",
            call_risk_ok,
            f"1-lot loss Rs {call_plan.risk_breakdown.one_lot_total_loss_inr:,.2f}" if call_plan else "MISSING",
            f"<= Rs {cfg['risk']['max_loss_per_trade_inr']:,.0f}, window/limits OK",
            "; ".join(call_risk_msgs) if call_risk_msgs else (call_plan.risk_breakdown.reason if call_plan else ""),
        ),
    ]

    # --- PUT CHECKS (1-9, mirror) ---
    p1 = c5_close is not None and c5_vwap is not None and c5_close < c5_vwap
    p2 = c5_ema_f is not None and c5_ema_s is not None and c5_ema_f < c5_ema_s
    p3 = c5_rsi is not None and _in_rsi_band(c5_rsi, rsi_p_min, rsi_p_max, rsi_inc)
    p4 = spot_close is not None and orl is not None and or_complete and spot_close < orl
    p5 = f1_vol_ratio is not None and f1_vol_ratio >= min_vol_ratio
    p6 = (
        pe_now is not None
        and pe_prev is not None
        and float(pe_now["close"]) > float(pe_prev["close"])
        and float(pe_now["oi"]) > float(pe_prev["oi"])
    )
    p7 = (
        ce_atm_now is not None
        and ce_atm_prev is not None
        and ce_up_now is not None
        and ce_up_prev is not None
        and float(ce_atm_now["oi"]) > float(ce_atm_prev["oi"])
        and float(ce_up_now["oi"]) > float(ce_up_prev["oi"])
    )
    p8 = vix_val is not None and vix_val < max_vix
    put_risk_ok = put_acct_ok and (put_plan is not None and put_plan.risk_breakdown.passed)
    put_risk_msgs = list(put_acct_failures)
    if put_plan is None:
        put_risk_msgs.append("Missing PE premium for lot sizing.")
    elif not put_plan.risk_breakdown.passed:
        put_risk_msgs.append(put_plan.risk_breakdown.reason)

    put_checks = [
        CheckResult(1, "5m Close < VWAP", "PUT", p1, f"{_fmt(c5_close)} vs VWAP {_fmt(c5_vwap)}", "close < VWAP", "Uses 5m futures close vs futures VWAP"),
        CheckResult(2, f"5m EMA{ema_fast_n} < EMA{ema_slow_n}", "PUT", p2, f"{_fmt(c5_ema_f)} vs {_fmt(c5_ema_s)}", f"EMA{ema_fast_n} < EMA{ema_slow_n}"),
        CheckResult(3, f"5m RSI({rsi_n}) in {rsi_p_min:g}-{rsi_p_max:g}", "PUT", p3, _fmt(c5_rsi), f"{rsi_p_min:g} {'<=' if rsi_inc else '<'} RSI {'<=' if rsi_inc else '<'} {rsi_p_max:g}"),
        CheckResult(4, "1m Close < Opening Range Low", "PUT", p4, f"{_fmt(spot_close)} vs ORL {_fmt(orl)}", "1m close < ORL", f"OR bars: {or_count}"),
        CheckResult(5, f"1m Futures Vol >= {min_vol_ratio:g}x avg", "PUT", p5, f"{_fmt(f1_vol_ratio, 2, 'x')} ({_fmt(f1_vol, 0)} / {_fmt(f1_vol_avg, 0)})", f">= {min_vol_ratio:g}x ({vol_n}-bar avg)"),
        CheckResult(
            6,
            f"Put prem & OI > {lookback_min}m ago",
            "PUT",
            p6,
            (
                f"Prem {_fmt(float(pe_now['close']) if pe_now is not None else None)} "
                f"(was {_fmt(float(pe_prev['close']) if pe_prev is not None else None)}), "
                f"OI {_fmt(float(pe_now['oi']) if pe_now is not None else None, 0)} "
                f"(was {_fmt(float(pe_prev['oi']) if pe_prev is not None else None, 0)})"
            ),
            f"Both higher than {lookback_min}m ago",
            f"Strike {put_strike} PE ({mode})" if put_strike else "Strike unavailable",
        ),
        CheckResult(
            7,
            "Call OI rising at ATM & ATM+1",
            "PUT",
            p7,
            (
                f"{put_atm} CE: {_fmt(float(ce_atm_now['oi']) - float(ce_atm_prev['oi']) if ce_atm_now is not None and ce_atm_prev is not None else None, 0)}, "
                f"{put_atm + step if put_atm else 'NA'} CE: {_fmt(float(ce_up_now['oi']) - float(ce_up_prev['oi']) if ce_up_now is not None and ce_up_prev is not None else None, 0)}"
            ),
            f"Both > 0 vs {lookback_min}m ago",
            "OI and volume clues (not buyer identity)",
        ),
        CheckResult(8, f"India VIX < {max_vix:g}", "PUT", p8, _fmt(vix_val), f"< {max_vix:g}"),
        CheckResult(
            9,
            "Risk check passes",
            "PUT",
            put_risk_ok,
            f"1-lot loss Rs {put_plan.risk_breakdown.one_lot_total_loss_inr:,.2f}" if put_plan else "MISSING",
            f"<= Rs {cfg['risk']['max_loss_per_trade_inr']:,.0f}, window/limits OK",
            "; ".join(put_risk_msgs) if put_risk_msgs else (put_plan.risk_breakdown.reason if put_plan else ""),
        ),
    ]

    # OI and volume clues summary (never claim buyer identity!)
    oi_clues: dict[str, object] = {
        "label": "OI and volume clues",
        "lookback_minutes": lookback_min,
        "futures_vol_ratio": round(f1_vol_ratio, 2) if f1_vol_ratio is not None else None,
        "call_strike": call_strike,
        "put_strike": put_strike,
        "atm_strike": call_atm,
        "ce_atm_oi_change": float(ce_atm_now["oi"]) - float(ce_atm_prev["oi"]) if ce_atm_now is not None and ce_atm_prev is not None else None,
        "ce_up_oi_change": float(ce_up_now["oi"]) - float(ce_up_prev["oi"]) if ce_up_now is not None and ce_up_prev is not None else None,
        "pe_atm_oi_change": float(pe_atm_now["oi"]) - float(pe_atm_prev["oi"]) if pe_atm_now is not None and pe_atm_prev is not None else None,
        "pe_dn_oi_change": float(pe_dn_now["oi"]) - float(pe_dn_prev["oi"]) if pe_dn_now is not None and pe_dn_prev is not None else None,
        "ce_selected_prem_change": float(ce_now["close"]) - float(ce_prev["close"]) if ce_now is not None and ce_prev is not None else None,
        "pe_selected_prem_change": float(pe_now["close"]) - float(pe_prev["close"]) if pe_now is not None and pe_prev is not None else None,
    }

    snapshot: dict[str, object] = {
        "spot_close": spot_close,
        "futures_close": float(latest_fut_bar["close"]) if latest_fut_bar is not None and pd.notna(latest_fut_bar["close"]) else None,
        "vwap": c5_vwap,
        "ema_fast_5m": c5_ema_f,
        "ema_slow_5m": c5_ema_s,
        "rsi_5m": c5_rsi,
        "orh": orh,
        "orl": orl,
        "or_complete": or_complete,
        "vix": vix_val,
        "vol_ratio_1m": f1_vol_ratio,
        "fut_1m_closed_count": len(fut_1m),
        "fut_5m_closed_count": len(fut_5m),
    }

    # Decide final signal: ANY missing/stale data issue immediately forces NO TRADE
    if data_issues:
        return SignalResult(
            as_of=as_of_ts.to_pydatetime(),
            latest_closed_1m=target_ts.to_pydatetime() if target_ts is not None else None,
            latest_closed_5m=latest_5m_ts.to_pydatetime() if latest_5m_ts is not None else None,
            symbol=dataset.symbol,
            signal="NO TRADE",
            signal_status="NONE",
            reasons=data_issues,
            data_issues=data_issues,
            call_checks=call_checks,
            put_checks=put_checks,
            trade_plan=None,
            selected_expiry=active_expiry,
            oi_volume_clues=oi_clues,
            snapshot=snapshot,
        )

    call_all_pass = all(ch.passed for ch in call_checks)
    put_all_pass = all(ch.passed for ch in put_checks)

    if call_all_pass and not put_all_pass and call_plan is not None:
        return SignalResult(
            as_of=as_of_ts.to_pydatetime(),
            latest_closed_1m=target_ts.to_pydatetime() if target_ts is not None else None,
            latest_closed_5m=latest_5m_ts.to_pydatetime() if latest_5m_ts is not None else None,
            symbol=dataset.symbol,
            signal="CALL",
            signal_status="ACTIVE",
            reasons=["All 9 CALL checks passed on closed candles."],
            data_issues=[],
            call_checks=call_checks,
            put_checks=put_checks,
            trade_plan=call_plan,
            selected_expiry=active_expiry,
            oi_volume_clues=oi_clues,
            snapshot=snapshot,
        )

    if put_all_pass and not call_all_pass and put_plan is not None:
        return SignalResult(
            as_of=as_of_ts.to_pydatetime(),
            latest_closed_1m=target_ts.to_pydatetime() if target_ts is not None else None,
            latest_closed_5m=latest_5m_ts.to_pydatetime() if latest_5m_ts is not None else None,
            symbol=dataset.symbol,
            signal="PUT",
            signal_status="ACTIVE",
            reasons=["All 9 PUT checks passed on closed candles."],
            data_issues=[],
            call_checks=call_checks,
            put_checks=put_checks,
            trade_plan=put_plan,
            selected_expiry=active_expiry,
            oi_volume_clues=oi_clues,
            snapshot=snapshot,
        )

    # Otherwise NO TRADE with concise summary of why
    call_fails = [f"C{ch.number}: {ch.name}" for ch in call_checks if not ch.passed]
    put_fails = [f"P{ch.number}: {ch.name}" for ch in put_checks if not ch.passed]
    reasons = [
        f"CALL failed {len(call_fails)}/9 ({', '.join(call_fails[:4])}{'...' if len(call_fails) > 4 else ''}).",
        f"PUT failed {len(put_fails)}/9 ({', '.join(put_fails[:4])}{'...' if len(put_fails) > 4 else ''}).",
    ]
    return SignalResult(
        as_of=as_of_ts.to_pydatetime(),
        latest_closed_1m=target_ts.to_pydatetime() if target_ts is not None else None,
        latest_closed_5m=latest_5m_ts.to_pydatetime() if latest_5m_ts is not None else None,
        symbol=dataset.symbol,
        signal="NO TRADE",
        signal_status="NONE",
        reasons=reasons,
        data_issues=[],
        call_checks=call_checks,
        put_checks=put_checks,
        trade_plan=None,
        selected_expiry=active_expiry,
        oi_volume_clues=oi_clues,
        snapshot=snapshot,
    )


class SignalTracker:
    """Locks the first valid signal until it expires and prevents re-signaling
    the same direction until its conditions have failed at least once.

    Guarantees:
      - Strike, entry range, stop, target, and original signal_time stay frozen while ACTIVE.
      - Once expired, keeps displaying the expired plan with status='EXPIRED'.
      - Does NOT issue a new signal in the same direction until raw conditions fail >= 1 time.
      - Uses strictly closed candles (zero look-ahead bias).
    """

    def __init__(self) -> None:
        self.locked_plan: TradePlan | None = None
        self.locked_status: Literal["ACTIVE", "EXPIRED", "NONE"] = "NONE"
        self.cooldown_direction: Literal["CALL", "PUT"] | None = None
        self.saw_failure_since_signal: bool = False

    def reset(self) -> None:
        self.locked_plan = None
        self.locked_status = "NONE"
        self.cooldown_direction = None
        self.saw_failure_since_signal = False

    def _current_option_close(
        self,
        dataset: MarketDataset,
        as_of_ts: pd.Timestamp,
        plan: TradePlan,
        selected_expiry: str | None,
    ) -> float | None:
        opt_closed = filter_closed_candles(dataset.option_chain, as_of_ts, timeframe_minutes=1)
        exp_to_use = plan.expiry or selected_expiry
        opt_exp, _, err = filter_option_chain_by_expiry(opt_closed, exp_to_use, as_of_ts.date())
        if err is not None or opt_exp.empty:
            return None
        target_ts = as_of_ts - pd.Timedelta(minutes=1)
        bar = _latest_option_bar(opt_exp, plan.strike, plan.option_type, target_ts)
        if bar is None:
            return None
        return float(bar["close"])

    def step(
        self,
        dataset: MarketDataset,
        as_of: pd.Timestamp,
        cfg: dict[str, Any],
        strike_mode: StrikeMode | None = None,
        trades_today: int = 0,
        realized_pnl_today: float = 0.0,
        open_positions: int = 0,
        selected_expiry: str | None = None,
    ) -> SignalResult:
        """Advance signal lock state by one closed-candle timestamp `as_of`."""
        raw = evaluate_signal(
            dataset=dataset,
            as_of=as_of,
            cfg=cfg,
            strike_mode=strike_mode,
            trades_today=trades_today,
            realized_pnl_today=realized_pnl_today,
            open_positions=open_positions,
            selected_expiry=selected_expiry,
        )

        as_of_ts = pd.Timestamp(as_of)
        if as_of_ts.tzinfo is None:
            as_of_ts = as_of_ts.tz_localize(cfg["app"]["timezone"])
        else:
            as_of_ts = as_of_ts.tz_convert(cfg["app"]["timezone"])

        raw_call_ok = (not raw.data_issues) and all(c.passed for c in raw.call_checks)
        raw_put_ok = (not raw.data_issues) and all(c.passed for c in raw.put_checks)

        # Track whether conditions for the locked/cooldown direction failed at least once
        if self.cooldown_direction == "CALL" and not raw_call_ok:
            self.saw_failure_since_signal = True
            if self.locked_status != "ACTIVE":
                self.cooldown_direction = None
        elif self.cooldown_direction == "PUT" and not raw_put_ok:
            self.saw_failure_since_signal = True
            if self.locked_status != "ACTIVE":
                self.cooldown_direction = None

        # 1) If a locked signal is currently ACTIVE, keep its strike/entry/time frozen until expiry
        if self.locked_plan is not None and self.locked_status == "ACTIVE":
            curr_px = self._current_option_close(dataset, as_of_ts, self.locked_plan, selected_expiry)
            if raw.data_issues:
                expired_reason = "Data missing/stale: " + "; ".join(raw.data_issues[:2])
                new_status = "EXPIRED"
            elif curr_px is None:
                expired_reason = f"Option data unavailable for locked strike {self.locked_plan.strike} {self.locked_plan.option_type}."
                new_status = "EXPIRED"
            else:
                new_status, expired_reason = evaluate_signal_expiry(
                    self.locked_plan, curr_px, as_of_ts.to_pydatetime(), cfg
                )

            if new_status == "ACTIVE":
                return replace(
                    raw,
                    signal=self.locked_plan.direction,
                    signal_status="ACTIVE",
                    trade_plan=replace(self.locked_plan, status="ACTIVE", status_reason=expired_reason),
                    reasons=[
                        f"LOCKED ACTIVE {self.locked_plan.direction} signal from "
                        f"{self.locked_plan.signal_time.strftime('%H:%M')} IST — "
                        f"strike {self.locked_plan.strike} {self.locked_plan.option_type}, "
                        f"entry Rs {self.locked_plan.entry_low:.2f}-{self.locked_plan.entry_high:.2f}."
                    ],
                )

            # Transition ACTIVE -> EXPIRED
            self.locked_status = "EXPIRED"
            self.locked_plan = replace(self.locked_plan, status="EXPIRED", status_reason=expired_reason)
            if self.saw_failure_since_signal:
                self.cooldown_direction = None
            return replace(
                raw,
                signal="NO TRADE",
                signal_status="EXPIRED",
                trade_plan=self.locked_plan,
                reasons=[f"Previous {self.locked_plan.direction} signal EXPIRED: {expired_reason}"],
            )

        # 2) If raw emits a fresh signal, honor same-direction cooldown
        if raw.signal in ("CALL", "PUT") and raw.trade_plan is not None:
            if self.cooldown_direction == raw.signal:
                expired_plan = self.locked_plan
                return replace(
                    raw,
                    signal="NO TRADE",
                    signal_status="EXPIRED" if expired_plan is not None else "NONE",
                    trade_plan=expired_plan,
                    reasons=[
                        f"{raw.signal} signal suppressed: waiting for conditions to fail at least once "
                        f"after prior {raw.signal} signal before issuing a new one."
                    ],
                )

            # Lock this brand-new signal!
            self.locked_plan = replace(raw.trade_plan, status="ACTIVE", status_reason="Locked at signal trigger.")
            self.locked_status = "ACTIVE"
            self.cooldown_direction = raw.signal
            self.saw_failure_since_signal = False
            return replace(
                raw,
                signal=raw.signal,
                signal_status="ACTIVE",
                trade_plan=self.locked_plan,
            )

        # 3) No fresh signal; if last locked signal is EXPIRED and still in same-day view, keep showing EXPIRED
        if self.locked_plan is not None and self.locked_status == "EXPIRED":
            return replace(
                raw,
                signal="NO TRADE",
                signal_status="EXPIRED",
                trade_plan=self.locked_plan,
                reasons=[f"Prior {self.locked_plan.direction} signal EXPIRED: {self.locked_plan.status_reason}"] + raw.reasons,
            )

        return raw
