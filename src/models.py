"""Data models for candles, checks, signals, trade plans, positions, and backtest results."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

import pandas as pd

SignalDirection = Literal["CALL", "PUT", "NO TRADE"]
SignalStatus = Literal["ACTIVE", "EXPIRED", "NONE"]
OptionType = Literal["CE", "PE"]
StrikeMode = Literal["ATM", "ITM1"]


@dataclass(frozen=True)
class MarketDataset:
    """Container for read-only intraday market data returned by any DataSource.

    Timestamp convention:
        Every `timestamp` column holds timezone-aware IST candle START times.
        A 1m candle stamped 09:15 covers [09:15:00, 09:16:00) and is closed at 09:16:00.

    Required DataFrame columns:
        index_candles:   timestamp, open, high, low, close
        futures_candles: timestamp, open, high, low, close, volume
        option_chain:    timestamp, expiry, strike, option_type ('CE'|'PE'),
                         open, high, low, close, volume, oi
        vix_candles:     timestamp, close
    """

    symbol: str
    source_name: str
    scenario: str
    is_synthetic: bool
    index_candles: pd.DataFrame
    futures_candles: pd.DataFrame
    option_chain: pd.DataFrame
    vix_candles: pd.DataFrame
    notes: str = ""


@dataclass(frozen=True)
class CheckResult:
    """Result of a single strategy rule check."""

    number: int
    name: str
    direction: Literal["CALL", "PUT", "DATA", "RISK"]
    passed: bool
    actual: str
    threshold: str
    detail: str = ""


@dataclass(frozen=True)
class RiskBreakdown:
    """Detailed per-lot and position risk & cost calculation."""

    lots: int
    lot_size: int
    quantity: int
    entry_ref_price: float
    stop_price: float
    raw_stop_loss_inr: float
    estimated_charges_inr: float
    estimated_slippage_inr: float
    total_max_loss_inr: float
    one_lot_total_loss_inr: float
    max_loss_limit_inr: float
    passed: bool
    reason: str = ""


@dataclass(frozen=True)
class TradePlan:
    """Actionable signal trade plan (for manual execution by the user only)."""

    symbol: str
    direction: Literal["CALL", "PUT"]
    option_type: OptionType
    strike: int
    strike_mode: StrikeMode
    atm_strike: int
    entry_low: float
    entry_high: float
    signal_option_close: float
    stop_price: float
    target_price: float
    risk_per_unit: float
    reward_per_unit: float
    reward_risk_ratio: float
    lots: int
    lot_size: int
    quantity: int
    risk_breakdown: RiskBreakdown
    expiry_day: str
    force_exit_time: str
    signal_time: datetime
    expiry: str = ""
    status: SignalStatus = "ACTIVE"
    status_reason: str = ""


@dataclass(frozen=True)
class ExitAlert:
    """Alert generated when an open simulated position hits an exit condition."""

    reason: Literal["STOP", "TARGET", "EMA_REVERSAL", "TIME_EXIT"]
    triggered_at: datetime
    option_price: float
    detail: str


@dataclass(frozen=True)
class SignalResult:
    """Full evaluation output at a single closed-candle evaluation timestamp."""

    as_of: datetime
    latest_closed_1m: datetime | None
    latest_closed_5m: datetime | None
    symbol: str
    signal: SignalDirection
    signal_status: SignalStatus
    reasons: list[str]
    data_issues: list[str]
    call_checks: list[CheckResult]
    put_checks: list[CheckResult]
    trade_plan: TradePlan | None
    selected_expiry: str | None = None
    oi_volume_clues: dict[str, object] = field(default_factory=dict)
    snapshot: dict[str, object] = field(default_factory=dict)


@dataclass
class OpenPosition:
    """Tracks a single simulated open option-buying position (analysis/backtest only)."""

    symbol: str
    direction: Literal["CALL", "PUT"]
    option_type: OptionType
    strike: int
    strike_mode: StrikeMode
    entry_time: datetime
    entry_price: float
    entry_fill_price: float
    lots: int
    lot_size: int
    quantity: int
    stop_price: float
    target_price: float
    signal_time: datetime
    entry_low: float
    entry_high: float
    expiry: str = ""


@dataclass(frozen=True)
class BacktestTrade:
    """Completed trade record produced by candle-by-candle replay."""

    trade_id: int
    symbol: str
    direction: Literal["CALL", "PUT"]
    option_type: OptionType
    strike: int
    strike_mode: str
    lots: int
    quantity: int
    signal_time: datetime
    entry_time: datetime
    entry_price: float
    exit_time: datetime
    exit_price: float
    stop_price: float
    target_price: float
    exit_reason: str
    gross_pnl_inr: float
    charges_inr: float
    slippage_inr: float
    net_pnl_inr: float
    expiry: str = ""


@dataclass(frozen=True)
class BacktestResult:
    """Summary metrics and trade log of a backtest run."""

    symbol: str
    scenario: str
    source_name: str
    is_synthetic: bool
    total_trades: int
    wins: int
    losses: int
    win_rate_pct: float | None
    gross_pnl_inr: float
    total_charges_inr: float
    total_slippage_inr: float
    net_pnl_inr: float
    max_drawdown_inr: float
    trades: list[BacktestTrade]
    equity_curve: pd.DataFrame
    exit_reason_counts: dict[str, int]
    expired_signals: int = 0
    csv_path: str | None = None
