"""Configuration loader for config.yaml and optional .env overrides."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"

REQUIRED_SECTIONS = (
    "app",
    "data",
    "session",
    "instruments",
    "indicators",
    "strategy",
    "trade_plan",
    "risk",
    "costs",
    "backtest",
)


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load and validate config.yaml. Loads .env if present (never commits secrets)."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)

    env_path = os.getenv("TRADECHECK_CONFIG")
    resolved = Path(config_path or env_path or DEFAULT_CONFIG_PATH)
    if not resolved.is_absolute():
        resolved = PROJECT_ROOT / resolved

    if not resolved.exists():
        raise FileNotFoundError(f"Configuration file not found: {resolved}")

    with resolved.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    if not isinstance(cfg, dict):
        raise ValueError("config.yaml must contain a YAML mapping at the top level.")

    missing = [section for section in REQUIRED_SECTIONS if section not in cfg]
    if missing:
        raise ValueError(f"config.yaml is missing required sections: {missing}")

    if not cfg.get("app", {}).get("signal_only", True):
        raise ValueError("This tool is strictly signal-only. app.signal_only must be true.")

    # Basic sanity checks on key thresholds
    risk = cfg["risk"]
    if risk["max_loss_per_trade_inr"] <= 0 or risk["max_daily_loss_inr"] <= 0:
        raise ValueError("Risk loss limits must be positive numbers.")
    if risk["max_trades_per_day"] < 1 or risk["max_open_positions"] < 1:
        raise ValueError("Trade count and open position limits must be >= 1.")

    tp = cfg["trade_plan"]
    if not (0 < tp["stop_loss_pct"] < 1):
        raise ValueError("trade_plan.stop_loss_pct must be between 0 and 1.")
    if tp["reward_risk_ratio"] <= 0:
        raise ValueError("trade_plan.reward_risk_ratio must be > 0.")

    ind = cfg["indicators"]
    if ind["ema_fast"] >= ind["ema_slow"]:
        raise ValueError("indicators.ema_fast must be smaller than indicators.ema_slow.")
    if ind["rsi_period"] < 2 or ind["volume_sma_period"] < 1:
        raise ValueError("Invalid indicator period in config.yaml.")

    return cfg


def get_instrument_config(cfg: dict[str, Any], symbol: str) -> dict[str, Any]:
    """Return instrument config dict for NIFTY or SENSEX."""
    key = symbol.upper()
    instruments = cfg["instruments"]
    if key not in instruments:
        raise ValueError(f"Unsupported symbol '{symbol}'. Available: {list(instruments.keys())}")
    return instruments[key]
