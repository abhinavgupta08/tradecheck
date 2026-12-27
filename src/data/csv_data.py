"""CSV-backed read-only data source following the common DataSource interface.

Expected directory layout under `<csv_dir>/<symbol>/<scenario>/` (or flat `<csv_dir>/`):
    index_1m.csv   : timestamp,open,high,low,close
    futures_1m.csv : timestamp,open,high,low,close,volume
    options_1m.csv : timestamp,expiry,strike,option_type,open,high,low,close,volume,oi
    vix_1m.csv     : timestamp,close
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.models import MarketDataset

from .base import DataSource

INDEX_COLS = ["timestamp", "open", "high", "low", "close"]
FUTURES_COLS = ["timestamp", "open", "high", "low", "close", "volume"]
OPTIONS_COLS = ["timestamp", "expiry", "strike", "option_type", "open", "high", "low", "close", "volume", "oi"]
VIX_COLS = ["timestamp", "close"]


def _parse_timestamps(series: pd.Series, timezone: str) -> pd.Series:
    ts = pd.to_datetime(series, errors="coerce")
    if ts.dt.tz is None:
        return ts.dt.tz_localize(timezone)
    return ts.dt.tz_convert(timezone)


def _read_table(path: Path, required_cols: list[str], timezone: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Required CSV file not found: {path}")
    df = pd.read_csv(path)
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"CSV file {path.name} is missing columns: {missing}")
    df = df.copy()
    df["timestamp"] = _parse_timestamps(df["timestamp"], timezone)
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    return df


def save_dataset_to_csv(dataset: MarketDataset, output_dir: str | Path) -> Path:
    """Export any MarketDataset to the standard CSV layout for testing/archiving."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    dataset.index_candles.to_csv(out / "index_1m.csv", index=False)
    dataset.futures_candles.to_csv(out / "futures_1m.csv", index=False)
    dataset.option_chain.to_csv(out / "options_1m.csv", index=False)
    dataset.vix_candles.to_csv(out / "vix_1m.csv", index=False)
    return out


class CSVData(DataSource):
    """Loads local CSV files implementing the standard DataSource interface."""

    def __init__(self, base_dir: str | Path | None = None) -> None:
        self._base_dir = Path(base_dir) if base_dir is not None else None

    @property
    def name(self) -> str:
        return "CSVData"

    @property
    def is_synthetic(self) -> bool:
        return False

    def _resolve_root(self, cfg: dict[str, Any]) -> Path:
        if self._base_dir is not None:
            return self._base_dir
        project_root = Path(__file__).resolve().parent.parent.parent
        return project_root / cfg["data"]["csv_dir"]

    def list_scenarios(self) -> list[str]:
        if self._base_dir is None or not self._base_dir.exists():
            return []
        found: list[str] = []
        for entry in sorted(self._base_dir.rglob("index_1m.csv")):
            rel = entry.parent.relative_to(self._base_dir)
            found.append(str(rel).replace("\\", "/") or "default")
        return found

    def load_dataset(
        self,
        symbol: str,
        scenario: str,
        cfg: dict[str, Any],
    ) -> MarketDataset:
        tz = cfg["app"]["timezone"]
        root = self._resolve_root(cfg)

        candidates = [
            root / symbol.upper() / scenario,
            root / scenario,
            root,
        ]
        target_dir = next((p for p in candidates if (p / "index_1m.csv").exists()), None)
        if target_dir is None:
            raise FileNotFoundError(
                f"No CSV dataset found for {symbol}/{scenario} in {root}. "
                f"Expected index_1m.csv, futures_1m.csv, options_1m.csv, vix_1m.csv."
            )

        index_df = _read_table(target_dir / "index_1m.csv", INDEX_COLS, tz)
        futures_df = _read_table(target_dir / "futures_1m.csv", FUTURES_COLS, tz)
        options_df = _read_table(target_dir / "options_1m.csv", OPTIONS_COLS, tz)
        vix_df = _read_table(target_dir / "vix_1m.csv", VIX_COLS, tz)

        options_df["strike"] = options_df["strike"].astype(int)
        options_df["option_type"] = options_df["option_type"].astype(str).str.upper()
        options_df["expiry"] = options_df["expiry"].where(options_df["expiry"].notna(), "").astype(str).str.strip()

        return MarketDataset(
            symbol=symbol.upper(),
            source_name=self.name,
            scenario=scenario,
            is_synthetic=self.is_synthetic,
            index_candles=index_df,
            futures_candles=futures_df,
            option_chain=options_df,
            vix_candles=vix_df,
            notes=f"Loaded from local CSV directory: {target_dir}",
        )
