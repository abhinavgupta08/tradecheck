"""Abstract read-only interface for market data sources.

IMPORTANT:
    This interface is STRICTLY READ-ONLY by design.
    It must NEVER contain order placement, modification, or cancellation methods.
    Phase 2 can add a read-only KiteDataSource implementing `load_dataset`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from src.models import MarketDataset


class DataSource(ABC):
    """Common read-only interface for SampleData, CSVData, and future live feeds."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable name of this data source."""

    @property
    @abstractmethod
    def is_synthetic(self) -> bool:
        """True if data is synthetically generated rather than real market data."""

    @abstractmethod
    def list_scenarios(self) -> list[str]:
        """List available datasets/scenarios."""

    @abstractmethod
    def load_dataset(
        self,
        symbol: str,
        scenario: str,
        cfg: dict[str, Any],
    ) -> MarketDataset:
        """Load intraday 1m index, futures, option chain, and VIX candles.

        All timestamps returned MUST be timezone-aware IST candle START times.
        """
