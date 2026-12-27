"""Unit tests for the read-only data layer (SampleData & CSVData)."""

from __future__ import annotations

from pathlib import Path

from src.config import load_config
from src.data import SCENARIOS, CSVData, SampleData
from src.data.csv_data import save_dataset_to_csv


def test_sample_data_has_all_required_scenarios_and_is_synthetic():
    cfg = load_config()
    src = SampleData()
    assert src.is_synthetic is True
    expected = {"call_signal", "put_signal", "sideways", "false_breakout", "stop_loss_hit", "missing_data"}
    assert expected.issubset(set(src.list_scenarios()))
    assert expected.issubset(set(SCENARIOS.keys()))

    ds = src.load_dataset("NIFTY", "call_signal", cfg)
    assert ds.is_synthetic is True
    assert not ds.index_candles.empty
    assert not ds.futures_candles.empty
    assert not ds.option_chain.empty
    assert not ds.vix_candles.empty
    assert "expiry" in ds.option_chain.columns
    assert (ds.option_chain["expiry"].astype(str).str.strip() != "").all()
    assert "volume" in ds.futures_candles.columns
    assert "volume" not in ds.index_candles.columns


def test_csv_data_round_trip(tmp_path: Path):
    cfg = load_config()
    sample = SampleData().load_dataset("SENSEX", "call_signal", cfg)
    target = tmp_path / "SENSEX" / "call_signal"
    save_dataset_to_csv(sample, target)

    csv_src = CSVData(base_dir=tmp_path)
    assert csv_src.is_synthetic is False
    loaded = csv_src.load_dataset("SENSEX", "call_signal", cfg)

    assert loaded.symbol == "SENSEX"
    assert len(loaded.index_candles) == len(sample.index_candles)
    assert len(loaded.futures_candles) == len(sample.futures_candles)
    assert len(loaded.option_chain) == len(sample.option_chain)
    assert len(loaded.vix_candles) == len(sample.vix_candles)


def test_data_layer_has_no_order_methods():
    forbidden = ("place_order", "modify_order", "cancel_order", "order")
    for cls in (SampleData, CSVData):
        attrs = [a.lower() for a in dir(cls) if not a.startswith("_")]
        for word in forbidden:
            assert not any(word in a for a in attrs), f"Forbidden order method found on {cls.__name__}: {attrs}"
