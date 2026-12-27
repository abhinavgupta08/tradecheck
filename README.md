# TradeCheck — NIFTY & SENSEX Intraday Option Buying Analysis (Phase 1)

A local, **signal-only** Python + Streamlit analysis tool for NIFTY and SENSEX intraday option buying.
It inspects closed 1-minute and 5-minute candles, evaluates every rule transparently with `PASS` / `FAIL`, calculates a conservative trade plan and cost-adjusted lot size, and provides a candle-by-candle backtest replay.

> **Important:** You place, manage, and exit all trades yourself.
> This tool contains **no order placement, modification, or cancellation code** of any kind.

---

## What Is Included in Phase 1

- **No broker connection required** — runs completely locally on synthetic `SampleData` or your own `CSVData`.
- **Common read-only data interface** (`src/data/base.py`) so a read-only Kite data source can be added cleanly in Phase 2 without touching strategy logic.
- **6 built-in synthetic scenarios** (clearly labelled **SYNTHETIC** on screen):
  - `call_signal` — bullish breakout with volume, rising CE premium/OI, and PE OI support.
  - `put_signal` — bearish breakdown with volume, rising PE premium/OI, and CE OI buildup.
  - `sideways` — choppy range-bound session with low volume (`NO TRADE`).
  - `false_breakout` — weak first spike above ORH (filtered by volume & OI), followed by an overbought push (filtered by RSI > 70) before reversing sharply (`NO TRADE`).
  - `stop_loss_hit` — valid CALL breakout entry that reverses sharply and hits the 12% `STOP` loss (demonstrates drawdown and losing trade costs).
  - `missing_data` — intentionally corrupted feed (NaN VIX, missing futures bars, missing strike OI, stale index feed) showing `NO TRADE` with reasons.
- **Interactive Exit Alerts tab** — check `STOP`, `TARGET`, closed 5m EMA reversal, and `15:10` time exit alerts for a manual position strictly using closed candles up to the selected evaluation time.
- **Candle-by-candle backtest replay** (single-day default or multi-day replay checkbox for multi-day CSVs) with CSV export to `outputs/`.
- **All thresholds in `config.yaml`** (lot size, expiry day, RSI/EMA/VWAP/volume/VIX limits, stop/target, entry range, brokerage/taxes/slippage, risk limits, staleness limits).
- **Strict closed-candle evaluation** (zero look-ahead bias, incomplete 5m candles are ignored).
- **Candle-by-candle backtest replay** with CSV export to `outputs/`.
- **Unit tests** covering indicators, all 9 signal conditions, risk limits, look-ahead bias, backtesting, and data layer.

---

## Beginner Setup Steps (Windows PowerShell)

1. **Open PowerShell** in this project folder (`d:\trading\tradecheck`).

2. **Create a virtual environment** (one-time setup):
   ```powershell
   python -m venv .venv
   ```

3. **Install dependencies**:
   ```powershell
   .venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

4. **Start the Streamlit dashboard**:
   ```powershell
   .venv\Scripts\python.exe -m streamlit run app.py
   ```
   A browser tab will open automatically at `http://localhost:8501`.

5. **Run the unit tests**:
   ```powershell
   .venv\Scripts\python.exe -m pytest -v
   ```

6. *(Optional, for Phase 2 later)* Copy `.env.example` to `.env` if you ever add a read-only data feed:
   ```powershell
   Copy-Item .env.example .env
   ```
   `.env` is already listed in `.gitignore` so API keys or tokens are never committed to git.

---

## Candle Timestamp Convention

- Every candle `timestamp` is its **START time (IST)**.
  - A 1-minute candle stamped `09:15` covers `09:15:00`–`09:15:59` and is **closed at `09:16:00`**.
  - A 5-minute candle stamped `09:15` covers `09:15:00`–`09:19:59` and is **closed at `09:20:00`**.
- Evaluating at `09:40` uses only 1m bars up through `09:39` and only **complete** 5m bars up through `09:35` (all 5 constituent 1m bars must exist).
- Synthetic datasets include a prior trading session (`2026-12-23`) for EMA9/EMA21/RSI(14) warmup, while **VWAP and Opening Range reset cleanly at `09:15` on the trading day (`2026-12-24`)**.

---

## Using Local CSV Data (`CSVData`)

Place four CSV files under `data/csv/<SYMBOL>/<SCENARIO>/` (for example `data/csv/NIFTY/my_day/`):

| File | Required Columns |
|---|---|
| `index_1m.csv` | `timestamp,open,high,low,close` |
| `futures_1m.csv` | `timestamp,open,high,low,close,volume` |
| `options_1m.csv` | `timestamp,expiry,strike,option_type,open,high,low,close,volume,oi` |
| `vix_1m.csv` | `timestamp,close` |

Notes:
- Include prior trading day(s) of 1m candles if you want 5m EMA21 and RSI(14) warmed up right at `09:30`. Without enough closed 5m bars, the tool safely displays `NO TRADE`.
- `option_type` must be `CE` or `PE`.
- Timestamps without a timezone offset are interpreted as `Asia/Kolkata` (IST).

---

## Key Rules Implemented

### BUY CALL (mirror for BUY PUT)
1. 5m close above VWAP (futures close vs futures VWAP)
2. 5m EMA9 above EMA21
3. 5m RSI(14) between 50 and 70 (PUT: 30 to 50)
4. 1m close above 09:15–09:30 opening range high (PUT: below opening range low)
5. 1m futures volume at least 1.5x its prior 20-candle average
6. Selected Call strike premium AND Call OI both higher than 5 minutes ago
7. Put OI rising at ATM and ATM − 1 strike (PUT: Call OI rising at ATM and ATM + 1 strike)
8. India VIX below the configured limit (`config.yaml`: default `20.0`)
9. Risk check passes (entry window `09:30`–`14:45`, max 1 open position, max 3 trades/day, max daily loss `Rs 2,000`, and 1 lot worst-case stop loss + charges + slippage ≤ `Rs 1,000`)

If **any** required data is missing, NaN, incomplete, or stale → **NO TRADE** with the exact reason.

### Trade Plan & Backtest Assumptions
- **Entry range**: `[close * (1 - 0.5%), close * (1 + 1.5%)]` (configurable). Signal expires if price leaves the range or exceeds `signal_validity_minutes`.
- **Stop / Target**: 12% stop loss and 2× risk target calculated conservatively from `entry_high` (configurable to `signal_close`).
- **Lot size & expiry day**: Starting defaults are NIFTY `65` (Tuesday) and SENSEX `20` (Thursday) in `config.yaml`. **Verify against current NSE/BSE circulars before trading real money.**
- **Same-candle conflict**: In backtesting, if both stop and target hit inside the same 1m candle, **STOP is assumed hit first**.
- **OI and Volume Clues**: Never claim to know who is buying or selling; OI/volume metrics are labelled strictly as clues.
- **No fabricated probabilities**: Win rate is shown only when measured from a backtest, alongside the trade count `n`.

---

## Project Structure

```
tradecheck/
├── app.py                  # Streamlit dashboard
├── config.yaml             # All thresholds, session windows, costs & risk limits
├── requirements.txt        # Phase 1 Python dependencies (no broker SDKs)
├── .env.example            # Placeholder for future Phase 2 read-only feed keys
├── .gitignore              # Ignores .env, .venv, caches, outputs/
├── src/
│   ├── config.py           # Config loader & validator
│   ├── models.py           # Dataclasses for signals, checks, plans & backtest results
│   ├── indicators.py       # VWAP, EMA, RSI, opening range, volume ratio, 5m resampling
│   ├── risk.py             # Charges, slippage, lot sizing & daily risk checks
│   ├── strategy.py         # 9-check CALL/PUT evaluator, expiry & exit alerts
│   ├── backtest.py         # Candle-by-candle replay & CSV exporter
│   ├── charts.py           # Plotly 1m, 5m, OI clues & equity curve charts
│   └── data/
│       ├── base.py         # Read-only DataSource interface
│       ├── sample_data.py  # 5 synthetic scenarios for NIFTY & SENSEX
│       └── csv_data.py     # Local CSV loader
└── tests/
    ├── test_indicators.py
    ├── test_strategy.py
    ├── test_risk.py
    ├── test_lookahead.py
    ├── test_backtest.py
    └── test_data.py
```

---

## Verification Status & Phase 2 Notes

- Phase 2 (not built yet): read-only Kite market data adapter implementing `src/data/base.py` using `KITE_API_KEY` and `KITE_ACCESS_TOKEN` from `.env`, with zero order-placement capability.
- Verify statutory charges (`stt_sell_pct`, `exchange_txn_pct`, `stamp_duty_buy_pct`, `gst_pct`), lot sizes, and expiry days in `config.yaml` against your broker contract note and latest NSE/BSE circulars before relying on real-world numbers.
