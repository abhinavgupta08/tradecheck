"""Streamlit dashboard for NIFTY & SENSEX intraday option buying analysis.

SIGNAL-ONLY: This tool NEVER places, modifies, or cancels any orders.
You review the checks and place any trades manually yourself.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.backtest import run_backtest, trades_to_dataframe
from src.charts import (
    build_1m_chart,
    build_5m_chart,
    build_equity_curve_chart,
    build_oi_clues_chart,
)
from src.config import get_instrument_config, load_config
from src.data import SCENARIOS, CSVData, SampleData
from src.indicators import enrich_1m_and_5m_indicators, filter_closed_candles
from src.models import OpenPosition
from src.risk import estimate_round_trip_costs
from src.strategy import (
    SignalTracker,
    check_exit_alert,
    filter_option_chain_by_expiry,
    list_available_expiries,
    pick_default_expiry,
)

st.set_page_config(
    page_title="TradeCheck — NIFTY & SENSEX Signal Analysis",
    page_icon="📊",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def _load_cached_config():
    return load_config()


@st.cache_data(show_spinner=False)
def _load_dataset(source_choice: str, symbol: str, scenario: str, csv_dir: str, cfg: dict):
    if source_choice == "SampleData":
        return SampleData().load_dataset(symbol, scenario, cfg)
    return CSVData(base_dir=csv_dir).load_dataset(symbol, scenario, cfg)


@st.cache_data(show_spinner=False)
def _run_cached_backtest(
    source_choice: str,
    symbol: str,
    scenario: str,
    csv_dir: str,
    strike_mode: str,
    replay_all_days: bool,
    selected_expiry: str | None,
    cfg: dict,
):
    ds = _load_dataset(source_choice, symbol, scenario, csv_dir, cfg)
    return run_backtest(
        ds,
        cfg,
        strike_mode=strike_mode,
        save_csv=True,
        replay_all_days=replay_all_days,
        selected_expiry=selected_expiry,
    )


@st.cache_data(show_spinner=False)
def _evaluate_locked_signal_at(
    source_choice: str,
    symbol: str,
    scenario: str,
    csv_dir: str,
    strike_mode: str,
    selected_expiry: str | None,
    trades_today: int,
    realized_pnl_today: float,
    open_positions: int,
    as_of_iso: str,
    cfg: dict,
):
    """Replay session closed candles from entry_start up to `as_of_iso` through SignalTracker."""
    ds = _load_dataset(source_choice, symbol, scenario, csv_dir, cfg)
    as_of_ts = pd.Timestamp(as_of_iso)
    trading_date = as_of_ts.date()
    entry_start_t = pd.Timestamp(cfg["session"]["entry_start"]).time()

    bar_starts = sorted(
        ds.index_candles.loc[
            (ds.index_candles["timestamp"].dt.date == trading_date)
            & (ds.index_candles["timestamp"].dt.time >= entry_start_t)
            & (ds.index_candles["timestamp"] < as_of_ts),
            "timestamp",
        ].unique()
    )

    tracker = SignalTracker()
    last_res = None
    for b_ts in bar_starts:
        step_as_of = pd.Timestamp(b_ts) + pd.Timedelta(minutes=1)
        last_res = tracker.step(
            dataset=ds,
            as_of=step_as_of,
            cfg=cfg,
            strike_mode=strike_mode,
            trades_today=trades_today,
            realized_pnl_today=realized_pnl_today,
            open_positions=open_positions,
            selected_expiry=selected_expiry,
        )

    if last_res is None:
        return tracker.step(
            dataset=ds,
            as_of=as_of_ts,
            cfg=cfg,
            strike_mode=strike_mode,
            trades_today=trades_today,
            realized_pnl_today=realized_pnl_today,
            open_positions=open_positions,
            selected_expiry=selected_expiry,
        )
    return last_res


def _checks_dataframe(checks) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "#": ch.number,
                "Check": ch.name,
                "Status": "PASS" if ch.passed else "FAIL",
                "Actual": ch.actual,
                "Threshold": ch.threshold,
                "Notes": ch.detail,
            }
            for ch in checks
        ]
    )


def _style_status(val: str) -> str:
    if val == "PASS":
        return "background-color: #dcfce7; color: #166534; font-weight: 700;"
    return "background-color: #fee2e2; color: #991b1b; font-weight: 700;"


def main() -> None:
    cfg = _load_cached_config()

    st.title("NIFTY & SENSEX Intraday Option Buying Analysis")
    st.caption(
        "Signal-only decision aid • Strictly closed candles • No order placement, modification, or cancellation code."
    )

    # Sidebar controls
    with st.sidebar:
        st.header("Controls")
        source_choice = st.selectbox("Data Source", ["SampleData", "CSVData"], index=0)
        symbols = list(cfg["instruments"].keys())
        default_sym_idx = symbols.index(cfg["app"]["default_symbol"]) if cfg["app"]["default_symbol"] in symbols else 0
        symbol = st.selectbox("Index", symbols, index=default_sym_idx)
        inst_cfg = get_instrument_config(cfg, symbol)

        csv_dir = cfg["data"]["csv_dir"]
        if source_choice == "SampleData":
            scenario_keys = list(SCENARIOS.keys())
            def_scen = cfg["app"]["default_scenario"]
            scen_idx = scenario_keys.index(def_scen) if def_scen in scenario_keys else 0
            scenario = st.selectbox(
                "Synthetic Scenario",
                scenario_keys,
                index=scen_idx,
                help="Synthetic test scenarios for Phase 1 verification.",
            )
            st.caption(SCENARIOS[scenario])
        else:
            csv_dir = st.text_input("CSV Directory", value=cfg["data"]["csv_dir"])
            available = CSVData(base_dir=csv_dir).list_scenarios()
            if available:
                scenario = st.selectbox("CSV Dataset", available)
            else:
                scenario = st.text_input("CSV Scenario Folder", value="default")

        strike_mode = st.radio(
            "Strike Preference",
            ["ATM", "ITM1"],
            index=0 if cfg["strategy"]["default_strike_mode"] == "ATM" else 1,
            horizontal=True,
        )

        st.divider()
        st.subheader("Daily Risk State (Manual)")
        trades_today = st.number_input("Trades taken today", min_value=0, max_value=10, value=0, step=1)
        realized_pnl_today = st.number_input("Realized P&L today (Rs)", value=0.0, step=100.0)
        open_positions = st.number_input("Current open positions", min_value=0, max_value=5, value=0, step=1)

        st.divider()
        st.subheader("Config Snapshot")
        st.markdown(
            f"- **Lot size:** `{inst_cfg['lot_size']}` *(verify circular)*\n"
            f"- **Expiry day:** `{inst_cfg['expiry_day']}` *(verify circular)*\n"
            f"- **Strike step:** `{inst_cfg['strike_step']}`\n"
            f"- **Stop / Target:** `{cfg['trade_plan']['stop_loss_pct']*100:.0f}%` / `{cfg['trade_plan']['reward_risk_ratio']:g}R`\n"
            f"- **Max loss/trade:** `Rs {cfg['risk']['max_loss_per_trade_inr']:,.0f}`\n"
            f"- **Max daily loss:** `Rs {cfg['risk']['max_daily_loss_inr']:,.0f}`\n"
            f"- **Max trades/day:** `{cfg['risk']['max_trades_per_day']}`\n"
            f"- **Entry window:** `{cfg['session']['entry_start']}-{cfg['session']['entry_end']}`\n"
            f"- **Exit all by:** `{cfg['session']['force_exit_time']}`"
        )

    # Load dataset safely
    try:
        dataset = _load_dataset(source_choice, symbol, scenario, csv_dir, cfg)
    except Exception as exc:
        st.error(f"NO TRADE — Data loading error: {exc}")
        st.info(
            "For CSVData, provide `index_1m.csv`, `futures_1m.csv`, `options_1m.csv`, and `vix_1m.csv` "
            "inside the configured CSV directory. See README.md for exact column names."
        )
        return

    # Prominent synthetic banner
    if dataset.is_synthetic:
        st.warning(
            f"⚠️ **SYNTHETIC SAMPLE DATA** — `{dataset.symbol}` / `{dataset.scenario}`. "
            "All prices, volumes, OI, and VIX values on screen are artificially generated for testing only. "
            "Not live market data."
        )
    else:
        st.info(f"Loaded local CSV dataset: `{dataset.symbol}` / `{dataset.scenario}` ({dataset.notes})")

    if dataset.index_candles.empty:
        st.error("NO TRADE — Dataset contains no index candles.")
        return

    # Build time scrubber over the latest trading session's candle CLOSE times
    trading_date = dataset.index_candles["timestamp"].max().date()
    session_open_t = pd.Timestamp(cfg["session"]["market_open"]).time()
    day_bar_starts = sorted(
        dataset.index_candles.loc[
            (dataset.index_candles["timestamp"].dt.date == trading_date)
            & (dataset.index_candles["timestamp"].dt.time >= session_open_t),
            "timestamp",
        ].unique()
    )
    eval_times = [pd.Timestamp(ts) + pd.Timedelta(minutes=1) for ts in day_bar_starts]

    # Pick a sensible default evaluation timestamp
    default_idx = min(len(eval_times) - 1, 22)  # ~09:38 IST for immediate breakout visibility
    if scenario == "missing_data":
        # Default near end of truncated feed so stale + NaN issues are obvious
        default_idx = len(eval_times) - 1
    elif scenario == "false_breakout":
        default_idx = min(len(eval_times) - 1, 21)  # weak first spike at 09:36-09:37

    time_labels = [t.strftime("%H:%M") for t in eval_times]
    selected_label = st.select_slider(
        f"Evaluation Time (IST) on {trading_date} — evaluates strictly closed candles up to this timestamp",
        options=time_labels,
        value=time_labels[default_idx],
    )
    as_of_ts = eval_times[time_labels.index(selected_label)]

    # Resolve available option expiries for the selected dataset (never mix expiries)
    available_expiries = list_available_expiries(dataset.option_chain)
    default_expiry = pick_default_expiry(available_expiries, trading_date)
    with st.sidebar:
        st.divider()
        st.subheader("Option Expiry")
        if available_expiries and default_expiry is not None:
            selected_expiry = st.selectbox(
                "Contract Expiry",
                available_expiries,
                index=available_expiries.index(default_expiry),
                help="Defaults to the earliest expiry on or after the evaluation date. Only this expiry is used.",
            )
        elif available_expiries:
            selected_expiry = None
            st.error(
                f"No option expiry on or after `{trading_date}` "
                f"(available: {', '.join(available_expiries)}) — NO TRADE."
            )
        else:
            selected_expiry = None
            st.error("No valid `expiry` column/values found — NO TRADE.")

    # Evaluate locked signal strictly on closed candles up to `as_of_ts`
    result = _evaluate_locked_signal_at(
        source_choice=source_choice,
        symbol=symbol,
        scenario=scenario,
        csv_dir=csv_dir,
        strike_mode=strike_mode,
        selected_expiry=selected_expiry,
        trades_today=int(trades_today),
        realized_pnl_today=float(realized_pnl_today),
        open_positions=int(open_positions),
        as_of_iso=as_of_ts.isoformat(),
        cfg=cfg,
    )

    tab_signal, tab_charts, tab_exits, tab_backtest = st.tabs(
        ["Signal & Checks", "Charts & OI Clues", "Exit Alerts", "Backtest Replay"]
    )

    # ---------------- TAB 1: SIGNAL & CHECKS ----------------
    with tab_signal:
        status_badge = result.signal_status
        if result.signal == "CALL":
            st.success(f"## SIGNAL: BUY CALL  •  STATUS: `{status_badge}`  ({result.symbol} — {selected_label} IST)")
            st.caption(" • ".join(result.reasons))
        elif result.signal == "PUT":
            st.error(f"## SIGNAL: BUY PUT  •  STATUS: `{status_badge}`  ({result.symbol} — {selected_label} IST)")
            st.caption(" • ".join(result.reasons))
        elif status_badge == "EXPIRED":
            st.warning(
                f"## SIGNAL: NO TRADE  •  PRIOR SIGNAL: `EXPIRED`  ({result.symbol} — {selected_label} IST)\n\n"
                + "\n".join(f"- {r}" for r in result.reasons)
            )
        else:
            st.markdown(
                f"""
                <div style="background-color:#f3f4f6;border-left:6px solid #6b7280;padding:16px 20px;border-radius:6px;margin-bottom:12px;">
                    <h2 style="margin:0;color:#111827;">SIGNAL: NO TRADE ({result.symbol} — {selected_label} IST)</h2>
                    <p style="margin:6px 0 0 0;color:#374151;">{'<br>'.join(result.reasons)}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        if result.data_issues:
            st.error("**Data Quality / Staleness Issues (forcing NO TRADE):**\n" + "\n".join(f"- {i}" for i in result.data_issues))

        # Key snapshot KPIs
        snap = result.snapshot
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric("Spot Close (1m)", f"{snap['spot_close']:,.2f}" if snap.get("spot_close") is not None else "MISSING")
        c2.metric("Futures VWAP", f"{snap['vwap']:,.2f}" if snap.get("vwap") is not None else "MISSING")
        c3.metric(
            f"5m RSI({cfg['indicators']['rsi_period']})",
            f"{snap['rsi_5m']:.2f}" if snap.get("rsi_5m") is not None else "MISSING",
        )
        c4.metric(
            "1m Fut Vol Ratio",
            f"{snap['vol_ratio_1m']:.2f}x" if snap.get("vol_ratio_1m") is not None else "MISSING",
        )
        c5.metric("India VIX", f"{snap['vix']:.2f}" if snap.get("vix") is not None else "MISSING")
        c6.metric(
            "Closed 5m Bars",
            f"{snap['fut_5m_closed_count']}",
            help="Only complete 5m bars (all 5 one-minute candles closed) are used.",
        )

        # Trade Plan card
        st.subheader("Trade Plan")
        if result.trade_plan is not None:
            plan = result.trade_plan
            rb = plan.risk_breakdown
            p1, p2, p3, p4, p5 = st.columns(5)
            p1.metric("Option Strike", f"{plan.strike} {plan.option_type} ({plan.strike_mode})")
            p2.metric("Entry Range", f"Rs {plan.entry_low:.2f} – {plan.entry_high:.2f}")
            p3.metric("Stop Loss", f"Rs {plan.stop_price:.2f}")
            p4.metric(f"Target ({plan.reward_risk_ratio:g}R)", f"Rs {plan.target_price:.2f}")
            p5.metric("Lots (Qty)", f"{plan.lots} ({plan.quantity})")

            st.caption(
                f"Signal status: **{plan.status}** • Locked at: **{plan.signal_time.strftime('%H:%M')} IST** • "
                f"Expiry: **{plan.expiry or selected_expiry or 'MISSING'}** ({plan.expiry_day} — *verify*) • "
                f"Max loss worst-case: **Rs {rb.total_max_loss_inr:,.2f}** "
                f"(Stop Rs {rb.raw_stop_loss_inr:,.2f} + Charges Rs {rb.estimated_charges_inr:,.2f} + "
                f"Slippage Rs {rb.estimated_slippage_inr:,.2f}) vs Limit Rs {rb.max_loss_limit_inr:,.2f} • "
                f"Exit all by **{plan.force_exit_time} IST**"
            )
            if plan.status == "EXPIRED":
                st.warning(f"**Locked signal EXPIRED:** {plan.status_reason}")
            else:
                st.info(
                    "Note: First signal stays locked (same strike, entry range, and signal time) until it expires "
                    f"beyond the entry range or after {cfg['trade_plan']['signal_validity_minutes']} minutes. "
                    "A new signal in the same direction is suppressed until conditions fail at least once."
                )
        else:
            st.info("No active trade plan because signal is **NO TRADE**. No win probability is shown here.")

        # All 9 checks (PASS/FAIL, actual, threshold)
        st.subheader("Rule Checks (Every Condition on Closed Candles)")
        col_call, col_put = st.columns(2)
        with col_call:
            st.markdown("#### BUY CALL Checks (1–9)")
            call_df = _checks_dataframe(result.call_checks)
            st.dataframe(
                call_df.style.map(_style_status, subset=["Status"]),
                use_container_width=True,
                hide_index=True,
            )
        with col_put:
            st.markdown("#### BUY PUT Checks (1–9)")
            put_df = _checks_dataframe(result.put_checks)
            st.dataframe(
                put_df.style.map(_style_status, subset=["Status"]),
                use_container_width=True,
                hide_index=True,
            )

        st.caption(
            f"Latest closed 1m bar: `{result.latest_closed_1m.strftime('%H:%M') if result.latest_closed_1m else 'NONE'}` • "
            f"Latest complete 5m bar: `{result.latest_closed_5m.strftime('%H:%M') if result.latest_closed_5m else 'NONE'}` • "
            f"ORH/ORL ({cfg['session']['opening_range_start']}-{cfg['session']['opening_range_end']}): "
            f"`{snap['orh']}` / `{snap['orl']}`"
        )

    # ---------------- TAB 2: CHARTS & OI CLUES ----------------
    with tab_charts:
        idx_closed = filter_closed_candles(dataset.index_candles, as_of_ts, 1)
        fut_raw_closed = filter_closed_candles(dataset.futures_candles, as_of_ts, 1)
        opt_closed = filter_closed_candles(dataset.option_chain, as_of_ts, 1)
        fut_1m, fut_5m = enrich_1m_and_5m_indicators(idx_closed, fut_raw_closed, cfg, as_of=as_of_ts)

        # Adjust ORH/ORL display line only when plotting spot OR onto futures price chart
        orh_disp = result.snapshot.get("orh")
        orl_disp = result.snapshot.get("orl")
        or_suffix = ""
        if (
            cfg["indicators"].get("opening_range_source", "index") == "index"
            and orh_disp is not None
            and orl_disp is not None
            and result.snapshot.get("spot_close") is not None
            and result.snapshot.get("futures_close") is not None
        ):
            basis = float(result.snapshot["futures_close"]) - float(result.snapshot["spot_close"])
            orh_disp = float(orh_disp) + basis
            orl_disp = float(orl_disp) + basis
            or_suffix = " (spot+basis)"

        ch1, ch2 = st.columns(2)
        with ch1:
            fig_1m = build_1m_chart(
                fut_1m=fut_1m,
                trading_date=trading_date,
                ema_fast_n=int(cfg["indicators"]["ema_fast"]),
                ema_slow_n=int(cfg["indicators"]["ema_slow"]),
                orh_display=orh_disp,
                orl_display=orl_disp,
                or_label_suffix=or_suffix,
            )
            st.plotly_chart(fig_1m, use_container_width=True)
        with ch2:
            fig_5m = build_5m_chart(
                fut_5m=fut_5m,
                trading_date=trading_date,
                ema_fast_n=int(cfg["indicators"]["ema_fast"]),
                ema_slow_n=int(cfg["indicators"]["ema_slow"]),
                rsi_n=int(cfg["indicators"]["rsi_period"]),
                rsi_put_min=float(cfg["strategy"]["rsi_put_min"]),
                rsi_call_max=float(cfg["strategy"]["rsi_call_max"]),
            )
            st.plotly_chart(fig_5m, use_container_width=True)

        st.subheader("OI and Volume Clues")
        st.caption(
            "These metrics summarize changes in option open interest, premiums, and futures volume over the configured lookback window. "
            "They are market-structure clues only — they do NOT identify who is buying or selling."
        )
        clues = result.oi_volume_clues
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Futures Vol Ratio (1m)", f"{clues['futures_vol_ratio']}x" if clues.get("futures_vol_ratio") is not None else "MISSING")
        m2.metric("PE OI Δ (ATM)", f"{clues['pe_atm_oi_change']:+,.0f}" if clues.get("pe_atm_oi_change") is not None else "MISSING")
        m3.metric("PE OI Δ (ATM-1)", f"{clues['pe_dn_oi_change']:+,.0f}" if clues.get("pe_dn_oi_change") is not None else "MISSING")
        m4.metric("CE OI Δ (ATM)", f"{clues['ce_atm_oi_change']:+,.0f}" if clues.get("ce_atm_oi_change") is not None else "MISSING")

        fig_oi = build_oi_clues_chart(
            option_chain_closed=opt_closed,
            atm_strike=clues.get("atm_strike"),
            strike_step=int(inst_cfg["strike_step"]),
            lookback_minutes=int(cfg["strategy"]["oi_lookback_minutes"]),
            selected_expiry=selected_expiry,
        )
        st.plotly_chart(fig_oi, use_container_width=True)

    # ---------------- TAB 3: EXIT ALERTS ----------------
    with tab_exits:
        st.subheader("Manual Position Exit Alert Checker")
        st.caption(
            "Enter a position you placed manually (signal-only tool — never connects to a broker). "
            "Scans strictly closed 1m option candles and complete 5m EMA candles up to the selected Evaluation Time."
        )

        idx_closed_ex = filter_closed_candles(dataset.index_candles, as_of_ts, 1)
        fut_raw_ex = filter_closed_candles(dataset.futures_candles, as_of_ts, 1)
        opt_closed_ex_all = filter_closed_candles(dataset.option_chain, as_of_ts, 1)
        opt_closed_ex, ex_active_expiry, ex_expiry_err = filter_option_chain_by_expiry(
            opt_closed_ex_all, selected_expiry, trading_date
        )
        _, fut_5m_ex = enrich_1m_and_5m_indicators(idx_closed_ex, fut_raw_ex, cfg, as_of=as_of_ts)

        if ex_expiry_err is not None:
            st.error(f"NO TRADE — {ex_expiry_err}")
        available_strikes = sorted(opt_closed_ex["strike"].unique().tolist()) if not opt_closed_ex.empty else []
        if not available_strikes:
            st.warning("No closed option chain candles available up to the selected evaluation time.")
        else:
            def_dir = result.trade_plan.direction if result.trade_plan else "CALL"
            def_strike = (
                result.trade_plan.strike
                if (result.trade_plan and result.trade_plan.strike in available_strikes)
                else available_strikes[len(available_strikes) // 2]
            )
            def_entry_px = float(result.trade_plan.signal_option_close) if result.trade_plan else float(inst_cfg.get("sample_atm_premium", 95.0))
            def_lots = int(result.trade_plan.lots) if (result.trade_plan and result.trade_plan.lots > 0) else 1

            ec1, ec2, ec3, ec4, ec5 = st.columns(5)
            ex_dir = ec1.selectbox("Direction", ["CALL", "PUT"], index=0 if def_dir == "CALL" else 1, key="ex_dir")
            ex_opt_type = "CE" if ex_dir == "CALL" else "PE"
            ex_strike = ec2.selectbox("Strike", available_strikes, index=available_strikes.index(def_strike), key="ex_strike")
            ex_entry_px = ec3.number_input("Entry Premium (Rs)", min_value=0.05, value=def_entry_px, step=0.5, key="ex_px")
            ex_lots = ec4.number_input("Lots", min_value=1, max_value=20, value=def_lots, step=1, key="ex_lots")

            stop_pct = float(cfg["trade_plan"]["stop_loss_pct"])
            rr_ratio = float(cfg["trade_plan"]["reward_risk_ratio"])
            ex_risk_u = round(ex_entry_px * stop_pct, 2)
            ex_stop = round(max(0.05, ex_entry_px - ex_risk_u), 2)
            ex_target = round(ex_entry_px + ex_risk_u * rr_ratio, 2)
            ex_qty = int(ex_lots) * int(inst_cfg["lot_size"])

            entry_time_choices = [t.strftime("%H:%M") for t in day_bar_starts if pd.Timestamp(t) < as_of_ts]
            if not entry_time_choices:
                entry_time_choices = [selected_label]
            ex_entry_label = ec5.selectbox(
                "Entry Bar (IST)",
                entry_time_choices,
                index=max(0, min(len(entry_time_choices) - 1, 19)),
                key="ex_entry_time",
            )
            ex_entry_ts = pd.Timestamp(f"{trading_date} {ex_entry_label}", tz=cfg["app"]["timezone"])

            sim_pos = OpenPosition(
                symbol=symbol,
                direction=ex_dir,
                option_type=ex_opt_type,
                strike=int(ex_strike),
                strike_mode=strike_mode,
                entry_time=ex_entry_ts.to_pydatetime(),
                entry_price=ex_entry_px,
                entry_fill_price=ex_entry_px,
                lots=int(ex_lots),
                lot_size=int(inst_cfg["lot_size"]),
                quantity=ex_qty,
                stop_price=ex_stop,
                target_price=ex_target,
                signal_time=ex_entry_ts.to_pydatetime(),
                entry_low=round(ex_entry_px * (1 - float(cfg["trade_plan"]["entry_range_below_pct"])), 2),
                entry_high=round(ex_entry_px * (1 + float(cfg["trade_plan"]["entry_range_above_pct"])), 2),
                expiry=ex_active_expiry or "",
            )

            # Check closed option bars strictly from entry_ts up to as_of_ts
            pos_bars = opt_closed_ex.loc[
                (opt_closed_ex["strike"] == int(ex_strike))
                & (opt_closed_ex["option_type"] == ex_opt_type)
                & (opt_closed_ex["timestamp"] >= ex_entry_ts)
            ].sort_values("timestamp")

            triggered_alert = None
            for _, row in pos_bars.iterrows():
                bar_close_ts = pd.Timestamp(row["timestamp"]) + pd.Timedelta(minutes=1)
                bars_5m_to_t = fut_5m_ex.loc[
                    (fut_5m_ex["timestamp"] + pd.Timedelta(minutes=int(cfg["indicators"]["direction_timeframe_minutes"]))) <= bar_close_ts
                ]
                latest_5m_t = bars_5m_to_t.iloc[-1] if not bars_5m_to_t.empty else None
                alert = check_exit_alert(sim_pos, row, latest_5m_t, bar_close_ts.to_pydatetime(), cfg)
                if alert is not None:
                    triggered_alert = alert
                    break

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Stop Level", f"Rs {ex_stop:.2f}")
            m2.metric(f"Target Level ({rr_ratio:g}R)", f"Rs {ex_target:.2f}")
            m3.metric("Quantity", f"{ex_qty} ({ex_lots} lot)")
            if not pos_bars.empty:
                curr_px = float(pos_bars.iloc[-1]["close"])
                ref_px = triggered_alert.option_price if triggered_alert else curr_px
                gross = (ref_px - ex_entry_px) * ex_qty
                ch, sl = estimate_round_trip_costs(ex_entry_px, ref_px, ex_qty, cfg)
                est_net = gross - ch - sl
                m4.metric("Est. Net P&L (after costs)", f"Rs {est_net:,.2f}", delta=f"Gross Rs {gross:,.2f}")
            else:
                m4.metric("Est. Net P&L (after costs)", "No bars yet")

            if triggered_alert is not None:
                st.error(
                    f"🔔 **EXIT ALERT: {triggered_alert.reason}** at `{triggered_alert.triggered_at.strftime('%H:%M')} IST` "
                    f"(Ref price: `Rs {triggered_alert.option_price:.2f}`) — {triggered_alert.detail}"
                )
            elif pos_bars.empty:
                st.info("No closed option candles at or after the chosen entry bar yet. Move the Evaluation Time slider forward.")
            else:
                st.success(
                    f"**HOLD / NO EXIT ALERT** as of `{selected_label} IST` — "
                    f"Latest closed `{ex_strike} {ex_opt_type}` close is `Rs {float(pos_bars.iloc[-1]['close']):.2f}`."
                )

    # ---------------- TAB 4: BACKTEST REPLAY ----------------
    with tab_backtest:
        st.subheader("Candle-by-Candle Backtest Replay")
        st.caption(
            "Strict closed-candle simulation • Configurable charges & slippage • "
            "If stop and target hit in the same 1m candle, STOP is assumed first."
        )

        replay_all_days = st.checkbox(
            "Replay all trading days after first warmup day (for multi-day CSV datasets)",
            value=False,
        )
        bt_expiry = None if replay_all_days else selected_expiry
        if replay_all_days:
            st.caption("Multi-day mode chooses the earliest expiry on or after each trading day separately.")
        bt = _run_cached_backtest(
            source_choice, symbol, scenario, csv_dir, strike_mode, replay_all_days, bt_expiry, cfg
        )
        if bt.is_synthetic:
            st.warning("Backtest results below are measured on **SYNTHETIC** sample data and do not reflect live market performance.")

        b1, b2, b3, b4, b5, b6 = st.columns(6)
        b1.metric("Trades", bt.total_trades)
        b2.metric(
            "Expired Signals",
            bt.expired_signals,
            help="Queued signals that expired (price moved outside entry range or timed out) before entry.",
        )
        b3.metric(
            "Measured Win Rate",
            f"{bt.win_rate_pct:.1f}% (n={bt.total_trades})" if bt.win_rate_pct is not None else "N/A (0 trades)",
            help="Measured strictly from this backtest sample — NOT a future probability guarantee.",
        )
        b4.metric("Net P&L (After Costs)", f"Rs {bt.net_pnl_inr:,.2f}")
        b5.metric("Max Drawdown", f"Rs {bt.max_drawdown_inr:,.2f}")
        b6.metric("Charges + Slippage", f"Rs {bt.total_charges_inr + bt.total_slippage_inr:,.2f}")

        st.plotly_chart(build_equity_curve_chart(bt.equity_curve), use_container_width=True)

        if bt.exit_reason_counts:
            st.markdown("**Exit Reasons:** " + " • ".join(f"`{k}`: {v}" for k, v in bt.exit_reason_counts.items()))

        trades_df = trades_to_dataframe(bt.trades)
        st.dataframe(trades_df, use_container_width=True, hide_index=True)

        col_dl, col_path = st.columns([1, 3])
        with col_dl:
            st.download_button(
                label="Download Backtest CSV",
                data=trades_df.to_csv(index=False).encode("utf-8"),
                file_name=f"backtest_{bt.symbol}_{bt.scenario}_{strike_mode}.csv",
                mime="text/csv",
            )
        with col_path:
            if bt.csv_path:
                st.caption(f"Saved automatically to: `{bt.csv_path}`")


if __name__ == "__main__":
    main()
