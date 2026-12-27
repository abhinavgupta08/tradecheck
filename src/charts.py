"""Plotly chart builders for the Streamlit dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def _filter_session_day(df: pd.DataFrame, trading_date: object) -> pd.DataFrame:
    if df.empty:
        return df
    return df.loc[df["timestamp"].dt.date == trading_date].copy()


def build_1m_chart(
    fut_1m: pd.DataFrame,
    trading_date: object,
    ema_fast_n: int,
    ema_slow_n: int,
    orh_display: float | None = None,
    orl_display: float | None = None,
    or_label_suffix: str = "",
) -> go.Figure:
    """1-minute Futures candlestick chart with VWAP, EMAs, optional ORH/ORL, and volume."""
    df = _filter_session_day(fut_1m, trading_date)
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.74, 0.26],
        subplot_titles=("1m Futures Candles (VWAP & EMAs)", "1m Futures Volume vs 20-bar Avg"),
    )

    if df.empty:
        fig.update_layout(height=460, template="plotly_white", title="No 1m futures candles available")
        return fig

    fig.add_trace(
        go.Candlestick(
            x=df["timestamp"],
            open=df["open"],
            high=df["high"],
            low=df["low"],
            close=df["close"],
            name="Futures 1m",
            increasing_line_color="#16a34a",
            decreasing_line_color="#dc2626",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=df["timestamp"], y=df["vwap"], mode="lines", name="VWAP", line=dict(color="#2563eb", width=2)),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=df["timestamp"], y=df["ema_fast"], mode="lines", name=f"EMA{ema_fast_n}", line=dict(color="#f59e0b", width=1.5)),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=df["timestamp"], y=df["ema_slow"], mode="lines", name=f"EMA{ema_slow_n}", line=dict(color="#7c3aed", width=1.5)),
        row=1,
        col=1,
    )

    if orh_display is not None:
        fig.add_hline(
            y=orh_display,
            line_dash="dash",
            line_color="#0f766e",
            annotation_text=f"ORH{or_label_suffix} {orh_display:,.1f}",
            annotation_position="top left",
            row=1,
            col=1,
        )
    if orl_display is not None:
        fig.add_hline(
            y=orl_display,
            line_dash="dash",
            line_color="#b91c1c",
            annotation_text=f"ORL{or_label_suffix} {orl_display:,.1f}",
            annotation_position="bottom left",
            row=1,
            col=1,
        )

    bar_colors = ["#16a34a" if c >= o else "#dc2626" for o, c in zip(df["open"], df["close"])]
    fig.add_trace(
        go.Bar(x=df["timestamp"], y=df["volume"], name="Futures Vol", marker_color=bar_colors, opacity=0.75),
        row=2,
        col=1,
    )
    if "vol_avg" in df.columns:
        fig.add_trace(
            go.Scatter(x=df["timestamp"], y=df["vol_avg"], mode="lines", name="Vol SMA", line=dict(color="#111827", width=1.4, dash="dot")),
            row=2,
            col=1,
        )

    fig.update_layout(
        height=500,
        template="plotly_white",
        xaxis_rangeslider_visible=False,
        margin=dict(l=40, r=20, t=40, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def build_5m_chart(
    fut_5m: pd.DataFrame,
    trading_date: object,
    ema_fast_n: int,
    ema_slow_n: int,
    rsi_n: int,
    rsi_put_min: float = 30.0,
    rsi_call_max: float = 70.0,
) -> go.Figure:
    """5-minute Futures candlestick chart with VWAP, EMAs, and RSI panel."""
    df = _filter_session_day(fut_5m, trading_date)
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.70, 0.30],
        subplot_titles=(
            "5m Complete Futures Candles (VWAP & EMAs)",
            f"5m RSI({rsi_n})",
        ),
    )

    if df.empty:
        fig.update_layout(height=460, template="plotly_white", title="No complete 5m futures candles available")
        return fig

    fig.add_trace(
        go.Candlestick(
            x=df["timestamp"],
            open=df["open"],
            high=df["high"],
            low=df["low"],
            close=df["close"],
            name="Futures 5m",
            increasing_line_color="#16a34a",
            decreasing_line_color="#dc2626",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=df["timestamp"], y=df["vwap"], mode="lines", name="VWAP", line=dict(color="#2563eb", width=2)),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=df["timestamp"], y=df["ema_fast"], mode="lines", name=f"EMA{ema_fast_n}", line=dict(color="#f59e0b", width=1.6)),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=df["timestamp"], y=df["ema_slow"], mode="lines", name=f"EMA{ema_slow_n}", line=dict(color="#7c3aed", width=1.6)),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(x=df["timestamp"], y=df["rsi"], mode="lines+markers", name=f"RSI({rsi_n})", line=dict(color="#0284c7", width=1.8), marker=dict(size=4)),
        row=2,
        col=1,
    )
    fig.add_hline(y=rsi_call_max, line_dash="dash", line_color="#16a34a", row=2, col=1)
    fig.add_hline(y=50.0, line_dash="dot", line_color="#6b7280", row=2, col=1)
    fig.add_hline(y=rsi_put_min, line_dash="dash", line_color="#dc2626", row=2, col=1)

    fig.update_yaxes(range=[10, 90], row=2, col=1)
    fig.update_layout(
        height=500,
        template="plotly_white",
        xaxis_rangeslider_visible=False,
        margin=dict(l=40, r=20, t=40, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def build_oi_clues_chart(
    option_chain_closed: pd.DataFrame,
    atm_strike: int | None,
    strike_step: int,
    lookback_minutes: int,
    selected_expiry: str | None = None,
) -> go.Figure:
    """Bar chart of OI change over the last N minutes across strikes near ATM (single expiry only)."""
    fig = go.Figure()
    if option_chain_closed.empty or atm_strike is None:
        fig.update_layout(height=340, template="plotly_white", title="OI and Volume Clues — Data Unavailable")
        return fig

    opt = option_chain_closed
    if selected_expiry and "expiry" in opt.columns:
        opt = opt.loc[opt["expiry"].astype(str).str.strip() == selected_expiry]
    if opt.empty:
        fig.update_layout(height=340, template="plotly_white", title="OI and Volume Clues — Selected Expiry Missing")
        return fig

    latest_ts = opt["timestamp"].max()
    prev_ts = latest_ts - pd.Timedelta(minutes=lookback_minutes)
    strikes = [atm_strike + k * strike_step for k in range(-3, 4)]

    now_df = opt.loc[
        (opt["timestamp"] == latest_ts) & (opt["strike"].isin(strikes))
    ][["strike", "option_type", "oi"]].rename(columns={"oi": "oi_now"})
    prev_df = opt.loc[
        (opt["timestamp"] == prev_ts) & (opt["strike"].isin(strikes))
    ][["strike", "option_type", "oi"]].rename(columns={"oi": "oi_prev"})

    merged = now_df.merge(prev_df, on=["strike", "option_type"], how="inner")
    if merged.empty:
        fig.update_layout(height=340, template="plotly_white", title="OI and Volume Clues — Insufficient Lookback")
        return fig

    merged["oi_change"] = merged["oi_now"] - merged["oi_prev"]
    ce = merged.loc[merged["option_type"] == "CE"].sort_values("strike")
    pe = merged.loc[merged["option_type"] == "PE"].sort_values("strike")

    fig.add_trace(
        go.Bar(x=ce["strike"].astype(str), y=ce["oi_change"], name="CE OI Δ", marker_color="#dc2626")
    )
    fig.add_trace(
        go.Bar(x=pe["strike"].astype(str), y=pe["oi_change"], name="PE OI Δ", marker_color="#16a34a")
    )
    fig.add_hline(y=0, line_color="#374151", line_width=1)
    fig.update_layout(
        title=f"OI and Volume Clues: {lookback_minutes}m OI Change by Strike (ATM: {atm_strike})",
        xaxis_title="Strike",
        yaxis_title="OI Change (contracts)",
        barmode="group",
        height=340,
        template="plotly_white",
        margin=dict(l=40, r=20, t=50, b=35),
    )
    return fig


def build_equity_curve_chart(equity_df: pd.DataFrame) -> go.Figure:
    """Line chart of realized cumulative net P&L (after charges & slippage)."""
    fig = go.Figure()
    if equity_df.empty:
        fig.update_layout(height=300, template="plotly_white", title="Backtest Net P&L Curve (No Data)")
        return fig

    fig.add_trace(
        go.Scatter(
            x=equity_df["timestamp"],
            y=equity_df["equity_inr"],
            mode="lines",
            name="Net P&L (INR)",
            line=dict(color="#2563eb", width=2.2),
            fill="tozeroy",
            fillcolor="rgba(37, 99, 235, 0.12)",
        )
    )
    fig.add_hline(y=0, line_dash="dot", line_color="#6b7280")
    fig.update_layout(
        title="Realized Net P&L Curve (After Charges & Slippage)",
        xaxis_title="Time (IST)",
        yaxis_title="Cumulative Net P&L (INR)",
        height=300,
        template="plotly_white",
        margin=dict(l=40, r=20, t=45, b=35),
    )
    return fig
