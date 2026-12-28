import streamlit as st
import pandas as pd
import yfinance as yf
import plotly.graph_objects as go
from datetime import datetime

# --- SYMBOL MAPPING (4 Indian Indices) ---
INDEX_MAP = {
    "NIFTY": "^NSEI",
    "BANKNIFTY": "^NSEBANK",
    "FINNIFTY": "NIFTY_FIN_SERVICE.NS",
    "SENSEX": "^BSESN"
}

STRATEGIES = ["EMA_9_21", "VWAP_Breakout", "ORB_15m", "RSI_Reversal", "SuperTrend"]

# --- CACHED LOADERS ---
@st.cache_data(ttl=4)  # 5s refresh ke saath CSV fast read karne ke liye
def load_trades():
    try:
        df = pd.read_csv("trades_log.csv")
        for col in ["entry_time", "exit_time"]:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors="coerce")
        return df
    except FileNotFoundError:
        return pd.DataFrame()

@st.cache_data(ttl=30)  # yfinance rate-limit se bachne ke liye 30s cache
def fetch_candles(ticker, interval="5m", period="1d"):
    data = yf.download(ticker, period=period, interval=interval, progress=False)
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    data = data.reset_index()
    time_col = "Datetime" if "Datetime" in data.columns else "Date"
    data["Datetime"] = pd.to_datetime(data[time_col]).dt.tz_localize(None)
    return data

# --- LIVE CHART FRAGMENT (5 SECOND AUTO-REFRESH) ---
@st.fragment(run_every=5)
def render_live_chart_feed(selected_index, timeframe, period, strategy_filter):
    ticker = INDEX_MAP[selected_index]
    candles = fetch_candles(ticker, interval=timeframe, period=period)
    trades = load_trades()

    st.caption(f"Auto-refresh: 5s | Last UI sync: {datetime.now().strftime('%H:%M:%S')} | CSV cache: 4s | Candles cache: 30s")

    fig = go.Figure()

    # 1. Candlestick Chart
    if not candles.empty:
        fig.add_trace(go.Candlestick(
            x=candles["Datetime"],
            open=candles["Open"],
            high=candles["High"],
            low=candles["Low"],
            close=candles["Close"],
            name=selected_index,
            increasing_line_color="#26a69a",
            decreasing_line_color="#ef5350"
        ))

    # 2. Trade Markers (Entry / Exit)
    t_df = pd.DataFrame()
    if not trades.empty:
        idx_col = "symbol" if "symbol" in trades.columns else "index"
        if idx_col in trades.columns and "strategy" in trades.columns:
            t_df = trades[
                (trades[idx_col].str.upper() == selected_index) &
                (trades["strategy"].isin(strategy_filter))
            ].copy()

        if not t_df.empty:
            # BUY Entries
            buys = t_df[t_df["side"].str.upper() == "BUY"] if "side" in t_df.columns else t_df
            if not buys.empty:
                fig.add_trace(go.Scatter(
                    x=buys["entry_time"],
                    y=buys["entry_price"],
                    mode="markers+text",
                    name="BUY Entry",
                    text=buys["strategy"],
                    textposition="bottom center",
                    marker=dict(symbol="triangle-up", size=14, color="#00e676", line=dict(width=1, color="black")),
                    hovertemplate="<b>%{text} (BUY)</b><br>Time: %{x}<br>Entry: %{y:.2f}<extra></extra>"
                ))

            # SELL Entries
            if "side" in t_df.columns:
                sells = t_df[t_df["side"].str.upper() == "SELL"]
                if not sells.empty:
                    fig.add_trace(go.Scatter(
                        x=sells["entry_time"],
                        y=sells["entry_price"],
                        mode="markers+text",
                        name="SELL Entry",
                        text=sells["strategy"],
                        textposition="top center",
                        marker=dict(symbol="triangle-down", size=14, color="#ff1744", line=dict(width=1, color="black")),
                        hovertemplate="<b>%{text} (SELL)</b><br>Time: %{x}<br>Entry: %{y:.2f}<extra></extra>"
                    ))

            # Exits (Closed Trades)
            if "exit_time" in t_df.columns and "exit_price" in t_df.columns:
                closed = t_df.dropna(subset=["exit_time", "exit_price"])
                if not closed.empty:
                    pnl_col = "net_pnl" if "net_pnl" in closed.columns else "pnl"
                    hover_txt = [
                        f"<b>{row['strategy']} EXIT</b><br>Time: {row['exit_time']}<br>Exit: {row['exit_price']:.2f}<br>Net PnL: ₹{row[pnl_col]:.2f}"
                        for _, row in closed.iterrows()
                    ]
                    fig.add_trace(go.Scatter(
                        x=closed["exit_time"],
                        y=closed["exit_price"],
                        mode="markers",
                        name="Exit",
                        marker=dict(symbol="x", size=10, color="#ffd600", line=dict(width=2, color="black")),
                        hovertext=hover_txt,
                        hoverinfo="text"
                    ))

    fig.update_layout(
        height=580,
        xaxis_rangeslider_visible=False,
        template="plotly_dark",
        margin=dict(l=10, r=10, t=30, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    st.plotly_chart(fig, use_container_width=True)

    # 3. Live Setup Status Table (Active vs Closed)
    st.markdown("#### Setup-wise Trade Status")
    if not t_df.empty:
        cols = [c for c in ["strategy", "side", "status", "entry_time", "entry_price", "exit_time", "exit_price", "net_pnl"] if c in t_df.columns]
        st.dataframe(t_df[cols].sort_values("entry_time", ascending=False), use_container_width=True)
    else:
        st.info(f"Abhi {selected_index} ke selected setups mein koi logged trade nahi hai.")


# --- TABS SETUP ---
tab_overview, tab_live, tab_strategies = st.tabs(["Overview & Stats", "Live Chart Feed (5s)", "Per-Strategy Tabs"])

with tab_overview:
    # Aapka existing overview / summary / equity curve code yahan rahega
    st.write("Aapka existing Overview content yahan aayega.")

with tab_live:
    st.subheader("Live Chart & Setup Trade Markers")
    c1, c2, c3, c4 = st.columns([2, 2, 2, 3])
    with c1:
        sel_index = st.selectbox("Index", list(INDEX_MAP.keys()), key="live_idx")
    with c2:
        sel_tf = st.selectbox("Timeframe", ["1m", "5m", "15m"], index=1, key="live_tf")
    with c3:
        sel_period = st.selectbox("Range", ["1d", "5d"], index=0, key="live_range")
    with c4:
        sel_strats = st.multiselect("Setups", STRATEGIES, default=STRATEGIES, key="live_strats")

    # Sirf yeh section har 5 second mein refresh hoga
    render_live_chart_feed(sel_index, sel_tf, sel_period, sel_strats)

with tab_strategies:
    # Aapka existing per-strategy tabs code yahan rahega
    st.write("Aapke existing per-strategy tabs yahan aayenge.")
