import os
import sys
import subprocess
import pandas as pd
import streamlit as st

# ==================== PAGE CONFIG ====================
st.set_page_config(
    page_title="Strategy Arena | Simulator Dashboard",
    page_icon="📊",
    layout="wide",
)

CSV_FILE = "trades_log.csv"
STRATEGIES = ["EMA_9_21", "VWAP_Breakout", "ORB_15m", "RSI_Reversal", "SuperTrend"]
# =====================================================

st.title("📊 Strategy Arena — Multi-Strategy Simulator")
st.caption("5 Parallel Setups • Strict 1:3 R:R • Cost-to-Cost Trail @ 1:1 • Auto Brokerage ₹40/trade")

# ==================== SIDEBAR CONTROLS ====================
with st.sidebar:
    st.header("⚙️ Settings")

    capital = st.number_input(
        "Starting Capital (₹)",
        min_value=5000,
        max_value=10000000,
        value=100000,
        step=5000,
    )

    timeframe = st.selectbox(
        "Candle Timeframe",
        ["1m", "5m", "15m", "30m", "1h"],
        index=0,
    )

    # yfinance limits: 1m max ~7d, 5m/15m/30m max 60d
    if timeframe == "1m":
        period_opts = ["1d", "5d", "7d"]
        default_p = 1
    else:
        period_opts = ["5d", "1mo", "60d"]
        default_p = 1

    period = st.selectbox("Backtest Period", period_opts, index=default_p)

    if st.button("🔄 Run Backtest", use_container_width=True, type="primary"):
        with st.spinner(f"{period} ka {timeframe} data fetch & backtest chal raha hai..."):
            result = subprocess.run(
                [
                    sys.executable,
                    "strategy_arena.py",
                    "--backtest",
                    "--timeframe", timeframe,
                    "--period", period,
                    "--capital", str(capital),
                ],
                capture_output=True,
                text=True,
            )
            if result.returncode == 0:
                st.success(f"Backtest complete! ({timeframe} | {period})")
                st.rerun()
            else:
                st.error(f"Error: {result.stderr}")

    if st.button("🔁 Refresh Data", use_container_width=True):
        st.rerun()

    st.divider()
    if os.path.exists(CSV_FILE):
        if st.button("🗑️ Clear Trade Log", use_container_width=True):
            os.remove(CSV_FILE)
            st.warning("trades_log.csv clear kar di gayi.")
            st.rerun()

# ==================== LOAD DATA ====================
if not os.path.exists(CSV_FILE):
    st.warning("Abhi koi `trades_log.csv` nahi mili. Left sidebar mein Capital & Timeframe set karke **Run Backtest** par click karo.")
    st.stop()

df = pd.read_csv(CSV_FILE)

if df.empty:
    st.info("Log file khali hai. Left sidebar se **Run Backtest** click karo.")
    st.stop()

# Sidebar Index Filter
with st.sidebar:
    st.divider()
    st.subheader("Filters")
    sym_opts = ["ALL"] + sorted(df["Symbol"].dropna().unique().tolist())
    sel_sym = st.selectbox("Index", sym_opts)

filtered = df.copy()
if sel_sym != "ALL":
    filtered = filtered[filtered["Symbol"] == sel_sym]

# ==================== HELPER FUNCTION ====================
def show_metrics_and_charts(data_df, base_capital, title_prefix=""):
    total_trades = len(data_df)
    wins = int((data_df["Outcome"] == "WIN").sum())
    losses = int((data_df["Outcome"] == "LOSS").sum())
    be = int((data_df["Outcome"] == "BE").sum())
    win_rate = (wins / total_trades * 100) if total_trades > 0 else 0.0
    gross_pnl = data_df["Gross_PnL"].sum()
    total_brok = data_df["Brokerage"].sum()
    net_pnl = data_df["Net_PnL"].sum()
    roi_pct = (net_pnl / base_capital * 100) if base_capital > 0 else 0.0
    final_cap = base_capital + net_pnl

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Trades", total_trades, f"{wins}W / {losses}L / {be}BE")
    c2.metric("Win Rate", f"{win_rate:.1f}%")
    c3.metric("Gross P&L", f"₹{gross_pnl:,.0f}")
    c4.metric("Brokerage", f"₹{total_brok:,.0f}")
    c5.metric("Net P&L", f"₹{net_pnl:,.0f}", f"{roi_pct:.2f}% ROI")
    c6.metric("Final Capital", f"₹{final_cap:,.0f}")

    if total_trades > 0:
        eq_df = data_df.copy()
        eq_df["Timestamp"] = pd.to_datetime(eq_df["Timestamp"], errors="coerce")
        eq_df = eq_df.sort_values("Timestamp").reset_index(drop=True)
        eq_df["Equity"] = base_capital + eq_df["Net_PnL"].cumsum()
        st.subheader(f"{title_prefix}Equity Curve (Starting: ₹{base_capital:,.0f})")
        st.line_chart(eq_df.set_index("Timestamp")["Equity"])

# ==================== TABS LAYOUT ====================
tab_names = ["📊 Overview"] + STRATEGIES
tabs = st.tabs(tab_names)

# TAB 0: OVERVIEW
with tabs[0]:
    show_metrics_and_charts(filtered, capital, title_prefix="Combined ")
    st.divider()

    col_left, col_right = st.columns([1.3, 1])
    with col_left:
        st.subheader("Strategy Leaderboard")
        summary = (
            filtered.groupby("Strategy")
            .agg(
                Trades=("Net_PnL", "count"),
                Wins=("Outcome", lambda x: (x == "WIN").sum()),
                Losses=("Outcome", lambda x: (x == "LOSS").sum()),
                BE=("Outcome", lambda x: (x == "BE").sum()),
                Gross_PnL=("Gross_PnL", "sum"),
                Brokerage=("Brokerage", "sum"),
                Net_PnL=("Net_PnL", "sum"),
            )
            .reset_index()
            .sort_values("Net_PnL", ascending=False)
        )
        summary["Win_Rate_%"] = (summary["Wins"] / summary["Trades"] * 100).round(1)
        summary["ROI_%"] = (summary["Net_PnL"] / capital * 100).round(2)
        st.dataframe(summary, use_container_width=True, hide_index=True)

    with col_right:
        st.subheader("Net P&L by Strategy")
        st.bar_chart(summary.set_index("Strategy")["Net_PnL"])

    st.subheader("All Closed Trades")
    st.dataframe(
        filtered.sort_values("Timestamp", ascending=False),
        use_container_width=True,
        hide_index=True,
    )

# TABS 1-5: INDIVIDUAL STRATEGIES
for idx, strat_name in enumerate(STRATEGIES, start=1):
    with tabs[idx]:
        st.subheader(f"📌 Strategy: {strat_name}")
        s_df = filtered[filtered["Strategy"] == strat_name]
        if s_df.empty:
            st.info(f"Selected filters mein `{strat_name}` ka koi trade nahi mila.")
        else:
            show_metrics_and_charts(s_df, capital, title_prefix=f"{strat_name} ")
            st.divider()
            st.subheader(f"{strat_name} — Index Breakdown")
            idx_sum = (
                s_df.groupby("Symbol")
                .agg(
                    Trades=("Net_PnL", "count"),
                    Wins=("Outcome", lambda x: (x == "WIN").sum()),
                    Losses=("Outcome", lambda x: (x == "LOSS").sum()),
                    Net_PnL=("Net_PnL", "sum"),
                )
                .reset_index()
            )
            st.dataframe(idx_sum, use_container_width=True, hide_index=True)
            st.subheader(f"{strat_name} — Closed Trades")
            st.dataframe(
                s_df.sort_values("Timestamp", ascending=False),
                use_container_width=True,
                hide_index=True,
            )
