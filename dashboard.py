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
# =====================================================

st.title("📊 Strategy Arena — Multi-Strategy Simulator")
st.caption("5 Parallel Setups • Strict 1:3 R:R • Cost-to-Cost Trail @ 1:1 • Auto Brokerage ₹40/trade")

# Sidebar Controls
with st.sidebar:
    st.header("Controls")
    if st.button("🔄 Run 5-Day Backtest", use_container_width=True, type="primary"):
        with st.spinner("5 trading din ka 1m data fetch & backtest chal raha hai..."):
            result = subprocess.run(
                [sys.executable, "strategy_arena.py", "--backtest"],
                capture_output=True,
                text=True,
            )
            if result.returncode == 0:
                st.success("Backtest complete! Dashboard updated.")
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

    st.info("Live market mode ke liye alag terminal mein `python3 strategy_arena.py` chalao — yeh dashboard har Refresh par naye trades dikhayega.")

# Load Data
if not os.path.exists(CSV_FILE):
    st.warning("Abhi koi `trades_log.csv` nahi mili. Left sidebar mein **Run 5-Day Backtest** par click karo.")
    st.stop()

df = pd.read_csv(CSV_FILE)

if df.empty:
    st.info("Log file khali hai. Left sidebar se Backtest run karo ya Live mode mein trades aane do.")
    st.stop()

# Filters in Sidebar
with st.sidebar:
    st.divider()
    st.subheader("Filters")
    mode_opts = ["ALL"] + sorted(df["Mode"].dropna().unique().tolist())
    sel_mode = st.selectbox("Mode", mode_opts)
    strat_opts = ["ALL"] + sorted(df["Strategy"].dropna().unique().tolist())
    sel_strat = st.selectbox("Strategy", strat_opts)
    sym_opts = ["ALL"] + sorted(df["Symbol"].dropna().unique().tolist())
    sel_sym = st.selectbox("Index", sym_opts)

filtered = df.copy()
if sel_mode != "ALL":
    filtered = filtered[filtered["Mode"] == sel_mode]
if sel_strat != "ALL":
    filtered = filtered[filtered["Strategy"] == sel_strat]
if sel_sym != "ALL":
    filtered = filtered[filtered["Symbol"] == sel_sym]

# ==================== TOP KPI METRICS ====================
total_trades = len(filtered)
wins = int((filtered["Outcome"] == "WIN").sum())
losses = int((filtered["Outcome"] == "LOSS").sum())
be = int((filtered["Outcome"] == "BE").sum())
win_rate = (wins / total_trades * 100) if total_trades > 0 else 0.0
gross_pnl = filtered["Gross_PnL"].sum()
total_brok = filtered["Brokerage"].sum()
net_pnl = filtered["Net_PnL"].sum()

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total Trades", total_trades, f"{wins}W / {losses}L / {be}BE")
c2.metric("Win Rate", f"{win_rate:.1f}%")
c3.metric("Gross P&L", f"₹{gross_pnl:,.0f}")
c4.metric("Brokerage", f"₹{total_brok:,.0f}")
c5.metric("Net P&L", f"₹{net_pnl:,.0f}")

st.divider()

# ==================== STRATEGY SUMMARY ====================
col_left, col_right = st.columns([1.2, 1])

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
    st.dataframe(summary, use_container_width=True, hide_index=True)

with col_right:
    st.subheader("Net P&L by Strategy")
    chart_data = summary.set_index("Strategy")["Net_PnL"]
    st.bar_chart(chart_data)

# ==================== EQUITY CURVE ====================
st.subheader("Cumulative Net P&L (Equity Curve)")
eq_df = filtered.copy()
eq_df["Timestamp"] = pd.to_datetime(eq_df["Timestamp"], errors="coerce")
eq_df = eq_df.sort_values("Timestamp").reset_index(drop=True)
eq_df["Cumulative_PnL"] = eq_df["Net_PnL"].cumsum()
st.line_chart(eq_df["Cumulative_PnL"])

# ==================== TRADE LOG TABLE ====================
st.subheader("All Closed Trades")
st.dataframe(
    filtered.sort_values("Timestamp", ascending=False),
    use_container_width=True,
    hide_index=True,
)
