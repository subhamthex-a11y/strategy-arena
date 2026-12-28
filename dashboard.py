import streamlit as st
import pandas as pd
import os

# --- PAGE CONFIG ---
st.set_page_config(page_title="Strategy Arena", layout="wide")
st.title("Strategy Arena - Multi-Strategy Simulator")

LOG_FILE = "trades_log.csv"
STRATEGIES = ["EMA_9_21", "VWAP_Breakout", "ORB_15m", "RSI_Reversal", "SuperTrend"]

# --- SIDEBAR CONTROLS ---
st.sidebar.header("Simulation Settings")
capital = st.sidebar.number_input("Initial Capital (₹)", min_value=10000, value=100000, step=10000)
timeframe = st.sidebar.selectbox("Timeframe", ["1m", "5m", "15m"], index=1)
brokerage_per_trade = st.sidebar.number_input("Brokerage per Trade (₹)", min_value=0, value=40, step=10)

if st.sidebar.button("Refresh Data"):
    st.rerun()

# --- LOAD & CLEAN DATA ---
if not os.path.exists(LOG_FILE):
    st.warning(f"`{LOG_FILE}` file nahi mili. Pehle `strategy_arena.py` run karein taaki trades log ho sakein.")
    st.stop()

try:
    df = pd.read_csv(LOG_FILE)
except Exception as e:
    st.error(f"`{LOG_FILE}` read karne mein error aaya: {e}")
    st.stop()

if df.empty:
    st.info("Abhi `trades_log.csv` khali hai. Koi trade logged nahi mila.")
    st.stop()

# Flexible column detection (taaki alag column names par KeyError na aaye)
col_lower = {c.lower(): c for c in df.columns}
strat_col = col_lower.get("strategy")
pnl_col = col_lower.get("net_pnl") or col_lower.get("pnl")
sym_col = col_lower.get("symbol") or col_lower.get("index")
time_col = col_lower.get("entry_time") or col_lower.get("time") or col_lower.get("date")

# Ensure PnL numeric ho
if pnl_col:
    df[pnl_col] = pd.to_numeric(df[pnl_col], errors="coerce").fillna(0)

# Index Filter (agar CSV mein symbol/index column ho)
if sym_col:
    indices = ["ALL"] + sorted(df[sym_col].dropna().astype(str).unique().tolist())
    selected_idx = st.sidebar.selectbox("Filter by Index", indices)
    if selected_idx != "ALL":
        df = df[df[sym_col].astype(str) == selected_idx]

# --- HELPER FUNCTION: METRICS ---
def show_metrics(sub_df, base_capital):
    total_trades = len(sub_df)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Trades", total_trades)

    if pnl_col and total_trades > 0:
        wins = len(sub_df[sub_df[pnl_col] > 0])
        win_rate = (wins / total_trades) * 100
        net_pnl = sub_df[pnl_col].sum()
        # Agar CSV mein net_pnl column nahi tha, toh brokerage estimate dikhayein
        if pnl_col.lower() != "net_pnl":
            net_pnl -= total_trades * brokerage_per_trade

        c2.metric("Win Rate", f"{win_rate:.1f}%")
        c3.metric("Net P&L (₹)", f"{net_pnl:,.2f}")
        c4.metric("Current Capital (₹)", f"{base_capital + net_pnl:,.2f}")
    else:
        c2.metric("Win Rate", "0.0%")
        c3.metric("Net P&L (₹)", "0.00")
        c4.metric("Current Capital (₹)", f"{base_capital:,.2f}")

# --- TABS: OVERVIEW + PER-STRATEGY ---
tabs = st.tabs(["Overview"] + STRATEGIES)

with tabs[0]:
    st.subheader(f"Overview (Timeframe: {timeframe})")
    show_metrics(df, capital)

    # Equity curve (built-in Streamlit chart, no Plotly needed)
    if pnl_col and not df.empty:
        st.markdown("#### Cumulative P&L Curve")
        eq_df = df.copy()
        if time_col:
            eq_df[time_col] = pd.to_datetime(eq_df[time_col], errors="coerce")
            eq_df = eq_df.sort_values(time_col)
        eq_df["Cumulative_PnL"] = eq_df[pnl_col].cumsum()
        st.line_chart(eq_df["Cumulative_PnL"], use_container_width=True)

    # Strategy-wise Summary Table
    if strat_col and pnl_col:
        st.markdown("#### Strategy-wise Breakdown")
        summary = df.groupby(strat_col).agg(
            Trades=(pnl_col, "count"),
            Wins=(pnl_col, lambda x: (x > 0).sum()),
            Total_PnL=(pnl_col, "sum")
        ).reset_index()
        summary["Win Rate %"] = (summary["Wins"] / summary["Trades"] * 100).round(1)
        st.dataframe(summary, use_container_width=True)

    st.markdown("#### All Logged Trades")
    st.dataframe(df, use_container_width=True)

# --- PER-STRATEGY TABS ---
for i, strat in enumerate(STRATEGIES, start=1):
    with tabs[i]:
        st.subheader(f"{strat} Performance")
        if strat_col:
            s_df = df[df[strat_col].astype(str) == strat]
            if s_df.empty:
                st.info(f"Abhi `{strat}` mein koi trade logged nahi hai.")
            else:
                show_metrics(s_df, capital)
                if pnl_col:
                    st.markdown(f"#### {strat} Cumulative P&L")
                    st.line_chart(s_df[pnl_col].cumsum().reset_index(drop=True), use_container_width=True)
                st.markdown("#### Trade Log")
                st.dataframe(s_df, use_container_width=True)
        else:
            st.warning("`trades_log.csv` mein `strategy` column nahi mila.")
            st.dataframe(df, use_container_width=True)
