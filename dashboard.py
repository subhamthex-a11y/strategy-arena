import streamlit as st
import pandas as pd
import os
import calendar
import requests
from datetime import datetime

# --- PAGE CONFIG ---
st.set_page_config(page_title="Strategy Arena", layout="wide")
st.title("Strategy Arena - Multi-Strategy Simulator")

LOG_FILE = "trades_log.csv"
STRATEGIES = ["EMA_9_21", "VWAP_Breakout", "ORB_15m", "RSI_Reversal", "SuperTrend"]

# --- SIDEBAR CONTROLS ---
st.sidebar.header("Simulation Settings")
capital = st.sidebar.number_input("Initial Capital (₹)", min_value=1000, value=10000, step=1000)
timeframe = st.sidebar.selectbox("Timeframe", ["1m", "5m", "15m"], index=1)
brokerage_per_trade = st.sidebar.number_input("Brokerage per Trade (₹)", min_value=0, value=40, step=10)

st.sidebar.markdown("---")
st.sidebar.subheader("AI Analyst Settings")
# Streamlit secrets ya sidebar input se Gemini API Key lein
default_key = st.secrets.get("GEMINI_API_KEY", "") if hasattr(st, "secrets") else ""
gemini_api_key = st.sidebar.text_input("Gemini API Key (Free AI Studio)", value=default_key, type="password")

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

# Flexible column detection
col_lower = {c.lower(): c for c in df.columns}
strat_col = col_lower.get("strategy")
pnl_col = col_lower.get("net_pnl") or col_lower.get("pnl")
sym_col = col_lower.get("symbol") or col_lower.get("index")
time_col = col_lower.get("entry_time") or col_lower.get("time") or col_lower.get("date")

if pnl_col:
    df[pnl_col] = pd.to_numeric(df[pnl_col], errors="coerce").fillna(0)
    # Agar CSV mein net_pnl nahi hai toh net calculation ke liye helper column banayein
    if pnl_col.lower() != "net_pnl":
        df["_net_pnl"] = df[pnl_col] - brokerage_per_trade
    else:
        df["_net_pnl"] = df[pnl_col]
else:
    df["_net_pnl"] = 0.0

if time_col:
    df["_dt"] = pd.to_datetime(df[time_col], errors="coerce")
    df["_date"] = df["_dt"].dt.date
else:
    df["_dt"] = pd.NaT
    df["_date"] = None

# Index Filter
if sym_col:
    indices = ["ALL"] + sorted(df[sym_col].dropna().astype(str).unique().tolist())
    selected_idx = st.sidebar.selectbox("Filter by Index", indices)
    if selected_idx != "ALL":
        df = df[df[sym_col].astype(str) == selected_idx]

# --- HELPER: METRICS ---
def show_metrics(sub_df, base_capital):
    total_trades = len(sub_df)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Trades", total_trades)
    if total_trades > 0:
        wins = len(sub_df[sub_df["_net_pnl"] > 0])
        win_rate = (wins / total_trades) * 100
        net_pnl = sub_df["_net_pnl"].sum()
        c2.metric("Win Rate", f"{win_rate:.1f}%")
        c3.metric("Net P&L (₹)", f"{net_pnl:,.2f}")
        c4.metric("Current Capital (₹)", f"{base_capital + net_pnl:,.2f}")
    else:
        c2.metric("Win Rate", "0.0%")
        c3.metric("Net P&L (₹)", "0.00")
        c4.metric("Current Capital (₹)", f"{base_capital:,.2f}")

# --- HELPER: DATA SUMMARY FOR AI MEMORY ---
def build_data_context(data_df, base_cap):
    lines = [
        f"Starting Capital: ₹{base_cap:,.2f}",
        f"Total Logged Trades: {len(data_df)}",
        f"Overall Net P&L: ₹{data_df['_net_pnl'].sum():,.2f}",
        f"Brokerage assumed per trade: ₹{brokerage_per_trade}",
        "\n--- Strategy-wise Performance ---"
    ]
    if strat_col:
        for s, grp in data_df.groupby(strat_col):
            w = (grp["_net_pnl"] > 0).sum()
            wr = (w / len(grp) * 100) if len(grp) else 0
            lines.append(
                f"{s}: Trades={len(grp)}, Wins={w}, WinRate={wr:.1f}%, "
                f"NetPnL=₹{grp['_net_pnl'].sum():,.2f}, Best=₹{grp['_net_pnl'].max():,.2f}, Worst=₹{grp['_net_pnl'].min():,.2f}"
            )
    if sym_col:
        lines.append("\n--- Index-wise Performance ---")
        for idx, grp in data_df.groupby(sym_col):
            lines.append(f"{idx}: Trades={len(grp)}, NetPnL=₹{grp['_net_pnl'].sum():,.2f}")
    if "_date" in data_df.columns and data_df["_date"].notna().any():
        lines.append("\n--- Recent Daily P&L ---")
        daily = data_df.groupby("_date")["_net_pnl"].agg(["count", "sum"]).tail(10)
        for d, row in daily.iterrows():
            lines.append(f"{d}: {int(row['count'])} trades, NetPnL=₹{row['sum']:,.2f}")
    return "\n".join(lines)

# --- HELPER: CALL GEMINI API WITH CHAT HISTORY ---
def ask_gemini(api_key, system_context, chat_history, user_prompt):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
    contents = []
    # History + System Data Context
    contents.append({
        "role": "user",
        "parts": [{"text": f"You are a concise, practical Indian intraday trading coach analyzing the user's Strategy Arena simulator data. Reply in natural Hinglish. Always refer to this live data:\n{system_context}"}]
    })
    contents.append({
        "role": "model",
        "parts": [{"text": "Samajh gaya. Maine aapke Strategy Arena ka saara data yaad rakh liya hai. Puchiye kaunse setup ka analysis chahiye."}]
    })
    for msg in chat_history:
        role = "user" if msg["role"] == "user" else "model"
        contents.append({"role": role, "parts": [{"text": msg["content"]}]})
    contents.append({"role": "user", "parts": [{"text": user_prompt}]})

    payload = {"contents": contents}
    resp = requests.post(url, json=payload, timeout=30)
    if resp.status_code == 200:
        data = resp.json()
        return data["candidates"][0]["content"]["parts"][0]["text"]
    else:
        return f"API Error ({resp.status_code}): {resp.text[:200]}"

# --- HELPER: RENDER HTML P&L CALENDAR ---
def render_pnl_calendar(data_df, year, month):
    if data_df["_date"].isna().all():
        st.info("CSV mein valid date/time column nahi mila calendar banane ke liye.")
        return

    daily = data_df.groupby("_date").agg(
        pnl=("_net_pnl", "sum"),
        trades=("_net_pnl", "count")
    ).to_dict(orient="index")

    cal = calendar.monthcalendar(year, month)
    days_header = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

    html = """
    <style>
        .cal-table { width: 100%; border-collapse: collapse; table-layout: fixed; }
        .cal-table th { background: #1e222d; color: #b2b5be; padding: 8px; border: 1px solid #2a2e39; text-align: center; }
        .cal-table td { height: 85px; vertical-align: top; padding: 6px; border: 1px solid #2a2e39; font-family: sans-serif; }
        .day-num { font-size: 12px; color: #9ea3b0; font-weight: bold; }
        .pnl-pos { background-color: rgba(38, 166, 154, 0.25); color: #26a69a; }
        .pnl-neg { background-color: rgba(239, 83, 80, 0.25); color: #ef5350; }
        .pnl-zero { background-color: #131722; color: #787b86; }
        .pnl-val { font-size: 14px; font-weight: bold; margin-top: 8px; text-align: center; }
        .trade-cnt { font-size: 11px; color: #d1d4dc; text-align: center; margin-top: 2px; }
    </style>
    <table class="cal-table"><tr>
    """
    for h in days_header:
        html += f"<th>{h}</th>"
    html += "</tr>"

    for week in cal:
        html += "<tr>"
        for day in week:
            if day == 0:
                html += "<td class='pnl-zero'></td>"
            else:
                d_obj = datetime(year, month, day).date()
                if d_obj in daily:
                    p = daily[d_obj]["pnl"]
                    t = daily[d_obj]["trades"]
                    cls = "pnl-pos" if p > 0 else ("pnl-neg" if p < 0 else "pnl-zero")
                    sign = "+" if p > 0 else ""
                    html += f"<td class='{cls}'><div class='day-num'>{day}</div><div class='pnl-val'>{sign}₹{p:,.0f}</div><div class='trade-cnt'>{t} trade{'s' if t > 1 else ''}</div></td>"
                else:
                    html += f"<td class='pnl-zero'><div class='day-num'>{day}</div></td>"
        html += "</tr>"
    html += "</table>"
    st.markdown(html, unsafe_allow_html=True)

# --- TABS ---
tab_names = ["Overview", "P&L Calendar", "AI Analyst"] + STRATEGIES
tabs = st.tabs(tab_names)

# 1. OVERVIEW TAB
with tabs[0]:
    st.subheader(f"Overview (Timeframe: {timeframe})")
    show_metrics(df, capital)

    st.markdown("#### Cumulative P&L Curve")
    eq_df = df.sort_values("_dt") if df["_dt"].notna().any() else df.copy()
    eq_df["Cumulative_PnL"] = eq_df["_net_pnl"].cumsum()
    st.line_chart(eq_df["Cumulative_PnL"], use_container_width=True)

    if strat_col:
        st.markdown("#### Strategy-wise Breakdown")
        summary = df.groupby(strat_col).agg(
            Trades=("_net_pnl", "count"),
            Wins=("_net_pnl", lambda x: (x > 0).sum()),
            Net_PnL=("_net_pnl", "sum")
        ).reset_index()
        summary["Win Rate %"] = (summary["Wins"] / summary["Trades"] * 100).round(1)
        st.dataframe(summary, use_container_width=True)

    st.markdown("#### All Logged Trades")
    st.dataframe(df.drop(columns=["_dt", "_date", "_net_pnl"], errors="ignore"), use_container_width=True)

# 2. P&L CALENDAR TAB
with tabs[1]:
    st.subheader("Monthly P&L Calendar")
    valid_dates = df["_date"].dropna()
    default_year = valid_dates.max().year if not valid_dates.empty else datetime.now().year
    default_month = valid_dates.max().month if not valid_dates.empty else datetime.now().month

    cc1, cc2 = st.columns(2)
    with cc1:
        sel_year = st.selectbox("Year", list(range(default_year - 1, default_year + 2)), index=1)
    with cc2:
        sel_month = st.selectbox(
            "Month",
            list(range(1, 13)),
            index=default_month - 1,
            format_func=lambda m: calendar.month_name[m]
        )

    render_pnl_calendar(df, sel_year, sel_month)

    # Selected month summary
    m_df = df[df["_dt"].dt.year.eq(sel_year) & df["_dt"].dt.month.eq(sel_month)]
    st.markdown(f"**{calendar.month_name[sel_month]} {sel_year} Summary**")
    show_metrics(m_df, capital)

# 3. AI ANALYST TAB (WITH MEMORY)
with tabs[2]:
    st.subheader("AI Strategy Analyst")
    data_context = build_data_context(df, capital)

    with st.expander("View Data Summary Sent to AI"):
        st.code(data_context)

    if "ai_messages" not in st.session_state:
        st.session_state.ai_messages = []

    col_a, col_b = st.columns([3, 1])
    with col_b:
        if st.button("Clear Chat Memory"):
            st.session_state.ai_messages = []
            st.rerun()

    # Display chat history
    for msg in st.session_state.ai_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Chat input
    user_q = st.chat_input("Pucho: Kaunsa setup sabse best chal raha hai? Kis strategy ko band karun?")
    if user_q:
        st.session_state.ai_messages.append({"role": "user", "content": user_q})
        with st.chat_message("user"):
            st.markdown(user_q)

        with st.chat_message("assistant"):
            if not gemini_api_key:
                reply = "Please sidebar mein apna free **Gemini API Key** (Google AI Studio) paste karein."
            else:
                with st.spinner("Data analyze kar raha hun..."):
                    reply = ask_gemini(gemini_api_key, data_context, st.session_state.ai_messages[:-1], user_q)
            st.markdown(reply)
            st.session_state.ai_messages.append({"role": "assistant", "content": reply})

# 4. PER-STRATEGY TABS
for i, strat in enumerate(STRATEGIES, start=3):
    with tabs[i]:
        st.subheader(f"{strat} Performance")
        if strat_col:
            s_df = df[df[strat_col].astype(str) == strat]
            if s_df.empty:
                st.info(f"Abhi `{strat}` mein koi trade logged nahi hai.")
            else:
                show_metrics(s_df, capital)
                st.markdown(f"#### {strat} Cumulative P&L")
                st.line_chart(s_df["_net_pnl"].cumsum().reset_index(drop=True), use_container_width=True)
                st.markdown("#### Trade Log")
                st.dataframe(s_df.drop(columns=["_dt", "_date", "_net_pnl"], errors="ignore"), use_container_width=True)
        else:
            st.warning("`trades_log.csv` mein `strategy` column nahi mila.")
