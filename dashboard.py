import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import os
import calendar
import requests
from datetime import datetime

# --- PAGE CONFIG ---
st.set_page_config(page_title="Strategy Arena", layout="wide")
st.title("Strategy Arena - Multi-Strategy Simulator")

LOG_FILE = "trades_log.csv"
STRATEGIES = ["EMA_9_21", "VWAP_Breakout", "ORB_15m", "RSI_Reversal", "SuperTrend"]
INDEX_MAP = {
    "NIFTY": "^NSEI",
    "BANKNIFTY": "^NSEBANK",
    "FINNIFTY": "NIFTY_FIN_SERVICE.NS",
    "SENSEX": "^BSESN"
}

# --- SIDEBAR CONTROLS ---
st.sidebar.header("Simulation Settings")
capital = st.sidebar.number_input("Initial Capital (₹)", min_value=1000, value=10000, step=1000)
timeframe = st.sidebar.selectbox("Timeframe", ["1m", "5m", "15m"], index=1)
brokerage_per_trade = st.sidebar.number_input("Brokerage per Trade (₹)", min_value=0, value=40, step=10)

st.sidebar.markdown("---")
st.sidebar.subheader("AI Analyst Settings")
default_key = st.secrets.get("GEMINI_API_KEY", "") if hasattr(st, "secrets") else ""
gemini_api_key = st.sidebar.text_input("Gemini API Key (Free AI Studio)", value=default_key, type="password")

if st.sidebar.button("Refresh Data"):
    st.rerun()

# --- BACKTEST ENGINE ---
def compute_rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def compute_supertrend(df, period=10, multiplier=3.0):
    high, low, close = df["High"], df["Low"], df["Close"]
    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs()
    ], axis=1).max(axis=1)
    atr = tr.rolling(period).mean()
    hl2 = (high + low) / 2
    upper = hl2 + (multiplier * atr)
    lower = hl2 - (multiplier * atr)

    trend = np.ones(len(df), dtype=int)
    for i in range(1, len(df)):
        if close.iloc[i] > upper.iloc[i - 1]:
            trend[i] = 1
        elif close.iloc[i] < lower.iloc[i - 1]:
            trend[i] = -1
        else:
            trend[i] = trend[i - 1]
    return pd.Series(trend, index=df.index)

def run_backtest(index_name, period="5d", interval="5m", rr=3.0, brokerage=40, qty=1):
    ticker = INDEX_MAP[index_name]
    data = yf.download(ticker, period=period, interval=interval, progress=False)
    if data.empty:
        return pd.DataFrame()
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    data = data.reset_index()
    tcol = "Datetime" if "Datetime" in data.columns else "Date"
    data["Datetime"] = pd.to_datetime(data[tcol]).dt.tz_localize(None)
    data["DateOnly"] = data["Datetime"].dt.date

    # Indicators
    data["EMA9"] = data["Close"].ewm(span=9, adjust=False).mean()
    data["EMA21"] = data["Close"].ewm(span=21, adjust=False).mean()
    data["RSI"] = compute_rsi(data["Close"], 14)
    data["ST"] = compute_supertrend(data, 10, 3.0)

    # VWAP (Volume 0 hone par typical price fallback)
    tp = (data["High"] + data["Low"] + data["Close"]) / 3
    vol = data["Volume"].replace(0, 1)
    data["VWAP"] = (tp * vol).groupby(data["DateOnly"]).cumsum() / vol.groupby(data["DateOnly"]).cumsum()

    # ORB (first 3 candles of each day on 5m = 15m range)
    orb_high = data.groupby("DateOnly")["High"].transform(lambda x: x.iloc[:3].max())
    orb_low = data.groupby("DateOnly")["Low"].transform(lambda x: x.iloc[:3].min())

    # Generate entry signals per strategy
    signals = {
        "EMA_9_21": np.where((data["EMA9"] > data["EMA21"]) & (data["EMA9"].shift(1) <= data["EMA21"].shift(1)), "BUY",
                    np.where((data["EMA9"] < data["EMA21"]) & (data["EMA9"].shift(1) >= data["EMA21"].shift(1)), "SELL", None)),
        "VWAP_Breakout": np.where((data["Close"] > data["VWAP"]) & (data["Close"].shift(1) <= data["VWAP"].shift(1)), "BUY",
                         np.where((data["Close"] < data["VWAP"]) & (data["Close"].shift(1) >= data["VWAP"].shift(1)), "SELL", None)),
        "ORB_15m": np.where((data["Close"] > orb_high) & (data["Close"].shift(1) <= orb_high), "BUY",
                   np.where((data["Close"] < orb_low) & (data["Close"].shift(1) >= orb_low), "SELL", None)),
        "RSI_Reversal": np.where((data["RSI"] > 30) & (data["RSI"].shift(1) <= 30), "BUY",
                        np.where((data["RSI"] < 70) & (data["RSI"].shift(1) >= 70), "SELL", None)),
        "SuperTrend": np.where((data["ST"] == 1) & (data["ST"].shift(1) == -1), "BUY",
                      np.where((data["ST"] == -1) & (data["ST"].shift(1) == 1), "SELL", None)),
    }

    trades = []
    for strat_name, sig_arr in signals.items():
        in_trade = False
        side = None
        entry_price = 0.0
        entry_time = None
        sl = 0.0
        tp_price = 0.0
        risk = 0.0
        trailed = False

        for i in range(20, len(data)):
            row = data.iloc[i]
            if not in_trade:
                sig = sig_arr[i]
                if sig in ("BUY", "SELL"):
                    in_trade = True
                    side = sig
                    entry_price = float(row["Close"])
                    entry_time = row["Datetime"]
                    risk = max(entry_price * 0.002, 10.0)  # ~0.2% index stop-loss
                    trailed = False
                    if side == "BUY":
                        sl = entry_price - risk
                        tp_price = entry_price + (risk * rr)
                    else:
                        sl = entry_price + risk
                        tp_price = entry_price - (risk * rr)
            else:
                high_p, low_p = float(row["High"]), float(row["Low"])
                exit_price = None
                reason = None

                if side == "BUY":
                    # 1:1 cost-to-cost trailing SL
                    if not trailed and high_p >= entry_price + risk:
                        sl = entry_price
                        trailed = True
                    if low_p <= sl:
                        exit_price = sl
                        reason = "C2C_TRAIL" if trailed else "SL"
                    elif high_p >= tp_price:
                        exit_price = tp_price
                        reason = "TP"
                else:
                    if not trailed and low_p <= entry_price - risk:
                        sl = entry_price
                        trailed = True
                    if high_p >= sl:
                        exit_price = sl
                        reason = "C2C_TRAIL" if trailed else "SL"
                    elif low_p <= tp_price:
                        exit_price = tp_price
                        reason = "TP"

                if exit_price is not None:
                    gross_pnl = (exit_price - entry_price) * qty if side == "BUY" else (entry_price - exit_price) * qty
                    net_pnl = gross_pnl - brokerage
                    trades.append({
                        "strategy": strat_name,
                        "symbol": index_name,
                        "side": side,
                        "entry_time": entry_time,
                        "entry_price": round(entry_price, 2),
                        "exit_time": row["Datetime"],
                        "exit_price": round(exit_price, 2),
                        "exit_reason": reason,
                        "gross_pnl": round(gross_pnl, 2),
                        "net_pnl": round(net_pnl, 2)
                    })
                    in_trade = False

    return pd.DataFrame(trades)

# --- LOAD LOGGED TRADES ---
df = pd.DataFrame()
if os.path.exists(LOG_FILE):
    try:
        df = pd.read_csv(LOG_FILE)
    except Exception as e:
        st.error(f"`{LOG_FILE}` read karne mein error aaya: {e}")

# Flexible column detection
col_lower = {c.lower(): c for c in df.columns} if not df.empty else {}
strat_col = col_lower.get("strategy")
pnl_col = col_lower.get("net_pnl") or col_lower.get("pnl")
sym_col = col_lower.get("symbol") or col_lower.get("index")
time_col = col_lower.get("entry_time") or col_lower.get("time") or col_lower.get("date")

if not df.empty:
    if pnl_col:
        df[pnl_col] = pd.to_numeric(df[pnl_col], errors="coerce").fillna(0)
        df["_net_pnl"] = df[pnl_col] - brokerage_per_trade if pnl_col.lower() != "net_pnl" else df[pnl_col]
    else:
        df["_net_pnl"] = 0.0

    if time_col:
        df["_dt"] = pd.to_datetime(df[time_col], errors="coerce")
        df["_date"] = df["_dt"].dt.date
    else:
        df["_dt"] = pd.NaT
        df["_date"] = None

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
    if data_df.empty:
        return "Abhi koi trade logged nahi hai."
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
    return "\n".join(lines)

def ask_gemini(api_key, system_context, chat_history, user_prompt):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
    contents = [
        {"role": "user", "parts": [{"text": f"You are a concise, practical Indian intraday trading coach analyzing the user's Strategy Arena simulator data. Reply in natural Hinglish. Always refer to this live data:\n{system_context}"}]},
        {"role": "model", "parts": [{"text": "Samajh gaya. Maine aapke Strategy Arena ka saara data yaad rakh liya hai. Puchiye kaunse setup ka analysis chahiye."}]}
    ]
    for msg in chat_history:
        contents.append({"role": "user" if msg["role"] == "user" else "model", "parts": [{"text": msg["content"]}]})
    contents.append({"role": "user", "parts": [{"text": user_prompt}]})
    resp = requests.post(url, json={"contents": contents}, timeout=30)
    if resp.status_code == 200:
        return resp.json()["candidates"][0]["content"]["parts"][0]["text"]
    return f"API Error ({resp.status_code}): {resp.text[:200]}"

# --- HELPER: RENDER HTML P&L CALENDAR ---
def render_pnl_calendar(data_df, year, month):
    if data_df.empty or data_df["_date"].isna().all():
        st.info("CSV mein valid date/time column nahi mila calendar banane ke liye.")
        return
    daily = data_df.groupby("_date").agg(pnl=("_net_pnl", "sum"), trades=("_net_pnl", "count")).to_dict(orient="index")
    cal = calendar.monthcalendar(year, month)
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
    </style><table class="cal-table"><tr>
    """ + "".join(f"<th>{h}</th>" for h in ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]) + "</tr>"
    for week in cal:
        html += "<tr>"
        for day in week:
            if day == 0:
                html += "<td class='pnl-zero'></td>"
            else:
                d_obj = datetime(year, month, day).date()
                if d_obj in daily:
                    p, t = daily[d_obj]["pnl"], daily[d_obj]["trades"]
                    cls = "pnl-pos" if p > 0 else ("pnl-neg" if p < 0 else "pnl-zero")
                    sign = "+" if p > 0 else ""
                    html += f"<td class='{cls}'><div class='day-num'>{day}</div><div class='pnl-val'>{sign}₹{p:,.0f}</div><div class='trade-cnt'>{t} trade{'s' if t > 1 else ''}</div></td>"
                else:
                    html += f"<td class='pnl-zero'><div class='day-num'>{day}</div></td>"
        html += "</tr>"
    html += "</table>"
    st.markdown(html, unsafe_allow_html=True)

# --- TABS ---
tab_names = ["Overview", "Backtest", "P&L Calendar", "AI Analyst"] + STRATEGIES
tabs = st.tabs(tab_names)

# 1. OVERVIEW TAB
with tabs[0]:
    st.subheader(f"Overview (Timeframe: {timeframe})")
    if df.empty:
        st.info("Abhi `trades_log.csv` khali hai. **Backtest** tab mein jaakar backtest run karein aur save karein.")
    else:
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

# 2. BACKTEST TAB
with tabs[1]:
    st.subheader("Run 5-Strategy Backtest")
    b1, b2, b3, b4 = st.columns(4)
    with b1:
        bt_index = st.selectbox("Index", list(INDEX_MAP.keys()), key="bt_idx")
    with b2:
        bt_period = st.selectbox("Period", ["1d", "5d", "1mo"], index=1, key="bt_period")
    with b3:
        bt_qty = st.number_input("Qty / Multiplier", min_value=1, value=1, step=1, key="bt_qty")
    with b4:
        bt_rr = st.number_input("Risk:Reward (1:X)", min_value=1.0, value=3.0, step=0.5, key="bt_rr")

    if st.button("Run Backtest"):
        with st.spinner(f"{bt_index} ({bt_period}, {timeframe}) par backtest chal raha hai..."):
            bt_df = run_backtest(
                bt_index, period=bt_period, interval=timeframe,
                rr=bt_rr, brokerage=brokerage_per_trade, qty=bt_qty
            )
            st.session_state["last_bt_df"] = bt_df

    if "last_bt_df" in st.session_state:
        bt_df = st.session_state["last_bt_df"]
        if bt_df.empty:
            st.warning("Is period/timeframe ke liye koi trade signal nahi mila.")
        else:
            bt_show = bt_df.copy()
            bt_show["_net_pnl"] = bt_show["net_pnl"]
            show_metrics(bt_show, capital)

            st.markdown("#### Backtest Strategy Summary")
            bt_sum = bt_df.groupby("strategy").agg(
                Trades=("net_pnl", "count"),
                Wins=("net_pnl", lambda x: (x > 0).sum()),
                Net_PnL=("net_pnl", "sum")
            ).reset_index()
            bt_sum["Win Rate %"] = (bt_sum["Wins"] / bt_sum["Trades"] * 100).round(1)
            st.dataframe(bt_sum, use_container_width=True)

            st.markdown("#### Backtest Trade Log")
            st.dataframe(bt_df, use_container_width=True)

            if st.button("Save Backtest to trades_log.csv"):
                bt_df.to_csv(LOG_FILE, index=False)
                st.success(f"{len(bt_df)} trades `{LOG_FILE}` mein save ho gaye! Ab Overview, Calendar aur AI Analyst refresh karke dekh sakte hain.")
                st.rerun()

# 3. P&L CALENDAR TAB
with tabs[2]:
    st.subheader("Monthly P&L Calendar")
    if df.empty:
        st.info("Calendar dekhne ke liye pehle Backtest run karke save karein.")
    else:
        valid_dates = df["_date"].dropna()
        default_year = valid_dates.max().year if not valid_dates.empty else datetime.now().year
        default_month = valid_dates.max().month if not valid_dates.empty else datetime.now().month
        cc1, cc2 = st.columns(2)
        with cc1:
            sel_year = st.selectbox("Year", list(range(default_year - 1, default_year + 2)), index=1)
        with cc2:
            sel_month = st.selectbox("Month", list(range(1, 13)), index=default_month - 1, format_func=lambda m: calendar.month_name[m])
        render_pnl_calendar(df, sel_year, sel_month)
        m_df = df[df["_dt"].dt.year.eq(sel_year) & df["_dt"].dt.month.eq(sel_month)]
        st.markdown(f"**{calendar.month_name[sel_month]} {sel_year} Summary**")
        show_metrics(m_df, capital)

# 4. AI ANALYST TAB
with tabs[3]:
    st.subheader("AI Strategy Analyst")
    data_context = build_data_context(df, capital)
    with st.expander("View Data Summary Sent to AI"):
        st.code(data_context)
    if "ai_messages" not in st.session_state:
        st.session_state.ai_messages = []
    if st.button("Clear Chat Memory"):
        st.session_state.ai_messages = []
        st.rerun()
    for msg in st.session_state.ai_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
    user_q = st.chat_input("Pucho: Kaunsa setup sabse best chal raha hai?")
    if user_q:
        st.session_state.ai_messages.append({"role": "user", "content": user_q})
        with st.chat_message("user"):
            st.markdown(user_q)
        with st.chat_message("assistant"):
            if not gemini_api_key:
                reply = "Please sidebar mein apna free **Gemini API Key** paste karein."
            else:
                with st.spinner("Data analyze kar raha hun..."):
                    reply = ask_gemini(gemini_api_key, data_context, st.session_state.ai_messages[:-1], user_q)
            st.markdown(reply)
            st.session_state.ai_messages.append({"role": "assistant", "content": reply})

# 5. PER-STRATEGY TABS
for i, strat in enumerate(STRATEGIES, start=4):
    with tabs[i]:
        st.subheader(f"{strat} Performance")
        if df.empty or not strat_col:
            st.info("Abhi koi trade logged nahi hai.")
        else:
            s_df = df[df[strat_col].astype(str) == strat]
            if s_df.empty:
                st.info(f"Abhi `{strat}` mein koi trade logged nahi hai.")
            else:
                show_metrics(s_df, capital)
                st.markdown(f"#### {strat} Cumulative P&L")
                st.line_chart(s_df["_net_pnl"].cumsum().reset_index(drop=True), use_container_width=True)
                st.dataframe(s_df.drop(columns=["_dt", "_date", "_net_pnl"], errors="ignore"), use_container_width=True)
