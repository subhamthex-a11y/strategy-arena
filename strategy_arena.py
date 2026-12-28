import os
import pandas as pd
import numpy as np
import yfinance as yf
import requests
from datetime import datetime

# --- SECRETS FROM GITHUB ACTIONS ---
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

LOG_FILE = "trades_log.csv"
INDEX_MAP = {
    "NIFTY": "^NSEI",
    "BANKNIFTY": "^NSEBANK",
    "FINNIFTY": "NIFTY_FIN_SERVICE.NS",
    "SENSEX": "^BSESN"
}

def send_telegram_alert(message):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("ERROR: TELEGRAM_TOKEN or TELEGRAM_CHAT_ID missing in environment!")
        return False
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    try:
        resp = requests.post(
            url,
            json={"chat_id": TELEGRAM_CHAT_ID, "text": message, "parse_mode": "HTML"},
            timeout=15
        )
        print(f"Telegram status: {resp.status_code}")
        if resp.status_code != 200:
            print(f"Telegram response: {resp.text[:200]}")
        return resp.status_code == 200
    except Exception as e:
        print(f"Telegram Exception: {e}")
        return False

def ai_filter_setup(strategy, symbol, side, entry, sl, target):
    if not GEMINI_API_KEY:
        return True, "AI key missing - auto approved"
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={GEMINI_API_KEY}"
    prompt = (
        f"Evaluate this Indian intraday setup (1:3 RR, 1:1 C2C trail, ₹40 brokerage).\n"
        f"Reply in EXACT format:\nDECISION: APPROVE or REJECT\nREASON: One short line in Hinglish.\n"
        f"Strategy: {strategy}, Index: {symbol}, Side: {side}, Entry: {entry:.2f}, SL: {sl:.2f}, Target: {target:.2f}"
    )
    try:
        r = requests.post(url, json={"contents": [{"parts": [{"text": prompt}]}]}, timeout=15)
        if r.status_code == 200:
            txt = r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
            approved = "DECISION: APPROVE" in txt.upper()
            reason = txt.split("REASON:")[-1].strip() if "REASON:" in txt else txt
            return approved, reason
    except Exception as e:
        print(f"AI Filter Error: {e}")
    return True, "AI fallback - approved"

def compute_rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def compute_supertrend(df, period=10, multiplier=3.0):
    high, low, close = df["High"], df["Low"], df["Close"]
    tr = pd.concat([high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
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

def run_arena(period="5d", interval="5m", rr=3.0, brokerage=40):
    all_trades = []
    for index_name, ticker in INDEX_MAP.items():
        print(f"Fetching {index_name} ({ticker})...")
        data = yf.download(ticker, period=period, interval=interval, progress=False)
        if data.empty:
            continue
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)
        data = data.reset_index()
        tcol = "Datetime" if "Datetime" in data.columns else "Date"
        data["Datetime"] = pd.to_datetime(data[tcol]).dt.tz_localize(None)
        data["DateOnly"] = data["Datetime"].dt.date

        data["EMA9"] = data["Close"].ewm(span=9, adjust=False).mean()
        data["EMA21"] = data["Close"].ewm(span=21, adjust=False).mean()
        data["RSI"] = compute_rsi(data["Close"], 14)
        data["ST"] = compute_supertrend(data, 10, 3.0)

        tp = (data["High"] + data["Low"] + data["Close"]) / 3
        vol = data["Volume"].replace(0, 1)
        data["VWAP"] = (tp * vol).groupby(data["DateOnly"]).cumsum() / vol.groupby(data["DateOnly"]).cumsum()
        orb_high = data.groupby("DateOnly")["High"].transform(lambda x: x.iloc[:3].max())
        orb_low = data.groupby("DateOnly")["Low"].transform(lambda x: x.iloc[:3].min())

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

        for strat_name, sig_arr in signals.items():
            in_trade, side, entry_price, entry_time, sl, tp_price, risk, trailed = False, None, 0.0, None, 0.0, 0.0, 0.0, False
            for i in range(20, len(data)):
                row = data.iloc[i]
                if not in_trade:
                    sig = sig_arr[i]
                    if sig in ("BUY", "SELL"):
                        in_trade, side = True, sig
                        entry_price = float(row["Close"])
                        entry_time = row["Datetime"]
                        risk = max(entry_price * 0.002, 10.0)
                        trailed = False
                        sl = entry_price - risk if side == "BUY" else entry_price + risk
                        tp_price = entry_price + (risk * rr) if side == "BUY" else entry_price - (risk * rr)
                else:
                    h, l = float(row["High"]), float(row["Low"])
                    exit_price, reason = None, None
                    if side == "BUY":
                        if not trailed and h >= entry_price + risk:
                            sl, trailed = entry_price, True
                        if l <= sl:
                            exit_price, reason = sl, ("C2C_TRAIL" if trailed else "SL")
                        elif h >= tp_price:
                            exit_price, reason = tp_price, "TP"
                    else:
                        if not trailed and l <= entry_price - risk:
                            sl, trailed = entry_price, True
                        if h >= sl:
                            exit_price, reason = sl, ("C2C_TRAIL" if trailed else "SL")
                        elif l <= tp_price:
                            exit_price, reason = tp_price, "TP"

                    if exit_price is not None:
                        gross_pnl = (exit_price - entry_price) if side == "BUY" else (entry_price - exit_price)
                        net_pnl = gross_pnl - brokerage
                        all_trades.append({
                            "strategy": strat_name,
                            "symbol": index_name,
                            "side": side,
                            "entry_time": entry_time,
                            "entry_price": round(entry_price, 2),
                            "exit_time": row["Datetime"],
                            "exit_price": round(exit_price, 2),
                            "exit_reason": reason,
                            "gross_pnl": round(gross_pnl, 2),
                            "net_pnl": round(net_pnl, 2),
                            "sl": round(sl, 2),
                            "target": round(tp_price, 2)
                        })
                        in_trade = False

    df = pd.DataFrame(all_trades)
    if not df.empty:
        df = df.sort_values("entry_time")
        df.to_csv(LOG_FILE, index=False)
        print(f"Saved {len(df)} trades to {LOG_FILE}")

        # Latest trade ko AI se filter karke Telegram alert bhejein
        last = df.iloc[-1]
        approved, reason = ai_filter_setup(
            last["strategy"], last["symbol"], last["side"],
            last["entry_price"], last["sl"], last["target"]
        )
        status_tag = "AI APPROVED" if approved else "AI NOTE (REJECTED)"
        msg = (
            f"<b>Strategy Arena Live Sync ({status_tag})</b>\n"
            f"<b>Total Logged Trades (5d):</b> {len(df)}\n"
            f"<b>Net P&amp;L:</b> ₹{df['net_pnl'].sum():,.2f}\n\n"
            f"<b>Latest Setup:</b> {last['strategy']} | {last['symbol']} ({last['side']})\n"
            f"<b>Entry:</b> {last['entry_price']:.2f} | <b>SL:</b> {last['sl']:.2f} | <b>Target:</b> {last['target']:.2f}\n"
            f"<b>Result:</b> {last['exit_reason']} (Net ₹{last['net_pnl']:,.2f})\n"
            f"<b>AI Note:</b> {reason}"
        )
        send_telegram_alert(msg)
    else:
        print("No trades generated.")
        send_telegram_alert(f"<b>Strategy Arena Update</b>\nRun completed at {datetime.now().strftime('%H:%M')} — No new trades found.")

if __name__ == "__main__":
    run_arena()
