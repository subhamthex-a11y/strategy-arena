import os
import sys
import csv
import time
import datetime
import requests
import pandas as pd
import numpy as np
import yfinance as yf
from tabulate import tabulate

# ==================== CONFIGURATION ====================
INDICES = {
    "NIFTY": {"ticker": "^NSEI", "lot_size": 75, "sl_points": 15, "slippage": 0.5},
    "BANKNIFTY": {"ticker": "^NSEBANK", "lot_size": 30, "sl_points": 35, "slippage": 1.0},
    "FINNIFTY": {"ticker": "NIFTY_FIN_SERVICE.NS", "lot_size": 65, "sl_points": 20, "slippage": 0.5},
    "SENSEX": {"ticker": "^BSESN", "lot_size": 20, "sl_points": 50, "slippage": 1.5},
}

STRATEGIES = ["EMA_9_21", "VWAP_Breakout", "ORB_15m", "RSI_Reversal", "SuperTrend"]

BROKERAGE_PER_TRADE = 40.0  # Auto-deducted per closed Buy+Sell pair
MAX_TRADES_PER_DAY = 5      # Per strategy cap per day
RR_RATIO = 3.0              # Strict 1:3 Risk-to-Reward
REFRESH_SECONDS = 60        # Live mode refresh interval
CSV_FILE = "trades_log.csv"

# Optional: Telegram Alerts (Apna token aur chat_id yahan daalein)
TELEGRAM_BOT_TOKEN = ""     # e.g., "123456:ABC-DEF..."
TELEGRAM_CHAT_ID = ""       # e.g., "987654321"
# =======================================================

def send_telegram(message):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return
    try:
        url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
        requests.post(url, json={"chat_id": TELEGRAM_CHAT_ID, "text": message}, timeout=5)
    except Exception:
        pass

def init_csv():
    if not os.path.exists(CSV_FILE):
        with open(CSV_FILE, mode="w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "Timestamp", "Mode", "Strategy", "Symbol", "Side",
                "Entry", "Exit", "Outcome", "Gross_PnL", "Brokerage", "Net_PnL"
            ])

def log_trade_csv(mode, strat, symbol, side, entry, exit_p, outcome, gross, brok, net, ts=None):
    if ts is None:
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(CSV_FILE, mode="a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            ts, mode, strat, symbol, side,
            round(entry, 2), round(exit_p, 2), outcome,
            round(gross, 2), round(brok, 2), round(net, 2)
        ])

class StrategyEngine:
    def __init__(self, mode="LIVE"):
        self.mode = mode
        init_csv()
        self.stats = {
            s: {
                "trades": 0,
                "wins": 0,
                "losses": 0,
                "be": 0,
                "gross_pnl": 0.0,
                "brokerage": 0.0,
                "net_pnl": 0.0,
                "active_pos": None,
                "daily_trades": 0,
                "last_date": None,
            }
            for s in STRATEGIES
        }

    def fetch_data(self, ticker, period="1d"):
        try:
            df = yf.download(ticker, period=period, interval="1m", progress=False)
            if df.empty or len(df) < 25:
                return None
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            return df
        except Exception:
            return None

    def calculate_indicators(self, df):
        df = df.copy()
        df["EMA9"] = df["Close"].ewm(span=9, adjust=False).mean()
        df["EMA21"] = df["Close"].ewm(span=21, adjust=False).mean()

        tp = (df["High"] + df["Low"] + df["Close"]) / 3
        vol = df["Volume"].replace(0, 1)
        df["VWAP"] = (tp * vol).cumsum() / vol.cumsum()

        delta = df["Close"].diff()
        gain = delta.clip(lower=0).rolling(window=14).mean()
        loss = (-delta.clip(upper=0)).rolling(window=14).mean()
        rs = gain / loss.replace(0, np.nan)
        df["RSI"] = 100 - (100 / (1 + rs))

        hl = df["High"] - df["Low"]
        df["ATR"] = hl.rolling(window=7).mean()
        df["ST_Mid"] = (df["High"] + df["Low"]) / 2
        return df

    def check_signal(self, strat, df, i):
        if i < 22:
            return None
        last = df.iloc[i]
        prev = df.iloc[i - 1]

        if strat == "EMA_9_21":
            if prev["EMA9"] <= prev["EMA21"] and last["EMA9"] > last["EMA21"]:
                return "BUY"
            elif prev["EMA9"] >= prev["EMA21"] and last["EMA9"] < last["EMA21"]:
                return "SELL"

        elif strat == "VWAP_Breakout":
            if prev["Close"] <= prev["VWAP"] and last["Close"] > last["VWAP"]:
                return "BUY"
            elif prev["Close"] >= prev["VWAP"] and last["Close"] < last["VWAP"]:
                return "SELL"

        elif strat == "ORB_15m":
            orb_high = df["High"].iloc[:15].max()
            orb_low = df["Low"].iloc[:15].min()
            if prev["Close"] <= orb_high and last["Close"] > orb_high:
                return "BUY"
            elif prev["Close"] >= orb_low and last["Close"] < orb_low:
                return "SELL"

        elif strat == "RSI_Reversal":
            if prev["RSI"] < 30 and last["RSI"] >= 30:
                return "BUY"
            elif prev["RSI"] > 70 and last["RSI"] <= 70:
                return "SELL"

        elif strat == "SuperTrend":
            upper = last["ST_Mid"] + (2.0 * last["ATR"])
            lower = last["ST_Mid"] - (2.0 * last["ATR"])
            if last["Close"] > upper:
                return "BUY"
            elif last["Close"] < lower:
                return "SELL"

        return None

    def open_trade(self, strat, symbol, side, price):
        cfg = INDICES[symbol]
        sl_pts = cfg["sl_points"]
        slip = cfg["slippage"]

        entry = price + slip if side == "BUY" else price - slip
        sl = entry - sl_pts if side == "BUY" else entry + sl_pts
        target = entry + (sl_pts * RR_RATIO) if side == "BUY" else entry - (sl_pts * RR_RATIO)
        trail_trigger = entry + sl_pts if side == "BUY" else entry - sl_pts

        self.stats[strat]["active_pos"] = {
            "symbol": symbol,
            "side": side,
            "entry": entry,
            "sl": sl,
            "target": target,
            "trail_trigger": trail_trigger,
            "trailed": False,
            "lot_size": cfg["lot_size"],
            "slippage": slip,
        }
        if self.mode == "LIVE":
            send_telegram(f"🟢 ENTRY [{strat}]\n{side} {symbol} @ {entry:.2f}\nSL: {sl:.2f} | Target: {target:.2f}")

    def manage_trade(self, strat, current_price, ts=None):
        pos = self.stats[strat]["active_pos"]
        if not pos:
            return

        side = pos["side"]
        exit_price = None
        outcome = None

        if side == "BUY":
            if not pos["trailed"] and current_price >= pos["trail_trigger"]:
                pos["sl"] = pos["entry"]
                pos["trailed"] = True
                if self.mode == "LIVE":
                    send_telegram(f"🛡️ TRAIL C2C [{strat}]\n{pos['symbol']} SL moved to entry {pos['entry']:.2f}")
            if current_price >= pos["target"]:
                exit_price = pos["target"] - pos["slippage"]
                outcome = "WIN"
            elif current_price <= pos["sl"]:
                exit_price = pos["sl"] - pos["slippage"]
                outcome = "BE" if pos["trailed"] else "LOSS"
        else:
            if not pos["trailed"] and current_price <= pos["trail_trigger"]:
                pos["sl"] = pos["entry"]
                pos["trailed"] = True
                if self.mode == "LIVE":
                    send_telegram(f"🛡️ TRAIL C2C [{strat}]\n{pos['symbol']} SL moved to entry {pos['entry']:.2f}")
            if current_price <= pos["target"]:
                exit_price = pos["target"] + pos["slippage"]
                outcome = "WIN"
            elif current_price >= pos["sl"]:
                exit_price = pos["sl"] + pos["slippage"]
                outcome = "BE" if pos["trailed"] else "LOSS"

        if exit_price is not None:
            pts = (exit_price - pos["entry"]) if side == "BUY" else (pos["entry"] - exit_price)
            gross = pts * pos["lot_size"]
            net = gross - BROKERAGE_PER_TRADE
            st = self.stats[strat]
            st["trades"] += 1
            st["daily_trades"] += 1
            if outcome == "WIN":
                st["wins"] += 1
            elif outcome == "LOSS":
                st["losses"] += 1
            else:
                st["be"] += 1
            st["gross_pnl"] += gross
            st["brokerage"] += BROKERAGE_PER_TRADE
            st["net_pnl"] = st["gross_pnl"] - st["brokerage"]

            log_trade_csv(self.mode, strat, pos["symbol"], side, pos["entry"], exit_price, outcome, gross, BROKERAGE_PER_TRADE, net, ts)
            if self.mode == "LIVE":
                send_telegram(f"🔴 EXIT [{strat}] - {outcome}\n{side} {pos['symbol']}\nNet P&L: ₹{net:.0f}")
            st["active_pos"] = None

    def print_dashboard(self):
        rows = []
        for s in STRATEGIES:
            st = self.stats[s]
            pos = st["active_pos"]
            status = f"{pos['side']} {pos['symbol']} @ {pos['entry']:.1f}" if pos else "WAITING"
            rows.append([
                s,
                f"{st['trades']}",
                f"{st['wins']}W / {st['losses']}L / {st['be']}BE",
                f"₹{st['gross_pnl']:.0f}",
                f"₹{st['brokerage']:.0f}",
                f"₹{st['net_pnl']:.0f}",
                status,
            ])

        if self.mode == "LIVE":
            print("\033[H\033[J", end="")
        print(f"=== STRATEGY ARENA ({self.mode}) | {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ===")
        print(f"Rules: 1:3 R:R | C2C Trail at 1:1 | Brokerage: ₹{BROKERAGE_PER_TRADE}/trade | Log: {CSV_FILE}\n")
        print(tabulate(
            rows,
            headers=["Strategy", "Trades", "W/L/BE", "Gross P&L", "Brokerage", "Net P&L", "Status"],
            tablefmt="fancy_grid",
        ))

    def run_backtest(self):
        print("Fetching last 5 trading days of 1m data for Backtest...")
        for sym, cfg in INDICES.items():
            print(f" -> Testing {sym}...")
            df = self.fetch_data(cfg["ticker"], period="5d")
            if df is None:
                continue
            df = self.calculate_indicators(df)
            for i in range(22, len(df)):
                ts_val = df.index[i]
                cur_date = ts_val.date()
                ts_str = ts_val.strftime("%Y-%m-%d %H:%M:%S")
                ltp = float(df["Close"].iloc[i])

                for s in STRATEGIES:
                    st = self.stats[s]
                    if st["last_date"] != cur_date:
                        st["daily_trades"] = 0
                        st["last_date"] = cur_date
                    if st["active_pos"] and st["active_pos"]["symbol"] == sym:
                        self.manage_trade(s, ltp, ts_str)
                    elif not st["active_pos"] and st["daily_trades"] < MAX_TRADES_PER_DAY:
                        sig = self.check_signal(s, df, i)
                        if sig:
                            self.open_trade(s, sym, sig, ltp)
        self.print_dashboard()
        print(f"\nBacktest complete! Saare trades '{CSV_FILE}' mein save ho gaye hain.")

    def run_live(self):
        print("Starting Strategy Arena LIVE Mode...")
        while True:
            today = datetime.date.today()
            for sym, cfg in INDICES.items():
                df = self.fetch_data(cfg["ticker"], period="1d")
                if df is None:
                    continue
                df = self.calculate_indicators(df)
                ltp = float(df["Close"].iloc[-1])

                for s in STRATEGIES:
                    st = self.stats[s]
                    if st["last_date"] != today:
                        st["daily_trades"] = 0
                        st["last_date"] = today
                    if st["active_pos"] and st["active_pos"]["symbol"] == sym:
                        self.manage_trade(s, ltp)
                    elif not st["active_pos"] and st["daily_trades"] < MAX_TRADES_PER_DAY:
                        sig = self.check_signal(s, df, len(df) - 1)
                        if sig:
                            self.open_trade(s, sym, sig, ltp)

            self.print_dashboard()
            print("\nPress Ctrl+C to stop.")
            time.sleep(REFRESH_SECONDS)

if __name__ == "__main__":
    if "--backtest" in sys.argv:
        engine = StrategyEngine(mode="BACKTEST")
        engine.run_backtest()
    else:
        engine = StrategyEngine(mode="LIVE")
        engine.run_live()
