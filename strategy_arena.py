import os
import requests

# --- SECRETS (GitHub Actions ya Local Environment se) ---
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

def send_telegram_alert(message):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("Telegram credentials missing.")
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": message,
        "parse_mode": "HTML"
    }
    try:
        requests.post(url, json=payload, timeout=10)
    except Exception as e:
        print(f"Telegram Error: {e}")

def ai_filter_setup(strategy, symbol, side, entry, sl, target, extra_info=""):
    """
    Gemini API se setup ko filter karta hai.
    Returns: (approved: bool, reason: str)
    """
    if not GEMINI_API_KEY:
        return True, "AI key missing - auto approved"

    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={GEMINI_API_KEY}"
    prompt = f"""
You are a strict Indian intraday scalping filter (1:3 RR, 1:1 cost-to-cost trail, ₹40 brokerage).
Evaluate this trade setup and reply in EXACTLY this format:
DECISION: APPROVE or REJECT
REASON: One short line in Hinglish explaining why.

Setup Details:
- Strategy: {strategy}
- Index: {symbol}
- Side: {side}
- Entry: {entry:.2f}
- Stop Loss: {sl:.2f}
- Target (1:3): {target:.2f}
- Context: {extra_info}
"""
    try:
        resp = requests.post(
            url,
            json={"contents": [{"parts": [{"text": prompt}]}]},
            timeout=15
        )
        if resp.status_code == 200:
            text = resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
            approved = "DECISION: APPROVE" in text.upper()
            reason = text.split("REASON:")[-1].strip() if "REASON:" in text else text
            return approved, reason
    except Exception as e:
        print(f"AI Filter Error: {e}")

    # Agar API error aaye toh safe fallback
    return True, "AI timeout - auto approved"

# --- ALERT HELPERS (Entry, Trail SL, Exit) ---
def notify_entry(strategy, symbol, side, entry, sl, target, extra_info="", use_ai_filter=True):
    reason = "Direct signal"
    if use_ai_filter:
        approved, reason = ai_filter_setup(strategy, symbol, side, entry, sl, target, extra_info)
        if not approved:
            print(f"[AI REJECTED] {strategy} {symbol} {side}: {reason}")
            return False

    risk_pts = abs(entry - sl)
    msg = (
        f"<b>AI APPROVED SETUP</b>\n"
        f"<b>Strategy:</b> {strategy}\n"
        f"<b>Index:</b> {symbol} | <b>Side:</b> {side}\n"
        f"<b>Entry:</b> {entry:.2f}\n"
        f"<b>SL:</b> {sl:.2f} ({risk_pts:.1f} pts risk)\n"
        f"<b>Target (1:3):</b> {target:.2f}\n"
        f"<b>1:1 C2C Trigger:</b> {(entry + risk_pts if side == 'BUY' else entry - risk_pts):.2f}\n"
        f"<b>AI Note:</b> {reason}"
    )
    send_telegram_alert(msg)
    return True

def notify_trail_sl(strategy, symbol, side, entry):
    msg = (
        f"<b>SL TRAILED TO COST (1:1 HIT)</b>\n"
        f"<b>Strategy:</b> {strategy} | {symbol} ({side})\n"
        f"<b>New SL:</b> {entry:.2f} (Risk Free)"
    )
    send_telegram_alert(msg)

def notify_exit(strategy, symbol, side, entry, exit_price, exit_reason, net_pnl):
    status = "PROFIT" if net_pnl > 0 else ("LOSS" if net_pnl < 0 else "BREAKEVEN")
    msg = (
        f"<b>TRADE CLOSED ({exit_reason})</b>\n"
        f"<b>Strategy:</b> {strategy} | {symbol} ({side})\n"
        f"<b>Entry:</b> {entry:.2f} -> <b>Exit:</b> {exit_price:.2f}\n"
        f"<b>Result:</b> {status} | <b>Net P&amp;L:</b> ₹{net_pnl:,.2f} (after ₹40 brokerage)"
    )
    send_telegram_alert(msg)
