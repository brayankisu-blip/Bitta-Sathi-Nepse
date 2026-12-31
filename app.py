import os
import re
import subprocess
from io import StringIO
import numpy as np
import pandas as pd
import requests
import streamlit as st

try:
    from bs4 import BeautifulSoup
except Exception:
    BeautifulSoup = None

st.set_page_config(
    page_title="वित्त साथी — NEPSE Backtester",
    page_icon="📈",
    layout="wide",
)

st.markdown(
    """
<style>
    .main-title { font-size: 2rem; font-weight: 700; color: #0F4C81; margin-bottom: 0.1rem; }
    .sub-title { font-size: 0.95rem; color: #555; margin-bottom: 1.2rem; }
    div[data-testid="stMetric"] {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        padding: 12px 16px;
        border-radius: 10px;
    }
</style>
""",
    unsafe_allow_html=True,
)

REPO_DIR = "nepse-historical-market-data-csv"
REPO_URL = "https://github.com/menaceXnadin/nepse-historical-market-data-csv.git"

NEW_RAW_BASES = [
    "https://raw.githubusercontent.com/binayabaral/nepal-market-data/main/data/{sym}.csv",
    "https://raw.githubusercontent.com/binayabaral/nepal-market-data/main/{sym}.csv",
    "https://raw.githubusercontent.com/binayabaral/nepal-market-data/master/data/{sym}.csv",
]

FUNDAMENTALS_FALLBACK = {
    "NLIC": {"Sector": "Life Insurance", "Lock-in": "जाँच्नुहोस्", "Note": "रिपोर्ट अनुसार अपडेट गर्नुहोस्"},
    "EBL": {"Sector": "Commercial Bank", "Lock-in": "मुक्त", "Note": "Stock SIP / Bonus ट्र्याक"},
    "BPCL": {"Sector": "Hydro Power", "Lock-in": "जाँच्नुहोस्", "Note": "स्विङ संरचना हेर्नुहोस्"},
    "AHPC": {"Sector": "Hydro Power", "Lock-in": "जाँच्नुहोस्", "Note": "भोलुम ब्रेकआउट जाँच्नुहोस्"},
}


@st.cache_data(ttl=14400, show_spinner=False)
def fetch_remote_symbol_csv(symbol: str):
    sym = symbol.strip().upper()
    for url_tpl in NEW_RAW_BASES:
        url = url_tpl.format(sym=sym)
        try:
            resp = requests.get(url, timeout=12)
            if resp.status_code == 200 and len(resp.text) > 100:
                return pd.read_csv(StringIO(resp.text)), url
        except Exception:
            continue
    return None, None


@st.cache_data(ttl=14400, show_spinner=False)
def sync_github_data():
    if not os.path.exists(REPO_DIR):
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL], check=False)
    else:
        subprocess.run(["git", "-C", REPO_DIR, "pull"], check=False)
    return True


def normalize_market_df(df: pd.DataFrame):
    try:
        df = df.copy()
        df.columns = [str(c).strip() for c in df.columns]
        col_map = {}

        for c in df.columns:
            cl = c.lower()
            if "close" in cl or "ltp" in cl:
                col_map["close"] = c
            elif "open" in cl:
                col_map["open"] = c
            elif "high" in cl:
                col_map["high"] = c
            elif "low" in cl:
                col_map["low"] = c
            elif any(k in cl for k in ["vol", "qty", "turnover", "share"]):
                if "vol" not in col_map:
                    col_map["vol"] = c
            elif any(k in cl for k in ["date", "time", "published", "timestamp"]):
                col_map["date"] = c

        if "close" not in col_map:
            return None, "CSV मा Close कोलम भेटिएन।"

        clean = pd.DataFrame()
        date_col = col_map.get("date", df.columns[0])
        parsed_dates = pd.to_datetime(df[date_col], errors="coerce")
        if parsed_dates.notna().sum() > len(df) * 0.5:
            clean["Date"] = parsed_dates
        else:
            clean["Date"] = pd.RangeIndex(len(df))

        clean["Close"] = pd.to_numeric(
            df[col_map["close"]].astype(str).str.replace(",", ""), errors="coerce"
        )
        clean["Open"] = (
            pd.to_numeric(
                df[col_map["open"]].astype(str).str.replace(",", ""), errors="coerce"
            )
            if "open" in col_map
            else clean["Close"]
        )
        clean["High"] = (
            pd.to_numeric(
                df[col_map["high"]].astype(str).str.replace(",", ""), errors="coerce"
            )
            if "high" in col_map
            else clean["Close"]
        )
        clean["Low"] = (
            pd.to_numeric(
                df[col_map["low"]].astype(str).str.replace(",", ""), errors="coerce"
            )
            if "low" in col_map
            else clean["Close"]
        )
        clean["Volume"] = (
            pd.to_numeric(
                df[col_map["vol"]].astype(str).str.replace(",", ""), errors="coerce"
            )
            .fillna(0)
            if "vol" in col_map
            else 0
        )

        clean = (
            clean.dropna(subset=["Close", "Date"])
            .sort_values("Date", ascending=True)
            .reset_index(drop=True)
        )
        return clean, None
    except Exception as e:
        return None, f"डेटा लोड त्रुटि: {e}"


@st.cache_data(ttl=14400, show_spinner=False)
def load_symbol_df(symbol: str):
    sym = symbol.strip().upper()
    remote_df, _ = fetch_remote_symbol_csv(sym)
    if remote_df is not None and not remote_df.empty:
        clean, err = normalize_market_df(remote_df)
        if clean is not None and not clean.empty:
            return clean, None

    sync_github_data()
    if not os.path.exists(REPO_DIR):
        return None, f"{sym} को रिमोट CSV भेटिएन र लोकल फोल्डर '{REPO_DIR}' पनि तयार भएन।"

    target_path = None
    candidates = [f"{sym}_UNADJUSTED.CSV", f"{sym}.CSV"]
    for root, _, files in os.walk(REPO_DIR):
        for f in files:
            fu = f.upper()
            if fu.endswith(".CSV"):
                fname = fu[:-4]
                if fname == sym or fname.startswith(sym + "_") or f"_{sym}" in fname:
                    candidate_path = os.path.join(root, f)
                    if fu in candidates:
                        target_path = candidate_path
                        break
                    if target_path is None:
                        target_path = candidate_path
        if target_path and os.path.basename(target_path).upper() in candidates:
            break

    if not target_path or not os.path.exists(target_path):
        return None, f"{sym} को CSV फाइल '{REPO_DIR}' भित्र भेटिएन।"

    try:
        local_df = pd.read_csv(target_path)
        return normalize_market_df(local_df)
    except Exception as e:
        return None, f"डेटा लोड त्रुटि ({target_path}): {e}"


@st.cache_data(ttl=21600, show_spinner=False)
def fetch_sharesansar_fundamentals(symbol: str):
    if BeautifulSoup is None:
        return None
    sym = symbol.strip().upper()
    url = f"https://www.sharesansar.com/company/{sym.lower()}"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        "Accept-Language": "en-US,en;q=0.9",
    }
    try:
        resp = requests.get(url, headers=headers, timeout=10)
        if resp.status_code != 200 or len(resp.text) < 500:
            return None
        soup = BeautifulSoup(resp.text, "html.parser")
        text_map = {}

        for row in soup.find_all("tr"):
            cells = [c.get_text(" ", strip=True) for c in row.find_all(["th", "td"])]
            if len(cells) >= 2:
                text_map[cells[0].lower()] = cells[1]

        def pick(*keys):
            for k in keys:
                for tk, tv in text_map.items():
                    if k in tk and tv:
                        return tv
            return None

        sector_el = soup.find(string=re.compile("Sector", re.I))
        sector = "N/A"
        if sector_el and sector_el.parent:
            nxt = sector_el.parent.find_next(["span", "a", "div"])
            if nxt:
                sector = nxt.get_text(strip=True) or "N/A"

        eps = pick("eps", "earnings per share")
        pe = pick("p/e", "pe ratio")
        bv = pick("book value", "networth")
        lockin = pick("lock-in", "promoter")

        if not any([eps, pe, bv]):
            return None

        return {
            "Symbol": sym,
            "Sector": sector,
            "EPS": eps or "N/A",
            "PE": pe or "N/A",
            "Reserves_BV": bv or "N/A",
            "Lock-in": lockin or "N/A",
            "Note": "ShareSansar बाट लाइभ तानिएको",
            "Source": "ShareSansar Live",
        }
    except Exception:
        return None


def load_fundamentals(symbol: str, csv_path: str = "fundamentals.csv") -> dict:
    sym = symbol.strip().upper()
    live = fetch_sharesansar_fundamentals(sym)
    if live:
        return live

    if os.path.exists(csv_path):
        try:
            fdf = pd.read_csv(csv_path)
            fdf["Symbol"] = fdf["Symbol"].astype(str).str.strip().str.upper()
            row = fdf[fdf["Symbol"] == sym]
            if not row.empty:
                d = row.iloc[0].to_dict()
                d["Source"] = "Local fundamentals.csv"
                d.setdefault("Note", "रिपोको fundamentals.csv बाट लोड")
                return d
        except Exception:
            pass

    base = FUNDAMENTALS_FALLBACK.get(sym, {})
    return {
        "Symbol": sym,
        "Sector": base.get("Sector", "N/A"),
        "EPS": "N/A",
        "PE": "N/A",
        "Reserves_BV": "N/A",
        "Lock-in": base.get("Lock-in", "N/A"),
        "Note": base.get("Note", "fundamentals.csv मा थप्न सकिन्छ"),
        "Source": "Fallback (ShareSansar ब्लक/अनुपलब्ध)",
    }


def calc_supertrend(df: pd.DataFrame, period: int = 10, multiplier: float = 2.0):
    high, low, close = df["High"], df["Low"], df["Close"]
    tr = pd.concat(
        [high - low, (high - close.shift()).abs(), (low - close.shift()).abs()],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(period).mean()
    hl2 = (high + low) / 2
    upperband = hl2 + (multiplier * atr)
    lowerband = hl2 - (multiplier * atr)

    in_uptrend = [True] * len(df)
    st_line = [np.nan] * len(df)

    for i in range(period, len(df)):
        curr_close = close.iloc[i]
        prev_upper = upperband.iloc[i - 1]
        prev_lower = lowerband.iloc[i - 1]

        if curr_close > prev_upper:
            in_uptrend[i] = True
        elif curr_close < prev_lower:
            in_uptrend[i] = False
        else:
            in_uptrend[i] = in_uptrend[i - 1]
            if in_uptrend[i] and lowerband.iloc[i] < prev_lower:
                lowerband.iloc[i] = prev_lower
            if not in_uptrend[i] and upperband.iloc[i] > prev_upper:
                upperband.iloc[i] = prev_upper

        st_line[i] = lowerband.iloc[i] if in_uptrend[i] else upperband.iloc[i]

    return pd.Series(st_line, index=df.index), pd.Series(in_uptrend, index=df.index)


def run_custom_backtest(
    df: pd.DataFrame, strategy: str, params: dict, initial_capital: float = 100000.0
):
    df = df.copy()
    close = df["Close"]
    stop_loss = float(params.get("sl", 0.0))
    target = float(params.get("tp", 0.0))
    use_vol_filter = bool(params.get("use_vol_filter", False))
    vol_mult = float(params.get("vol_mult", 1.5))

    df["Vol_Avg20"] = df["Volume"].rolling(20).mean()
    df["Vol_Ratio"] = np.where(df["Vol_Avg20"] > 0, df["Volume"] / df["Vol_Avg20"], 1.0)

    df["EMA_Fast"] = close.ewm(span=int(params.get("ema_fast", 20)), adjust=False).mean()
    df["EMA_Slow"] = close.ewm(span=int(params.get("ema_slow", 50)), adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    df["RSI"] = 100 - (100 / (1 + gain / loss.replace(0, np.nan)))

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()

    if strategy == "Supertrend":
        st_line, st_dir = calc_supertrend(
            df, int(params.get("st_period", 10)), float(params.get("st_mult", 2.0))
        )
        df["Supertrend"] = st_line
        df["ST_Uptrend"] = st_dir

    if strategy == "Heikin Ashi Trend":
        ha_close = (df["Open"] + df["High"] + df["Low"] + df["Close"]) / 4
        ha_open = [(df["Open"].iloc[0] + df["Close"].iloc[0]) / 2]
        for i in range(1, len(df)):
            ha_open.append((ha_open[i - 1] + ha_close.iloc[i - 1]) / 2)
        df["HA_Open"] = ha_open
        df["HA_Close"] = ha_close
        df["HA_Green"] = df["HA_Close"] > df["HA_Open"]

    start_idx = max(50, int(params.get("ema_slow", 50))) if strategy == "EMA Crossover" else 20
    in_pos = False
    buy_price = 0.0
    buy_date = None
    buy_vol_ratio = 1.0
    equity = initial_capital
    equity_curve = []
    trades = []
    filtered_signals = 0

    for i in range(start_idx, len(df)):
        row, prev = df.iloc[i], df.iloc[i - 1]
        price, date = row["Close"], row["Date"]
        buy_sig, sell_sig, exit_reason = False, False, "Strategy Signal"

        if strategy == "EMA Crossover":
            buy_sig = (prev["EMA_Fast"] <= prev["EMA_Slow"]) and (row["EMA_Fast"] > row["EMA_Slow"])
            sell_sig = (prev["EMA_Fast"] >= prev["EMA_Slow"]) and (row["EMA_Fast"] < row["EMA_Slow"])
        elif strategy == "RSI Custom":
            buy_sig = (prev["RSI"] < params["rsi_buy"]) and (row["RSI"] >= params["rsi_buy"])
            sell_sig = (prev["RSI"] > params["rsi_sell"]) and (row["RSI"] <= params["rsi_sell"])
        elif strategy == "MACD Crossover":
            buy_sig = (prev["MACD"] <= prev["Signal"]) and (row["MACD"] > row["Signal"])
            sell_sig = (prev["MACD"] >= prev["Signal"]) and (row["MACD"] < row["Signal"])
        elif strategy == "Supertrend":
            buy_sig = (not prev["ST_Uptrend"]) and row["ST_Uptrend"]
            sell_sig = prev["ST_Uptrend"] and (not row["ST_Uptrend"])
        elif strategy == "Heikin Ashi Trend":
            buy_sig = (not prev["HA_Green"]) and row["HA_Green"]
            sell_sig = prev["HA_Green"] and (not row["HA_Green"])

        if not in_pos and buy_sig:
            vol_ok = True
            if use_vol_filter and row["Vol_Avg20"] > 0:
                vol_ok = row["Volume"] >= (row["Vol_Avg20"] * vol_mult)
            if vol_ok:
                in_pos = True
                buy_price = price
                buy_date = date
                buy_vol_ratio = float(row["Vol_Ratio"])
            else:
                filtered_signals += 1
        elif in_pos:
            chg_pct = ((price - buy_price) / buy_price) * 100
            if stop_loss > 0 and chg_pct <= -stop_loss:
                sell_sig, exit_reason = True, f"Stop-Loss (-{stop_loss}%)"
            elif target > 0 and chg_pct >= target:
                sell_sig, exit_reason = True, f"Target (+{target}%)"

            if sell_sig:
                in_pos = False
                equity = equity * (1 + chg_pct / 100)
                trades.append(
                    {
                        "किनेको मिति": buy_date.strftime("%Y-%m-%d")
                        if hasattr(buy_date, "strftime")
                        else str(buy_date),
                        "किनेको मूल्य": round(buy_price, 2),
                        "Vol Ratio": f"{buy_vol_ratio:.2f}x",
                        "बेचेको मिति": date.strftime("%Y-%m-%d")
                        if hasattr(date, "strftime")
                        else str(date),
                        "बेचेको मूल्य": round(price, 2),
                        "कारण": exit_reason,
                        "नाफा/घाटा (%)": round(chg_pct, 2),
                    }
                )

        equity_curve.append(equity * (price / buy_price) if in_pos else equity)

    eq_series = pd.Series(equity_curve) if equity_curve else pd.Series([initial_capital])
    max_dd = ((eq_series - eq_series.cummax()) / eq_series.cummax() * 100).min()
    total_return = ((eq_series.iloc[-1] - initial_capital) / initial_capital) * 100
    trades_df = pd.DataFrame(trades)
    win_rate = (trades_df["नाफा/घाटा (%)"] > 0).mean() * 100 if not trades_df.empty else 0.0

    return {
        "total_trades": len(trades_df),
        "filtered_signals": filtered_signals,
        "win_rate": win_rate,
        "total_return": total_return,
        "max_dd": max_dd,
        "final_capital": eq_series.iloc[-1],
        "trades_df": trades_df,
    }


def render_overview(df: pd.DataFrame, symbol: str, fundamentals: dict):
    d = df.copy()
    d["EMA20"] = d["Close"].ewm(span=20, adjust=False).mean()
    d["EMA50"] = d["Close"].ewm(span=50, adjust=False).mean()
    delta = d["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    d["RSI14"] = 100 - (100 / (1 + gain / loss.replace(0, np.nan)))

    last = d.iloc[-1]
    prev_close = d["Close"].iloc[-2] if len(d) > 1 else last["Close"]
    chg = ((last["Close"] - prev_close) / prev_close * 100) if prev_close else 0.0
    high_52w = d["Close"].tail(240).max()
    low_52w = d["Close"].tail(240).min()
    vol_avg20 = d["Volume"].tail(20).mean()
    vol_ratio = (last["Volume"] / vol_avg20) if vol_avg20 > 0 else 0.0

    st.subheader(f"१. प्राइस र टेक्निकल एनालाइसिस — {symbol}")
    t1, t2, t3, t4, t5 = st.columns(5)
    t1.metric("LTP / Close", f"{last['Close']:.2f}", f"{chg:+.2f}%")
    t2.metric("EMA 20 / 50", f"{last['EMA20']:.1f} / {last['EMA50']:.1f}")
    t3.metric("RSI (14)", f"{last['RSI14']:.1f}" if pd.notna(last["RSI14"]) else "N/A")
    t4.metric("52W Range", f"{low_52w:.0f} - {high_52w:.0f}")
    t5.metric("Vol Ratio (20D)", f"{vol_ratio:.2f}x")

    chart_df = d.tail(180).set_index("Date")[["Close", "EMA20", "EMA50"]]
    st.line_chart(chart_df, use_container_width=True)

    st.subheader(f"२. फन्डामेन्टल स्न्यापसट — {symbol}")
    f1, f2, f3, f4, f5 = st.columns(5)
    f1.metric("सेक्टर", str(fundamentals.get("Sector", "N/A")))
    f2.metric("EPS", str(fundamentals.get("EPS", "N/A")))
    f3.metric("P/E Ratio", str(fundamentals.get("PE", "N/A")))
    f4.metric("Reserves / BV", str(fundamentals.get("Reserves_BV", "N/A")))
    f5.metric("Lock-in", str(fundamentals.get("Lock-in", "N/A")))
    st.caption(
        f"स्रोत: **{fundamentals.get('Source', 'N/A')}** — {fundamentals.get('Note', '')}"
    )

    trend_label = "Bullish (EMA20 > EMA50)" if last["EMA20"] > last["EMA50"] else "Bearish/Sideways"
    return {
        "trend": trend_label,
        "rsi": float(last["RSI14"]) if pd.notna(last["RSI14"]) else None,
        "vol_ratio": float(vol_ratio),
    }


st.markdown(
    '<div class="main-title">📈 वित्त साथी — NEPSE एनालाइसिस र ब्याकटेस्ट</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="sub-title">पहिले प्राइस + फन्डामेन्टल हेर्नुहोस्, अनि तल रणनीति ब्याकटेस्ट गर्नुहोस्</div>',
    unsafe_allow_html=True,
)

top_c1, top_c2 = st.columns([1.4, 3.6])
symbol = top_c1.text_input("कम्पनीको सिम्बोल", value="NLIC").strip().upper()
capital = top_c2.number_input("सुरुको लगानी (रु.)", value=100000, step=10000)

df_hist, err = load_symbol_df(symbol)
fundamentals = load_fundamentals(symbol)

overview_meta = None
if err or df_hist is None or len(df_hist) < 20:
    st.warning(err or f"{symbol} को प्राइस डेटा भेटिएन; फन्डामेन्टल मात्र देखाइँदै छ।")
    st.subheader(f"२. फन्डामेन्टल स्न्यापसट — {symbol}")
    f1, f2, f3, f4, f5 = st.columns(5)
    f1.metric("सेक्टर", str(fundamentals.get("Sector", "N/A")))
    f2.metric("EPS", str(fundamentals.get("EPS", "N/A")))
    f3.metric("P/E Ratio", str(fundamentals.get("PE", "N/A")))
    f4.metric("Reserves / BV", str(fundamentals.get("Reserves_BV", "N/A")))
    f5.metric("Lock-in", str(fundamentals.get("Lock-in", "N/A")))
else:
    overview_meta = render_overview(df_hist, symbol, fundamentals)

st.divider()
st.subheader("३. रणनीति र ब्याकटेस्ट")

c1, c2, c3, c4 = st.columns([1.8, 1, 1, 1])
strategy = c1.selectbox(
    "रणनीति छान्नुहोस्",
    ["Supertrend", "EMA Crossover", "RSI Custom", "MACD Crossover", "Heikin Ashi Trend"],
)

params = {}
if strategy == "EMA Crossover":
    params["ema_fast"] = c2.number_input("EMA Fast", 2, 100, 20)
    params["ema_slow"] = c3.number_input("EMA Slow", 5, 250, 50)
    c4.empty()
elif strategy == "RSI Custom":
    params["rsi_buy"] = c2.number_input("Buy RSI (तल)", 5, 60, 30)
    params["rsi_sell"] = c3.number_input("Sell RSI (माथि)", 40, 95, 70)
    c4.empty()
elif strategy == "Supertrend":
    params["st_period"] = c2.number_input("ATR Period", 3, 50, 10)
    params["st_mult"] = c3.number_input("Multiplier", 0.5, 6.0, 2.0, step=0.5)
    c4.empty()
else:
    c2.empty()
    c3.empty()
    c4.empty()

s1, s2, v1, v2 = st.columns([1, 1, 1.2, 1.8])
params["sl"] = s1.number_input("Stop-Loss (%) [०=बन्द]", 0.0, 50.0, 0.0, step=1.0)
params["tp"] = s2.number_input("Target (%) [०=बन्द]", 0.0, 200.0, 0.0, step=2.0)
params["use_vol_filter"] = v1.checkbox("20-Day Avg Volume फिल्टर", value=False)
params["vol_mult"] = v2.slider(
    "Avg Volume Multiplier",
    min_value=1.0,
    max_value=3.0,
    value=1.5,
    step=0.1,
    disabled=not params["use_vol_filter"],
)

if st.button("ब्याकटेस्ट चलाउनुहोस् ⚡", type="primary", use_container_width=True):
    if df_hist is None or len(df_hist) < 60:
        st.error(f"{symbol} को ब्याकटेस्ट गर्न कम्तिमा ६० दिनको डेटा चाहिन्छ।")
    else:
        res = run_custom_backtest(df_hist, strategy, params, float(capital))
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("कुल ट्रेड", f"{res['total_trades']}")
        k2.metric("Win Rate", f"{res['win_rate']:.1f}%")
        k3.metric("कुल प्रतिफल", f"{res['total_return']:.2f}%")
        k4.metric("अधिकतम घाटा", f"{res['max_dd']:.2f}%")
        k5.metric("फिल्टर गरिएका Buy", f"{res['filtered_signals']}")

        st.subheader("📋 ट्रेड इतिहास (Trade History)")
        if not res["trades_df"].empty:
            st.dataframe(res["trades_df"], use_container_width=True)
        else:
            st.info("यो सेटिङअनुसार कुनै पनि पूरा ट्रेड सिग्नल भेटिएन।")

        st.subheader("📝 संयुक्त रिपोर्ट निचोड")
        trend_txt = overview_meta["trend"] if overview_meta else "N/A"
        rsi_txt = (
            f"{overview_meta['rsi']:.1f}"
            if overview_meta and overview_meta["rsi"] is not None
            else "N/A"
        )
        st.info(
            f"**{symbol}** — ट्रेन्ड: **{trend_txt}** | RSI(14): **{rsi_txt}** | "
            f"फन्डामेन्टल स्रोत: **{fundamentals.get('Source', 'N/A')}** | "
            f"ब्याकटेस्ट ({strategy}): Win Rate **{res['win_rate']:.1f}%**, Return **{res['total_return']:.2f}%**।"
        )

st.caption("*नोट: यो टूल ऐतिहासिक डेटामा आधारित शैक्षिक तथा विश्लेषणात्मक परीक्षणका लागि मात्र हो।*")
