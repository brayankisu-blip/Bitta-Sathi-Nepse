import os
import subprocess
from io import StringIO
import numpy as np
import pandas as pd
import requests
import streamlit as st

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


st.markdown(
    '<div class="main-title">📈 वित्त साथी — NEPSE स्विङ ब्याकटेस्टिङ टूल</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="sub-title">चार्टबिना सफा KPI कार्ड, 20-Day Avg Volume फिल्टर र ट्रेड तालिका</div>',
    unsafe_allow_html=True,
)

c1, c2, c3 = st.columns([1.2, 1.8, 1])
symbol = c1.text_input("कम्पनीको सिम्बोल", value="NLIC").strip().upper()
strategy = c2.selectbox(
    "रणनीति छान्नुहोस्",
    ["Supertrend", "EMA Crossover", "RSI Custom", "MACD Crossover", "Heikin Ashi Trend"],
)
capital = c3.number_input("सुरुको लगानी (रु.)", value=100000, step=10000)

params = {}
p1, p2, p3, p4 = st.columns(4)
if strategy == "EMA Crossover":
    params["ema_fast"] = p1.number_input("EMA Fast", 2, 100, 20)
    params["ema_slow"] = p2.number_input("EMA Slow", 5, 250, 50)
elif strategy == "RSI Custom":
    params["rsi_buy"] = p1.number_input("Buy RSI (तल)", 5, 60, 30)
    params["rsi_sell"] = p2.number_input("Sell RSI (माथि)", 40, 95, 70)
elif strategy == "Supertrend":
    params["st_period"] = p1.number_input("ATR Period", 3, 50, 10)
    params["st_mult"] = p2.number_input("Multiplier", 0.5, 6.0, 2.0, step=0.5)

params["sl"] = p3.number_input("Stop-Loss (%) [०=बन्द]", 0.0, 50.0, 0.0, step=1.0)
params["tp"] = p4.number_input("Target (%) [०=बन्द]", 0.0, 200.0, 0.0, step=2.0)

v1, v2 = st.columns([1.4, 2.6])
params["use_vol_filter"] = v1.checkbox("20-Day Avg Volume फिल्टर चालू गर्ने", value=False)
params["vol_mult"] = v2.slider(
    "कम्तिमा कति गुणा भोलुम चाहिने? (Avg Volume Multiplier)",
    min_value=1.0,
    max_value=3.0,
    value=1.5,
    step=0.1,
    disabled=not params["use_vol_filter"],
)

if st.button("ब्याकटेस्ट चलाउनुहोस् ⚡", type="primary", use_container_width=True):
    df_hist, err = load_symbol_df(symbol)
    if err or df_hist is None or len(df_hist) < 60:
        st.error(err or f"{symbol} को ब्याकटेस्ट गर्न पर्याप्त डेटा छैन।")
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

st.caption("*नोट: यो टूल ऐतिहासिक डेटामा आधारित शैक्षिक तथा विश्लेषणात्मक परीक्षणका लागि मात्र हो।*")
