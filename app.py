import streamlit as st
import pandas as pd
import numpy as np
import requests
from bs4 import BeautifulSoup
from io import StringIO
import os
import subprocess
from google import genai

# १. पेज सेटिङ र सफा टूल-शैली डिजाइन (CSS)
st.set_page_config(
    page_title="वित्त साथी — NEPSE Tool",
    page_icon="📈",
    layout="wide"
)

st.markdown("""
<style>
    .main-title { font-size: 2rem; font-weight: 700; color: #0F4C81; margin-bottom: 0.1rem; }
    .sub-title { font-size: 0.95rem; color: #555; margin-bottom: 1rem; }
    .card {
        background-color: #f8fafc;
        padding: 1.2rem;
        border-radius: 12px;
        border-left: 5px solid #0F4C81;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# २. Gemini API Client
api_key = st.secrets.get("GEMINI_API_KEY", os.environ.get("GEMINI_API_KEY", ""))
client = genai.Client(api_key=api_key) if api_key else None

REPO_DIR = "nepse-historical-market-data-csv"
REPO_URL = "https://github.com/menaceXnadin/nepse-historical-market-data-csv.git"

# ३. अटो-अपडेट डेटा लोडर (प्रत्येक ४ घण्टामा स्वतः अपडेट)
@st.cache_data(ttl=14400, show_spinner=False)
def load_live_and_github_data():
    if not os.path.exists(REPO_DIR):
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL], check=False)
    else:
        subprocess.run(["git", "-C", REPO_DIR, "pull"], check=False)

    df_live = pd.DataFrame()
    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        r = requests.get("https://www.sharesansar.com/today-share-price", headers=headers, timeout=20)
        tables = pd.read_html(StringIO(r.text))
        if tables:
            df_live = tables[0]
    except Exception:
        pass
    return df_live

@st.cache_data(ttl=14400, show_spinner=False)
def fetch_fundamentals_merolagani(symbol):
    symbol = symbol.strip().upper()
    url = f"https://merolagani.com/CompanyDetail.aspx?symbol={symbol}"
    try:
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
        soup = BeautifulSoup(r.text, "html.parser")
        wanted = ["Sector", "Market Price", "52 Weeks High - Low", "EPS", "P/E Ratio", "Book Value", "PBV"]
        info = []
        for row in soup.find_all("tr"):
            cols = row.find_all(["th", "td"])
            if len(cols) >= 2:
                k = cols[0].get_text(" ", strip=True)
                v = " ".join(cols[1].get_text(" ", strip=True).split())
                if any(w.lower() in k.lower() for w in wanted) and len(v) < 80:
                    info.append(f"• {k}: {v}")
        return "\n".join(info) if info else "Merolagani बाट विवरण भेटिएन।"
    except Exception as e:
        return f"त्रुटि: {e}"

@st.cache_data(ttl=14400, show_spinner=False)
def fetch_dividend_sharesansar(symbol):
    symbol = symbol.strip().upper()
    url = f"https://www.sharesansar.com/company/{symbol.lower()}"
    try:
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
        tables = pd.read_html(StringIO(r.text))
        for tbl in tables:
            cols = [str(c).lower() for c in tbl.columns]
            if any("bonus" in c for c in cols) or any("cash" in c for c in cols) or any("fiscal" in c for c in cols):
                return tbl.head(5).to_string(index=False)
        return "पछिल्लो लाभांश तालिका भेटिएन।"
    except Exception as e:
        return f"त्रुटि: {e}"

# ४. GitHub CSV बाट सफा OHLCV DataFrame निकाल्ने
def load_symbol_df(symbol):
    symbol = symbol.strip().upper()
    target_path = None
    for root, dirs, files in os.walk(REPO_DIR):
        for f in files:
            if f.endswith(".csv"):
                fname = f.upper().replace(".CSV", "")
                if fname == symbol or fname.startswith(symbol + "_") or f"_{symbol}" in fname:
                    target_path = os.path.join(root, f)
                    break
        if target_path:
            break

    if not target_path:
        return None, f"{symbol} को हिस्टोरिकल CSV फाइल भेटिएन।"

    try:
        df = pd.read_csv(target_path)
        df.columns = [str(c).strip() for c in df.columns]
        col_map = {}
        for c in df.columns:
            cl = c.lower()
            if "close" in cl or "ltp" in cl: col_map["close"] = c
            elif "open" in cl: col_map["open"] = c
            elif "high" in cl: col_map["high"] = c
            elif "low" in cl: col_map["low"] = c
            elif "vol" in cl or "qty" in cl: col_map["vol"] = c
            elif "date" in cl: col_map["date"] = c

        if "close" not in col_map:
            return None, "CSV मा Close कोलम भेटिएन।"

        clean = pd.DataFrame()
        if "date" in col_map:
            clean["Date"] = pd.to_datetime(df[col_map["date"]], errors="coerce")
        else:
            clean["Date"] = pd.RangeIndex(len(df))

        clean["Close"] = pd.to_numeric(df[col_map["close"]].astype(str).str.replace(",", ""), errors="coerce")
        clean["Open"] = pd.to_numeric(df[col_map["open"]].astype(str).str.replace(",", ""), errors="coerce") if "open" in col_map else clean["Close"]
        clean["High"] = pd.to_numeric(df[col_map["high"]].astype(str).str.replace(",", ""), errors="coerce") if "high" in col_map else clean["Close"]
        clean["Low"] = pd.to_numeric(df[col_map["low"]].astype(str).str.replace(",", ""), errors="coerce") if "low" in col_map else clean["Close"]
        clean["Volume"] = pd.to_numeric(df[col_map["vol"]].astype(str).str.replace(",", ""), errors="coerce") if "vol" in col_map else 0

        clean = clean.dropna(subset=["Close"]).sort_values("Date", ascending=True).reset_index(drop=True)
        return clean, None
    except Exception as e:
        return None, f"डेटा लोड त्रुटि: {e}"

# ५. Supertrend गणना फंसन
def calc_supertrend(df, period=10, multiplier=2.0):
    high = df["High"]
    low = df["Low"]
    close = df["Close"]

    tr1 = high - low
    tr2 = (high - close.shift()).abs()
    tr3 = (low - close.shift()).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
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

# ६. कस्टम ब्याकटेस्टिङ इन्जिन (Stop-Loss र Target सहित)
def run_custom_backtest(df, strategy, params, initial_capital=100000.0):
    df = df.copy()
    close = df["Close"]
    stop_loss = params.get("sl", 0.0)
    target = params.get("tp", 0.0)

    # सूचकहरू तयार पार्ने
    ema_fast = close.ewm(span=int(params.get("ema_fast", 20)), adjust=False).mean()
    ema_slow = close.ewm(span=int(params.get("ema_slow", 50)), adjust=False).mean()
    df["EMA_Fast"] = ema_fast
    df["EMA_Slow"] = ema_slow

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
            df,
            period=int(params.get("st_period", 10)),
            multiplier=float(params.get("st_mult", 2.0))
        )
        df["Supertrend"] = st_line
        df["ST_Uptrend"] = st_dir

    if strategy == "Heikin Ashi Trend":
        ha_close = (df["Open"] + df["High"] + df["Low"] + df["Close"]) / 4
        ha_open = [((df["Open"].iloc[0] + df["Close"].iloc[0]) / 2)]
        for i in range(1, len(df)):
            ha_open.append((ha_open[i - 1] + ha_close.iloc[i - 1]) / 2)
        df["HA_Open"] = ha_open
        df["HA_Close"] = ha_close
        df["HA_Green"] = df["HA_Close"] > df["HA_Open"]

    start_idx = max(50, int(params.get("ema_slow", 50))) if strategy == "EMA Crossover" else 20
    in_pos = False
    buy_price = 0.0
    buy_date = None
    equity = initial_capital
    equity_curve = []
    trades = []

    for i in range(start_idx, len(df)):
        row = df.iloc[i]
        prev = df.iloc[i - 1]
        price = row["Close"]
        date = row["Date"]

        buy_sig = False
        sell_sig = False
        exit_reason = "Strategy Signal"

        if strategy == "EMA Crossover":
            buy_sig = (prev["EMA_Fast"] <= prev["EMA_Slow"]) and (row["EMA_Fast"] > row["EMA_Slow"])
            sell_sig = (prev["EMA_Fast"] >= prev["EMA_Slow"]) and (row["EMA_Fast"] < row["EMA_Slow"])
        elif strategy == "RSI Custom":
            rsi_buy = float(params.get("rsi_buy", 30))
            rsi_sell = float(params.get("rsi_sell", 70))
            buy_sig = (prev["RSI"] < rsi_buy) and (row["RSI"] >= rsi_buy)
            sell_sig = (prev["RSI"] > rsi_sell) and (row["RSI"] <= rsi_sell)
        elif strategy == "MACD Crossover":
            buy_sig = (prev["MACD"] <= prev["Signal"]) and (row["MACD"] > row["Signal"])
            sell_sig = (prev["MACD"] >= prev["Signal"]) and (row["MACD"] < row["Signal"])
        elif strategy == "Supertrend":
            buy_sig = (not prev["ST_Uptrend"]) and row["ST_Uptrend"]
            sell_sig = prev["ST_Uptrend"] and (not row["ST_Uptrend"])
        elif strategy == "Heikin Ashi Trend":
            # लगातार २ वटा हरियो क्यान्डलमा Buy र रातो क्यान्डलमा Sell
            buy_sig = (not prev["HA_Green"]) and row["HA_Green"]
            sell_sig = prev["HA_Green"] and (not row["HA_Green"])

        if not in_pos and buy_sig:
            in_pos = True
            buy_price = price
            buy_date = date
        elif in_pos:
            chg_pct = ((price - buy_price) / buy_price) * 100
            if stop_loss > 0 and chg_pct <= -stop_loss:
                sell_sig = True
                exit_reason = f"Stop-Loss (-{stop_loss}%)"
            elif target > 0 and chg_pct >= target:
                sell_sig = True
                exit_reason = f"Target (+{target}%)"

            if sell_sig:
                in_pos = False
                equity = equity * (1 + chg_pct / 100)
                trades.append({
                    "किनेको मिति": buy_date.strftime("%Y-%m-%d") if hasattr(buy_date, "strftime") else str(buy_date),
                    "किनेको मूल्य": round(buy_price, 2),
                    "बेचेको मिति": date.strftime("%Y-%m-%d") if hasattr(date, "strftime") else str(date),
                    "बेचेको मूल्य": round(price, 2),
                    "कारण": exit_reason,
                    "नाफा/घाटा (%)": round(chg_pct, 2)
                })

        cur_val = equity * (price / buy_price) if in_pos else equity
        equity_curve.append(cur_val)

    eq_series = pd.Series(equity_curve) if equity_curve else pd.Series([initial_capital])
    peak = eq_series.cummax()
    max_dd = ((eq_series - peak) / peak * 100).min()
    total_return = ((eq_series.iloc[-1] - initial_capital) / initial_capital) * 100

    trades_df = pd.DataFrame(trades)
    win_rate = (trades_df["नाफा/घाटा (%)"] > 0).mean() * 100 if not trades_df.empty else 0.0

    # चार्ट डेटा
    chart_cols = ["Close"]
    if strategy == "EMA Crossover":
        chart_cols += ["EMA_Fast", "EMA_Slow"]
    elif strategy == "Supertrend":
        chart_cols += ["Supertrend"]

    return {
        "total_trades": len(trades_df),
        "win_rate": win_rate,
        "total_return": total_return,
        "max_dd": max_dd,
        "final_capital": eq_series.iloc[-1],
        "trades_df": trades_df,
        "df_chart": df[["Date"] + chart_cols].set_index("Date")
    }

# ७. मुख्य सिंगल-पेज टूल इन्टरफेस
st.markdown('<div class="main-title">📈 वित्त साथी — NEPSE टूल</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">सिंगल-पेज एआई विश्लेषक तथा कस्टम स्विङ ब्याकटेस्टिङ टूल (स्वतः अपडेट हुने)</div>', unsafe_allow_html=True)

with st.spinner("ताजा डेटा जाँच गर्दैछु..."):
    df_live = load_live_and_github_data()

symbol = st.text_input("कम्पनीको सिम्बोल लेख्नुहोस् (जस्तै: NLIC, EBL, BPCL, SHPC)", value="NLIC").strip().upper()

tab1, tab2 = st.tabs(["🔍 AI विश्लेषण", "📊 कस्टम Backtest"])

# --- ट्याब १: AI विश्लेषण ---
with tab1:
    user_q = st.text_input("तपाईंको विशेष प्रश्न (ऐच्छिक)", placeholder="खाली छाडेमा पूर्ण ४-आयामी विश्लेषण आउँछ...")
    if st.button("विश्लेषण हेर्नुहोस् 🚀", type="primary"):
        if not client:
            st.error("Streamlit Secrets मा `GEMINI_API_KEY` सेट गरिएको छैन।")
        else:
            with st.spinner(f"{symbol} को विश्लेषण तयार हुँदैछ..."):
                live_str = "आजको कारोबार तालिकामा भेटिएन।"
                if not df_live.empty and "Symbol" in df_live.columns:
                    row = df_live[df_live["Symbol"].astype(str).str.upper() == symbol]
                    if not row.empty:
                        live_str = row.to_string(index=False)

                fund_str = fetch_fundamentals_merolagani(symbol)
                div_str = fetch_dividend_sharesansar(symbol)
                df_hist, err = load_symbol_df(symbol)

                tech_str = err if err else "डेटा अपुग छ।"
                if df_hist is not None and len(df_hist) >= 15:
                    close = df_hist["Close"]
                    ema20 = close.ewm(span=20, adjust=False).mean().iloc[-1]
                    ema50 = close.ewm(span=50, adjust=False).mean().iloc[-1] if len(df_hist) >= 50 else None
                    ema200 = close.ewm(span=200, adjust=False).mean().iloc[-1] if len(df_hist) >= 200 else None
                    delta = close.diff()
                    rsi = (100 - (100 / (1 + delta.clip(lower=0).rolling(14).mean() / (-delta.clip(upper=0)).rolling(14).mean().replace(0, np.nan)))).iloc[-1]
                    macd = (close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean())
                    sig = macd.ewm(span=9, adjust=False).mean()
                    h52 = df_hist["High"].tail(240).max()
                    l52 = df_hist["Low"].tail(240).min()

                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("पछिल्लो Close", f"रु. {close.iloc[-1]:.2f}")
                    m2.metric("RSI (14)", f"{rsi:.2f}")
                    m3.metric("EMA 20", f"रु. {ema20:.2f}")
                    m4.metric("52W H/L", f"{h52:.0f} / {l52:.0f}")

                    tech_str = f"Close: {close.iloc[-1]:.2f} | RSI(14): {rsi:.2f} | EMA20: {ema20:.2f} | EMA50: {f'{ema50:.2f}' if ema50 else 'अपुग'} | EMA200: {f'{ema200:.2f}' if ema200 else 'अपुग'} | MACD: {macd.iloc[-1]:.2f} / Signal: {sig.iloc[-1]:.2f} | 52W H/L: {h52:.2f}/{l52:.2f}"

                q_text = user_q if user_q.strip() else f"{symbol} को आजको मूल्य, Fundamental, लाभांश र Technical सूचकको सरल नेपाली विश्लेषण देऊ।"
                prompt = f"""तिमी 'वित्त साथी' हौ—सरल नेपालीमा NEPSE बुझाउने एआई एजेन्ट। तलको डेटा मात्र प्रयोग गरी ४ खण्डमा उत्तर देऊ: (१) आजको मूल्य र कारोबार, (२) वित्तीय अवस्था र लाभांश, (३) प्राविधिक सूचक, (४) समग्र बुझाइ। 'किन्नु/बेच्नु' प्रत्यक्ष सल्लाह नदेऊ।
आजको डेटा:\n{live_str}\n\nFundamental:\n{fund_str}\n\nलाभांश:\n{div_str}\n\nTechnical:\n{tech_str}\n\nप्रश्न: {q_text}"""

                try:
                    resp = client.models.generate_content(model="gemini-3.5-flash-lite", contents=prompt)
                    st.markdown('<div class="card">', unsafe_allow_html=True)
                    st.markdown(resp.text)
                    st.markdown('</div>', unsafe_allow_html=True)
                except Exception as e:
                    st.error(f"AI सर्भर त्रुटि: {e}")

# --- ट्याब २: कस्टम Backtest ---
with tab2:
    c1, c2 = st.columns([2, 1])
    with c1:
        strategy = st.selectbox(
            "स्विङ रणनीति छान्नुहोस्:",
            ["Supertrend", "EMA Crossover", "RSI Custom", "MACD Crossover", "Heikin Ashi Trend"]
        )
    with c2:
        capital = st.number_input("सुरुको लगानी (रु.)", value=100000, step=10000)

    params = {}
    st.markdown("**आफ्नै सेटिङ र जोखिम व्यवस्थापन (Custom Parameters):**")
    p1, p2, p3, p4 = st.columns(4)

    if strategy == "EMA Crossover":
        params["ema_fast"] = p1.number_input("EMA Fast", min_value=2, max_value=100, value=20)
        params["ema_slow"] = p2.number_input("EMA Slow", min_value=5, max_value=250, value=50)
    elif strategy == "RSI Custom":
        params["rsi_buy"] = p1.number_input("Buy RSI (तल)", min_value=5, max_value=60, value=30)
        params["rsi_sell"] = p2.number_input("Sell RSI (माथि)", min_value=40, max_value=95, value=70)
    elif strategy == "Supertrend":
        params["st_period"] = p1.number_input("ATR Period", min_value=3, max_value=50, value=10)
        params["st_mult"] = p2.number_input("Multiplier", min_value=0.5, max_value=6.0, value=2.0, step=0.5)

    params["sl"] = p3.number_input("Stop-Loss (%) [० = बन्द]", min_value=0.0, max_value=50.0, value=0.0, step=1.0)
    params["tp"] = p4.number_input("Target Profit (%) [० = बन्द]", min_value=0.0, max_value=200.0, value=0.0, step=2.0)

    if st.button("ब्याकटेस्ट चलाउनुहोस् ⚡", type="primary"):
        df_hist, err = load_symbol_df(symbol)
        if err or df_hist is None or len(df_hist) < 60:
            st.error(err or f"{symbol} को ब्याकटेस्ट गर्न पर्याप्त ऐतिहासिक डेटा छैन।")
        else:
            res = run_custom_backtest(df_hist, strategy, params, initial_capital=float(capital))
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("कुल ट्रेड", f"{res['total_trades']}")
            k2.metric("Win Rate", f"{res['win_rate']:.1f}%")
            k3.metric("कुल प्रतिफल (Return)", f"{res['total_return']:.2f}%")
            k4.metric("अधिकतम घाटा (Drawdown)", f"{res['max_dd']:.2f}%")

            st.subheader(f"📈 {symbol} — मूल्य र सूचक चार्ट ({strategy})")
            st.line_chart(res["df_chart"])

            st.subheader("📋 ट्रेड इतिहास (Trade History)")
            if not res["trades_df"].empty:
                st.dataframe(res["trades_df"], use_container_width=True)
            else:
                st.info("यो सेटिङअनुसार कुनै पनि पूरा ट्रेड सिग्नल भेटिएन।")

st.caption("*नोट: यो टूल सार्वजनिक डेटामा आधारित शैक्षिक तथा विश्लेषणात्मक जानकारीका लागि मात्र हो।*")
