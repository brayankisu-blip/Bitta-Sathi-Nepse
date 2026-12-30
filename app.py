import streamlit as st
import pandas as pd
import numpy as np
import requests
from bs4 import BeautifulSoup
from io import StringIO
import os
import subprocess
import time
from google import genai

# १. पेज सेटिङ र आकर्षक कस्टम डिजाइन (CSS)
st.set_page_config(
    page_title="वित्त साथी — NEPSE AI",
    page_icon="📈",
    layout="wide"
)

st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #0F4C81;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1rem;
        color: #555;
        margin-bottom: 1.5rem;
    }
    .card {
        background-color: #f8fafc;
        padding: 1.2rem;
        border-radius: 12px;
        border-left: 5px solid #0F4C81;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# २. Gemini API Client (Streamlit Secrets बाट सुरक्षित रूपमा तान्ने)
api_key = st.secrets.get("GEMINI_API_KEY", os.environ.get("GEMINI_API_KEY", ""))
if api_key:
    client = genai.Client(api_key=api_key)
else:
    client = None

REPO_DIR = "nepse-historical-market-data-csv"
REPO_URL = "https://github.com/menaceXnadin/nepse-historical-market-data-csv.git"

# ३. अटो-अपडेट हुने डेटा लोडर (प्रत्येक ४ घण्टा = १४४०० सेकेन्डमा आफैँ अपडेट हुन्छ)
@st.cache_data(ttl=14400, show_spinner=False)
def load_live_and_github_data():
    # (क) GitHub बाट हिस्टोरिकल डेटा क्लोन/पुल गर्ने
    if not os.path.exists(REPO_DIR):
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL], check=False)
    else:
        subprocess.run(["git", "-C", REPO_DIR, "pull"], check=False)

    # (ख) ShareSansar बाट आजको लाइभ मूल्य तान्ने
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

# ४. Fundamental (Merolagani) तान्ने फंसन
@st.cache_data(ttl=14400, show_spinner=False)
def fetch_fundamentals_merolagani(symbol):
    symbol = symbol.strip().upper()
    url = f"https://merolagani.com/CompanyDetail.aspx?symbol={symbol}"
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        r = requests.get(url, headers=headers, timeout=15)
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

# ५. Dividend (ShareSansar) तान्ने फंसन
@st.cache_data(ttl=14400, show_spinner=False)
def fetch_dividend_sharesansar(symbol):
    symbol = symbol.strip().upper()
    url = f"https://www.sharesansar.com/company/{symbol.lower()}"
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        r = requests.get(url, headers=headers, timeout=15)
        tables = pd.read_html(StringIO(r.text))
        for tbl in tables:
            cols = [str(c).lower() for c in tbl.columns]
            if any("bonus" in c for c in cols) or any("cash" in c for c in cols) or any("fiscal" in c for c in cols):
                return tbl.head(5).to_string(index=False)
        return "पछिल्लो लाभांश तालिका भेटिएन।"
    except Exception as e:
        return f"त्रुटि: {e}"

# ६. Technical सूचकहरू (GitHub CSV बाट) गणना गर्ने फंसन
def get_technical_from_github(symbol):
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
        return "हिस्टोरिकल CSV फाइल भेटिएन।", None

    try:
        df = pd.read_csv(target_path)
        df.columns = [str(c).strip() for c in df.columns]
        col_map = {}
        for c in df.columns:
            cl = c.lower()
            if "close" in cl or "ltp" in cl: col_map["close"] = c
            elif "high" in cl: col_map["high"] = c
            elif "low" in cl: col_map["low"] = c
            elif "vol" in cl or "qty" in cl: col_map["vol"] = c
            elif "date" in cl: col_map["date"] = c

        if "close" not in col_map:
            return "CSV मा Close कोलम भेटिएन।", None

        close_col = col_map["close"]
        for k in ["close", "high", "low", "vol"]:
            if k in col_map:
                df[col_map[k]] = pd.to_numeric(df[col_map[k]].astype(str).str.replace(",", ""), errors="coerce")

        if "date" in col_map:
            df[col_map["date"]] = pd.to_datetime(df[col_map["date"]], errors="coerce")
            df = df.sort_values(col_map["date"], ascending=True)

        df = df.dropna(subset=[close_col]).reset_index(drop=True)
        close = df[close_col]
        if len(df) < 15:
            return "डेटा अपुग छ।", None

        ema_20 = close.ewm(span=20, adjust=False).mean().iloc[-1]
        ema_50 = close.ewm(span=50, adjust=False).mean().iloc[-1] if len(df) >= 50 else None
        ema_200 = close.ewm(span=200, adjust=False).mean().iloc[-1] if len(df) >= 200 else None

        delta = close.diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta.clip(upper=0)).rolling(14).mean()
        rsi_14 = (100 - (100 / (1 + gain / loss.replace(0, np.nan)))).iloc[-1]

        ema_12 = close.ewm(span=12, adjust=False).mean()
        ema_26 = close.ewm(span=26, adjust=False).mean()
        macd_line = ema_12 - ema_26
        signal_line = macd_line.ewm(span=9, adjust=False).mean()

        recent_240 = df.tail(240)
        high_52w = recent_240[col_map["high"]].max() if "high" in col_map else recent_240[close_col].max()
        low_52w = recent_240[col_map["low"]].min() if "low" in col_map else recent_240[close_col].min()

        vol_text = "उपलब्ध छैन"
        if "vol" in col_map:
            vol_text = f"{df[col_map['vol']].iloc[-1]:,.0f} (२०-दिने औसत: {df[col_map['vol']].tail(20).mean():,.0f})"

        metrics = {
            "close": close.iloc[-1],
            "rsi": rsi_14,
            "ema20": ema_20,
            "ema50": ema_50,
            "ema200": ema_200,
            "macd": macd_line.iloc[-1],
            "signal": signal_line.iloc[-1],
            "high52": high_52w,
            "low52": low_52w
        }

        summary = f"""• पछिल्लो CSV Close: रु. {close.iloc[-1]:.2f}
• RSI (14): {rsi_14:.2f}
• EMA 20: रु. {ema_20:.2f} | EMA 50: {f"रु. {ema_50:.2f}" if ema_50 else "अपुग"} | EMA 200: {f"रु. {ema_200:.2f}" if ema_200 else "अपुग"}
• MACD: {macd_line.iloc[-1]:.2f} | Signal: {signal_line.iloc[-1]:.2f}
• Volume: {vol_text}
• 52-Week High / Low: रु. {high_52w:.2f} / रु. {low_52w:.2f}"""
        return summary, metrics
    except Exception as e:
        return f"गणना त्रुटि: {e}", None

# ७. मुख्य ड्यासबोर्ड UI
st.markdown('<div class="main-title">📈 वित्त साथी — NEPSE एआई विश्लेषक</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">वास्तविक मूल्य, EPS, P/E, Book Value, लाभांश र Technical सूचकहरूमा आधारित सरल नेपाली विश्लेषण (स्वतः अपडेट हुने)</div>', unsafe_allow_html=True)

with st.spinner("ताजा बजार डेटा जाँच र लोड गर्दैछु..."):
    df_live = load_live_and_github_data()

col1, col2 = st.columns([1, 2])
with col1:
    symbol = st.text_input("कम्पनीको सिम्बोल (NEPSE Symbol)", value="NLIC").strip().upper()
with col2:
    user_q = st.text_input("तपाईंको विशेष प्रश्न (ऐच्छिक)", placeholder="खाली छाडेमा पूर्ण ४-आयामी विश्लेषण आउँछ...")

if st.button("विश्लेषण हेर्नुहोस् 🚀", type="primary"):
    if not client:
        st.error("कृपया Streamlit Secrets मा `GEMINI_API_KEY` सेट गर्नुहोस्।")
    else:
        with st.spinner(f"{symbol} को ४-आयामी डेटा विश्लेषण हुँदैछ..."):
            live_str = "आजको कारोबार तालिकामा भेटिएन।"
            if not df_live.empty and "Symbol" in df_live.columns:
                row = df_live[df_live["Symbol"].astype(str).str.upper() == symbol]
                if not row.empty:
                    live_str = row.to_string(index=False)

            fund_str = fetch_fundamentals_merolagani(symbol)
            div_str = fetch_dividend_sharesansar(symbol)
            tech_str, metrics = get_technical_from_github(symbol)

            # माथि आकर्षक मेट्रिक कार्डहरू देखाउने
            if metrics:
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("पछिल्लो Close", f"रु. {metrics['close']:.2f}")
                m2.metric("RSI (14)", f"{metrics['rsi']:.2f}")
                m3.metric("EMA 20", f"रु. {metrics['ema20']:.2f}")
                m4.metric("52W High / Low", f"{metrics['high52']:.0f} / {metrics['low52']:.0f}")

            q_text = user_q if user_q.strip() else f"{symbol} को आजको मूल्य, Fundamental (EPS/P/E/Book Value), लाभांश र Technical (RSI, EMA 20/50/200, MACD, Volume, 52W High/Low) को सरल नेपाली विश्लेषण देऊ।"
            prompt = f"""तिमी 'वित्त साथी' हौ—नेपालका लगानीकर्तालाई सरल नेपालीमा NEPSE बुझाउने एआई एजेन्ट।
तलको वास्तविक डेटा मात्र प्रयोग गरेर सफासँग ४ खण्डमा उत्तर देऊ: (१) आजको मूल्य र कारोबार, (२) वित्तीय अवस्था र लाभांश, (३) प्राविधिक सूचक, (४) समग्र बुझाइ। 'किन्नु/बेच्नु' प्रत्यक्ष सल्लाह नदेऊ।

--- आजको डेटा ---
{live_str}

--- Fundamental (Merolagani) ---
{fund_str}

--- लाभांश (ShareSansar) ---
{div_str}

--- Technical (GitHub CSV) ---
{tech_str}

प्रश्न: {q_text}"""

            try:
                resp = client.models.generate_content(
                    model="gemini-3.5-flash-lite",
                    contents=prompt
                )
                st.markdown('<div class="card">', unsafe_allow_html=True)
                st.markdown(resp.text)
                st.markdown('</div>', unsafe_allow_html=True)
            except Exception as e:
                st.error(f"AI सर्भरमा समस्या आयो: {e}")

st.caption("*नोट: यहाँ दिइएका विवरणहरू सार्वजनिक डेटामा आधारित शैक्षिक तथा विश्लेषणात्मक जानकारी मात्र हुन्। सेयर कारोबारमा जोखिम हुने हुनाले आफ्नो अध्ययनअनुसार निर्णय लिनुहोला।*")
