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
