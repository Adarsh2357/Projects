import pandas as pd
import yfinance as yf
import streamlit as st

WIKI_URLS = {
    "NSE (NIFTY 50)": "https://en.wikipedia.org/wiki/NIFTY_50",
    "BSE (SENSEX 30)": "https://en.wikipedia.org/wiki/BSE_SENSEX",
}
# Yahoo Finance intraday limits mapping to prevent empty/error responses
INTRADAY_MAX_PERIOD = {
    "1m": {"5d", "1d"},
    "5m": {"1d", "5d", "1mo"},
    "10m": {"1d", "5d", "1mo"},  # Built by resampling 5m data
    "30m": {"1d", "5d", "1mo"},
    "1h": {"1d", "5d", "1mo", "6mo", "1y", "2y"},
}

@st.cache_data(ttl=86400, show_spinner=False)
def get_indian_stocks(exchange: str = "NSE (NIFTY 50)") -> dict:
    url = WIKI_URLS[exchange]
    stocks = {}
    try:
        tables = pd.read_html(url, storage_options={"User-Agent": "Mozilla/5.0"})
        for tbl in tables:
            cols = [str(c).strip().lower() for c in tbl.columns]
            sym_col = next(
                (tbl.columns[i] for i, c in enumerate(cols) if "symbol" in c or "ticker" in c or "scrip" in c),
                None,
            )
            name_col = next(
                (tbl.columns[i] for i, c in enumerate(cols) if "company" in c or "name" in c),
                None,
            )

            if sym_col is not None and name_col is not None and len(tbl) >= 25:
                for _, row in tbl.iterrows():
                    raw_sym = str(row[sym_col]).strip().upper()
                    name = str(row[name_col]).strip()
                    if not raw_sym or raw_sym == "NAN":
                        continue

                    raw_sym = raw_sym.replace("BSE:", "").replace("NSE:", "").strip()
                    base_sym = raw_sym.replace(".NS", "").replace(".BO", "")
                    suffix = ".NS" if "NSE" in exchange else ".BO"
                    ticker = f"{base_sym}{suffix}"
                    stocks[f"{name} ({ticker})"] = ticker
                break
    except Exception:
        # Fallback if Wikipedia layout changes or network fails temporarily
        if "NSE" in exchange:
            stocks = {
                "Reliance Industries (RELIANCE.NS)": "RELIANCE.NS",
                "TCS (TCS.NS)": "TCS.NS",
                "HDFC Bank (HDFCBANK.NS)": "HDFCBANK.NS",
                "Infosys (INFY.NS)": "INFY.NS",
                "ICICI Bank (ICICIBANK.NS)": "ICICIBANK.NS",
            }
        else:
            stocks = {
                "Reliance Industries (RELIANCE.BO)": "RELIANCE.BO",
                "TCS (TCS.BO)": "TCS.BO",
                "HDFC Bank (HDFCBANK.BO)": "HDFCBANK.BO",
                "Infosys (INFY.BO)": "INFY.BO",
                "ICICI Bank (ICICIBANK.BO)": "ICICIBANK.BO",
            }
    return stocks


@st.cache_data(ttl=300, show_spinner=False)
def fetch_live_ohlcv(ticker: str, period: str = "1y", interval: str = "1d") -> pd.DataFrame:
    yf_interval = "5m" if interval == "10m" else interval
    yf_period = period

    # Auto-clamp period to satisfy yfinance intraday limits
    if interval in INTRADAY_MAX_PERIOD and period not in INTRADAY_MAX_PERIOD[interval]:
        yf_period = "5d" if interval == "1m" else ("1mo" if interval in {"5m", "10m", "30m"} else "2y")

    try:
        df = yf.download(
            tickers=ticker,
            period=yf_period,
            interval=yf_interval,
            auto_adjust=True,
            multi_level_index=False,
            progress=False,
        )
    except Exception:
        return pd.DataFrame()

    if df is None or df.empty:
        return pd.DataFrame()

    df = df.dropna().copy()
    df.columns = [c.lower() for c in df.columns]
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_convert(None)

    if interval == "10m":
        agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
        if "volume" in df.columns:
            agg["volume"] = "sum"
        df = df.resample("10min").agg(agg).dropna()

    df.index.name = "date"
    return df
