from datetime import date, timedelta
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from data_loader import WIKI_URLS, get_indian_stocks, fetch_live_ohlcv
import ta_engine as ta
st.set_page_config(page_title="Indian TA & Quant Terminal", layout="wide")

#TRADING TERMINAL THEME
st.markdown(
    """
    <style>
    .stApp { background-color: #FFFFFF; color: #0F172A; }
    section[data-testid="stSidebar"] { background-color: #F8FAFC; border-right: 1px solid #E2E8F0; }
    div[data-testid="stMetric"] {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 6px;
        padding: 12px 16px;
    }
    div[data-testid="stMetricValue"] { color: #0F172A; font-family: monospace; }
    div[data-testid="stMetricLabel"] { color: #475569; }
    .stTabs [data-baseweb="tab-list"] { gap: 6px; background-color: #F1F5F9; padding: 6px; border-radius: 8px; }
    .stTabs [data-baseweb="tab"] {
        background-color: #FFFFFF;
        color: #334155;
        border: 1px solid #E2E8F0;
        border-radius: 6px;
        padding: 6px 14px;
    }
    .stTabs [aria-selected="true"] { background-color: #2962FF; color: #FFFFFF; border-color: #2962FF; }
    </style>
    """,
    unsafe_allow_html=True,
)

# MARKET & CALENDAR
st.sidebar.title("Indian Market Terminal")
exchange = st.sidebar.radio("Exchange (Live from Wikipedia)", list(WIKI_URLS.keys()))

with st.spinner("Loading company list from Wikipedia..."):
    stock_dict = get_indian_stocks(exchange)

if not stock_dict:
    st.error("Could not load stock list. Check internet connection.")
    st.stop()

stock_label = st.sidebar.selectbox("Select Company", list(stock_dict.keys()))
ticker = stock_dict[stock_label]

period_map = {
    "1 Day": "1d",
    "1 Week": "5d",
    "1 Month": "1mo",
    "6 Months": "6mo",
    "1 Year": "1y",
    "2 Years": "2y",
    "5 Years": "5y",
}
interval_map = {
    "1 min": "1m",
    "5 min": "5m",
    "10 min": "10m",
    "30 min": "30m",
    "1 hour": "1h",
    "1 day": "1d",
    "1 week": "1wk",
}

date_mode = st.sidebar.radio("Date Selection", ["Preset Period", "Custom Calendar Range"], horizontal=True)

start_dt, end_dt = None, None
if date_mode == "Preset Period":
    p_label = st.sidebar.selectbox("Period", list(period_map.keys()), index=4)
    period = period_map[p_label]
else:
    today = date.today()
    default_start = today - timedelta(days=180)
    picked = st.sidebar.date_input(
        "Pick Date Range (Calendar)",
        value=(default_start, today),
        max_value=today,
        format="DD/MM/YYYY",
    )
    if isinstance(picked, tuple) and len(picked) == 2:
        start_dt, end_dt = picked
    elif isinstance(picked, tuple) and len(picked) == 1:
        start_dt, end_dt = picked[0], today
    else:
        start_dt, end_dt = default_start, today

    span_days = max(1, (today - start_dt).days)
    if span_days <= 5:
        period = "5d"
    elif span_days <= 30:
        period = "1mo"
    elif span_days <= 180:
        period = "6mo"
    elif span_days <= 365:
        period = "1y"
    elif span_days <= 730:
        period = "2y"
    else:
        period = "5y"
    p_label = f"{start_dt.strftime('%d %b %Y')} → {end_dt.strftime('%d %b %Y')}"

i_label = st.sidebar.selectbox("Time Frame", list(interval_map.keys()), index=5)
interval = interval_map[i_label]

if st.sidebar.button("Refresh Live Price Data", use_container_width=True):
    fetch_live_ohlcv.clear()
    st.rerun()

# GEMINI AI ANALYST
st.sidebar.markdown("---")
st.sidebar.subheader("Gemini AI Analyst")
ai_mode = st.sidebar.radio(
    "Analysis Mode",
    ["Auto (Gemini Decides)", "Custom Prompt"],
    help="Auto lets Gemini choose all parameters. Custom Prompt tunes parameters around your specific question.",
)
ai_prompt = ""
if ai_mode == "Custom Prompt":
    ai_prompt = st.sidebar.text_area(
        "Your Instruction / Prompt",
        placeholder="e.g., Focus on 1-week swing trade, conservative RSI setup, and summarize.",
        height=95,
    )
run_ai_btn = st.sidebar.button("Run Gemini 7-Tab Audit", type="primary", use_container_width=True)

# FETCH LIVE DATA & APPLY CALENDAR FILTER
df = fetch_live_ohlcv(ticker, period=period, interval=interval)
if date_mode == "Custom Calendar Range" and start_dt and end_dt and not df.empty:
    df = df.loc[str(start_dt):str(end_dt)]

if df.empty or len(df) < 2:
    st.error(f"Insufficient live data returned for {ticker} ({p_label} / {i_label}). Try a wider date range or larger timeframe.")
    st.stop()

last_close = float(df["close"].iloc[-1])
prev_close = float(df["close"].iloc[-2])
pct_chg = ((last_close - prev_close) / prev_close) * 100

latest_ts = df.index[-1]
if interval in {"1m", "5m", "10m", "30m", "1h"}:
    latest_bar_str = latest_ts.strftime("%d %b %Y, %I:%M %p")
else:
    latest_bar_str = latest_ts.strftime("%d %b %Y")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Stock", ticker)
c2.metric("Last Close (INR)", f"₹{last_close:,.2f}", f"{pct_chg:+.2f}%")
c3.metric("Total Bars", f"{len(df):,}")
c4.metric("Latest Bar", latest_bar_str)

# Clean date tick format depending on intraday vs daily/weekly
is_intraday = interval in {"1m", "5m", "10m", "30m", "1h"}
xaxis_tickfmt = "%d %b %H:%M" if is_intraday else "%d %b %Y"

PLOT_LAYOUT = dict(
    template="plotly_white",
    paper_bgcolor="white",
    plot_bgcolor="white",
    font=dict(color="#0F172A"),
    xaxis=dict(gridcolor="#E2E8F0", linecolor="#CBD5E1", tickformat=xaxis_tickfmt),
    yaxis=dict(gridcolor="#E2E8F0", linecolor="#CBD5E1"),
    xaxis_rangeslider_visible=False,
)

# TABS
tabs = st.tabs([
    "MAs & Signals",
    "Alt Charts",
    "Fibonacci",
    "Volatility Lab",
    "Patterns",
    "K's Collection",
    "Backtest",
])

# TAB 1:Exotic Moving Averages
with tabs[0]:
    col1, col2, col3, col4 = st.columns(4)
    ma_type = col1.selectbox("Moving Average", ["SMA", "EMA", "SMMA", "WMA", "IWMA", "HMA", "KAMA", "ALMA", "LSMA"], index=5)
    ma_win = col2.slider("MA Lookback", 10, 100, 30)
    overlay_grp = col3.selectbox("Signal Overlay Group", ["None", "Rainbow", "BB Technique", "RSI Technique"])

    if overlay_grp == "Rainbow":
        sig_choice = col4.selectbox(
            "Rainbow Indicator",
            ["Red (Extreme E-BB)", "Orange (Extreme RSI-8)", "Yellow (Slope Divergence)",
             "Green (RSI Slope Flip)", "Blue (RSI of Price Slope)", "Indigo (Fibonacci Close)", "Violet (Fibonacci HMA Cross)"],
        )
    elif overlay_grp == "BB Technique":
        sig_choice = col4.selectbox("BB Technique", ["Aggressive", "Conservative", "Trend-Friendly", "RSI Overlay"])
    elif overlay_grp == "RSI Technique":
        sig_choice = col4.selectbox("RSI Technique", ["Aggressive", "Conservative", "V Technique", "DCC (13/34)", "MA Cross"])
    else:
        sig_choice = None

    ma_line = ta.add_moving_average(df, "close", ma_win, ma_type)
    mid, up, low = ta.bollinger_bands(df["close"], 20, 2)

    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=df.index, open=df["open"], high=df["high"], low=df["low"], close=df["close"],
        name=ticker, increasing_line_color="#00897B", decreasing_line_color="#E53935"
    ))
    fig.add_trace(go.Scatter(x=df.index, y=ma_line, name=f"{ma_type} ({ma_win})", line=dict(color="#F57C00", width=2)))
    fig.add_trace(go.Scatter(x=df.index, y=up, name="Upper BB", line=dict(color="rgba(41,98,255,0.45)", dash="dot")))
    fig.add_trace(go.Scatter(x=df.index, y=low, name="Lower BB", line=dict(color="rgba(41,98,255,0.45)", dash="dot")))

    if overlay_grp != "None" and sig_choice:
        if overlay_grp == "Rainbow":
            sig = ta.apply_rainbow_indicator(df, sig_choice)
        elif overlay_grp == "BB Technique":
            sig = ta.bb_signal_technique(df, sig_choice)
        else:
            sig = ta.rsi_signal_technique(df, sig_choice)

        buys, sells = sig[sig["buy"] == 1], sig[sig["sell"] == 1]
        fig.add_trace(go.Scatter(x=buys.index, y=buys["low"] * 0.99, mode="markers", name="Buy Signal",
                                 marker=dict(symbol="triangle-up", size=11, color="#00A152")))
        fig.add_trace(go.Scatter(x=sells.index, y=sells["high"] * 1.01, mode="markers", name="Sell Signal",
                                 marker=dict(symbol="triangle-down", size=11, color="#D32F2F")))

    fig.update_layout(height=550, title=f"{stock_label} — {ma_type} ({ma_win}) & Bollinger Bands", **PLOT_LAYOUT)
    st.plotly_chart(fig, use_container_width=True, theme=None)

# TAB 2: Alternative Charting Systems
with tabs[1]:
    chart_choice = st.radio("Chart Type", ["Heikin-Ashi", "K's Candlesticks (EMA OHLC)", "CARSI (Candlestick RSI)"], horizontal=True)
    if chart_choice == "Heikin-Ashi":
        cdf = ta.heikin_ashi(df)
    elif chart_choice == "K's Candlesticks (EMA OHLC)":
        cdf = ta.k_candlesticks(df, 5)
    else:
        cdf = ta.carsi(df, 14)

    fig_alt = go.Figure(go.Candlestick(
        x=cdf.index, open=cdf["open"], high=cdf["high"], low=cdf["low"], close=cdf["close"],
        name=chart_choice, increasing_line_color="#00897B", decreasing_line_color="#E53935"
    ))
    fig_alt.update_layout(height=520, title=f"{ticker} — {chart_choice}", **PLOT_LAYOUT)
    st.plotly_chart(fig_alt, use_container_width=True, theme=None)

# TAB 3: Fibonacci Suite
with tabs[2]:
    f_col1, f_col2 = st.columns(2)
    sw_win = f_col1.slider("Swing Detection Window", 10, 50, 20)
    fib_ratio = f_col2.selectbox("Fibonacci Ratio", [0.236, 0.382, 0.500, 0.618, 0.786], index=3)
    fdf = ta.fib_levels(df, sw_win, fib_ratio)

    fig_fib = go.Figure()
    fig_fib.add_trace(go.Candlestick(
        x=fdf.index, open=fdf["open"], high=fdf["high"], low=fdf["low"], close=fdf["close"],
        name=ticker, increasing_line_color="#00897B", decreasing_line_color="#E53935"
    ))
    fig_fib.add_trace(go.Scatter(x=fdf.index, y=fdf["swing_high"], mode="markers", name="Swing High", marker=dict(color="#D32F2F", size=7)))
    fig_fib.add_trace(go.Scatter(x=fdf.index, y=fdf["swing_low"], mode="markers", name="Swing Low", marker=dict(color="#00A152", size=7)))
    fig_fib.add_trace(go.Scatter(x=fdf.index, y=fdf["fib_support"], mode="markers", name=f"Fib Support ({fib_ratio})", marker=dict(color="#0288D1", symbol="line-ew", size=14)))
    fig_fib.add_trace(go.Scatter(x=fdf.index, y=fdf["fib_resistance"], mode="markers", name=f"Fib Resistance ({fib_ratio})", marker=dict(color="#8E24AA", symbol="line-ew", size=14)))
    fig_fib.update_layout(height=520, title=f"{ticker} — Real-Time Swing & {fib_ratio*100:.1f}% Fibonacci Levels", **PLOT_LAYOUT)
    st.plotly_chart(fig_fib, use_container_width=True, theme=None)

# TAB 4: Volatility Lab + India VIX RSI
with tabs[3]:
    v_win = st.slider("Volatility Lookback", 10, 50, 20)
    vdf = ta.volatility_lab(df, v_win)
    fig_v = make_subplots(rows=2, cols=1, shared_xaxes=True, subplot_titles=("ATR & EWSD", "Spike-Weighted Volatility (SWV)"))
    fig_v.add_trace(go.Scatter(x=vdf.index, y=vdf["atr"], name="ATR", line=dict(color="#F57C00")), row=1, col=1)
    fig_v.add_trace(go.Scatter(x=vdf.index, y=vdf["ewsd"], name="EWSD", line=dict(color="#0288D1")), row=1, col=1)
    fig_v.add_trace(go.Scatter(x=vdf.index, y=vdf["swv"], name="SWV", line=dict(color="#8E24AA")), row=2, col=1)
    fig_v.update_layout(height=560, title=f"{ticker} — Advanced Volatility Lab", **PLOT_LAYOUT)
    st.plotly_chart(fig_v, use_container_width=True, theme=None)

    with st.expander("India VIX RSI (Live Fear Gauge)"):
        vix_df = ta.fetch_india_vix_rsi(period="1y", rsi_window=5)
        if not vix_df.empty:
            fig_vix = go.Figure(go.Scatter(x=vix_df.index, y=vix_df["vix_rsi"], name="India VIX RSI(5)", line=dict(color="#D32F2F")))
            fig_vix.update_layout(height=280, title="India VIX — RSI(5)", **PLOT_LAYOUT)
            st.plotly_chart(fig_vix, use_container_width=True, theme=None)
        else:
            st.info("India VIX data temporarily unavailable.")

# TAB 5: Pattern Recognition
with tabs[4]:
    pat = st.selectbox("Select Pattern", [
        "Doji", "R Pattern", "Bottle", "Double Trouble", "Extreme Euphoria",
        "CARSI Hidden Shovel", "CARSI Absolute U-Turn",
        "ABCD Harmonic", "Gartley Harmonic", "Crab Harmonic", "FEIW Harmonic",
        "TD Setup", "TD Setup Perfected", "Fibonacci Timing",
        "Double Top / Bottom", "Head & Shoulders", "Gap Pattern (Mean Reversion)",
    ])
    pdf = ta.detect_pattern(df, pat)
    buys, sells = pdf[pdf["buy"] == 1], pdf[pdf["sell"] == 1]

    fig_p = go.Figure()
    fig_p.add_trace(go.Candlestick(
        x=pdf.index, open=pdf["open"], high=pdf["high"], low=pdf["low"], close=pdf["close"],
        name=ticker, increasing_line_color="#00897B", decreasing_line_color="#E53935"
    ))
    fig_p.add_trace(go.Scatter(x=buys.index, y=buys["low"] * 0.99, mode="markers", name="Bullish Pattern",
                               marker=dict(symbol="triangle-up", size=12, color="#00A152")))
    fig_p.add_trace(go.Scatter(x=sells.index, y=sells["high"] * 1.01, mode="markers", name="Bearish Pattern",
                               marker=dict(symbol="triangle-down", size=12, color="#D32F2F")))
    fig_p.update_layout(height=520, title=f"{ticker} — {pat} ({len(buys)} Buy / {len(sells)} Sell)", **PLOT_LAYOUT)
    st.plotly_chart(fig_p, use_container_width=True, theme=None)

# TAB 6: K's Collection
with tabs[5]:
    k_choice = st.selectbox(
        "Select Indicator",
        ["MACD", "K's ATR-Adjusted RSI", "K's RSI²", "K's MARSI", "K's Fibonacci MA (FMA)", "K's Reversal I", "K's Reversal II"],
    )
    if k_choice == "MACD":
        ml, ms, mh = ta.macd(df["close"])
        fig_k = go.Figure()
        fig_k.add_trace(go.Bar(x=df.index, y=mh, name="Histogram", marker_color="#94A3B8"))
        fig_k.add_trace(go.Scatter(x=df.index, y=ml, name="MACD", line=dict(color="#0288D1")))
        fig_k.add_trace(go.Scatter(x=df.index, y=ms, name="Signal", line=dict(color="#F57C00")))
    elif k_choice == "K's ATR-Adjusted RSI":
        ar = ta.atr_adjusted_rsi(df)
        fig_k = go.Figure(go.Scatter(x=df.index, y=ar, name="ATR-Adjusted RSI", line=dict(color="#00A152")))
    elif k_choice == "K's RSI²":
        r1, r2 = ta.rsi_square(df)
        fig_k = go.Figure()
        fig_k.add_trace(go.Scatter(x=df.index, y=r1, name="RSI(14)", line=dict(color="#0288D1")))
        fig_k.add_trace(go.Scatter(x=df.index, y=r2, name="RSI²(5)", line=dict(color="#F57C00", dash="dash")))
    elif k_choice == "K's MARSI":
        m = ta.marsi(df)
        fig_k = go.Figure(go.Scatter(x=df.index, y=m, name="MARSI", line=dict(color="#8E24AA")))
    elif k_choice == "K's Fibonacci MA (FMA)":
        fh, fl = ta.fibonacci_ma(df)
        fig_k = go.Figure()
        fig_k.add_trace(go.Candlestick(
            x=df.index, open=df["open"], high=df["high"], low=df["low"], close=df["close"],
            name=ticker, increasing_line_color="#00897B", decreasing_line_color="#E53935"
        ))
        fig_k.add_trace(go.Scatter(x=df.index, y=fh, name="FMA High", line=dict(color="#F57C00")))
        fig_k.add_trace(go.Scatter(x=df.index, y=fl, name="FMA Low", line=dict(color="#0288D1")))
    else:
        kdf = ta.k_reversal_1(df) if k_choice == "K's Reversal I" else ta.k_reversal_2(df)
        buys, sells = kdf[kdf["buy"] == 1], kdf[kdf["sell"] == 1]
        fig_k = go.Figure()
        fig_k.add_trace(go.Candlestick(
            x=kdf.index, open=kdf["open"], high=kdf["high"], low=kdf["low"], close=kdf["close"],
            name=ticker, increasing_line_color="#00897B", decreasing_line_color="#E53935"
        ))
        fig_k.add_trace(go.Scatter(x=buys.index, y=buys["low"] * 0.99, mode="markers", name="Buy", marker=dict(symbol="triangle-up", size=11, color="#00A152")))
        fig_k.add_trace(go.Scatter(x=sells.index, y=sells["high"] * 1.01, mode="markers", name="Sell", marker=dict(symbol="triangle-down", size=11, color="#D32F2F")))

    fig_k.update_layout(height=500, title=f"{ticker} — {k_choice}", **PLOT_LAYOUT)
    st.plotly_chart(fig_k, use_container_width=True, theme=None)

# TAB 7: Performance Evaluation
with tabs[6]:
    bt_col1, bt_col2 = st.columns(2)
    bt_sig_name = bt_col1.selectbox(
        "Strategy to Backtest",
        ["Red (Extreme E-BB)", "Orange (Extreme RSI-8)", "Yellow (Slope Divergence)",
         "Green (RSI Slope Flip)", "Blue (RSI of Price Slope)", "Indigo (Fibonacci Close)", "Violet (Fibonacci HMA Cross)"],
    )
    hold_days = bt_col2.slider("Holding Period (Bars)", 1, 20, 5)
    sig_df = ta.apply_rainbow_indicator(df, bt_sig_name)
    metrics = ta.backtest_metrics(sig_df, holding_days=hold_days, cost_pct=0.001)
    st.subheader(f"Backtest Results — {bt_sig_name} (0.1% round-trip cost buffer)")
    st.json(metrics)

# GEMINI AUTONOMOUS
st.markdown("---")
st.subheader("Gemini AI Analyst Report")

res_key = f"gemini_res_{ticker}"
chat_key = f"gemini_chat_{ticker}"

if run_ai_btn:
    from gemini_analyst import run_gemini_full_analyst

    chart_slots = st.container()
    with st.status(f"Running Gemini Analyst ({ai_mode}) for {ticker}...", expanded=True) as status:
        def show_step(msg: str):
            status.write(msg)

        def show_chart(label: str, img):
            with chart_slots:
                st.image(img, caption=label, use_container_width=True)

        res = run_gemini_full_analyst(
            ticker,
            default_period=period,
            default_interval=interval,
            mode=ai_mode,
            user_prompt=ai_prompt,
            temperature=0.0,
            on_status=show_step,
            on_chart=show_chart,
        )
        status.update(label="Gemini 7-Tab Analysis Complete!", state="complete", expanded=False)

    st.session_state[res_key] = res
    st.session_state[chat_key] = []

if res_key in st.session_state:
    res = st.session_state[res_key]

    # Direct PDF Download
    st.download_button(
        label="Download Structured Report (.pdf)",
        data=res["pdf_bytes"],
        file_name=f"{ticker}_gemini_report.pdf",
        mime="application/pdf",
        type="primary",
        use_container_width=True,
    )

    with st.expander("View Gemini's Chosen Hyperparameters & Backtest Snapshot"):
        st.json({"mode": res["mode"], "config": res["config"], "backtest": res["backtest"]})

    with st.expander("View Inspected Zoomed Charts (All 7 Tabs)", expanded=False):
        for label, img in res["images"]:
            st.image(img, caption=label, use_container_width=True)

    st.markdown(res["report"])

    # Follow-up Chat
    st.markdown("---")
    st.markdown("### Ask Follow-up Questions on This Report")
    for role, msg in st.session_state[chat_key]:
        with st.chat_message(role):
            st.markdown(msg)

    followup = st.chat_input(f"Ask anything about {ticker}'s levels, stop-loss, or scenarios...")
    if followup:
        st.session_state[chat_key].append(("user", followup))
        with st.chat_message("user"):
            st.markdown(followup)

        from gemini_analyst import ask_gemini_followup
        ans = ask_gemini_followup(
            ticker=ticker,
            digest=res["digest"],
            previous_report=res["report"],
            followup_question=followup,
        )
        st.session_state[chat_key].append(("assistant", ans))
        with st.chat_message("assistant"):
            st.markdown(ans)
else:
    st.info("Select **Auto (Gemini Decides)** or **Custom Prompt** in the sidebar, then click **Run Gemini 7-Tab Audit**.")
