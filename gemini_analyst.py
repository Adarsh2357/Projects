import io
import json
import os
from datetime import datetime
from typing import Callable, Optional
from dotenv import load_dotenv
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from PIL import Image
from google import genai
from google.genai import types
from data_loader import fetch_live_ohlcv
import ta_engine as ta
from fpdf import FPDF
load_dotenv()
GEMINI_API_KEY=os.getenv("GEMINI_API_KEY")

#OPTIONS IN THE DASHBOARD
PERIODS = ["1d", "5d", "1mo", "6mo", "1y", "2y", "5y"]
INTERVALS = ["1m", "5m", "10m", "30m", "1h", "1d", "1wk"]

MA_TYPES = ["SMA", "EMA", "SMMA", "WMA", "IWMA", "HMA", "KAMA", "ALMA", "LSMA"]
RAINBOW_OPTIONS = [
    "Red (Extreme E-BB)",
    "Orange (Extreme RSI-8)",
    "Yellow (Slope Divergence)",
    "Green (RSI Slope Flip)",
    "Blue (RSI of Price Slope)",
    "Indigo (Fibonacci Close)",
    "Violet (Fibonacci HMA Cross)",
]
BB_OPTIONS = ["Aggressive", "Conservative", "Trend-Friendly", "RSI Overlay"]
RSI_OPTIONS = ["Aggressive", "Conservative", "V Technique", "DCC (13/34)", "MA Cross"]

ALT_CHARTS = ["Heikin-Ashi", "K's Candlesticks (EMA OHLC)", "CARSI (Candlestick RSI)"]
FIB_RATIOS = [0.236, 0.382, 0.500, 0.618, 0.786]

PATTERNS = [
    "Doji", "R Pattern", "Bottle", "Double Trouble", "Extreme Euphoria",
    "CARSI Hidden Shovel", "CARSI Absolute U-Turn",
    "ABCD Harmonic", "Gartley Harmonic", "Crab Harmonic", "FEIW Harmonic",
    "TD Setup", "TD Setup Perfected", "Fibonacci Timing",
    "Double Top / Bottom", "Head & Shoulders", "Gap Pattern (Mean Reversion)",
]

K_INDICATORS = [
    "MACD",
    "K's ATR-Adjusted RSI",
    "K's RSI²",
    "K's MARSI",
    "K's Fibonacci MA (FMA)",
    "K's Reversal I",
    "K's Reversal II",
]

WHITE_LAYOUT = dict(
    template="plotly_white",
    paper_bgcolor="white",
    plot_bgcolor="white",
    font=dict(color="#0F172A"),
    xaxis=dict(gridcolor="#E2E8F0", linecolor="#CBD5E1"),
    yaxis=dict(gridcolor="#E2E8F0", linecolor="#CBD5E1"),
    xaxis_rangeslider_visible=False,
)


def _get_api_key(api_key: Optional[str] = None) -> str:
    key = (
        api_key
        or (GEMINI_API_KEY if GEMINI_API_KEY and "tumhari_api_key" not in GEMINI_API_KEY else None)
        or os.environ.get("GEMINI_API_KEY")
    )
    if not key:
        raise ValueError("Gemini API key missing! Paste your key in GEMINI_API_KEY inside gemini_analyst.py.")
    return key


def _fig_to_pil(fig: go.Figure, width: int = 1100, height: int = 520) -> Image.Image:
    png_bytes = fig.to_image(format="png", width=width, height=height, scale=1.5)
    return Image.open(io.BytesIO(png_bytes))


def _slice(df, zoom_bars: int):
    return df.iloc[-zoom_bars:] if len(df) > zoom_bars else df


def _candlestick(df, name: str):
    return go.Candlestick(
        x=df.index, open=df["open"], high=df["high"], low=df["low"], close=df["close"],
        name=name, increasing_line_color="#00897B", decreasing_line_color="#E53935",
    )


def _extract_json(text: str) -> dict:
    cleaned = text.strip()
    if "```json" in cleaned:
        cleaned = cleaned.split("```json", 1)[1].split("```", 1)[0]
    elif "```" in cleaned:
        cleaned = cleaned.split("```", 1)[1].split("```", 1)[0]
    return json.loads(cleaned.strip())


def _pre_sweep(df) -> dict:
    """Runs fast numerical scans across strategies & patterns so Gemini chooses with real data."""
    rainbow_bt = {
        name: ta.backtest_metrics(ta.apply_rainbow_indicator(df, name), holding_days=5, cost_pct=0.001)
        for name in RAINBOW_OPTIONS
    }
    bb_counts = {
        opt: {"buy": int((s := ta.bb_signal_technique(df, opt))["buy"].sum()), "sell": int(s["sell"].sum())}
        for opt in BB_OPTIONS
    }
    rsi_counts = {
        opt: {"buy": int((s := ta.rsi_signal_technique(df, opt))["buy"].sum()), "sell": int(s["sell"].sum())}
        for opt in RSI_OPTIONS
    }
    pattern_counts = {}
    for p in PATTERNS:
        ps = ta.detect_pattern(df, p)
        b, s_ = int(ps["buy"].sum()), int(ps["sell"].sum())
        if b + s_ > 0:
            pattern_counts[p] = {"buy": b, "sell": s_}

    return {
        "last_close": round(float(df["close"].iloc[-1]), 2),
        "bars": len(df),
        "pct_change_30_bars": round(float((df["close"].iloc[-1] / df["close"].iloc[-min(30, len(df))] - 1) * 100), 2),
        "vol_20_pct": round(float(df["close"].pct_change().rolling(20).std(ddof=0).iloc[-1] * 100), 2),
        "rainbow_5bar_backtests": rainbow_bt,
        "bb_signal_counts": bb_counts,
        "rsi_signal_counts": rsi_counts,
        "active_patterns": pattern_counts,
    }


def _safe_latin(text: str) -> str:
    #Replaces Unicode symbols unsupported by standard PDF fonts.
    replacements = {
        "₹": "INR ",
        "—": "-",
        "–": "-",
        "→": "->",
        "’": "'",
        "‘": "'",
        "“": '"',
        "”": '"',
        "•": "-",
        "²": "^2",
        "…": "...",
    }
    for k, v in replacements.items():
        text = text.replace(k, v)
    return text.encode("latin-1", "replace").decode("latin-1")


def build_pdf_report(ticker: str, mode: str, cfg: dict, report_md: str) -> bytes:
    #Generates a clean, structured PDF report as bytes for direct Streamlit download
    timestamp = datetime.now().strftime("%d %b %Y, %I:%M %p IST")
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.set_left_margin(12)
    pdf.set_right_margin(12)
    pdf.add_page()

    usable_w = pdf.w - pdf.l_margin - pdf.r_margin

    # Header Banner
    pdf.set_fill_color(41, 98, 255)
    pdf.rect(0, 0, pdf.w, 26, "F")
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_xy(pdf.l_margin, 6)
    pdf.cell(usable_w, 8, _safe_latin(f"{ticker} - Technical Analysis & Quant Report"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_x(pdf.l_margin)
    pdf.cell(usable_w, 6, _safe_latin(f"Mode: {mode}   |   Generated: {timestamp}"), new_x="LMARGIN", new_y="NEXT")

    pdf.ln(10)
    pdf.set_x(pdf.l_margin)
    pdf.set_text_color(15, 23, 42)

    # Selected Hyperparameters Box (2-column grid)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(usable_w, 7, "Selected Hyperparameters", new_x="LMARGIN", new_y="NEXT")
    pdf.set_fill_color(248, 250, 252)
    pdf.set_draw_color(203, 213, 225)
    pdf.set_font("Helvetica", "", 9)

    col_w = usable_w / 2
    items = list(cfg.items())
    for i in range(0, len(items), 2):
        pdf.set_x(pdf.l_margin)
        k1, v1 = items[i]
        pdf.cell(col_w, 6.5, _safe_latin(f"  {k1}: {v1}"), border=1, fill=True)
        if i + 1 < len(items):
            k2, v2 = items[i + 1]
            pdf.cell(col_w, 6.5, _safe_latin(f"  {k2}: {v2}"), border=1, fill=True, new_x="LMARGIN", new_y="NEXT")
        else:
            pdf.cell(col_w, 6.5, "", border=1, fill=True, new_x="LMARGIN", new_y="NEXT")

    pdf.ln(6)

    # Structured Report Body
    for raw_line in report_md.splitlines():
        line = _safe_latin(raw_line.strip())
        if not line:
            pdf.ln(2.5)
            continue

        # Always reset cursor to left margin before multi_cell
        pdf.set_x(pdf.l_margin)

        if line.startswith("### "):
            pdf.ln(2)
            pdf.set_x(pdf.l_margin)
            pdf.set_font("Helvetica", "B", 10.5)
            pdf.set_text_color(30, 41, 59)
            pdf.multi_cell(usable_w, 6, line[4:].replace("**", ""), new_x="LMARGIN", new_y="NEXT")
        elif line.startswith("## ") or line.startswith("# "):
            pdf.ln(3)
            pdf.set_x(pdf.l_margin)
            pdf.set_font("Helvetica", "B", 12.5)
            pdf.set_text_color(41, 98, 255)
            title_txt = line.lstrip("#").strip().replace("**", "")
            pdf.multi_cell(usable_w, 7, title_txt, new_x="LMARGIN", new_y="NEXT")
            pdf.set_draw_color(226, 232, 240)
            pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
            pdf.ln(2)
        elif line.startswith(("* ", "- ")):
            pdf.set_font("Helvetica", "", 9.5)
            pdf.set_text_color(15, 23, 42)
            pdf.multi_cell(usable_w, 5.5, f"  - {line[2:].replace('**', '')}", new_x="LMARGIN", new_y="NEXT")
        else:
            pdf.set_font("Helvetica", "", 9.5)
            pdf.set_text_color(15, 23, 42)
            pdf.multi_cell(usable_w, 5.5, line.replace("**", ""), new_x="LMARGIN", new_y="NEXT")

    return bytes(pdf.output())


def run_gemini_full_analyst(
    ticker: str,
    default_period: str = "1y",
    default_interval: str = "1d",
    mode: str = "Auto (Gemini Decides)",
    user_prompt: str = "",
    api_key: Optional[str] = None,
    model: str = "gemini-3.5-flash-lite",
    temperature: float = 0.0,
    on_status: Optional[Callable[[str], None]] = None,
    on_chart: Optional[Callable[[str, Image.Image], None]] = None,
) -> dict:
    #SCANNING PROCESS
    def log(msg: str):
        if on_status:
            on_status(msg)

    key = _get_api_key(api_key)
    client = genai.Client(api_key=key)
    gen_cfg = types.GenerateContentConfig(temperature=temperature)

    log(f"Step 1/5: Fetching baseline data for {ticker} ({default_period} / {default_interval})...")
    base_df = fetch_live_ohlcv(ticker, period=default_period, interval=default_interval)
    if base_df.empty or len(base_df) < 30:
        raise ValueError(f"Insufficient data for {ticker} ({default_period}/{default_interval}).")

    log("Step 2/5: Pre-sweeping 7 Rainbow strategies, BB/RSI techniques, and 17 patterns...")
    sweep = _pre_sweep(base_df)

    # STEP 3: Gemini tunes EVERY option across Sidebar + Tabs 1–7
    log(f"Step 3/5: Gemini ({mode}) selecting optimal hyperparameters across all 7 tabs...")
    plan_prompt = f"""
You are an expert Quantitative Technical Analyst configuring a 7-tab Indian Market Terminal for {ticker}.
Current baseline ({default_period} / {default_interval}) scan:
{json.dumps(sweep)}

Choose the BEST configuration across ALL controls and return ONLY valid JSON with these exact keys:
- "period": one of {PERIODS}
- "interval": one of {INTERVALS}
- "ma_type": one of {MA_TYPES}
- "ma_window": integer 10..100
- "overlay_group": one of ["None", "Rainbow", "BB Technique", "RSI Technique"]
- "overlay_option": string matching the chosen overlay_group:
    - Rainbow: {RAINBOW_OPTIONS}
    - BB Technique: {BB_OPTIONS}
    - RSI Technique: {RSI_OPTIONS}
    - None: "None"
- "alt_chart": one of {ALT_CHARTS}
- "fib_window": integer 10..50
- "fib_ratio": one of {FIB_RATIOS}
- "vol_window": integer 10..50
- "include_india_vix": boolean
- "pattern": one of {PATTERNS} (prefer one that has active signals)
- "k_indicator": one of {K_INDICATORS}
- "backtest_strategy": one of {RAINBOW_OPTIONS}
- "holding_days": integer 1..20
- "zoom_bars": integer 40..120 (how many recent bars to zoom in on)
"""
    if mode == "Custom Prompt" and user_prompt.strip():
        plan_prompt += f"\nUSER'S SPECIFIC FOCUS / INSTRUCTION:\n{user_prompt.strip()}\n"

    plan_resp = client.models.generate_content(model=model, contents=plan_prompt, config=gen_cfg)
    cfg = _extract_json(plan_resp.text)
    log(
        f"Selected: {cfg['period']}/{cfg['interval']} | "
        f"{cfg['ma_type']}({cfg['ma_window']}) | {cfg['overlay_group']}: {cfg['overlay_option']} | "
        f"Pattern: {cfg['pattern']} | Zoom: last {cfg.get('zoom_bars', 80)} bars"
    )

    df = fetch_live_ohlcv(ticker, period=cfg["period"], interval=cfg["interval"])
    if df.empty or len(df) < 40:
        df = base_df
        cfg["period"], cfg["interval"] = default_period, default_interval

    zoom = max(30, min(int(cfg.get("zoom_bars", 80)), len(df)))
    images = []
    image_labels = []

    def add_chart(label: str, fig: go.Figure):
        img = _fig_to_pil(fig)
        images.append(img)
        image_labels.append(label)
        if on_chart:
            on_chart(label, img)

    # STEP 4: Render ALL 7 Tabs
    log("Step 4/5: Rendering Full & Zoomed charts for Tabs 1–6...")

    # TAB 1: MAs & Signals
    ma_line = ta.add_moving_average(df, "close", int(cfg["ma_window"]), cfg["ma_type"])
    _, up, low = ta.bollinger_bands(df["close"], 20, 2)
    grp, opt = cfg["overlay_group"], cfg["overlay_option"]
    if grp == "Rainbow":
        sig1 = ta.apply_rainbow_indicator(df, opt)
    elif grp == "BB Technique":
        sig1 = ta.bb_signal_technique(df, opt)
    elif grp == "RSI Technique":
        sig1 = ta.rsi_signal_technique(df, opt)
    else:
        sig1 = df.assign(buy=0, sell=0)

    for is_zoom in (False, True):
        sub = _slice(df, zoom) if is_zoom else df
        s_ma = _slice(ma_line, zoom) if is_zoom else ma_line
        s_up = _slice(up, zoom) if is_zoom else up
        s_low = _slice(low, zoom) if is_zoom else low
        s_sig = _slice(sig1, zoom) if is_zoom else sig1
        buys, sells = s_sig[s_sig["buy"] == 1], s_sig[s_sig["sell"] == 1]

        fig1 = go.Figure()
        fig1.add_trace(_candlestick(sub, ticker))
        fig1.add_trace(go.Scatter(x=sub.index, y=s_ma, name=f"{cfg['ma_type']}({cfg['ma_window']})", line=dict(color="#F57C00", width=2)))
        fig1.add_trace(go.Scatter(x=sub.index, y=s_up, name="Upper BB", line=dict(color="rgba(41,98,255,0.45)", dash="dot")))
        fig1.add_trace(go.Scatter(x=sub.index, y=s_low, name="Lower BB", line=dict(color="rgba(41,98,255,0.45)", dash="dot")))
        fig1.add_trace(go.Scatter(x=buys.index, y=buys["low"] * 0.99, mode="markers", name="Buy", marker=dict(symbol="triangle-up", size=11, color="#00A152")))
        fig1.add_trace(go.Scatter(x=sells.index, y=sells["high"] * 1.01, mode="markers", name="Sell", marker=dict(symbol="triangle-down", size=11, color="#D32F2F")))
        tag = f"Zoomed {zoom} bars" if is_zoom else "Full View"
        fig1.update_layout(title=f"Tab 1: {ticker} {cfg['ma_type']}({cfg['ma_window']}) + {grp}: {opt} [{tag}]", **WHITE_LAYOUT)
        add_chart(f"Tab 1 ({tag})", fig1)

    # TAB 2: Alt Charts
    if cfg["alt_chart"] == "Heikin-Ashi":
        cdf = ta.heikin_ashi(df)
    elif cfg["alt_chart"] == "K's Candlesticks (EMA OHLC)":
        cdf = ta.k_candlesticks(df, 5)
    else:
        cdf = ta.carsi(df, 14)

    fig2 = go.Figure(_candlestick(_slice(cdf, zoom), cfg["alt_chart"]))
    fig2.update_layout(title=f"Tab 2: {ticker} — {cfg['alt_chart']} [Zoomed {zoom} bars]", **WHITE_LAYOUT)
    add_chart(f"Tab 2: {cfg['alt_chart']}", fig2)

    # TAB 3: Fibonacci
    fdf = ta.fib_levels(df, int(cfg["fib_window"]), float(cfg["fib_ratio"]))
    sfdf = _slice(fdf, zoom)
    fig3 = go.Figure()
    fig3.add_trace(_candlestick(sfdf, ticker))
    fig3.add_trace(go.Scatter(x=sfdf.index, y=sfdf["swing_high"], mode="markers", name="Swing High", marker=dict(color="#D32F2F", size=7)))
    fig3.add_trace(go.Scatter(x=sfdf.index, y=sfdf["swing_low"], mode="markers", name="Swing Low", marker=dict(color="#00A152", size=7)))
    fig3.add_trace(go.Scatter(x=sfdf.index, y=sfdf["fib_support"], mode="markers", name="Fib Support", marker=dict(color="#0288D1", symbol="line-ew", size=14)))
    fig3.add_trace(go.Scatter(x=sfdf.index, y=sfdf["fib_resistance"], mode="markers", name="Fib Resistance", marker=dict(color="#8E24AA", symbol="line-ew", size=14)))
    fig3.update_layout(title=f"Tab 3: {ticker} — Fib {cfg['fib_ratio']} (win={cfg['fib_window']}) [Zoomed]", **WHITE_LAYOUT)
    add_chart(f"Tab 3: Fibonacci {cfg['fib_ratio']}", fig3)

    # TAB 4: Volatility Lab (+ Optional India VIX)
    vdf = ta.volatility_lab(df, int(cfg["vol_window"]))
    svdf = _slice(vdf, zoom)
    fig4 = make_subplots(rows=2, cols=1, shared_xaxes=True, subplot_titles=("ATR & EWSD", "Spike-Weighted Volatility (SWV)"))
    fig4.add_trace(go.Scatter(x=svdf.index, y=svdf["atr"], name="ATR", line=dict(color="#F57C00")), row=1, col=1)
    fig4.add_trace(go.Scatter(x=svdf.index, y=svdf["ewsd"], name="EWSD", line=dict(color="#0288D1")), row=1, col=1)
    fig4.add_trace(go.Scatter(x=svdf.index, y=svdf["swv"], name="SWV", line=dict(color="#8E24AA")), row=2, col=1)
    fig4.update_layout(title=f"Tab 4: {ticker} — Volatility Lab (win={cfg['vol_window']})", **WHITE_LAYOUT)
    add_chart("Tab 4: Volatility Lab", fig4)

    vix_latest = None
    if cfg.get("include_india_vix", True):
        vix_df = ta.fetch_india_vix_rsi(period="1y", rsi_window=5)
        if not vix_df.empty:
            vix_latest = {"close": round(float(vix_df["close"].iloc[-1]), 2), "rsi5": round(float(vix_df["vix_rsi"].iloc[-1]), 2)}

    # TAB 5: Patterns
    pdf = ta.detect_pattern(df, cfg["pattern"])
    spdf = _slice(pdf, zoom)
    p_buys, p_sells = spdf[spdf["buy"] == 1], spdf[spdf["sell"] == 1]
    fig5 = go.Figure()
    fig5.add_trace(_candlestick(spdf, ticker))
    fig5.add_trace(go.Scatter(x=p_buys.index, y=p_buys["low"] * 0.99, mode="markers", name="Bullish", marker=dict(symbol="triangle-up", size=12, color="#00A152")))
    fig5.add_trace(go.Scatter(x=p_sells.index, y=p_sells["high"] * 1.01, mode="markers", name="Bearish", marker=dict(symbol="triangle-down", size=12, color="#D32F2F")))
    fig5.update_layout(title=f"Tab 5: {ticker} — {cfg['pattern']} [Zoomed]", **WHITE_LAYOUT)
    add_chart(f"Tab 5: {cfg['pattern']}", fig5)

    # TAB 6: K's Collection
    kc = cfg["k_indicator"]
    sdf = _slice(df, zoom)
    fig6 = go.Figure()
    k_summary = {"indicator": kc}
    if kc == "MACD":
        ml, ms, mh = ta.macd(df["close"])
        fig6.add_trace(go.Bar(x=sdf.index, y=_slice(mh, zoom), name="Histogram", marker_color="#94A3B8"))
        fig6.add_trace(go.Scatter(x=sdf.index, y=_slice(ml, zoom), name="MACD", line=dict(color="#0288D1")))
        fig6.add_trace(go.Scatter(x=sdf.index, y=_slice(ms, zoom), name="Signal", line=dict(color="#F57C00")))
        k_summary.update({"macd": round(float(ml.iloc[-1]), 3), "signal": round(float(ms.iloc[-1]), 3), "hist": round(float(mh.iloc[-1]), 3)})
    elif kc == "K's ATR-Adjusted RSI":
        ar = ta.atr_adjusted_rsi(df)
        fig6.add_trace(go.Scatter(x=_slice(ar, zoom).index, y=_slice(ar, zoom), name="ATR-Adj RSI", line=dict(color="#00A152")))
        k_summary["latest"] = round(float(ar.iloc[-1]), 2)
    elif kc == "K's RSI²":
        r1, r2 = ta.rsi_square(df)
        fig6.add_trace(go.Scatter(x=sdf.index, y=_slice(r1, zoom), name="RSI(14)", line=dict(color="#0288D1")))
        fig6.add_trace(go.Scatter(x=sdf.index, y=_slice(r2, zoom), name="RSI²(5)", line=dict(color="#F57C00", dash="dash")))
        k_summary.update({"rsi14": round(float(r1.iloc[-1]), 2), "rsi_sq5": round(float(r2.iloc[-1]), 2)})
    elif kc == "K's MARSI":
        m = ta.marsi(df)
        fig6.add_trace(go.Scatter(x=_slice(m, zoom).index, y=_slice(m, zoom), name="MARSI", line=dict(color="#8E24AA")))
        k_summary["latest"] = round(float(m.iloc[-1]), 2)
    elif kc == "K's Fibonacci MA (FMA)":
        fh, fl = ta.fibonacci_ma(df)
        fig6.add_trace(_candlestick(sdf, ticker))
        fig6.add_trace(go.Scatter(x=sdf.index, y=_slice(fh, zoom), name="FMA High", line=dict(color="#F57C00")))
        fig6.add_trace(go.Scatter(x=sdf.index, y=_slice(fl, zoom), name="FMA Low", line=dict(color="#0288D1")))
        k_summary.update({"fma_high": round(float(fh.iloc[-1]), 2), "fma_low": round(float(fl.iloc[-1]), 2)})
    else:
        kdf = ta.k_reversal_1(df) if kc == "K's Reversal I" else ta.k_reversal_2(df)
        skdf = _slice(kdf, zoom)
        kb, ks = skdf[skdf["buy"] == 1], skdf[skdf["sell"] == 1]
        fig6.add_trace(_candlestick(skdf, ticker))
        fig6.add_trace(go.Scatter(x=kb.index, y=kb["low"] * 0.99, mode="markers", name="Buy", marker=dict(symbol="triangle-up", size=11, color="#00A152")))
        fig6.add_trace(go.Scatter(x=ks.index, y=ks["high"] * 1.01, mode="markers", name="Sell", marker=dict(symbol="triangle-down", size=11, color="#D32F2F")))
        k_summary.update({"buy_count": int(kdf["buy"].sum()), "sell_count": int(kdf["sell"].sum())})
    fig6.update_layout(title=f"Tab 6: {ticker} — {kc} [Zoomed]", **WHITE_LAYOUT)
    add_chart(f"Tab 6: {kc}", fig6)

    # TAB 7: Backtest
    bt_sig_df = ta.apply_rainbow_indicator(df, cfg["backtest_strategy"])
    bt_metrics = ta.backtest_metrics(bt_sig_df, holding_days=int(cfg["holding_days"]), cost_pct=0.001)

    # STEP 5: Gemini Multimodal Audit & Prediction Report
    log("Step 5/5: Gemini is visually inspecting all zoomed charts and writing the final report...")
    digest = {
        "ticker": ticker,
        "mode": mode,
        "selected_config": cfg,
        "image_order": image_labels,
        "tab1_signal_counts": {"buy": int(sig1["buy"].sum()), "sell": int(sig1["sell"].sum())},
        "tab2_alt_chart": cfg["alt_chart"],
        "tab3_fib_latest": {
            "support": None if fdf["fib_support"].dropna().empty else round(float(fdf["fib_support"].dropna().iloc[-1]), 2),
            "resistance": None if fdf["fib_resistance"].dropna().empty else round(float(fdf["fib_resistance"].dropna().iloc[-1]), 2),
        },
        "tab4_volatility_latest": vdf.iloc[-1].round(4).to_dict() if not vdf.empty else {},
        "tab4_india_vix": vix_latest,
        "tab5_pattern_counts": {"pattern": cfg["pattern"], "buy": int(pdf["buy"].sum()), "sell": int(pdf["sell"].sum())},
        "tab6_k_indicator": k_summary,
        "tab7_backtest": bt_metrics,
    }

    report_prompt = f"""
You are a Senior Quantitative Technical Analyst auditing {ticker}.
You are given the following chart images in order: {image_labels}
And the exact numerical digest across ALL 7 tabs:
{json.dumps(digest, indent=2)}

Write a clear, structured, practically actionable report:
1. **Selected Hyperparameters & Rationale** (why each option across Sidebar + Tabs 1–7 was chosen).
2. **Tab-by-Tab Chart Interpretation (Tabs 1 to 7)** — cite both visual cues from the zoomed images and the exact numbers (include India VIX if available).
3. **Practical Action Plan** — Key Support/Resistance levels, Entry Trigger zone, Suggested Stop-Loss level, Target zones, and Risk/Position-Sizing note.
4. **Final Outlook & Scenarios** — Bullish, Base, and Bearish scenarios for the next 1 week and 1 month (note this is quantitative research, not guaranteed financial advice).
"""
    if mode == "Custom Prompt" and user_prompt.strip():
        report_prompt += f"\nUSER'S SPECIFIC QUESTION / INSTRUCTION (answer this directly):\n{user_prompt.strip()}\n"

    final_resp = client.models.generate_content(
        model=model,
        contents=[report_prompt, *images],
        config=gen_cfg,
    )
    report_text = final_resp.text
    pdf_bytes = build_pdf_report(ticker, mode, cfg, report_text)
    log("Done! All 7 tabs analyzed and PDF report ready.")

    return {
        "config": cfg,
        "mode": mode,
        "backtest": bt_metrics,
        "digest": digest,
        "images": list(zip(image_labels, images)),
        "report": report_text,
        "pdf_bytes": pdf_bytes,
    }


def ask_gemini_followup(
    ticker: str,
    digest: dict,
    previous_report: str,
    followup_question: str,
    api_key: Optional[str] = None,
    model: str = "gemini-3.5-flash-lite",
) -> str:
    """Answers follow-up questions using the saved 7-tab digest without re-rendering charts."""
    key = _get_api_key(api_key)
    client = genai.Client(api_key=key)
    ctx_prompt = f"""
You are continuing a quantitative technical analysis of {ticker}.
7-tab numerical digest:
{json.dumps(digest, indent=2)}

Previous report:
{previous_report[:3000]}

User follow-up question:
{followup_question}
Answer directly and concisely using the exact numbers above.
"""
    resp = client.models.generate_content(
        model=model,
        contents=ctx_prompt,
        config=types.GenerateContentConfig(temperature=0.0),
    )
    return resp.text
