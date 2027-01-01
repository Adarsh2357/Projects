import numpy as np
import pandas as pd
import yfinance as yf

#CORE INDICATORS & EXOTIC MOVING AVERAGES
def add_moving_average(df: pd.DataFrame, col="close", window=50, ma_type="SMA") -> pd.Series:
    if ma_type == "SMA":
        return df[col].rolling(window).mean()
    elif ma_type == "EMA":
        return df[col].ewm(span=window, adjust=False).mean()
    elif ma_type == "SMMA":
        return df[col].ewm(span=(window * 2) - 1, adjust=False).mean()
    elif ma_type == "WMA":
        weights = np.arange(1, window + 1)
        return df[col].rolling(window).apply(lambda x: np.dot(x, weights) / weights.sum(), raw=True)
    elif ma_type == "IWMA":
        weights = np.arange(1, window + 1)[::-1]
        return df[col].rolling(window).apply(lambda x: np.dot(x, weights) / weights.sum(), raw=True)
    elif ma_type == "HMA":
        half = max(2, window // 2)
        sqrt_w = max(2, int(np.sqrt(window)))
        w_half = add_moving_average(df, col, half, "WMA")
        w_full = add_moving_average(df, col, window, "WMA")
        tmp = pd.DataFrame({"diff": 2 * w_half - w_full})
        return add_moving_average(tmp, "diff", sqrt_w, "WMA")
    elif ma_type == "KAMA":
        # uses dynamic 'window'
        change = (df[col] - df[col].shift(window)).abs()
        vol = df[col].diff().abs().rolling(window).sum()
        er = (change / (vol + 1e-8)).fillna(0)
        sc = (er * (2 / 3 - 2 / 31) + 2 / 31) ** 2
        kama = pd.Series(np.nan, index=df.index)
        if len(df) > window:
            kama.iloc[window] = df[col].iloc[window]
            vals = df[col].to_numpy()
            sc_vals = sc.to_numpy()
            k_vals = np.full(len(df), np.nan)
            k_vals[window] = vals[window]
            for i in range(window + 1, len(df)):
                k_vals[i] = k_vals[i - 1] + sc_vals[i] * (vals[i] - k_vals[i - 1])
            kama = pd.Series(k_vals, index=df.index)
        return kama
    elif ma_type == "ALMA":
        m = 0.85 * (window - 1)
        s = window / 3.0
        w = np.exp(-((np.arange(window) - m) ** 2) / (2 * s**2))
        w /= w.sum()
        return df[col].rolling(window).apply(lambda x: np.dot(x, w), raw=True)
    elif ma_type == "LSMA":
        x = np.arange(1, window + 1)
        X = np.vstack([np.ones(window), x]).T

        def _fit(y):
            b, *_ = np.linalg.lstsq(X, y, rcond=None)
            return b[0] + b[1] * window

        return df[col].rolling(window).apply(_fit, raw=True)
    return df[col].rolling(window).mean()

def rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.ewm(alpha=1 / window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / window, adjust=False).mean()
    rs = avg_gain / (avg_loss + 1e-8)
    return 100 - (100 / (1 + rs))

def bollinger_bands(series: pd.Series, window: int = 20, num_std: float = 2.0, use_ema: bool = False):
    mid = series.ewm(span=window, adjust=False).mean() if use_ema else series.rolling(window).mean()
    # ddof=0 matches TradingView / standard TA charting platforms
    std = series.rolling(window).std(ddof=0)
    return mid, mid + num_std * std, mid - num_std * std

def atr(df: pd.DataFrame, window: int = 14) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(span=(window * 2) - 1, adjust=False).mean()

def macd(series: pd.Series, short=12, long=26, signal=9):
    line = series.ewm(span=short, adjust=False).mean() - series.ewm(span=long, adjust=False).mean()
    sig = line.ewm(span=signal, adjust=False).mean()
    hist = line - sig
    return line, sig, hist

# MODERN BOLLINGER BANDS & RSI TECHNIQUES
def bb_signal_technique(df: pd.DataFrame, technique: str = "Aggressive", bb_window: int = 20, num_std: float = 2.0) -> pd.DataFrame:
    out = df.copy()
    out["buy"] = 0
    out["sell"] = 0
    c = out["close"]
    mid, up, low = bollinger_bands(c, bb_window, num_std)

    if technique == "Aggressive":
        out.loc[(c < low) & (c.shift(1) > low.shift(1)), "buy"] = 1
        out.loc[(c > up) & (c.shift(1) < up.shift(1)), "sell"] = 1
    elif technique == "Conservative":
        out.loc[(c > low) & (c < mid) & (c.shift(1) < low.shift(1)), "buy"] = 1
        out.loc[(c < up) & (c > mid) & (c.shift(1) > up.shift(1)), "sell"] = 1
    elif technique == "Trend-Friendly":
        sma100 = c.rolling(100).mean()
        out.loc[(out["low"] < low) & (out["low"].shift(1) < low.shift(1)) & (out["low"] > sma100.shift(10)), "buy"] = 1
        out.loc[(out["high"] > up) & (out["high"].shift(1) > up.shift(1)) & (out["high"] < sma100.shift(10)), "sell"] = 1
    elif technique == "RSI Overlay":
        r = rsi(c, 14)
        _, r_up, r_low = bollinger_bands(r, bb_window, num_std)
        out.loc[(r > r_low) & (r.shift(1) < r_low.shift(1)), "buy"] = 1
        out.loc[(r < r_up) & (r.shift(1) > r_up.shift(1)), "sell"] = 1
    return out


def rsi_signal_technique(df: pd.DataFrame, technique: str = "Aggressive", window: int = 14) -> pd.DataFrame:
    out = df.copy()
    out["buy"] = 0
    out["sell"] = 0
    r = rsi(out["close"], window)

    if technique == "Aggressive":
        out.loc[(r < 30) & (r.shift(1) > 30), "buy"] = 1
        out.loc[(r > 70) & (r.shift(1) < 70), "sell"] = 1
    elif technique == "Conservative":
        out.loc[(r > 30) & (r.shift(1) < 30), "buy"] = 1
        out.loc[(r < 70) & (r.shift(1) > 70), "sell"] = 1
    elif technique == "V Technique":
        r5 = rsi(out["close"], 5)
        out.loc[(r5 > 15) & (r5 < 50) & (r5.shift(1) < 15) & (r5.shift(2) > 15), "buy"] = 1
        out.loc[(r5 < 85) & (r5 > 50) & (r5.shift(1) > 85) & (r5.shift(2) < 85), "sell"] = 1
    elif technique == "DCC (13/34)":
        r13 = rsi(out["close"], 13)
        r34 = rsi(out["close"], 34)
        out.loc[(r13 > 30) & (r13.shift(1) < 30) & (r34 > 30) & (r34.shift(1) < 30), "buy"] = 1
        out.loc[(r13 < 70) & (r13.shift(1) > 70) & (r34 < 70) & (r34.shift(1) > 70), "sell"] = 1
    elif technique == "MA Cross":
        r5 = rsi(out["close"], 5)
        sig = r5.rolling(5).mean()
        out.loc[(r5 > sig) & (r5.shift(1) < sig.shift(1)) & (r5 < 25), "buy"] = 1
        out.loc[(r5 < sig) & (r5.shift(1) > sig.shift(1)) & (r5 > 75), "sell"] = 1
    return out

# CHAPTER 3: RAINBOW INDICATORS
def apply_rainbow_indicator(df: pd.DataFrame, name: str) -> pd.DataFrame:
    out = df.copy()
    out["buy"] = 0
    out["sell"] = 0

    if name == "Red (Extreme E-BB)":
        mid, up, low = bollinger_bands(out["close"], 20, 2, use_ema=True)
        out.loc[(out["close"] > low) & (out["close"] < mid) &
                (out["close"].shift(1) < low.shift(1)) & (out["close"].shift(2) < low.shift(2)) &
                (out["close"].shift(3) < low.shift(3)), "buy"] = 1
        out.loc[(out["close"] < up) & (out["close"] > mid) &
                (out["close"].shift(1) > up.shift(1)) & (out["close"].shift(2) > up.shift(2)) &
                (out["close"].shift(3) > up.shift(3)), "sell"] = 1

    elif name == "Orange (Extreme RSI-8)":
        r = rsi(out["close"], 8)
        cond_b = (r > 35) & (r < 50) & (r.shift(1) < 35) & (r.shift(2) < 35) & (r.shift(3) < 35) & (r.shift(4) < 35) & (r.shift(5) < 35)
        cond_s = (r < 65) & (r > 50) & (r.shift(1) > 65) & (r.shift(2) > 65) & (r.shift(3) > 65) & (r.shift(4) > 65) & (r.shift(5) > 65)
        out.loc[cond_b, "buy"] = 1
        out.loc[cond_s, "sell"] = 1

    elif name == "Yellow (Slope Divergence)":
        r = rsi(out["close"], 14)
        sr = r.diff(14)
        sm = out["close"].diff(14)
        out.loc[(sr > 0) & (sr.shift(1) < 0) & (sm < 0) & (sm.shift(1) < 0) & (r < 35), "buy"] = 1
        out.loc[(sr < 0) & (sr.shift(1) > 0) & (sm > 0) & (sm.shift(1) > 0) & (r > 65), "sell"] = 1

    elif name == "Green (RSI Slope Flip)":
        r = rsi(out["close"], 14)
        sr = r.diff(14)
        out.loc[(sr > 0) & (sr.shift(1) < 0) & (r < 35), "buy"] = 1
        out.loc[(sr < 0) & (sr.shift(1) > 0) & (r > 65), "sell"] = 1

    elif name == "Blue (RSI of Price Slope)":
        sl = out["close"].diff(5)
        rs = rsi(sl, 5)
        out.loc[(rs > 30) & (rs < 35) & (rs.shift(1) < 30) & (out["low"] < out["low"].shift(1)), "buy"] = 1
        out.loc[(rs < 70) & (rs > 65) & (rs.shift(1) > 70) & (out["high"] > out["high"].shift(1)), "sell"] = 1

    elif name == "Indigo (Fibonacci Close)":
        c = out["close"]
        out.loc[(c > c.shift(1)) & (c.shift(1) < c.shift(2)) & (c.shift(2) < c.shift(3)) &
                (c.shift(3) < c.shift(5)) & (c.shift(5) < c.shift(8)) &
                (c.shift(8) < c.shift(13)) & (c.shift(13) < c.shift(21)) & (c.shift(21) < c.shift(34)), "buy"] = 1
        out.loc[(c < c.shift(1)) & (c.shift(1) > c.shift(2)) & (c.shift(2) > c.shift(3)) &
                (c.shift(3) > c.shift(5)) & (c.shift(5) > c.shift(8)) &
                (c.shift(8) > c.shift(13)) & (c.shift(13) > c.shift(21)) & (c.shift(21) > c.shift(34)), "sell"] = 1

    elif name == "Violet (Fibonacci HMA Cross)":
        c = out["close"]
        h = add_moving_average(out, "close", 20, "HMA")
        out.loc[(c > h) & (c.shift(1) < h.shift(1)) & (c.shift(2) < h.shift(2)) & (c.shift(3) < h.shift(3)) &
                (c.shift(5) < h.shift(5)) & (c.shift(8) < h.shift(8)) & (c.shift(13) < h.shift(13)) & (c.shift(21) < h.shift(21)), "buy"] = 1
        out.loc[(c < h) & (c.shift(1) > h.shift(1)) & (c.shift(2) > h.shift(2)) & (c.shift(3) > h.shift(3)) &
                (c.shift(5) > h.shift(5)) & (c.shift(8) > h.shift(8)) & (c.shift(13) > h.shift(13)) & (c.shift(21) > h.shift(21)), "sell"] = 1

    return out

# ALTERNATIVE CHARTING SYSTEMS
def volume_candlesticks(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "volume" not in out.columns or out["volume"].max() == out["volume"].min():
        out["norm_vol"] = 0.5
    else:
        vmin, vmax = out["volume"].min(), out["volume"].max()
        out["norm_vol"] = (out["volume"] - vmin) / (vmax - vmin + 1e-8)
    out["vol_width"] = pd.cut(out["norm_vol"], bins=[-0.01, 0.25, 0.5, 0.75, 1.01], labels=[2, 3, 5, 7]).astype(int)
    return out

def heikin_ashi(df: pd.DataFrame) -> pd.DataFrame:
    ha = pd.DataFrame(index=df.index)
    ha_close = ((df["open"] + df["high"] + df["low"] + df["close"]) / 4).to_numpy()
    ha_open = np.zeros(len(df))
    ha_open[0] = df["open"].iloc[0]
    for i in range(1, len(df)):
        ha_open[i] = (ha_open[i - 1] + ha_close[i - 1]) / 2
    ha["open"] = ha_open
    ha["close"] = ha_close
    ha["high"] = pd.concat([df["high"], ha["open"], ha["close"]], axis=1).max(axis=1)
    ha["low"] = pd.concat([df["low"], ha["open"], ha["close"]], axis=1).min(axis=1)
    return ha

def k_candlesticks(df: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    kc = pd.DataFrame(index=df.index)
    for col in ["open", "high", "low", "close"]:
        kc[col] = df[col].ewm(span=window, adjust=False).mean()
    return kc

def carsi(df: pd.DataFrame, window: int = 14) -> pd.DataFrame:
    ro = rsi(df["open"], window)
    rh = rsi(df["high"], window)
    rl = rsi(df["low"], window)
    rc = rsi(df["close"], window)
    bull = df["close"] >= df["open"]
    out = pd.DataFrame(index=df.index)
    out["open"] = np.where(bull, np.minimum(ro, rc), np.maximum(ro, rc))
    out["close"] = np.where(bull, np.maximum(ro, rc), np.minimum(ro, rc))
    out["high"] = pd.concat([ro, rh, rl, rc], axis=1).max(axis=1)
    out["low"] = pd.concat([ro, rh, rl, rc], axis=1).min(axis=1)
    return out.dropna()

# SWING POINTS & FIBONACCI RETRACEMENTS
def swing_detect(df: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """Fixed: center=False removes look-ahead bias (uses only past bars)."""
    out = df.copy()
    roll_low = out["low"].rolling(window, min_periods=window, center=False).min()
    roll_high = out["high"].rolling(window, min_periods=window, center=False).max()
    out["swing_low"] = np.where(out["low"] == roll_low, out["low"], np.nan)
    out["swing_high"] = np.where(out["high"] == roll_high, out["high"], np.nan)
    return out

def _get_alternating_swings(df: pd.DataFrame, window: int = 20) -> list:
    sw = swing_detect(df, window)
    swings = []
    for idx, row in sw.iterrows():
        if pd.notna(row["swing_high"]):
            t, v = "high", float(row["swing_high"])
        elif pd.notna(row["swing_low"]):
            t, v = "low", float(row["swing_low"])
        else:
            continue
        if swings and swings[-1][1] == t:
            if (t == "high" and v > swings[-1][2]) or (t == "low" and v < swings[-1][2]):
                swings[-1] = (idx, t, v)
        else:
            swings.append((idx, t, v))
    return swings

def fib_levels(df: pd.DataFrame, window: int = 20, ratio: float = 0.618) -> pd.DataFrame:
    out = swing_detect(df, window)
    out["fib_support"] = np.nan
    out["fib_resistance"] = np.nan
    last_type, last_val = None, None
    for idx, row in out.iterrows():
        if pd.notna(row["swing_high"]):
            cur_type, cur_val = "high", row["swing_high"]
        elif pd.notna(row["swing_low"]):
            cur_type, cur_val = "low", row["swing_low"]
        else:
            continue
        if last_type and cur_type != last_type:
            if cur_type == "low":
                out.at[idx, "fib_resistance"] = cur_val + (last_val - cur_val) * ratio
            else:
                out.at[idx, "fib_support"] = cur_val - (cur_val - last_val) * ratio
        last_type, last_val = cur_type, cur_val
    return out

# ADVANCED VOLATILITY INDICATORS + INDIA VIX RSI
def volatility_lab(df: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["std_dev"] = df["close"].rolling(window).std(ddof=0)
    out["ewsd"] = df["close"].ewm(span=window, adjust=False).std()
    out["atr"] = atr(df, window)
    rets = df["close"].pct_change()
    spike = (rets - rets.rolling(window).mean()).abs() / (rets.rolling(window).std(ddof=0) + 1e-8)
    out["swv"] = np.sqrt(((rets**2) * (1 + spike)).rolling(window).mean())
    return out.dropna()

def fetch_india_vix_rsi(period: str = "2y", rsi_window: int = 5) -> pd.DataFrame:
    try:
        vix = yf.download("^INDIAVIX", period=period, interval="1d", multi_level_index=False, progress=False)
    except Exception:
        return pd.DataFrame()
    if vix is None or vix.empty:
        return pd.DataFrame()
    vix = vix.dropna().copy()
    vix.columns = [c.lower() for c in vix.columns]
    if getattr(vix.index, "tz", None) is not None:
        vix.index = vix.index.tz_convert(None)
    vix["vix_rsi"] = rsi(vix["close"], rsi_window)
    return vix.dropna()

# COMPLETE PATTERN RECOGNITION SUITE
def detect_pattern(df: pd.DataFrame, pattern: str) -> pd.DataFrame:
    out = df.copy()
    out["buy"] = 0
    out["sell"] = 0
    o, h, l, c = out["open"], out["high"], out["low"], out["close"]
    body = (c - o).abs()

    if pattern == "Doji":  # Ch. 7
        doji = (c - o).abs() <= (h - l) * 0.1
        out.loc[(c.shift(2) < o.shift(2)) & doji.shift(1) & (c > o), "buy"] = 1
        out.loc[(c.shift(2) > o.shift(2)) & doji.shift(1) & (c < o), "sell"] = 1

    elif pattern == "R Pattern":  # Ch. 7
        r = rsi(c, 14)
        out.loc[(l > l.shift(1)) & (l.shift(1) > l.shift(2)) & (l.shift(2) < l.shift(3)) &
                (c > c.shift(1)) & (c.shift(1) > c.shift(2)) & (r < 50), "buy"] = 1
        out.loc[(h < h.shift(1)) & (h.shift(1) < h.shift(2)) & (h.shift(2) > h.shift(3)) &
                (c < c.shift(1)) & (c.shift(1) < c.shift(2)) & (r > 50), "sell"] = 1

    elif pattern == "Bottle":  # Ch. 7
        out.loc[(c > o) & (o == l) & (c.shift(1) > o.shift(1)), "buy"] = 1
        out.loc[(c < o) & (o == h) & (c.shift(1) < o.shift(1)), "sell"] = 1

    elif pattern == "Double Trouble":  # Ch. 7
        a = atr(out, 14)
        out.loc[(c > o) & (c.shift(1) > o.shift(1)) & (c > c.shift(1)) & ((c - o) > 2 * a.shift(1)), "buy"] = 1
        out.loc[(c < o) & (c.shift(1) < o.shift(1)) & (c < c.shift(1)) & ((o - c) > 2 * a.shift(1)), "sell"] = 1

    elif pattern == "Extreme Euphoria":  # Ch. 7
        down5 = (c < o) & (c.shift(1) < o.shift(1)) & (c.shift(2) < o.shift(2)) & (c.shift(3) < o.shift(3)) & (c.shift(4) < o.shift(4))
        up5 = (c > o) & (c.shift(1) > o.shift(1)) & (c.shift(2) > o.shift(2)) & (c.shift(3) > o.shift(3)) & (c.shift(4) > o.shift(4))
        grow = (body > body.shift(1)) & (body.shift(1) > body.shift(2))
        out.loc[down5 & grow, "buy"] = 1
        out.loc[up5 & grow, "sell"] = 1

    elif pattern == "CARSI Hidden Shovel":  # Ch. 7
        cs = carsi(out, 14)
        b = (cs["low"] < 30) & (cs["close"] > 30) & (cs["open"] > 30) & (cs["high"] > 30) & (cs["low"].shift(1) > 30)
        s = (cs["high"] > 70) & (cs["close"] < 70) & (cs["open"] < 70) & (cs["low"] < 70) & (cs["high"].shift(1) < 70)
        out.loc[b.reindex(out.index, fill_value=False), "buy"] = 1
        out.loc[s.reindex(out.index, fill_value=False), "sell"] = 1

    elif pattern == "CARSI Absolute U-Turn":  # Ch. 7
        cs = carsi(out, 14)
        b = (cs["low"] > 20) & (cs["low"].shift(1) < 20) & (cs["low"].shift(2) < 20) & (cs["low"].shift(3) < 20) & (cs["low"].shift(4) < 20) & (cs["low"].shift(5) < 20)
        s = (cs["high"] < 80) & (cs["high"].shift(1) > 80) & (cs["high"].shift(2) > 80) & (cs["high"].shift(3) > 80) & (cs["high"].shift(4) > 80) & (cs["high"].shift(5) > 80)
        out.loc[b.reindex(out.index, fill_value=False), "buy"] = 1
        out.loc[s.reindex(out.index, fill_value=False), "sell"] = 1

    elif pattern == "ABCD Harmonic":  # Ch. 8
        swings = _get_alternating_swings(out, 15)
        for i in range(len(swings) - 2):
            _, t1, v1 = swings[i]
            _, t2, v2 = swings[i + 1]
            i3, t3, v3 = swings[i + 2]
            if t1 == "high" and t2 == "low" and t3 == "high" and v3 <= v1:
                out.at[i3, "buy"] = 1
            elif t1 == "low" and t2 == "high" and t3 == "low" and v3 >= v1:
                out.at[i3, "sell"] = 1

    elif pattern == "Gartley Harmonic":  # Ch. 8
        swings = _get_alternating_swings(out, 15)
        tol = 0.08  # Tightened from 0.25 to reduce false positives
        for i in range(len(swings) - 4):
            (_, tx, px), (_, ta, pa), (_, tb, pb), (_, tc, pc), (idxd, td, pd_) = swings[i:i + 5]
            xa, ab, bc, cd, ad = abs(pa - px), abs(pb - pa), abs(pc - pb), abs(pd_ - pc), abs(pd_ - px)
            if min(xa, ab, bc) == 0:
                continue
            valid = (
                np.isclose(ab / xa, 0.618, atol=tol)
                and (0.382 <= bc / ab <= 0.886)
                and (1.27 <= cd / bc <= 1.618)
                and np.isclose(ad / xa, 0.786, atol=tol)
            )
            if valid:
                if [tx, ta, tb, tc, td] == ["low", "high", "low", "high", "low"] and pd_ >= px:
                    out.at[idxd, "buy"] = 1
                elif [tx, ta, tb, tc, td] == ["high", "low", "high", "low", "high"] and pd_ <= px:
                    out.at[idxd, "sell"] = 1

    elif pattern == "Crab Harmonic":  # Ch. 8
        swings = _get_alternating_swings(out, 15)
        tol = 0.08  # Tightened from 0.30
        for i in range(len(swings) - 4):
            (_, tx, px), (_, ta, pa), (_, tb, pb), (_, tc, pc), (idxd, td, pd_) = swings[i:i + 5]
            xa, ab, bc, cd, ad = abs(pa - px), abs(pb - pa), abs(pc - pb), abs(pd_ - pc), abs(pd_ - px)
            if min(xa, ab, bc) == 0:
                continue
            valid = (
                np.isclose(ab / xa, 0.382, atol=tol)
                and (0.382 <= bc / ab <= 0.886)
                and (1.618 <= cd / bc <= 3.618)
                and np.isclose(ad / xa, 1.618, atol=tol)
            )
            if valid:
                if [tx, ta, tb, tc, td] == ["low", "high", "low", "high", "low"] and pd_ <= px:
                    out.at[idxd, "buy"] = 1
                elif [tx, ta, tb, tc, td] == ["high", "low", "high", "low", "high"] and pd_ >= px:
                    out.at[idxd, "sell"] = 1

    elif pattern == "FEIW Harmonic":  # Ch. 8
        swings = _get_alternating_swings(out, 15)
        for i in range(len(swings) - 2):
            (_, tx, px), (_, ta, pa), (idxc, tc, pc) = swings[i:i + 3]
            xa, ab = abs(pa - px), abs(pc - pa)
            if xa == 0:
                continue
            ratio = ab / xa
            if 1.13 <= ratio <= 2.24:
                if [tx, ta, tc] == ["low", "high", "low"]:
                    out.at[idxc, "buy"] = 1
                elif [tx, ta, tc] == ["high", "low", "high"]:
                    out.at[idxc, "sell"] = 1

    elif pattern in ["TD Setup", "TD Setup Perfected"]:  # Ch. 9
        perfect = "Perfected" in pattern
        buy_cnt = sell_cnt = 0
        for i in range(4, len(out)):
            buy_cnt = buy_cnt + 1 if c.iloc[i] < c.iloc[i - 4] else 0
            sell_cnt = sell_cnt + 1 if c.iloc[i] > c.iloc[i - 4] else 0
            if buy_cnt == 9:
                if not perfect or (min(l.iloc[i], l.iloc[i - 1]) < min(l.iloc[i - 2], l.iloc[i - 3])):
                    out.iloc[i, out.columns.get_loc("buy")] = 1
                buy_cnt = 0
            if sell_cnt == 9:
                if not perfect or (max(h.iloc[i], h.iloc[i - 1]) > max(h.iloc[i - 2], h.iloc[i - 3])):
                    out.iloc[i, out.columns.get_loc("sell")] = 1
                sell_cnt = 0

    elif pattern == "Fibonacci Timing":  # Ch. 9
        buy_cnt = sell_cnt = 0
        for i in range(21, len(out)):
            buy_cnt = buy_cnt + 1 if (c.iloc[i] < c.iloc[i - 5] < c.iloc[i - 21]) else 0
            sell_cnt = sell_cnt + 1 if (c.iloc[i] > c.iloc[i - 5] > c.iloc[i - 21]) else 0
            if buy_cnt == 8:
                out.iloc[i, out.columns.get_loc("buy")] = 1
                buy_cnt = 0
            if sell_cnt == 8:
                out.iloc[i, out.columns.get_loc("sell")] = 1
                sell_cnt = 0

    elif pattern == "Double Top / Bottom":  # Ch. 10
        swings = _get_alternating_swings(out, 15)
        for i in range(len(swings) - 2):
            _, t1, v1 = swings[i]
            _, t2, v2 = swings[i + 1]
            i3, t3, v3 = swings[i + 2]
            if t1 == "low" and t2 == "high" and t3 == "low" and abs(v3 - v1) / v1 <= 0.05:
                out.at[i3, "buy"] = 1
            elif t1 == "high" and t2 == "low" and t3 == "high" and abs(v3 - v1) / v1 <= 0.05:
                out.at[i3, "sell"] = 1

    elif pattern == "Head & Shoulders":  # Ch. 10
        swings = _get_alternating_swings(out, 15)
        for i in range(len(swings) - 4):
            (_, t1, v1), (_, t2, v2), (_, t3, v3), (_, t4, v4), (i5, t5, v5) = swings[i:i + 5]
            shoulders_close = abs(v1 - v5) / max(v1, v5) <= 0.08
            if [t1, t2, t3, t4, t5] == ["high", "low", "high", "low", "high"] and v3 > max(v1, v5) and shoulders_close:
                out.at[i5, "sell"] = 1
            elif [t1, t2, t3, t4, t5] == ["low", "high", "low", "high", "low"] and v3 < min(v1, v5) and shoulders_close:
                out.at[i5, "buy"] = 1

    elif pattern == "Gap Pattern (Mean Reversion)":  # Ch. 10
        a = atr(out, 14)
        out.loc[(o < c.shift(1)) & ((c.shift(1) - o) > a.shift(1) * 0.5), "buy"] = 1
        out.loc[(o > c.shift(1)) & ((o - c.shift(1)) > a.shift(1) * 0.5), "sell"] = 1

    return out

# K'S COLLECTION
def k_reversal_1(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    ml, ms, _ = macd(out["close"], 12, 26, 9)
    mid, up, low = bollinger_bands(out["close"], 100, 2.0)
    out["buy"] = ((out["low"] < low) & (out["high"] < mid) & (ml > ms) & (ml.shift(1) < ms.shift(1))).astype(int)
    out["sell"] = ((out["high"] > up) & (out["low"] > mid) & (ml < ms) & (ml.shift(1) > ms.shift(1))).astype(int)
    return out

def k_reversal_2(df: pd.DataFrame, ma_window: int = 13, threshold: int = 21) -> pd.DataFrame:
    out = df.copy()
    ma = out["close"].rolling(ma_window).mean()
    count_above = (out["close"] > ma).astype(int).rolling(threshold).sum()
    out["buy"] = (count_above == 0).astype(int)
    out["sell"] = (count_above == threshold).astype(int)
    return out

def atr_adjusted_rsi(df: pd.DataFrame, rsi_w=13, atr_w=5) -> pd.Series:
    return rsi(rsi(df["close"], rsi_w) * atr(df, atr_w), rsi_w)

def rsi_square(df: pd.DataFrame, w1=14, w2=5):
    r1 = rsi(df["close"], w1)
    return r1, rsi(r1, w2)

def marsi(df: pd.DataFrame, ma_w=20, rsi_w=14) -> pd.Series:
    return rsi(df["close"].rolling(ma_w).mean(), rsi_w)

def fibonacci_ma(df: pd.DataFrame):
    fibs = [2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610, 987, 1597]
    fma_high = sum(df["high"].ewm(span=f, adjust=False).mean() for f in fibs) / len(fibs)
    fma_low = sum(df["low"].ewm(span=f, adjust=False).mean() for f in fibs) / len(fibs)
    return fma_high, fma_low


# PERFORMANCE EVALUATION METRIC
def backtest_metrics(df_signals: pd.DataFrame, holding_days: int = 5, cost_pct: float = 0.001) -> dict:
    #Non-overlapping sequential trades + Max Drawdown (%)
    returns = []
    i = 0
    n = len(df_signals)
    while i < n - holding_days:
        if df_signals["buy"].iloc[i] == 1:
            r = (df_signals["close"].iloc[i + holding_days] - df_signals["close"].iloc[i]) / df_signals["close"].iloc[i]
            returns.append(r - cost_pct)
            i += holding_days  # Skip until trade exits
        elif df_signals["sell"].iloc[i] == 1:
            r = (df_signals["close"].iloc[i] - df_signals["close"].iloc[i + holding_days]) / df_signals["close"].iloc[i]
            returns.append(r - cost_pct)
            i += holding_days
        else:
            i += 1

    if not returns:
        return {"Trades": 0}

    s = pd.Series(returns)
    equity = (1 + s).cumprod()
    running_max = equity.cummax()
    max_dd = ((equity - running_max) / running_max).min() * 100

    wins = s[s > 0]
    losses = s[s <= 0]
    hit_ratio = (len(wins) / len(s)) * 100
    avg_gain = wins.mean() if len(wins) else 0.0
    avg_loss = losses.abs().mean() if len(losses) else 1e-8
    rr_ratio = avg_gain / avg_loss if avg_loss > 0 else 0.0
    expectancy = (hit_ratio / 100) * avg_gain - (1 - hit_ratio / 100) * avg_loss
    profit_factor = wins.sum() / (losses.abs().sum() + 1e-8)
    sharpe = (s.mean() / (s.std(ddof=0) + 1e-8)) * np.sqrt(252 / holding_days)
    downside = s[s < 0].std(ddof=0) + 1e-8
    sortino = (s.mean() / downside) * np.sqrt(252 / holding_days)
    net_ret = (equity.iloc[-1] - 1) * 100

    return {
        "Trades": len(s),
        "Net Return (%)": round(net_ret, 2),
        "Max Drawdown (%)": round(max_dd, 2),
        "Hit Ratio (%)": round(hit_ratio, 2),
        "Risk-Reward": round(rr_ratio, 2),
        "Expectancy (%)": round(expectancy * 100, 3),
        "Profit Factor": round(profit_factor, 2),
        "Sharpe Ratio": round(sharpe, 2),
        "Sortino Ratio": round(sortino, 2),
    }
