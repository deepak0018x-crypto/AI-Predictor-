# ============================================================
# 📈 YAHOO FINANCE LIVE TRACKER
# Auto-refresh 60s · ML Predict · Today / Yesterday / Tomorrow
# Run: streamlit run yahoo_finance_tracker.py
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import requests
import time
from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
from xgboost import XGBRegressor
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Yahoo Finance Live",
    page_icon="📈",
    layout="wide"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Inter:wght@400;600;700;800&display=swap');
* { font-family: 'Inter', sans-serif; }
.stApp { background: #060810; color: #e0e0ff; }

h1 { font-weight:800; background: linear-gradient(90deg,#00f5ff,#7b2fff,#ff006e);
     -webkit-background-clip:text; -webkit-text-fill-color:transparent;
     font-size:2.2rem !important; }
h2,h3,h4 { color:#e0e0ff !important; }

.kpi {
    background: linear-gradient(135deg,#0d1117,#111827);
    border: 1px solid #1f2937; border-radius:14px;
    padding: 18px 14px; text-align:center; margin:4px 0;
}
.kpi-val {
    font-size:1.7rem; font-weight:800;
    font-family:'Space Mono',monospace; line-height:1.2;
}
.kpi-label { color:#6b7280; font-size:0.7rem; letter-spacing:1.5px;
             text-transform:uppercase; margin-top:5px; }
.kpi-sub   { font-size:0.78rem; margin-top:5px; }

.pred-box {
    background: linear-gradient(135deg,#0d1f2d,#0a1628);
    border: 2px solid #00f5ff; border-radius:18px;
    padding: 28px; text-align:center; margin:12px 0;
}
.pred-val {
    font-size:3.2rem; font-weight:800;
    font-family:'Space Mono',monospace;
}
.live-badge {
    display:inline-flex; align-items:center; gap:6px;
    background:#ff006e22; color:#ff006e;
    border:1px solid #ff006e55; border-radius:20px;
    padding:4px 14px; font-size:0.78rem;
    font-weight:700; letter-spacing:1px;
}
.live-dot {
    width:8px; height:8px; background:#ff006e;
    border-radius:50%; animation:pulse 1s infinite;
    display:inline-block;
}
@keyframes pulse {
    0%,100%{opacity:1;transform:scale(1)}
    50%{opacity:0.4;transform:scale(1.4)}
}
.ts { font-family:'Space Mono',monospace; color:#00f5ff;
      background:#00f5ff11; padding:3px 10px;
      border-radius:4px; font-size:0.78rem; }
.up   { color:#10b981; font-weight:600; }
.down { color:#ef4444; font-weight:600; }
.neutral { color:#9ca3af; }
.section-title {
    color:#e0e0ff; font-size:1rem; font-weight:700;
    margin:18px 0 10px 0; border-left:3px solid #00f5ff;
    padding-left:10px;
}
div[data-testid="metric-container"] {
    background:#0d1117; border:1px solid #1f2937;
    border-radius:10px; padding:10px;
}
.stTabs [data-baseweb="tab-list"] { gap:8px; }
.stTabs [data-baseweb="tab"] {
    background:#0d1117; border:1px solid #1f2937;
    border-radius:8px; color:#9ca3af; padding:8px 20px;
}
.stTabs [aria-selected="true"] {
    background:#00f5ff22; border-color:#00f5ff; color:#00f5ff !important;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────
def _init(k, v):
    if k not in st.session_state:
        st.session_state[k] = v

_init("yf_symbol",        "AAPL")
_init("yf_history",       pd.DataFrame())
_init("yf_model",         None)
_init("yf_scaler",        None)
_init("yf_feat_cols",     [])
_init("yf_trained_at",    None)
_init("yf_train_rmse",    None)
_init("yf_last_refresh",  None)
_init("yf_daily_cache",   {})   # symbol -> list of daily dicts
_init("yf_daily_fetched", None) # timestamp

# ─────────────────────────────────────────────
# HELPERS — FORMAT
# ─────────────────────────────────────────────
def fmt(n, prefix=""):
    try:
        n = float(n)
        if abs(n) >= 1_000_000_000: return f"{prefix}{n/1_000_000_000:.2f}B"
        if abs(n) >= 1_000_000:     return f"{prefix}{n/1_000_000:.2f}M"
        if abs(n) >= 1_000:         return f"{prefix}{n/1_000:.2f}K"
        return f"{prefix}{n:,.4f}" if abs(n) < 10 else f"{prefix}{n:,.2f}"
    except: return str(n)

def arrow_cls(val):
    return ("▲", "up") if val >= 0 else ("▼", "down")

# ─────────────────────────────────────────────
# YAHOO FINANCE — DATA FETCHERS
# ─────────────────────────────────────────────
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}

def fetch_live_tick(symbol):
    """Live 1-min tick — price, OHLCV, change%"""
    try:
        url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
               "?interval=1m&range=1d")
        r = requests.get(url, headers=HEADERS, timeout=8)
        d = r.json()["chart"]["result"][0]
        m = d["meta"]
        price      = float(m.get("regularMarketPrice", 0))
        prev_close = float(m.get("previousClose", price))
        change     = round(price - prev_close, 4)
        change_pct = round(change / max(prev_close, 0.001) * 100, 4)
        return {
            "timestamp":  datetime.now(),
            "symbol":     symbol,
            "price":      price,
            "open":       float(m.get("regularMarketOpen", price)),
            "high":       float(m.get("regularMarketDayHigh", price)),
            "low":        float(m.get("regularMarketDayLow", price)),
            "prev_close": prev_close,
            "volume":     int(m.get("regularMarketVolume", 0)),
            "change":     change,
            "change_pct": change_pct,
            "52w_high":   float(m.get("fiftyTwoWeekHigh", 0)),
            "52w_low":    float(m.get("fiftyTwoWeekLow", 0)),
            "currency":   m.get("currency", "USD"),
            "exchange":   m.get("exchangeName", ""),
            "full_name":  m.get("longName", symbol),
        }
    except Exception as e:
        return None

def fetch_daily_history(symbol, period="30d"):
    """Fetch 30 days of daily OHLCV"""
    try:
        url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
               f"?interval=1d&range={period}")
        r = requests.get(url, headers=HEADERS, timeout=10)
        d = r.json()["chart"]["result"][0]
        ts = d.get("timestamp", [])
        q  = d["indicators"]["quote"][0]
        rows = []
        for i, t in enumerate(ts):
            try:
                rows.append({
                    "date":   datetime.fromtimestamp(t).strftime("%Y-%m-%d"),
                    "open":   round(float(q["open"][i]   or 0), 4),
                    "high":   round(float(q["high"][i]   or 0), 4),
                    "low":    round(float(q["low"][i]    or 0), 4),
                    "close":  round(float(q["close"][i]  or 0), 4),
                    "volume": int(q["volume"][i] or 0),
                })
            except: pass
        return [r for r in rows if r["close"] > 0]
    except:
        return []

# ─────────────────────────────────────────────
# ML — TRAIN & PREDICT
# ─────────────────────────────────────────────
def build_features(df):
    """Build feature matrix from tick history"""
    d = df.copy().reset_index(drop=True)
    base_feats = ["open","high","low","volume","prev_close","change_pct"]
    base_feats = [c for c in base_feats if c in d.columns]

    # Rolling stats
    d["ma5"]    = d["price"].rolling(5,  min_periods=1).mean()
    d["ma10"]   = d["price"].rolling(10, min_periods=1).mean()
    d["std5"]   = d["price"].rolling(5,  min_periods=1).std().fillna(0)
    d["vol_ma5"]= d["volume"].rolling(5, min_periods=1).mean() if "volume" in d.columns else 0

    # Lag features (last 3 ticks)
    for f in base_feats:
        d[f"{f}_lag1"] = d[f].shift(1)
        d[f"{f}_lag2"] = d[f].shift(2)
        d[f"{f}_lag3"] = d[f].shift(3)

    # Price momentum
    d["momentum2"] = d["price"] - d["price"].shift(2)
    d["momentum5"] = d["price"] - d["price"].shift(5)

    all_feats = (base_feats + ["ma5","ma10","std5","vol_ma5","momentum2","momentum5"] +
                 [f"{f}_lag{n}" for f in base_feats for n in [1,2,3]])
    all_feats = [c for c in all_feats if c in d.columns]
    return d, all_feats

def train_model(hist_df):
    """Train XGBoost to predict next tick price — uses lag + rolling features"""
    if len(hist_df) < 15:
        return False
    try:
        d, all_feats = build_features(hist_df)
        d["target"]  = d["price"].shift(-1)   # predict NEXT price
        d = d.dropna()
        if len(d) < 10: return False

        X = d[all_feats]
        y = d["target"]

        sc    = StandardScaler()
        Xs    = sc.fit_transform(X)
        model = XGBRegressor(
            n_estimators=150, max_depth=4, learning_rate=0.06,
            subsample=0.85, colsample_bytree=0.8, min_child_weight=3,
            random_state=42, verbosity=0, tree_method="hist", n_jobs=-1
        )
        model.fit(Xs, y)

        # Compute in-sample RMSE as quality indicator
        preds = model.predict(Xs)
        rmse  = round(float(np.sqrt(mean_squared_error(y, preds))), 4)

        st.session_state.yf_model      = model
        st.session_state.yf_scaler     = sc
        st.session_state.yf_feat_cols  = all_feats
        st.session_state.yf_trained_at = datetime.now()
        st.session_state.yf_train_rmse = rmse
        return True
    except Exception as e:
        return False

def predict_next_tick(hist_df):
    """Predict price for next 60-second tick"""
    if st.session_state.yf_model is None: return None
    try:
        d, _ = build_features(hist_df)
        row  = d.iloc[-1]
        all_feats = st.session_state.yf_feat_cols
        inp  = pd.DataFrame([{c: row.get(c, 0) for c in all_feats}]).fillna(0)
        inp_sc = st.session_state.yf_scaler.transform(inp)
        return round(float(st.session_state.yf_model.predict(inp_sc)[0]), 4)
    except:
        return None

def predict_tomorrow(hist_df, daily_rows):
    """Predict tomorrow closing price using daily OHLCV + ML model"""
    if st.session_state.yf_model is None or len(daily_rows) < 4: return None
    try:
        # Build a synthetic 'tick' row from daily close values
        last  = daily_rows[-1]
        prev  = daily_rows[-2]
        prev2 = daily_rows[-3]
        prev3 = daily_rows[-4] if len(daily_rows) >= 4 else prev2

        closes = [r["close"] for r in daily_rows[-10:]]
        change_pct = round((last["close"] - prev["close"]) / max(prev["close"], 0.001) * 100, 4)

        row = {
            "open":       last["open"],
            "high":       last["high"],
            "low":        last["low"],
            "volume":     last["volume"],
            "prev_close": prev["close"],
            "change_pct": change_pct,
            # lag1
            "open_lag1":       prev["open"],
            "high_lag1":       prev["high"],
            "low_lag1":        prev["low"],
            "volume_lag1":     prev["volume"],
            "prev_close_lag1": prev2["close"],
            "change_pct_lag1": round((prev["close"]-prev2["close"])/max(prev2["close"],0.001)*100,4),
            # lag2
            "open_lag2":       prev2["open"],
            "high_lag2":       prev2["high"],
            "low_lag2":        prev2["low"],
            "volume_lag2":     prev2["volume"],
            "prev_close_lag2": prev3["close"],
            "change_pct_lag2": round((prev2["close"]-prev3["close"])/max(prev3["close"],0.001)*100,4),
            # lag3
            "open_lag3":       prev3["open"],
            "high_lag3":       prev3["high"],
            "low_lag3":        prev3["low"],
            "volume_lag3":     prev3["volume"],
            "prev_close_lag3": prev3["close"],
            "change_pct_lag3": 0,
            # rolling
            "ma5":     float(np.mean(closes[-5:])),
            "ma10":    float(np.mean(closes[-10:])),
            "std5":    float(np.std(closes[-5:])),
            "vol_ma5": float(np.mean([r["volume"] for r in daily_rows[-5:]])),
            "momentum2": last["close"] - prev2["close"],
            "momentum5": last["close"] - (daily_rows[-6]["close"] if len(daily_rows)>=6 else prev3["close"]),
        }
        all_feats = st.session_state.yf_feat_cols
        inp = pd.DataFrame([{c: row.get(c, 0) for c in all_feats}]).fillna(0)
        inp_sc = st.session_state.yf_scaler.transform(inp)
        return round(float(st.session_state.yf_model.predict(inp_sc)[0]), 4)
    except:
        return None

# ══════════════════════════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════════════════════════
col_h1, col_h2, col_h3 = st.columns([5, 1, 1])
with col_h1:
    st.markdown("# 📈 Yahoo Finance Live Tracker")
with col_h2:
    st.markdown('<div class="live-badge" style="margin-top:18px"><span class="live-dot"></span>LIVE</div>',
                unsafe_allow_html=True)
with col_h3:
    st.markdown(f'<div style="margin-top:22px"><span class="ts">🕐 {datetime.now().strftime("%H:%M:%S")}</span></div>',
                unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 📈 Symbol Settings")

    popular_syms = ["AAPL","TSLA","GOOGL","MSFT","NVDA","AMZN","META",
                    "NFLX","AMD","INTC","TCS.NS","INFY.NS","RELIANCE.NS"]
    sel = st.selectbox("Popular Symbols", popular_syms,
                       index=popular_syms.index(st.session_state.yf_symbol)
                       if st.session_state.yf_symbol in popular_syms else 0)
    custom = st.text_input("Or enter any symbol", placeholder="e.g. WIPRO.NS, HDFCBANK.NS")

    # Resolve active symbol
    active_sym = custom.upper().strip() if custom.strip() else sel

    # Reset history when symbol changes
    if active_sym != st.session_state.yf_symbol:
        st.session_state.yf_symbol       = active_sym
        st.session_state.yf_history      = pd.DataFrame()
        st.session_state.yf_model        = None
        st.session_state.yf_scaler       = None
        st.session_state.yf_trained_at   = None
        st.session_state.yf_train_rmse   = None
        st.session_state.yf_last_refresh = None
        st.session_state.yf_daily_cache  = {}
        st.session_state.yf_daily_fetched= None

    st.divider()
    st.markdown("### ⚙️ Settings")
    refresh_interval = st.slider("Auto Refresh (seconds)", 30, 120, 60, 10)
    max_ticks        = st.slider("Max History Ticks", 30, 200, 100, 10)

    st.divider()
    # Model status
    if st.session_state.yf_model is not None:
        ta   = st.session_state.yf_trained_at
        rmse = st.session_state.yf_train_rmse
        n    = len(st.session_state.yf_history)
        st.success(f"✅ Model Ready\n{n} ticks | RMSE: {rmse}")
        st.caption(f"Trained at {ta.strftime('%H:%M:%S') if ta else '—'}")
        if st.button("🔁 Retrain Model", use_container_width=True):
            ok = train_model(st.session_state.yf_history)
            st.success("✅ Retrained!" if ok else "❌ Need more data")
            st.rerun()
    else:
        n = len(st.session_state.yf_history)
        st.warning(f"⏳ Model Training\n{n}/15 ticks collected")

    st.divider()
    if st.button("🗑️ Reset All Data", use_container_width=True):
        for k in ["yf_history","yf_model","yf_scaler","yf_trained_at",
                  "yf_train_rmse","yf_last_refresh","yf_daily_cache","yf_daily_fetched"]:
            st.session_state[k] = pd.DataFrame() if k == "yf_history" else (
                {} if "cache" in k else None)
        st.rerun()

sym = st.session_state.yf_symbol

# ══════════════════════════════════════════════════════════════════
# AUTO REFRESH LOGIC — 60 seconds
# ══════════════════════════════════════════════════════════════════
now_ts   = datetime.now()
last_rf  = st.session_state.yf_last_refresh
elapsed  = int((now_ts - last_rf).total_seconds()) if last_rf else refresh_interval + 1
need_rf  = elapsed >= refresh_interval

# Manual refresh button in top area
top_c1, top_c2, top_c3 = st.columns([5, 1, 1])
with top_c2:
    if st.button("🔄 Refresh Now", use_container_width=True, type="primary"):
        need_rf = True
        elapsed = refresh_interval
with top_c3:
    remaining = max(0, refresh_interval - elapsed)
    pct_done  = int(min(elapsed / refresh_interval * 100, 100))
    st.markdown(f'<div style="text-align:center;margin-top:6px"><span class="ts">⏱️ {remaining}s</span></div>',
                unsafe_allow_html=True)

# Progress bar for next refresh
prog_bar = st.progress(pct_done, f"⏱️ Next refresh in {remaining}s")

# ── FETCH DATA ──
if need_rf:
    with st.spinner(f"📡 Fetching {sym} from Yahoo Finance..."):
        tick = fetch_live_tick(sym)
    if tick:
        hist = st.session_state.yf_history
        hist = pd.concat([hist, pd.DataFrame([tick])], ignore_index=True).tail(max_ticks)
        st.session_state.yf_history      = hist
        st.session_state.yf_last_refresh = now_ts

        # Auto-train when enough data
        if len(hist) >= 15 and st.session_state.yf_model is None:
            train_model(hist)
        elif len(hist) >= 15 and len(hist) % 10 == 0:
            # Retrain every 10 new ticks to stay accurate
            train_model(hist)
    else:
        st.error(f"❌ Failed to fetch {sym}. Check the symbol (e.g. TCS.NS for Indian stocks).")

# ── Fetch daily history (once per session or symbol change) ──
if (st.session_state.yf_daily_fetched is None or
        sym not in st.session_state.yf_daily_cache):
    daily_rows = fetch_daily_history(sym, period="30d")
    st.session_state.yf_daily_cache[sym]  = daily_rows
    st.session_state.yf_daily_fetched     = now_ts
else:
    daily_rows = st.session_state.yf_daily_cache.get(sym, [])

hist_df = st.session_state.yf_history

if len(hist_df) == 0:
    st.info(f"⏳ Waiting for first tick for **{sym}**... Click 🔄 Refresh Now")
    st.stop()

latest = hist_df.iloc[-1]
cur    = float(latest["price"])
cur_c  = latest.get("currency", "USD")

# ── Predict ──
pred_next = predict_next_tick(hist_df)

# ══════════════════════════════════════════════════════════════════
# TOP KPI ROW
# ══════════════════════════════════════════════════════════════════
st.markdown(f'<div class="section-title">📊 {sym} — Live Snapshot · {latest["timestamp"].strftime("%H:%M:%S")}</div>',
            unsafe_allow_html=True)

chg    = float(latest["change"])
chgpct = float(latest["change_pct"])
arr, cls = arrow_cls(chg)

k1,k2,k3,k4,k5,k6 = st.columns(6)
with k1:
    st.markdown(f"""<div class="kpi">
        <div class="kpi-val" style="color:#00f5ff">{cur_c} {fmt(cur)}</div>
        <div class="kpi-label">💰 Current Price</div>
        <div class="kpi-sub"><span class="{cls}">{arr} {cur_c} {abs(chg):.2f} ({abs(chgpct):.2f}%)</span></div>
    </div>""", unsafe_allow_html=True)
with k2:
    st.markdown(f"""<div class="kpi">
        <div class="kpi-val" style="color:#7b2fff">{cur_c} {fmt(latest['open'])}</div>
        <div class="kpi-label">🔔 Open</div>
        <div class="kpi-sub neutral">Prev Close: {fmt(latest['prev_close'])}</div>
    </div>""", unsafe_allow_html=True)
with k3:
    st.markdown(f"""<div class="kpi">
        <div class="kpi-val" style="color:#10b981">{cur_c} {fmt(latest['high'])}</div>
        <div class="kpi-label">📈 Day High</div>
        <div class="kpi-sub neutral">Low: {cur_c} {fmt(latest['low'])}</div>
    </div>""", unsafe_allow_html=True)
with k4:
    st.markdown(f"""<div class="kpi">
        <div class="kpi-val" style="color:#f59e0b">{fmt(latest['volume'])}</div>
        <div class="kpi-label">📦 Volume</div>
        <div class="kpi-sub neutral">{latest.get('exchange','')}</div>
    </div>""", unsafe_allow_html=True)
with k5:
    h52  = float(latest.get("52w_high", 0))
    l52  = float(latest.get("52w_low",  0))
    st.markdown(f"""<div class="kpi">
        <div class="kpi-val" style="color:#06b6d4">{cur_c} {fmt(h52)}</div>
        <div class="kpi-label">📅 52W High</div>
        <div class="kpi-sub neutral">52W Low: {cur_c} {fmt(l52)}</div>
    </div>""", unsafe_allow_html=True)
with k6:
    if pred_next:
        pd_arr, pd_cls = arrow_cls(pred_next - cur)
        pd_diff        = pred_next - cur
        st.markdown(f"""<div class="kpi" style="border-color:#ff006e44">
            <div class="kpi-val" style="color:#ff006e">{cur_c} {fmt(pred_next)}</div>
            <div class="kpi-label">🤖 ML Next 60s</div>
            <div class="kpi-sub"><span class="{pd_cls}">{pd_arr} {abs(pd_diff):.2f}</span></div>
        </div>""", unsafe_allow_html=True)
    else:
        n_pts = len(hist_df)
        st.markdown(f"""<div class="kpi">
            <div class="kpi-val" style="color:#6b7280">⏳</div>
            <div class="kpi-label">🤖 ML Training</div>
            <div class="kpi-sub neutral">{n_pts}/15 ticks</div>
        </div>""", unsafe_allow_html=True)

st.divider()

# ══════════════════════════════════════════════════════════════════
# LIVE CHARTS
# ══════════════════════════════════════════════════════════════════
ch1, ch2 = st.columns([3, 2])

with ch1:
    # Price line + ML prediction overlay
    if len(hist_df) >= 3:
        hc = hist_df.copy().reset_index(drop=True)

        # Build rolling predictions for chart
        preds_chart = [None] * len(hc)
        for i in range(14, len(hc)):
            sub = hc.iloc[:i+1]
            p   = predict_next_tick(sub)
            preds_chart[i] = p

        hc["ml_pred"] = preds_chart

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=hc["timestamp"], y=hc["price"],
            name="Actual Price",
            line=dict(color="#00f5ff", width=2.5),
            fill="tozeroy", fillcolor="rgba(0,245,255,0.03)"
        ))
        valid_pred = hc[hc["ml_pred"].notna()]
        if len(valid_pred) >= 2:
            fig.add_trace(go.Scatter(
                x=valid_pred["timestamp"], y=valid_pred["ml_pred"],
                name="ML Predicted",
                line=dict(color="#ff006e", width=2, dash="dot")
            ))
        fig.update_layout(
            title=f"📈 {sym} — Live Price + ML Prediction",
            template="plotly_dark",
            plot_bgcolor="#0d1117", paper_bgcolor="#0d1117",
            height=340, margin=dict(t=50,b=30,l=30,r=30),
            legend=dict(orientation="h", y=1.15),
            xaxis=dict(gridcolor="#1f2937"),
            yaxis=dict(gridcolor="#1f2937")
        )
        st.plotly_chart(fig, use_container_width=True)

with ch2:
    # Candlestick chart
    if len(hist_df) >= 5:
        fig_c = go.Figure(go.Candlestick(
            x=hist_df["timestamp"],
            open=hist_df["open"],
            high=hist_df["high"],
            low=hist_df["low"],
            close=hist_df["price"],
            increasing_line_color="#10b981",
            decreasing_line_color="#ef4444"
        ))
        fig_c.update_layout(
            title=f"🕯️ {sym} Candlestick",
            template="plotly_dark",
            plot_bgcolor="#0d1117", paper_bgcolor="#0d1117",
            height=340, margin=dict(t=50,b=30,l=10,r=10),
            xaxis_rangeslider_visible=False,
            xaxis=dict(gridcolor="#1f2937"),
            yaxis=dict(gridcolor="#1f2937")
        )
        st.plotly_chart(fig_c, use_container_width=True)

st.divider()

# ══════════════════════════════════════════════════════════════════
# TODAY / YESTERDAY / TOMORROW TABS
# ══════════════════════════════════════════════════════════════════
today_str     = datetime.now().strftime("%Y-%m-%d")
yesterday_str = (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d")
tomorrow_str  = (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d")

st.markdown('<div class="section-title">📅 Daily Analysis</div>', unsafe_allow_html=True)
tab_today, tab_yest, tab_tom = st.tabs([
    f"📅 Today  ({today_str})",
    f"📆 Yesterday  ({yesterday_str})",
    f"🔮 Tomorrow  ({tomorrow_str})"
])

# ──────────────────────────────────────────────
# TAB 1 — TODAY
# ──────────────────────────────────────────────
with tab_today:
    st.markdown(f"#### 📅 {sym} — Today's Live Activity")

    td1,td2,td3,td4 = st.columns(4)
    with td1:
        st.markdown(f"""<div class="kpi">
            <div class="kpi-val" style="color:#00f5ff">{cur_c} {fmt(cur)}</div>
            <div class="kpi-label">💰 Current Price</div>
            <div class="kpi-sub"><span class="{cls}">{arr} {abs(chgpct):.2f}% today</span></div>
        </div>""", unsafe_allow_html=True)
    with td2:
        day_range = float(latest["high"]) - float(latest["low"])
        st.markdown(f"""<div class="kpi">
            <div class="kpi-val" style="color:#10b981">{fmt(latest['high'])}</div>
            <div class="kpi-label">📈 Day High</div>
            <div class="kpi-sub neutral">Range: {cur_c} {fmt(day_range)}</div>
        </div>""", unsafe_allow_html=True)
    with td3:
        st.markdown(f"""<div class="kpi">
            <div class="kpi-val" style="color:#ef4444">{fmt(latest['low'])}</div>
            <div class="kpi-label">📉 Day Low</div>
            <div class="kpi-sub neutral">Open: {cur_c} {fmt(latest['open'])}</div>
        </div>""", unsafe_allow_html=True)
    with td4:
        n_ticks = len(hist_df)
        avg_vol = hist_df["volume"].mean() if "volume" in hist_df.columns else 0
        st.markdown(f"""<div class="kpi">
            <div class="kpi-val" style="color:#f59e0b">{n_ticks}</div>
            <div class="kpi-label">📊 Ticks Collected</div>
            <div class="kpi-sub neutral">Avg Vol: {fmt(avg_vol)}</div>
        </div>""", unsafe_allow_html=True)

    if len(hist_df) >= 5:
        tc1, tc2 = st.columns(2)
        with tc1:
            # Volume chart today
            colors_vol = []
            for i in range(len(hist_df)):
                if i == 0:
                    colors_vol.append("#6b7280")
                else:
                    colors_vol.append("#10b981" if hist_df["price"].iloc[i] >= hist_df["price"].iloc[i-1]
                                      else "#ef4444")
            fig_v = go.Figure(go.Bar(
                x=hist_df["timestamp"], y=hist_df["volume"],
                marker_color=colors_vol, name="Volume"
            ))
            fig_v.update_layout(title="📦 Volume Today",
                                 template="plotly_dark",
                                 plot_bgcolor="#0d1117", paper_bgcolor="#0d1117",
                                 height=250, margin=dict(t=40,b=20,l=20,r=10))
            st.plotly_chart(fig_v, use_container_width=True)
        with tc2:
            # Price change % over ticks
            fig_pct = go.Figure(go.Scatter(
                x=hist_df["timestamp"], y=hist_df["change_pct"],
                fill="tozeroy",
                fillcolor="rgba(16,185,129,0.1)",
                line=dict(color="#10b981", width=2),
                name="Change %"
            ))
            fig_pct.add_hline(y=0, line_dash="dash", line_color="#6b7280")
            fig_pct.update_layout(title="📊 Change % Over Time",
                                   template="plotly_dark",
                                   plot_bgcolor="#0d1117", paper_bgcolor="#0d1117",
                                   height=250, margin=dict(t=40,b=20,l=20,r=10))
            st.plotly_chart(fig_pct, use_container_width=True)

    # Live tick table
    st.markdown("**📋 Live Tick Feed**")
    disp = hist_df.tail(20).copy()
    disp["time"]       = disp["timestamp"].dt.strftime("%H:%M:%S")
    disp["chg%"]       = disp["change_pct"].apply(lambda x: f"{'▲' if x>=0 else '▼'} {abs(x):.2f}%")
    disp["chg% style"] = disp["change_pct"].apply(lambda x: "🟢" if x >= 0 else "🔴")
    st.dataframe(
        disp[["time","price","open","high","low","volume","chg%"]].rename(
            columns={"time":"Time","price":"Price","open":"Open",
                     "high":"High","low":"Low","volume":"Volume","chg%":"Change%"}),
        use_container_width=True, height=320
    )

# ──────────────────────────────────────────────
# TAB 2 — YESTERDAY
# ──────────────────────────────────────────────
with tab_yest:
    st.markdown(f"#### 📆 {sym} — Yesterday ({yesterday_str})")

    if not daily_rows:
        st.warning("Could not load daily history. Check connection.")
    else:
        # Find yesterday row — market might be closed so fallback to last available
        yest = next((r for r in reversed(daily_rows) if r["date"] == yesterday_str), None)
        if yest is None:
            yest = daily_rows[-2] if len(daily_rows) >= 2 else daily_rows[-1]

        prev_day = next((r for r in reversed(daily_rows) if r["date"] < yest["date"]), None)

        chg_y   = round(yest["close"] - yest["open"], 4)
        pct_y   = round(chg_y / max(yest["open"], 0.001) * 100, 2)
        arr_y, cls_y = arrow_cls(chg_y)
        rng_y   = yest["high"] - yest["low"]

        y1,y2,y3,y4,y5 = st.columns(5)
        with y1:
            st.markdown(f"""<div class="kpi">
                <div class="kpi-val" style="color:#00f5ff">{cur_c} {fmt(yest['close'])}</div>
                <div class="kpi-label">📌 Closing Price</div>
                <div class="kpi-sub"><span class="{cls_y}">{arr_y} {abs(pct_y):.2f}% on day</span></div>
            </div>""", unsafe_allow_html=True)
        with y2:
            st.markdown(f"""<div class="kpi">
                <div class="kpi-val" style="color:#7b2fff">{cur_c} {fmt(yest['open'])}</div>
                <div class="kpi-label">🔔 Open</div>
                <div class="kpi-sub neutral">Date: {yest['date']}</div>
            </div>""", unsafe_allow_html=True)
        with y3:
            st.markdown(f"""<div class="kpi">
                <div class="kpi-val" style="color:#10b981">{cur_c} {fmt(yest['high'])}</div>
                <div class="kpi-label">📈 High</div>
                <div class="kpi-sub neutral">Low: {cur_c} {fmt(yest['low'])}</div>
            </div>""", unsafe_allow_html=True)
        with y4:
            st.markdown(f"""<div class="kpi">
                <div class="kpi-val" style="color:#f59e0b">{fmt(yest['volume'])}</div>
                <div class="kpi-label">📦 Volume</div>
                <div class="kpi-sub neutral">Total traded</div>
            </div>""", unsafe_allow_html=True)
        with y5:
            st.markdown(f"""<div class="kpi">
                <div class="kpi-val" style="color:#ff006e">{cur_c} {fmt(rng_y)}</div>
                <div class="kpi-label">↕️ Day Range</div>
                <div class="kpi-sub neutral">{fmt(yest['low'])} → {fmt(yest['high'])}</div>
            </div>""", unsafe_allow_html=True)

        yc1, yc2 = st.columns(2)
        with yc1:
            # OHLC bar
            fig_ohlc = go.Figure(go.Bar(
                x=["Open","High","Low","Close"],
                y=[yest["open"], yest["high"], yest["low"], yest["close"]],
                marker_color=["#7b2fff","#10b981","#ef4444","#00f5ff"],
                text=[f"{cur_c} {v:,.2f}" for v in [yest["open"],yest["high"],yest["low"],yest["close"]]],
                textposition="auto"
            ))
            fig_ohlc.update_layout(
                title=f"📊 {sym} Yesterday OHLC — {yest['date']}",
                template="plotly_dark",
                plot_bgcolor="#0d1117", paper_bgcolor="#0d1117",
                height=300, margin=dict(t=50,b=20,l=20,r=20)
            )
            st.plotly_chart(fig_ohlc, use_container_width=True)

        with yc2:
            # Last 7 days close line
            if len(daily_rows) >= 3:
                df_wk = pd.DataFrame(daily_rows[-10:])
                colors_d = ["#10b981" if df_wk["close"].iloc[i] >= df_wk["close"].iloc[i-1]
                            else "#ef4444" for i in range(len(df_wk))]
                fig_wk = go.Figure()
                fig_wk.add_trace(go.Bar(x=df_wk["date"], y=df_wk["close"],
                                         marker_color=colors_d, name="Close"))
                fig_wk.update_layout(
                    title="📅 Last 10 Days Closing Prices",
                    template="plotly_dark",
                    plot_bgcolor="#0d1117", paper_bgcolor="#0d1117",
                    height=300, margin=dict(t=50,b=20,l=20,r=20)
                )
                st.plotly_chart(fig_wk, use_container_width=True)

        # Daily history table
        st.markdown("**📋 Last 15 Trading Days**")
        df_hist_tbl = pd.DataFrame(daily_rows[-15:]).copy()
        df_hist_tbl["change"] = (df_hist_tbl["close"] - df_hist_tbl["open"]).round(4)
        df_hist_tbl["change%"] = ((df_hist_tbl["change"] / df_hist_tbl["open"]) * 100).round(2)
        df_hist_tbl["trend"]  = df_hist_tbl["change%"].apply(
            lambda x: f"🟢 ▲ {abs(x):.2f}%" if x >= 0 else f"🔴 ▼ {abs(x):.2f}%")
        st.dataframe(
            df_hist_tbl[["date","open","high","low","close","volume","trend"]].rename(
                columns={"date":"Date","open":"Open","high":"High","low":"Low",
                         "close":"Close","volume":"Volume","trend":"Trend"}),
            use_container_width=True, height=380
        )

# ──────────────────────────────────────────────
# TAB 3 — TOMORROW (ML PREDICTION)
# ──────────────────────────────────────────────
with tab_tom:
    st.markdown(f"#### 🔮 {sym} — Tomorrow Prediction ({tomorrow_str})")

    if st.session_state.yf_model is None:
        st.info(f"⏳ Model not trained yet. Collecting data... ({len(hist_df)}/15 ticks)"
                "\n\nClick **🔄 Refresh Now** a few more times to collect data.")
    elif not daily_rows:
        st.warning("Daily history not loaded. Check connection.")
    else:
        pred_tom = predict_tomorrow(hist_df, daily_rows)
        ta_yf    = st.session_state.yf_trained_at
        n_ticks  = len(hist_df)
        n_days   = len(daily_rows)
        rmse_v   = st.session_state.yf_train_rmse or 0

        if pred_tom:
            diff_tom  = pred_tom - cur
            pct_tom   = diff_tom / max(cur, 0.001) * 100
            arr_t, _  = arrow_cls(diff_tom)
            col_tom   = "#10b981" if diff_tom >= 0 else "#ef4444"
            sentiment = "🟢 BULLISH" if diff_tom > 0 else "🔴 BEARISH"

            # Big display box
            st.markdown(f"""
            <div class="pred-box">
                <div style="color:#6b7280;font-size:0.85rem;letter-spacing:2px;margin-bottom:8px">
                    🤖 ML PREDICTED CLOSING PRICE — TOMORROW ({tomorrow_str})
                </div>
                <div class="pred-val" style="color:{col_tom}">
                    {cur_c} {pred_tom:,.2f}
                </div>
                <div style="font-size:1.4rem;color:{col_tom};margin:12px 0;font-weight:700">
                    {arr_t} {cur_c} {abs(diff_tom):.2f} &nbsp;·&nbsp;
                    {arr_t} {abs(pct_tom):.2f}% &nbsp;·&nbsp; {sentiment}
                </div>
                <div style="color:#6b7280;font-size:0.8rem">
                    Model: XGBoost + Lag Features + Rolling Statistics &nbsp;·&nbsp;
                    Trained: {ta_yf.strftime('%H:%M:%S') if ta_yf else '—'} &nbsp;·&nbsp;
                    Training RMSE: {cur_c} {rmse_v:.4f} &nbsp;·&nbsp;
                    Based on: {n_ticks} live ticks + {n_days} daily bars
                </div>
            </div>""", unsafe_allow_html=True)

            # Confidence range using price std
            recent_closes = [r["close"] for r in daily_rows[-10:]]
            price_std     = float(np.std(recent_closes)) if len(recent_closes) >= 3 else abs(diff_tom)
            low_b   = round(pred_tom - price_std * 1.5, 4)
            high_b  = round(pred_tom + price_std * 1.5, 4)

            cb1,cb2,cb3,cb4 = st.columns(4)
            with cb1:
                st.markdown(f"""<div class="kpi">
                    <div class="kpi-val" style="color:#ef4444">{cur_c} {fmt(low_b)}</div>
                    <div class="kpi-label">📉 Lower Bound</div>
                    <div class="kpi-sub neutral">−1.5σ</div>
                </div>""", unsafe_allow_html=True)
            with cb2:
                st.markdown(f"""<div class="kpi">
                    <div class="kpi-val" style="color:{col_tom}">{cur_c} {fmt(pred_tom)}</div>
                    <div class="kpi-label">🎯 Target</div>
                    <div class="kpi-sub neutral">ML Best Estimate</div>
                </div>""", unsafe_allow_html=True)
            with cb3:
                st.markdown(f"""<div class="kpi">
                    <div class="kpi-val" style="color:#10b981">{cur_c} {fmt(high_b)}</div>
                    <div class="kpi-label">📈 Upper Bound</div>
                    <div class="kpi-sub neutral">+1.5σ</div>
                </div>""", unsafe_allow_html=True)
            with cb4:
                conf = max(0, min(100, round(100 - (rmse_v / max(cur, 0.001)) * 100, 1)))
                col_conf = "#10b981" if conf >= 70 else "#f59e0b" if conf >= 50 else "#ef4444"
                st.markdown(f"""<div class="kpi">
                    <div class="kpi-val" style="color:{col_conf}">{conf:.0f}%</div>
                    <div class="kpi-label">🎲 Confidence</div>
                    <div class="kpi-sub neutral">RMSE-based score</div>
                </div>""", unsafe_allow_html=True)

            # Prediction chart: past 5 days + tomorrow prediction
            if len(daily_rows) >= 3:
                last5 = daily_rows[-5:]
                labels = [r["date"] for r in last5] + [tomorrow_str]
                prices = [r["close"] for r in last5] + [None]
                pred_pt= [None] * len(last5) + [pred_tom]

                fig_tom = go.Figure()
                fig_tom.add_trace(go.Scatter(
                    x=labels[:-1], y=prices[:-1],
                    name="Historical Close",
                    mode="lines+markers",
                    line=dict(color="#00f5ff", width=3),
                    marker=dict(size=8)
                ))
                # Connect last historical to tomorrow prediction
                fig_tom.add_trace(go.Scatter(
                    x=[labels[-2], labels[-1]],
                    y=[prices[-2], pred_tom],
                    name="Prediction",
                    mode="lines+markers",
                    line=dict(color=col_tom, width=3, dash="dash"),
                    marker=dict(size=14, symbol="star",
                                color=col_tom, line=dict(width=2))
                ))
                # Confidence band shading
                fig_tom.add_trace(go.Scatter(
                    x=[labels[-1], labels[-1]],
                    y=[low_b, high_b],
                    mode="lines+markers",
                    line=dict(color=col_tom, width=1),
                    marker=dict(size=8, symbol="line-ew"),
                    name=f"Range (±1.5σ)"
                ))
                fig_tom.update_layout(
                    title=f"🔮 {sym} — Historical + Tomorrow Prediction",
                    template="plotly_dark",
                    plot_bgcolor="#0d1117", paper_bgcolor="#0d1117",
                    height=380, margin=dict(t=50,b=30,l=30,r=30),
                    xaxis=dict(gridcolor="#1f2937"),
                    yaxis=dict(gridcolor="#1f2937"),
                    legend=dict(orientation="h", y=1.15)
                )
                # Add band fill
                fig_tom.add_hrect(y0=low_b, y1=high_b,
                                   fillcolor=col_tom, opacity=0.05,
                                   layer="below", line_width=0)
                st.plotly_chart(fig_tom, use_container_width=True)

            st.caption(
                "⚠️ **Disclaimer:** This is an ML-based statistical prediction only — NOT financial advice. "
                "Stock prices are influenced by many unpredictable factors. "
                "Always consult a financial advisor before making investment decisions."
            )
        else:
            st.warning("Prediction failed. Try refreshing more data.")

# ══════════════════════════════════════════════════════════════════
# AUTO RERUN every 60s
# ══════════════════════════════════════════════════════════════════
last_rf2 = st.session_state.yf_last_refresh
if last_rf2 and (datetime.now() - last_rf2).total_seconds() >= refresh_interval:
    time.sleep(0.5)
    st.rerun()
