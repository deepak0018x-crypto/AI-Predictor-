# =====================================================
# AI PREDICTION PLATFORM — LIVE REAL-TIME EDITION
# Stock · Crypto · Weather · Sales · ML Auto-Predict
# + Persistent Prediction History (survives restarts)
# =====================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import requests
import os, json, zipfile, time
from io import StringIO, BytesIO
from datetime import datetime, timedelta
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_squared_error, accuracy_score
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from xgboost import XGBRegressor, XGBClassifier
from lightgbm import LGBMRegressor, LGBMClassifier
import warnings
warnings.filterwarnings("ignore")

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(page_title="AI Live Platform", page_icon="🔴", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;700;800&display=swap');
* { font-family: 'Syne', sans-serif; }
.stApp { background: #060810; }
h1 { font-weight:800; background: linear-gradient(90deg,#00f5ff,#7b2fff,#ff006e);
     -webkit-background-clip:text; -webkit-text-fill-color:transparent; font-size:2.4rem !important; }
h2,h3 { color:#e0e0ff !important; }
.live-badge { display:inline-flex; align-items:center; gap:6px; background:#ff006e22;
  color:#ff006e; border:1px solid #ff006e55; border-radius:20px;
  padding:4px 14px; font-size:0.78rem; font-weight:700; letter-spacing:1px; }
.live-dot { width:8px; height:8px; background:#ff006e; border-radius:50%;
  animation: pulse 1s infinite; display:inline-block; }
@keyframes pulse { 0%,100%{opacity:1;transform:scale(1)} 50%{opacity:0.4;transform:scale(1.3)} }
.kpi { background:linear-gradient(135deg,#0d1117,#111827); border:1px solid #1f2937;
  border-radius:14px; padding:20px; text-align:center; }
.kpi-val { font-size:1.9rem; font-weight:800; font-family:'Space Mono',monospace; }
.kpi-label { color:#6b7280; font-size:0.75rem; letter-spacing:1px; text-transform:uppercase; margin-top:4px; }
.kpi-sub { font-size:0.78rem; margin-top:5px; }
.card { background:#0d1117; border:1px solid #1f2937; border-radius:12px; padding:16px; margin:6px 0; }
.up { color:#10b981; } .down { color:#ef4444; } .neutral { color:#6b7280; }
.result-box { background:linear-gradient(135deg,#0d2137,#0a1628);
  border:2px solid #00f5ff; border-radius:16px; padding:24px; text-align:center; }
.result-val { color:#00f5ff; font-size:3rem; font-family:'Space Mono',monospace; font-weight:700; }
.ts { font-family:'Space Mono',monospace; color:#00f5ff; background:#00f5ff11;
  padding:3px 10px; border-radius:4px; font-size:0.78rem; }
div[data-testid="metric-container"] { background:#0d1117; border:1px solid #1f2937;
  border-radius:10px; padding:10px; }
.section-title { color:#e0e0ff; font-size:1.1rem; font-weight:700; margin:16px 0 10px 0;
  border-left:3px solid #00f5ff; padding-left:10px; }
.hist-card { border-radius:14px; padding:18px; margin:8px 0; }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════
# PERSISTENT PREDICTION HISTORY SYSTEM
# Saves to prediction_history.json — survives app restarts
# ══════════════════════════════════════════════
HISTORY_FILE = "prediction_history.json"

CATEGORY_CONFIG = {
    "Stock":   {"color":"#00f5ff", "icon":"📈"},
    "Crypto":  {"color":"#7b2fff", "icon":"💹"},
    "Weather": {"color":"#ff006e", "icon":"🌦️"},
    "Sales":   {"color":"#10b981", "icon":"💳"},
    "Sports":  {"color":"#f59e0b", "icon":"🏆"},
    "ML/AI":   {"color":"#06b6d4", "icon":"🤖"},
    "Oil":     {"color":"#f97316", "icon":"🛢️"},
    "Yahoo":   {"color":"#a855f7", "icon":"📊"},
}

def load_history():
    """Load all prediction records from JSON file"""
    try:
        if os.path.exists(HISTORY_FILE):
            with open(HISTORY_FILE, "r") as f:
                return json.load(f)
    except:
        pass
    return []

def save_history_file(records):
    """Save all records to JSON file"""
    try:
        with open(HISTORY_FILE, "w") as f:
            json.dump(records, f, indent=2, default=str)
    except Exception as e:
        pass

def save_prediction(category, dataset_name, model_name, inputs_dict,
                    prediction_value, prediction_label, extra_info=None):
    """
    Save a single prediction to history.
    category        : "Stock" | "Crypto" | "Weather" | "Sales" | "Sports" | "ML/AI" | "Oil" | "Yahoo"
    dataset_name    : name of the file/symbol (e.g. "AAPL", "titanic.csv")
    model_name      : e.g. "XGBoost", "LightGBM", "RandomForest", "DeepLearning"
    inputs_dict     : dict of input features used
    prediction_value: the numeric prediction result
    prediction_label: human-readable string (e.g. "$195.42", "32.1°C", "UP")
    extra_info      : optional dict with additional info (rmse, accuracy, etc.)
    """
    records = load_history()
    record = {
        "id":           len(records) + 1,
        "category":     category,
        "dataset_name": dataset_name,
        "model_name":   model_name,
        "inputs":       inputs_dict,
        "prediction_value": float(prediction_value) if prediction_value is not None else None,
        "prediction_label": str(prediction_label),
        "extra_info":   extra_info or {},
        "timestamp":    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "date":         datetime.now().strftime("%Y-%m-%d"),
        "time":         datetime.now().strftime("%H:%M:%S"),
        "day":          datetime.now().strftime("%A"),
    }
    records.insert(0, record)
    records = records[:1000]    # keep last 1000
    save_history_file(records)
    return record

# ─────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────
defaults = {
    "df_raw": None, "trained": False, "model_store": {},
    "scaler": None, "feature_cols": [], "problem_type": None,
    "best_model": None, "scores": {}, "preds": None,
    "y_test": None, "target_col": None, "label_encoders": {},
    "df_processed": None, "enable_fe": False, "y_le": None,
    "dl_n_out": 1,
    "live_history": {},
    "last_refresh": None,
    "weather_api_key": "",
    "stock_history": pd.DataFrame(),
    "crypto_history": pd.DataFrame(),
    "weather_history": pd.DataFrame(),
    "sales_history": pd.DataFrame(),
    "sports_history": pd.DataFrame(),
    "live_models": {},
    "live_scalers": {},
    "live_trained_at": {},
    "yf_symbol":       "AAPL",
    "yf_history":      pd.DataFrame(),
    "yf_model":        None,
    "yf_scaler":       None,
    "yf_feat_cols":    [],
    "yf_trained_at":   None,
    "yf_last_refresh": None,
    "yf_yesterday":    {},
    "yf_tomorrow_pred":{},
    "oil_type":        "WTI",
    "oil_history":     pd.DataFrame(),
    "oil_model":       None,
    "oil_scaler":      None,
    "oil_feat_cols":   [],
    "oil_trained_at":  None,
    "oil_train_rmse":  None,
    "oil_last_refresh":None,
    "oil_daily_cache": {},
    "show_inr":        False,
    "usd_inr_rate":    84.0,
    "inr_last_fetch":  None,
    "lstm_model":      None,
    "lstm_scaler":     None,
    "lstm_trained_at": None,
    "lstm_seq_len":    20,
    "lstm_train_rmse": None,
    "dataset_file_name": "",
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ─────────────────────────────────────────────
# HELPERS — General
# ─────────────────────────────────────────────
def fmt(n):
    try:
        n = float(n)
        if abs(n) >= 1_000_000: return f"{n/1_000_000:.2f}M"
        if abs(n) >= 1_000:     return f"{n/1_000:.2f}K"
        return f"{n:,.2f}"
    except: return str(n)

def fetch_usd_inr():
    try:
        url = "https://query1.finance.yahoo.com/v8/finance/chart/USDINR=X?interval=1m&range=1d"
        r   = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=6)
        rate = float(r.json()["chart"]["result"][0]["meta"]["regularMarketPrice"])
        if 75 < rate < 100:
            st.session_state.usd_inr_rate   = round(rate, 4)
            st.session_state.inr_last_fetch  = datetime.now()
            return rate
    except: pass
    return st.session_state.usd_inr_rate

def cv(val):
    try:
        v = float(val)
        return round(v * st.session_state.usd_inr_rate, 4) if st.session_state.show_inr else v
    except: return val

def csym():
    return "₹" if st.session_state.show_inr else "$"

def cfmt(val, dec=2):
    try:
        v = cv(float(val)); sym = csym()
        if abs(v) >= 1_000_000_000: return f"{sym}{v/1_000_000_000:.2f}B"
        if abs(v) >= 1_000_000:     return f"{sym}{v/1_000_000:.2f}M"
        if abs(v) >= 1_000:         return f"{sym}{v/1_000:.2f}K"
        return f"{sym}{v:,.{dec}f}"
    except: return str(val)

def delta_html(cur, prev):
    if prev == 0: return ""
    d = ((cur - prev) / abs(prev)) * 100
    cls = "up" if d > 0 else "down"
    arrow = "▲" if d > 0 else "▼"
    return f'<span class="{cls}">{arrow} {abs(d):.2f}%</span>'

def now_str(): return datetime.now().strftime("%H:%M:%S")

# ─────────────────────────────────────────────
# HELPERS — Live Data Fetchers
# ─────────────────────────────────────────────
def fetch_crypto(symbol="bitcoin"):
    try:
        url = (f"https://api.coingecko.com/api/v3/simple/price?ids={symbol}"
               f"&vs_currencies=usd&include_24hr_change=true&include_market_cap=true")
        r = requests.get(url, timeout=8); data = r.json()
        if symbol in data:
            return {"symbol": symbol.upper(), "price": data[symbol]["usd"],
                    "change_24h": data[symbol].get("usd_24h_change", 0),
                    "market_cap": data[symbol].get("usd_market_cap", 0),
                    "timestamp": datetime.now()}
    except: pass
    return None

def fetch_stock(symbol="AAPL"):
    try:
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?interval=1m&range=1d"
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=8)
        result = r.json()["chart"]["result"][0]; meta = result["meta"]
        return {"symbol": symbol, "price": meta.get("regularMarketPrice", 0),
                "open": meta.get("regularMarketOpen", 0),
                "high": meta.get("regularMarketDayHigh", 0),
                "low":  meta.get("regularMarketDayLow", 0),
                "volume": meta.get("regularMarketVolume", 0),
                "prev_close": meta.get("previousClose", 0),
                "timestamp": datetime.now()}
    except: pass
    return None

def fetch_weather(city="Chennai", api_key=""):
    if not api_key:
        base_temp = {"Chennai":32,"Mumbai":30,"Delhi":28,"Bangalore":25}.get(city, 27)
        return {"city": city,
                "temp": round(base_temp + np.random.uniform(-2, 2), 1),
                "feels_like": round(base_temp + np.random.uniform(-3, 1), 1),
                "humidity": int(np.random.uniform(60, 90)),
                "wind_speed": round(np.random.uniform(2, 15), 1),
                "description": np.random.choice(["Clear sky","Partly cloudy","Haze","Light rain"]),
                "timestamp": datetime.now(), "simulated": True}
    try:
        url = f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={api_key}&units=metric"
        r = requests.get(url, timeout=8); d = r.json()
        return {"city": city, "temp": d["main"]["temp"],
                "feels_like": d["main"]["feels_like"],
                "humidity": d["main"]["humidity"],
                "wind_speed": d["wind"]["speed"],
                "description": d["weather"][0]["description"].title(),
                "timestamp": datetime.now(), "simulated": False}
    except: pass
    return None

def generate_sales_tick():
    categories = ["Electronics","Clothing","Food","Books","Sports"]
    regions    = ["North","South","East","West","Central"]
    return {"timestamp": datetime.now(),
            "amount":    round(np.random.exponential(1500) + 100, 2),
            "quantity":  int(np.random.randint(1, 20)),
            "category":  np.random.choice(categories),
            "region":    np.random.choice(regions),
            "discount":  round(np.random.uniform(0, 0.3), 2),
            "profit":    round(np.random.uniform(50, 800), 2),
            "customer_id": int(np.random.randint(1000, 9999))}

def generate_sports_tick():
    teams = [("CSK","MI"),("RCB","KKR"),("MI","DC"),("SRH","RR"),
             ("ManUtd","Liverpool"),("Arsenal","Chelsea"),("Lakers","Bulls")]
    team_a, team_b = teams[np.random.randint(len(teams))]
    sport = np.random.choice(["Cricket","Football","Basketball"])
    max_s = 200 if sport=="Cricket" else 5 if sport=="Football" else 120
    return {"timestamp": datetime.now(), "sport": sport,
            "team_a": team_a, "team_b": team_b,
            "score_a": int(np.random.randint(0, max_s)),
            "score_b": int(np.random.randint(0, max_s)),
            "possession_a": round(np.random.uniform(35, 65), 1),
            "shots_a": int(np.random.randint(1, 20)),
            "shots_b": int(np.random.randint(1, 20)),
            "win_prob_a": round(np.random.uniform(0.1, 0.9), 2)}

# ─────────────────────────────────────────────
# DEDICATED LIVE MODEL SYSTEM
# ─────────────────────────────────────────────
LIVE_MODEL_CONFIG = {
    "stock":   {"target":"price",      "features":["open","high","low","volume","prev_close"],
                "label":"Next Stock Price","unit":"$","color":"#00f5ff"},
    "crypto":  {"target":"price",      "features":["change_24h","market_cap"],
                "label":"Next Crypto Price","unit":"$","color":"#7b2fff"},
    "weather": {"target":"temp",       "features":["humidity","wind_speed","feels_like"],
                "label":"Predicted Temperature","unit":"°C","color":"#ff006e"},
    "sports":  {"target":"win_prob_a", "features":["score_a","score_b","possession_a","shots_a","shots_b"],
                "label":"Win Probability Team A","unit":"","color":"#f59e0b"},
    "sales":   {"target":"profit",     "features":["amount","quantity","discount"],
                "label":"Predicted Profit","unit":"₹","color":"#10b981"},
}

def train_dedicated_model(data_key, min_rows=10):
    cfg = LIVE_MODEL_CONFIG.get(data_key)
    if not cfg: return False
    df = st.session_state.get(f"{data_key}_history", pd.DataFrame()).copy()
    if len(df) < min_rows: return False
    target = cfg["target"]
    feat_cols = [c for c in cfg["features"] if c in df.columns]
    if target not in df.columns or not feat_cols: return False
    try:
        for col in feat_cols:
            df[f"{col}_lag1"] = df[col].shift(1)
            df[f"{col}_lag2"] = df[col].shift(2)
        df["target_next"] = df[target].shift(-1)
        le_map = {}
        for c in df.select_dtypes(include="object").columns:
            le = LabelEncoder(); df[c] = le.fit_transform(df[c].astype(str)); le_map[c] = le
        df = df.dropna()
        if len(df) < 5: return False
        all_feat = feat_cols + [f"{c}_lag1" for c in feat_cols] + [f"{c}_lag2" for c in feat_cols]
        all_feat = [c for c in all_feat if c in df.columns]
        X = df[all_feat]; y = df["target_next"]
        sc = StandardScaler(); Xs = sc.fit_transform(X)
        model = XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.08,
                             subsample=0.8, colsample_bytree=0.8,
                             random_state=42, verbosity=0, tree_method="hist", n_jobs=-1)
        model.fit(Xs, y)
        for key, obj in [("live_models",model),("live_scalers",sc),
                         ("live_feat_cols",all_feat),("live_le_maps",le_map),
                         ("live_trained_at",datetime.now())]:
            if key not in st.session_state: st.session_state[key] = {}
            st.session_state[key][data_key] = obj
        return True
    except: return False

def predict_dedicated(data_key, current_row_dict, prev_row_dict=None, prev2_row_dict=None):
    if "live_models" not in st.session_state or data_key not in st.session_state.live_models:
        return None, "Model not ready — collecting data..."
    cfg       = LIVE_MODEL_CONFIG[data_key]
    feat_cols = cfg["features"]
    all_feat  = st.session_state.live_feat_cols.get(data_key, [])
    sc        = st.session_state.live_scalers[data_key]
    model     = st.session_state.live_models[data_key]
    le_map    = st.session_state.live_le_maps.get(data_key, {})
    try:
        row   = {}
        prev  = prev_row_dict  or current_row_dict
        prev2 = prev2_row_dict or prev_row_dict or current_row_dict
        for col in feat_cols:
            row[col]           = current_row_dict.get(col, 0)
            row[f"{col}_lag1"] = prev.get(col, 0)
            row[f"{col}_lag2"] = prev2.get(col, 0)
        inp = pd.DataFrame([row])
        for c in inp.select_dtypes(include="object").columns:
            if c in le_map:
                val = inp[c].values[0]
                inp[c] = le_map[c].transform([val if val in le_map[c].classes_ else le_map[c].classes_[0]])
            else: inp[c] = 0
        for c in all_feat:
            if c not in inp.columns: inp[c] = 0
        inp = inp[all_feat].fillna(0)
        result = model.predict(sc.transform(inp))[0]
        return round(float(result), 4), None
    except Exception as e: return None, str(e)

def pred_box(label, value, trained_at=None, color="#00f5ff", accuracy=None):
    acc_str = f" | {accuracy}" if accuracy else ""
    ta = f"Trained {trained_at.strftime('%H:%M:%S')}" if trained_at else "Dedicated XGBoost"
    return f"""<div class="result-box" style="margin:8px 0">
        <div style="color:#888;font-size:0.82rem">{label}</div>
        <div class="result-val" style="color:{color}">{value}</div>
        <div style="color:#7b2fff;font-size:0.8rem">{ta}{acc_str}</div>
    </div>"""

def retrain_button(data_key, hist_key, min_rows=10):
    df = st.session_state.get(hist_key, pd.DataFrame()); n = len(df)
    col1, col2 = st.columns([3, 1])
    with col1:
        if data_key in st.session_state.get("live_models", {}):
            ta = st.session_state.live_trained_at.get(data_key)
            st.success(f"✅ Model ready | {n} pts | {ta.strftime('%H:%M:%S') if ta else ''}")
        else:
            st.info(f"⏳ Need {min_rows} pts — have {n}")
    with col2:
        if n >= min_rows:
            if st.button("🔁 Retrain", key=f"retrain_{data_key}", use_container_width=True):
                ok = train_dedicated_model(data_key, min_rows=min_rows)
                st.success("Retrained!" if ok else "Failed"); st.rerun()
    if n >= min_rows and data_key not in st.session_state.get("live_models", {}):
        train_dedicated_model(data_key, min_rows=min_rows)

def append_history(key, new_row, max_len=60):
    df = st.session_state[key]
    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    if len(df) > max_len: df = df.tail(max_len).reset_index(drop=True)
    st.session_state[key] = df; return df

# ─────────────────────────────────────────────
# HELPERS — ML
# ─────────────────────────────────────────────
def clean(df):
    df = df.drop_duplicates()
    for c in df.columns:
        if df[c].dtype == "object":
            df[c] = df[c].fillna(df[c].mode()[0] if not df[c].mode().empty else "Unknown")
        else: df[c] = df[c].fillna(df[c].median())
    return df

def encode(df):
    les = {}
    for c in df.select_dtypes(include="object").columns:
        le = LabelEncoder(); df[c] = le.fit_transform(df[c].astype(str)); les[c] = le
    return df, les

def detect_type(series):
    if not pd.api.types.is_numeric_dtype(series): return "classification"
    if series.nunique() <= 2: return "classification"
    if pd.api.types.is_float_dtype(series): return "regression"
    return "regression" if series.nunique()/len(series) > 0.05 else "classification"

# ─────────────────────────────────────────────
# PYTORCH DEEP LEARNING
# ─────────────────────────────────────────────
if TORCH_AVAILABLE:
    class FastNet(nn.Module):
        def __init__(self, n_in, n_out, is_clf):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(n_in,128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.2),
                nn.Linear(128, 64), nn.BatchNorm1d(64),  nn.ReLU(), nn.Dropout(0.2),
                nn.Linear(64, 32),  nn.ReLU(), nn.Linear(32, n_out))
            self.is_clf = is_clf; self.n_out = n_out
        def forward(self, x):
            out = self.net(x)
            if self.is_clf and self.n_out == 1: return torch.sigmoid(out)
            return out

    def train_pytorch(Xtr, ytr, pt, epochs=15, batch_size=256):
        device = torch.device("cpu"); n_in = Xtr.shape[1]
        is_clf = (pt == "classification")
        X_t = torch.FloatTensor(Xtr).to(device)
        if is_clf:
            classes = np.unique(ytr)
            n_out   = 1 if len(classes) == 2 else len(classes)
            y_t     = torch.FloatTensor(ytr.astype(float)).unsqueeze(1).to(device) if n_out==1 \
                      else torch.LongTensor(ytr.astype(int)).to(device)
            loss_fn = nn.BCELoss() if n_out == 1 else nn.CrossEntropyLoss()
        else:
            n_out   = 1
            y_t     = torch.FloatTensor(ytr.astype(float)).unsqueeze(1).to(device)
            loss_fn = nn.MSELoss()
        dataset = TensorDataset(X_t, y_t)
        loader  = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        model   = FastNet(n_in, n_out, is_clf).to(device)
        opt     = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=5, gamma=0.5)
        model.train()
        for epoch in range(epochs):
            for xb, yb in loader:
                opt.zero_grad(); loss_fn(model(xb), yb).backward(); opt.step()
            scheduler.step()
        return model, n_out

    def predict_pytorch(model, Xte, pt, n_out):
        model.eval()
        with torch.no_grad():
            out = model(torch.FloatTensor(Xte)).numpy()
        if pt == "regression": return out.flatten()
        return (out.flatten() > 0.5).astype(int) if n_out == 1 else np.argmax(out, axis=1)

def get_kaggle_creds():
    p = os.path.expanduser("~/.kaggle/kaggle.json")
    if os.path.exists(p):
        with open(p) as f: c = json.load(f)
        return c.get("username"), c.get("key")
    return None, None

def load_kaggle(ref):
    u, k = get_kaggle_creds()
    if not u: return None, "kaggle.json not found"
    try:
        r = requests.get(f"https://www.kaggle.com/api/v1/datasets/download/{ref}",
                         auth=(u,k), stream=True, timeout=120)
        if r.status_code != 200: return None, f"HTTP {r.status_code}"
        zf   = zipfile.ZipFile(BytesIO(r.content))
        csvs = sorted([f for f in zf.namelist() if f.endswith(".csv")],
                      key=lambda f: zf.getinfo(f).file_size, reverse=True)
        if not csvs: return None, "No CSV in dataset"
        with zf.open(csvs[0]) as f: df = pd.read_csv(f)
        return df, f"Loaded `{csvs[0]}` — {df.shape[0]:,} rows x {df.shape[1]} cols"
    except Exception as e: return None, str(e)

def parse_kaggle_url(url):
    url = url.strip().rstrip("/")
    if "kaggle.com/datasets/" in url:
        p = url.split("kaggle.com/datasets/")[-1].split("/")
        if len(p) >= 2: return f"{p[0]}/{p[1]}"
    return None

# ══════════════════════════════════════════════════════
# YAHOO FINANCE HELPERS
# ══════════════════════════════════════════════════════
def fetch_yf_live(symbol):
    try:
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?interval=1m&range=1d"
        r = requests.get(url, headers={"User-Agent":"Mozilla/5.0"}, timeout=8)
        d = r.json()["chart"]["result"][0]; meta = d["meta"]
        price = meta.get("regularMarketPrice", 0)
        return {"timestamp": datetime.now(), "symbol": symbol, "price": price,
                "open": meta.get("regularMarketOpen", price),
                "high": meta.get("regularMarketDayHigh", price),
                "low":  meta.get("regularMarketDayLow", price),
                "prev_close": meta.get("previousClose", price),
                "volume": meta.get("regularMarketVolume", 0),
                "market_cap": meta.get("marketCap", 0),
                "change": round(price - meta.get("previousClose", price), 4),
                "change_pct": round((price - meta.get("previousClose", price)) /
                                    max(meta.get("previousClose",1),1)*100, 4),
                "52w_high": meta.get("fiftyTwoWeekHigh", 0),
                "52w_low":  meta.get("fiftyTwoWeekLow", 0),
                "currency": meta.get("currency","USD"),
                "exchange": meta.get("exchangeName","")}
    except: return None

def fetch_yf_daily(symbol, days=5):
    try:
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?interval=1d&range={days}d"
        r = requests.get(url, headers={"User-Agent":"Mozilla/5.0"}, timeout=8)
        d = r.json()["chart"]["result"][0]
        ts = d.get("timestamp",[]); q = d["indicators"]["quote"][0]
        return [{"date": datetime.fromtimestamp(t).strftime("%Y-%m-%d"),
                 "open": round(q["open"][i] or 0,4), "high": round(q["high"][i] or 0,4),
                 "low":  round(q["low"][i]  or 0,4), "close": round(q["close"][i] or 0,4),
                 "volume": int(q["volume"][i] or 0)} for i,t in enumerate(ts)]
    except: return []

def train_yf_model(hist_df):
    if len(hist_df) < 12: return False
    try:
        df = hist_df.copy()
        feats = [c for c in ["open","high","low","volume","prev_close","change_pct"] if c in df.columns]
        df["price_ma5"]  = df["price"].rolling(5, min_periods=1).mean()
        df["price_std5"] = df["price"].rolling(5, min_periods=1).std().fillna(0)
        df["vol_ma5"]    = df["volume"].rolling(5, min_periods=1).mean() if "volume" in df.columns else 0
        for f in feats:
            for l in [1,2,3]: df[f"{f}_lag{l}"] = df[f].shift(l)
        df["target"] = df["price"].shift(-1)
        df = df.dropna()
        all_feats = feats + ["price_ma5","price_std5","vol_ma5"] + \
                    [f"{f}_lag{l}" for f in feats for l in [1,2,3]]
        all_feats = [c for c in all_feats if c in df.columns]
        X = df[all_feats]; y = df["target"]
        sc = StandardScaler(); Xs = sc.fit_transform(X)
        model = XGBRegressor(n_estimators=120, max_depth=4, learning_rate=0.06,
                             subsample=0.85, colsample_bytree=0.8,
                             random_state=42, verbosity=0, tree_method="hist", n_jobs=-1)
        model.fit(Xs, y)
        st.session_state.yf_model     = model
        st.session_state.yf_scaler    = sc
        st.session_state.yf_feat_cols = all_feats
        st.session_state.yf_trained_at= datetime.now()
        return True
    except: return False

def predict_yf_next(hist_df):
    if st.session_state.yf_model is None or len(hist_df) < 4: return None
    try:
        df = hist_df.copy()
        feats = [c for c in ["open","high","low","volume","prev_close","change_pct"] if c in df.columns]
        df["price_ma5"]  = df["price"].rolling(5, min_periods=1).mean()
        df["price_std5"] = df["price"].rolling(5, min_periods=1).std().fillna(0)
        df["vol_ma5"]    = df["volume"].rolling(5, min_periods=1).mean() if "volume" in df.columns else 0
        for f in feats:
            for l in [1,2,3]: df[f"{f}_lag{l}"] = df[f].shift(l)
        row = df.iloc[-1]; all_feats = st.session_state.yf_feat_cols
        inp = pd.DataFrame([{c: row.get(c,0) for c in all_feats}]).fillna(0)
        return round(float(st.session_state.yf_model.predict(
            st.session_state.yf_scaler.transform(inp))[0]), 4)
    except: return None

def predict_yf_tomorrow(hist_df, daily_rows):
    if st.session_state.yf_model is None or len(daily_rows) < 3: return None
    try:
        last = daily_rows[-1]; prev = daily_rows[-2] if len(daily_rows)>1 else last
        pr2  = daily_rows[-3] if len(daily_rows)>2 else prev
        inp_dict = {
            "open":last["open"],"high":last["high"],"low":last["low"],
            "volume":last["volume"],"prev_close":prev["close"],
            "change_pct":round((last["close"]-prev["close"])/max(prev["close"],1)*100,4),
            "open_lag1":prev["open"],"high_lag1":prev["high"],"low_lag1":prev["low"],
            "volume_lag1":prev["volume"],"prev_close_lag1":pr2["close"],
            "change_pct_lag1":round((prev["close"]-pr2["close"])/max(pr2["close"],1)*100,4),
            "open_lag2":pr2["open"],"high_lag2":pr2["high"],"low_lag2":pr2["low"],
            "volume_lag2":pr2["volume"],"prev_close_lag2":pr2["close"],"change_pct_lag2":0,
            "open_lag3":pr2["open"],"high_lag3":pr2["high"],"low_lag3":pr2["low"],
            "volume_lag3":pr2["volume"],"prev_close_lag3":pr2["close"],"change_pct_lag3":0,
            "price_ma5":np.mean([r["close"] for r in daily_rows[-5:]]),
            "price_std5":float(np.std([r["close"] for r in daily_rows[-5:]])),
            "vol_ma5":np.mean([r["volume"] for r in daily_rows[-5:]]),
        }
        all_feats = st.session_state.yf_feat_cols
        inp = pd.DataFrame([{c:inp_dict.get(c,0) for c in all_feats}]).fillna(0)
        return round(float(st.session_state.yf_model.predict(
            st.session_state.yf_scaler.transform(inp))[0]), 4)
    except: return None

# ══════════════════════════════════════════════
# CRUDE OIL HELPERS
# ══════════════════════════════════════════════
OIL_SYMBOLS = {"WTI":"CL=F","Brent":"BZ=F","Natural Gas":"NG=F","Heating Oil":"HO=F"}

def _calc_rsi(series, period=14):
    delta = series.diff()
    gain  = delta.clip(lower=0).rolling(period, min_periods=1).mean()
    loss  = (-delta.clip(upper=0)).rolling(period, min_periods=1).mean()
    return 100 - (100 / (1 + gain / (loss + 1e-9)))

def _calc_macd(series):
    ema12 = series.ewm(span=12, adjust=False).mean()
    ema26 = series.ewm(span=26, adjust=False).mean()
    macd  = ema12 - ema26; sig = macd.ewm(span=9, adjust=False).mean()
    return macd, sig, macd - sig

def _calc_bb(series, period=10):
    ma = series.rolling(period, min_periods=1).mean()
    sd = series.rolling(period, min_periods=1).std().fillna(0)
    return ma+2*sd, ma, ma-2*sd

def _calc_atr(df, period=5):
    if "high" not in df.columns: return pd.Series(0, index=df.index)
    h_l  = df["high"]-df["low"]
    h_pc = (df["high"]-df["price"].shift(1)).abs()
    l_pc = (df["low"] -df["price"].shift(1)).abs()
    tr   = pd.concat([h_l,h_pc,l_pc], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=1).mean()

def _build_oil_features(df):
    d = df.copy().reset_index(drop=True)
    base = [c for c in ["open","high","low","volume","prev_close","change_pct"] if c in d.columns]
    d["ma5"]=d["price"].rolling(5,min_periods=1).mean()
    d["ma10"]=d["price"].rolling(10,min_periods=1).mean()
    d["ma20"]=d["price"].rolling(20,min_periods=1).mean()
    d["ema5"]=d["price"].ewm(span=5,adjust=False).mean()
    d["ema10"]=d["price"].ewm(span=10,adjust=False).mean()
    d["std5"]=d["price"].rolling(5,min_periods=1).std().fillna(0)
    d["std10"]=d["price"].rolling(10,min_periods=1).std().fillna(0)
    d["atr5"]=_calc_atr(d,5)
    bb_u,bb_m,bb_l=_calc_bb(d["price"],10)
    d["bb_upper"]=bb_u; d["bb_mid"]=bb_m; d["bb_lower"]=bb_l
    d["bb_width"]=bb_u-bb_l; d["bb_pos"]=(d["price"]-bb_l)/(bb_u-bb_l+1e-9)
    d["rsi14"]=_calc_rsi(d["price"],14); d["rsi7"]=_calc_rsi(d["price"],7)
    macd,sig,hist_m=_calc_macd(d["price"])
    d["macd"]=macd; d["macd_signal"]=sig; d["macd_hist"]=hist_m
    d["return1"]=d["price"].pct_change(1).fillna(0)
    d["return3"]=d["price"].pct_change(3).fillna(0)
    d["return5"]=d["price"].pct_change(5).fillna(0)
    d["mom3"]=d["price"]-d["price"].shift(3).fillna(d["price"])
    d["mom5"]=d["price"]-d["price"].shift(5).fillna(d["price"])
    d["mom10"]=d["price"]-d["price"].shift(10).fillna(d["price"])
    d["hl_ratio"]=(d["high"]-d["low"])/(d["price"]+1e-9) if "high" in d.columns else 0
    d["close_pos"]=((d["price"]-d["low"])/(d["high"]-d["low"]+1e-9) if "high" in d.columns else 0.5)
    if "volume" in d.columns:
        d["vol_ma5"]=d["volume"].rolling(5,min_periods=1).mean()
        d["vol_ma10"]=d["volume"].rolling(10,min_periods=1).mean()
        d["vol_ratio"]=d["volume"]/(d["vol_ma5"]+1)
    for f in base:
        for lag in [1,2,3,5]: d[f"{f}_lag{lag}"]=d[f].shift(lag)
    all_feats=(base+["ma5","ma10","ma20","ema5","ema10","std5","std10","atr5",
                     "bb_upper","bb_mid","bb_lower","bb_width","bb_pos",
                     "rsi14","rsi7","macd","macd_signal","macd_hist",
                     "return1","return3","return5","mom3","mom5","mom10",
                     "hl_ratio","close_pos","vol_ma5","vol_ma10","vol_ratio"]+
               [f"{f}_lag{lag}" for f in base for lag in [1,2,3,5]])
    all_feats=[c for c in all_feats if c in d.columns]
    return d, all_feats

def _train_oil_ensemble(hist_df):
    if len(hist_df) < 20: return False
    try:
        d, all_feats = _build_oil_features(hist_df)
        d["target"]=d["price"].shift(-1); d=d.dropna()
        if len(d) < 15: return False
        X=d[all_feats]; y=d["target"]
        sc=StandardScaler(); Xs=sc.fit_transform(X)
        xgb=XGBRegressor(n_estimators=200,max_depth=4,learning_rate=0.05,
                         subsample=0.8,colsample_bytree=0.75,min_child_weight=3,
                         random_state=42,verbosity=0,tree_method="hist",n_jobs=-1)
        xgb.fit(Xs,y)
        lgb=LGBMRegressor(n_estimators=200,max_depth=4,learning_rate=0.05,
                          subsample=0.8,colsample_bytree=0.75,min_child_samples=5,
                          random_state=42,verbose=-1,n_jobs=-1)
        lgb.fit(Xs,y)
        rf=RandomForestRegressor(n_estimators=100,max_depth=6,
                                 min_samples_leaf=3,random_state=42,n_jobs=-1)
        rf.fit(Xs,y)
        rmse_xgb=np.sqrt(mean_squared_error(y,xgb.predict(Xs)))
        rmse_lgb=np.sqrt(mean_squared_error(y,lgb.predict(Xs)))
        rmse_rf =np.sqrt(mean_squared_error(y,rf.predict(Xs)))
        w_xgb=1/max(rmse_xgb,1e-6); w_lgb=1/max(rmse_lgb,1e-6); w_rf=1/max(rmse_rf,1e-6)
        total_w=w_xgb+w_lgb+w_rf
        ens=(xgb.predict(Xs)*w_xgb+lgb.predict(Xs)*w_lgb+rf.predict(Xs)*w_rf)/total_w
        rmse_ens=round(float(np.sqrt(mean_squared_error(y,ens))),4)
        st.session_state.oil_model={"xgb":xgb,"lgb":lgb,"rf":rf,
                                     "w_xgb":w_xgb,"w_lgb":w_lgb,"w_rf":w_rf,"total_w":total_w}
        st.session_state.oil_scaler=sc; st.session_state.oil_feat_cols=all_feats
        st.session_state.oil_trained_at=datetime.now(); st.session_state.oil_train_rmse=rmse_ens
        return True
    except: return False

def _predict_oil_next(hist_df):
    if st.session_state.oil_model is None: return None
    try:
        d,_=_build_oil_features(hist_df); row=d.iloc[-1]
        inp=pd.DataFrame([{c:row.get(c,0) for c in st.session_state.oil_feat_cols}]).fillna(0)
        inp_sc=st.session_state.oil_scaler.transform(inp); m=st.session_state.oil_model
        pred=(m["xgb"].predict(inp_sc)*m["w_xgb"]+m["lgb"].predict(inp_sc)*m["w_lgb"]+
              m["rf"].predict(inp_sc)*m["w_rf"])/m["total_w"]
        return round(float(pred[0]),4)
    except: return None

def _predict_oil_tomorrow(hist_df, daily_rows):
    if st.session_state.oil_model is None or len(daily_rows)<10: return None
    try:
        df_d=pd.DataFrame(daily_rows).copy().rename(columns={"close":"price"})
        df_d["prev_close"]=df_d["price"].shift(1).fillna(df_d["price"])
        df_d["change_pct"]=((df_d["price"]-df_d["prev_close"])/
                             df_d["prev_close"].replace(0,np.nan)*100).fillna(0)
        d,all_feats=_build_oil_features(df_d); row=d.iloc[-1]
        inp=pd.DataFrame([{c:row.get(c,0) for c in st.session_state.oil_feat_cols}]).fillna(0)
        inp_sc=st.session_state.oil_scaler.transform(inp); m=st.session_state.oil_model
        pred=(m["xgb"].predict(inp_sc)*m["w_xgb"]+m["lgb"].predict(inp_sc)*m["w_lgb"]+
              m["rf"].predict(inp_sc)*m["w_rf"])/m["total_w"]
        return round(float(pred[0]),4)
    except: return None

def _oil_batch_predict(hist_df):
    if st.session_state.oil_model is None: return []
    try:
        d,all_feats=_build_oil_features(hist_df); d["target"]=d["price"].shift(-1)
        d=d.dropna(subset=["target"])
        if len(d)==0: return []
        inp_sc=st.session_state.oil_scaler.transform(d[all_feats].fillna(0))
        m=st.session_state.oil_model
        preds=(m["xgb"].predict(inp_sc)*m["w_xgb"]+m["lgb"].predict(inp_sc)*m["w_lgb"]+
               m["rf"].predict(inp_sc)*m["w_rf"])/m["total_w"]
        return list(preds.round(4))
    except: return []

# LSTM
def _make_sequences(arr, seq_len):
    X, y = [], []
    for i in range(len(arr)-seq_len):
        X.append(arr[i:i+seq_len]); y.append(arr[i+seq_len])
    return np.array(X), np.array(y)

def train_lstm(price_series, seq_len=20):
    if not TORCH_AVAILABLE: return False, "PyTorch not installed"
    if len(price_series) < seq_len+10: return False, f"Need {seq_len+10}+ pts"
    try:
        arr = np.array(price_series, dtype=np.float32).reshape(-1,1)
        sc  = StandardScaler(); arr_sc = sc.fit_transform(arr).flatten()
        X, y = _make_sequences(arr_sc, seq_len)
        X_t  = torch.FloatTensor(X).unsqueeze(-1); y_t = torch.FloatTensor(y)
        class LSTMNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.lstm1 = nn.LSTM(1,64,num_layers=2,batch_first=True,dropout=0.2)
                self.fc1=nn.Linear(64,32); self.relu=nn.ReLU()
                self.drop=nn.Dropout(0.1); self.fc2=nn.Linear(32,1)
            def forward(self, x):
                out,_ = self.lstm1(x)
                return self.fc2(self.drop(self.relu(self.fc1(out[:,-1,:])))).squeeze(-1)
        model=LSTMNet(); opt=torch.optim.Adam(model.parameters(),lr=0.001); loss_fn=nn.MSELoss()
        loader=DataLoader(TensorDataset(X_t,y_t), batch_size=16, shuffle=True)
        model.train()
        for epoch in range(60):
            for xb,yb in loader:
                opt.zero_grad(); loss_fn(model(xb),yb).backward(); opt.step()
        model.eval()
        with torch.no_grad(): preds=model(X_t).numpy()
        preds_inv=sc.inverse_transform(preds.reshape(-1,1)).flatten()
        y_inv=sc.inverse_transform(y.reshape(-1,1)).flatten()
        rmse=round(float(np.sqrt(mean_squared_error(y_inv,preds_inv))),4)
        st.session_state.lstm_model=(model,seq_len)
        st.session_state.lstm_scaler=sc
        st.session_state.lstm_trained_at=datetime.now()
        st.session_state.lstm_train_rmse=rmse
        return True, rmse
    except Exception as e: return False, str(e)

def predict_lstm(price_series):
    if st.session_state.lstm_model is None or not TORCH_AVAILABLE: return None
    try:
        model, seq_len = st.session_state.lstm_model; sc=st.session_state.lstm_scaler
        arr = np.array(price_series[-seq_len:], dtype=np.float32).reshape(-1,1)
        arr_sc = sc.transform(arr).flatten()
        X_t = torch.FloatTensor(arr_sc).unsqueeze(0).unsqueeze(-1)
        model.eval()
        with torch.no_grad(): pred_sc=model(X_t).item()
        return round(float(sc.inverse_transform([[pred_sc]])[0][0]),4)
    except: return None

# ══════════════════════════════════════════════════════════════════
# NAVIGATION
# ══════════════════════════════════════════════════════════════════
st.markdown("# 🔴 AI Live Prediction Platform")
col_title, col_badge, col_time = st.columns([4,1,1])
with col_badge:
    st.markdown('<div class="live-badge"><span class="live-dot"></span>LIVE</div>', unsafe_allow_html=True)
with col_time:
    st.markdown(f'<span class="ts">🕐 {datetime.now().strftime("%H:%M:%S")}</span>', unsafe_allow_html=True)

page = st.radio("",
    ["🤖 AI Predict","📊 Dashboard","🔴 Live Data","🌦️ Weather",
     "💹 Stock & Crypto","📈 Yahoo Finance","🛢️ Crude Oil","📚 Prediction History"],
    horizontal=True, label_visibility="collapsed")
st.divider()

# ══════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    test_size = st.slider("Test Split", 0.1, 0.4, 0.2, 0.05)
    max_rows  = st.select_slider("Max Rows", [5000,10000,20000,50000], value=20000)
    enable_fe = st.toggle("Feature Engineering", value=False)
    st.divider()

    st.markdown("### 💱 Currency")
    show_inr_toggle = st.toggle("Show prices in INR (₹)", value=st.session_state.show_inr)
    if show_inr_toggle != st.session_state.show_inr: st.session_state.show_inr = show_inr_toggle
    if st.session_state.show_inr:
        last_inr_fetch = st.session_state.inr_last_fetch
        if last_inr_fetch is None or (datetime.now()-last_inr_fetch).total_seconds()>300:
            rate_live = fetch_usd_inr()
        else: rate_live = st.session_state.usd_inr_rate
        rate_col1, rate_col2 = st.columns([2,1])
        with rate_col1:
            manual_rate = st.number_input("1 USD = ₹", min_value=60.0, max_value=120.0,
                                           value=float(rate_live), step=0.01, format="%.4f")
            if abs(manual_rate - st.session_state.usd_inr_rate) > 0.001:
                st.session_state.usd_inr_rate = manual_rate
        with rate_col2:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("🔄", help="Refresh live rate", use_container_width=True):
                r=fetch_usd_inr(); st.success(f"₹{r:.2f}"); st.rerun()
        st.caption(f"Live rate: **₹{st.session_state.usd_inr_rate:.2f}**")
    st.divider()

    st.markdown("### 🌦️ Weather API Key")
    weather_key = st.text_input("OpenWeatherMap API Key",
                                value=st.session_state.weather_api_key, type="password")
    if weather_key != st.session_state.weather_api_key:
        st.session_state.weather_api_key = weather_key
    if not weather_key: st.caption("No key = simulated data")
    st.divider()

    # History summary
    hist_all = load_history()
    st.markdown(f"### 📚 History — {len(hist_all)} saved")
    if hist_all:
        cats = {}
        for r in hist_all: cats[r.get("category","Other")] = cats.get(r.get("category","Other"),0)+1
        for cat, cnt in sorted(cats.items(), key=lambda x:-x[1]):
            cfg_ = CATEGORY_CONFIG.get(cat, {"color":"#6b7280","icon":"●"})
            st.markdown(f'<span style="color:{cfg_["color"]}">{cfg_["icon"]}</span> **{cat}**: {cnt}',
                        unsafe_allow_html=True)
    st.divider()

    if st.session_state.trained:
        st.success(f"✅ Model Ready\n**{st.session_state.best_model}**")
    else: st.warning("⏳ Not trained yet")
    st.divider()
    if st.button("🔄 Refresh All Data Now", use_container_width=True):
        st.session_state.last_refresh = None; st.rerun()
    if st.button("🗑️ Reset App State", use_container_width=True):
        for k in list(st.session_state.keys()): del st.session_state[k]
        st.rerun()

# ──────────────────────────────────────────────
# AUTO REFRESH LOGIC
# ──────────────────────────────────────────────
now_dt = datetime.now()
last   = st.session_state.last_refresh
should_refresh = (last is None)

# ══════════════════════════════════════════════════════════════════
# PAGE: 🔴 LIVE DATA
# ══════════════════════════════════════════════════════════════════
if page == "🔴 Live Data":
    st.markdown("## 🔴 Live Real-Time Data Feed")
    st.caption("All data auto-refreshes every 60 seconds • ML predictions auto-run on latest data")

    c1, c2, c3 = st.columns(3)
    with c1: stock_sym    = st.text_input("📈 Stock Symbol", value="AAPL")
    with c2: crypto_sym   = st.selectbox("💹 Crypto", ["bitcoin","ethereum","dogecoin","solana","bnb"])
    with c3: weather_city = st.text_input("🌦️ City", value="Chennai")
    st.divider()

    if should_refresh:
        with st.spinner("🔄 Fetching live data..."):
            stock_data = fetch_stock(stock_sym.upper())
            if stock_data: append_history("stock_history", stock_data)
            crypto_data = fetch_crypto(crypto_sym)
            if crypto_data: append_history("crypto_history", crypto_data)
            w_data = fetch_weather(weather_city, st.session_state.weather_api_key)
            if w_data: append_history("weather_history", w_data)
            for _ in range(5): append_history("sales_history", generate_sales_tick(), max_len=300)
            for _ in range(3): append_history("sports_history", generate_sports_tick(), max_len=150)
            st.session_state.last_refresh = datetime.now()

    ref_col1, ref_col2 = st.columns([3,1])
    with ref_col1:
        last_time = st.session_state.last_refresh.strftime("%H:%M:%S") if st.session_state.last_refresh else "—"
        st.markdown(f'<span class="ts">🕐 Last refresh: {last_time}</span>', unsafe_allow_html=True)
    with ref_col2:
        if st.button("🔄 Refresh Now", use_container_width=True, type="primary"):
            st.session_state.last_refresh = None; st.rerun()

    st.markdown('<div class="section-title">📊 Live Snapshot</div>', unsafe_allow_html=True)
    k1,k2,k3,k4 = st.columns(4)

    sh = st.session_state.stock_history
    if len(sh)>0:
        s=sh.iloc[-1]; prev=sh.iloc[-2]["price"] if len(sh)>1 else s["price"]
        with k1:
            st.markdown(f"""<div class="kpi">
                <div class="kpi-val" style="color:#00f5ff">${fmt(s['price'])}</div>
                <div class="kpi-label">📈 {s['symbol']} Stock</div>
                <div class="kpi-sub">{delta_html(s['price'],prev)}</div>
            </div>""", unsafe_allow_html=True)

    ch2 = st.session_state.crypto_history
    if len(ch2)>0:
        c2_=ch2.iloc[-1]; chg=c2_.get("change_24h",0); chg_cls="up" if chg>0 else "down"
        with k2:
            st.markdown(f"""<div class="kpi">
                <div class="kpi-val" style="color:#7b2fff">${fmt(c2_['price'])}</div>
                <div class="kpi-label">💹 {c2_['symbol']}</div>
                <div class="kpi-sub"><span class="{chg_cls}">{'▲' if chg>0 else '▼'} {abs(chg):.2f}% 24h</span></div>
            </div>""", unsafe_allow_html=True)

    wh = st.session_state.weather_history
    if len(wh)>0:
        w=wh.iloc[-1]; sim_badge=" (sim)" if w.get("simulated") else ""
        with k3:
            st.markdown(f"""<div class="kpi">
                <div class="kpi-val" style="color:#ff006e">{w['temp']}°C</div>
                <div class="kpi-label">🌦️ {w['city']}{sim_badge}</div>
                <div class="kpi-sub"><span class="neutral">💧 {w['humidity']}% | 💨 {w['wind_speed']} m/s</span></div>
            </div>""", unsafe_allow_html=True)

    sah = st.session_state.sales_history
    if len(sah)>0:
        total_now=sah.tail(5)["amount"].sum()
        with k4:
            st.markdown(f"""<div class="kpi">
                <div class="kpi-val" style="color:#10b981">₹{fmt(total_now)}</div>
                <div class="kpi-label">💳 Latest 5 Sales</div>
                <div class="kpi-sub"><span class="neutral">Total: {len(sah)} transactions</span></div>
            </div>""", unsafe_allow_html=True)

    st.divider()
    st.markdown('<div class="section-title">📈 Live Charts</div>', unsafe_allow_html=True)
    ch_col1, ch_col2 = st.columns(2)
    with ch_col1:
        if len(sh)>1:
            fig_s=px.line(sh,x="timestamp",y="price",title=f"📈 {stock_sym.upper()} — Live Price",
                          template="plotly_dark",color_discrete_sequence=["#00f5ff"])
            fig_s.update_layout(plot_bgcolor="#0d1117",paper_bgcolor="#0d1117",height=300,
                                margin=dict(t=40,b=20,l=20,r=20))
            st.plotly_chart(fig_s,use_container_width=True)
        else: st.info("Collecting stock data...")
    with ch_col2:
        if len(ch2)>1:
            fig_c=px.line(ch2,x="timestamp",y="price",title=f"💹 {crypto_sym.upper()} — Live Price",
                          template="plotly_dark",color_discrete_sequence=["#7b2fff"])
            fig_c.update_layout(plot_bgcolor="#0d1117",paper_bgcolor="#0d1117",height=300,
                                margin=dict(t=40,b=20,l=20,r=20))
            st.plotly_chart(fig_c,use_container_width=True)
        else: st.info("Collecting crypto data...")

    ch_col3, ch_col4 = st.columns(2)
    with ch_col3:
        if len(wh)>1:
            fig_w=go.Figure()
            fig_w.add_trace(go.Scatter(x=wh["timestamp"],y=wh["temp"],name="Temp °C",line=dict(color="#ff006e")))
            fig_w.add_trace(go.Scatter(x=wh["timestamp"],y=wh["humidity"],name="Humidity %",
                                       line=dict(color="#10b981"),yaxis="y2"))
            fig_w.update_layout(title=f"🌦️ {weather_city} — Temp & Humidity",template="plotly_dark",
                plot_bgcolor="#0d1117",paper_bgcolor="#0d1117",height=300,
                margin=dict(t=40,b=20,l=20,r=20),yaxis2=dict(overlaying="y",side="right",showgrid=False))
            st.plotly_chart(fig_w,use_container_width=True)
        else: st.info("Collecting weather data...")
    with ch_col4:
        if len(sah)>5:
            df_cat=sah.groupby("category")["amount"].sum().reset_index()
            fig_sa=px.bar(df_cat,x="category",y="amount",title="💳 Live Sales by Category",
                          template="plotly_dark",color="amount",color_continuous_scale="Viridis")
            fig_sa.update_layout(plot_bgcolor="#0d1117",paper_bgcolor="#0d1117",height=300,
                                 margin=dict(t=40,b=20,l=20,r=20))
            st.plotly_chart(fig_sa,use_container_width=True)
        else: st.info("Collecting sales data...")

    st.divider()
    st.markdown('<div class="section-title">🤖 ML Live Predictions — Dedicated Models Per Data Type</div>',
                unsafe_allow_html=True)

    tab_stock, tab_sports, tab_weather, tab_sales = st.tabs([
        "💹 Stock & Crypto","🏆 Sports","🌦️ Weather","💳 Sales & Business"])

    def _chart(df,x,y_actual,y_pred,title,color_a,color_p):
        fig=go.Figure()
        fig.add_trace(go.Scatter(x=df[x],y=df[y_actual],name="Actual",line=dict(color=color_a,width=2)))
        fig.add_trace(go.Scatter(x=df[x],y=df[y_pred],name="Predicted",line=dict(color=color_p,width=2,dash="dash")))
        fig.update_layout(title=title,template="plotly_dark",plot_bgcolor="#0d1117",
                          paper_bgcolor="#0d1117",height=280,margin=dict(t=40,b=20,l=20,r=20))
        st.plotly_chart(fig,use_container_width=True)

    with tab_stock:
        st.markdown("#### 💹 Stock / Crypto — Dedicated Price Prediction")
        sh=st.session_state.stock_history
        retrain_button("stock","stock_history",min_rows=10)
        retrain_button("crypto","crypto_history",min_rows=6)

        if len(sh)>=3:
            s=sh.iloc[-1]; prev=sh.iloc[-2].to_dict() if len(sh)>1 else s.to_dict()
            prev2=sh.iloc[-3].to_dict() if len(sh)>2 else prev
            result,err=predict_dedicated("stock",s.to_dict(),prev,prev2)
            ta=st.session_state.get("live_trained_at",{}).get("stock")
            sc1,sc2=st.columns(2)
            with sc1:
                st.markdown(f"""<div class="kpi">
                    <div class="kpi-val" style="color:#00f5ff">${fmt(s['price'])}</div>
                    <div class="kpi-label">📈 {s['symbol']} Current</div>
                    <div class="kpi-sub">{delta_html(s['price'],s.get('prev_close',s['price']))}</div>
                </div>""", unsafe_allow_html=True)
            with sc2:
                if result is not None:
                    direction="▲" if result>s["price"] else "▼"
                    dir_color="#10b981" if result>s["price"] else "#ef4444"
                    st.markdown(pred_box(f"📈 {s['symbol']} — Next Predicted Price",
                        f"${result:,.2f} <span style='color:{dir_color};font-size:1.2rem'>{direction}</span>",
                        ta,"#00f5ff"), unsafe_allow_html=True)
                    save_prediction("Stock", s['symbol'], "XGBoost (Dedicated)",
                        {"symbol":s['symbol'],"current_price":float(s['price']),
                         "open":float(s['open']),"high":float(s['high']),"low":float(s['low'])},
                        result, f"${result:,.2f}",
                        {"direction":"UP" if result>s["price"] else "DOWN",
                         "change":round(result-float(s['price']),4)})
                else: st.info(f"⏳ {err}")

        ch2b=st.session_state.crypto_history
        if len(ch2b)>=3:
            c_=ch2b.iloc[-1]; prev=ch2b.iloc[-2].to_dict() if len(ch2b)>1 else c_.to_dict()
            prev2=ch2b.iloc[-3].to_dict() if len(ch2b)>2 else prev
            result_c,err_c=predict_dedicated("crypto",c_.to_dict(),prev,prev2)
            ta_c=st.session_state.get("live_trained_at",{}).get("crypto")
            cc1,cc2=st.columns(2)
            with cc1:
                chg=c_.get("change_24h",0)
                st.markdown(f"""<div class="kpi">
                    <div class="kpi-val" style="color:#7b2fff">${fmt(c_['price'])}</div>
                    <div class="kpi-label">💹 {c_['symbol']} Current</div>
                    <div class="kpi-sub"><span class="{'up' if chg>0 else 'down'}">
                    {'▲' if chg>0 else '▼'} {abs(chg):.2f}% 24h</span></div>
                </div>""", unsafe_allow_html=True)
            with cc2:
                if result_c is not None:
                    d2="▲" if result_c>c_["price"] else "▼"; dc="#10b981" if result_c>c_["price"] else "#ef4444"
                    st.markdown(pred_box(f"💹 {c_['symbol']} — Next Predicted Price",
                        f"${result_c:,.4f} <span style='color:{dc};font-size:1.2rem'>{d2}</span>",
                        ta_c,"#7b2fff"), unsafe_allow_html=True)
                    save_prediction("Crypto", c_['symbol'], "XGBoost (Dedicated)",
                        {"symbol":c_['symbol'],"current_price":float(c_['price']),"change_24h":float(chg)},
                        result_c, f"${result_c:,.4f}",
                        {"direction":"UP" if result_c>c_["price"] else "DOWN"})
                else: st.info(f"⏳ {err_c}")

        if "stock" in st.session_state.get("live_models",{}) and len(sh)>=5:
            sh_c=sh.copy().reset_index(drop=True)
            preds=[]
            for i,row in sh_c.iterrows():
                p=sh_c.iloc[i-1].to_dict() if i>0 else row.to_dict()
                p2=sh_c.iloc[i-2].to_dict() if i>1 else p
                r,_=predict_dedicated("stock",row.to_dict(),p,p2)
                preds.append(r if r is not None else row["price"])
            sh_c["predicted"]=preds
            _chart(sh_c,"timestamp","price","predicted",
                   "📈 Stock — Actual vs XGBoost Predicted","#00f5ff","#ff006e")

    with tab_sports:
        st.markdown("#### 🏆 Sports — Win Probability Prediction")
        sph=st.session_state.sports_history
        retrain_button("sports","sports_history",min_rows=10)
        if len(sph)>=3:
            latest=sph.iloc[-1]; prev=sph.iloc[-2].to_dict() if len(sph)>1 else latest.to_dict()
            prev2=sph.iloc[-3].to_dict() if len(sph)>2 else prev
            result_sp,err_sp=predict_dedicated("sports",latest.to_dict(),prev,prev2)
            ta_sp=st.session_state.get("live_trained_at",{}).get("sports")
            m1,m2,m3=st.columns(3)
            with m1:
                st.markdown(f"""<div class="kpi">
                    <div style="font-size:1.8rem">{'🏏' if latest['sport']=='Cricket' else '⚽' if latest['sport']=='Football' else '🏀'}</div>
                    <div class="kpi-val" style="color:#f59e0b;font-size:1.1rem">{latest['team_a']} vs {latest['team_b']}</div>
                    <div class="kpi-label">{latest['sport']}</div>
                    <div class="kpi-sub neutral">{latest['score_a']} — {latest['score_b']}</div>
                </div>""", unsafe_allow_html=True)
            with m2:
                act_wp=latest.get("win_prob_a",0.5)*100
                st.markdown(f"""<div class="kpi">
                    <div class="kpi-val" style="color:#10b981">{act_wp:.0f}%</div>
                    <div class="kpi-label">Current Win Prob — {latest['team_a']}</div>
                    <div class="kpi-sub neutral">Shots: {latest['shots_a']} | Pos: {latest['possession_a']:.0f}%</div>
                </div>""", unsafe_allow_html=True)
            with m3:
                if result_sp is not None:
                    pred_wp=min(max(result_sp,0),1)*100
                    st.markdown(pred_box(f"🎯 Predicted Win Prob — {latest['team_a']}",
                        f"{pred_wp:.1f}%",ta_sp,"#f59e0b"), unsafe_allow_html=True)
                    save_prediction("Sports",f"{latest['team_a']} vs {latest['team_b']}","XGBoost (Dedicated)",
                        {"sport":latest['sport'],"team_a":latest['team_a'],"team_b":latest['team_b'],
                         "score_a":int(latest['score_a']),"score_b":int(latest['score_b']),
                         "possession_a":float(latest['possession_a'])},
                        float(pred_wp),f"{pred_wp:.1f}%",{"sport":latest['sport']})
                else: st.info(f"⏳ {err_sp}")

            if "sports" in st.session_state.get("live_models",{}) and len(sph)>=5:
                sp_c=sph.copy().reset_index(drop=True); sp_preds=[]
                for i,row in sp_c.iterrows():
                    p=sp_c.iloc[i-1].to_dict() if i>0 else row.to_dict()
                    p2=sp_c.iloc[i-2].to_dict() if i>1 else p
                    r,_=predict_dedicated("sports",row.to_dict(),p,p2)
                    sp_preds.append(r if r is not None else row["win_prob_a"])
                sp_c["predicted_wp"]=sp_preds
                _chart(sp_c,"timestamp","win_prob_a","predicted_wp",
                       "🏆 Win Probability — Actual vs Predicted","#f59e0b","#7b2fff")

            if len(sph)>=3:
                disp=sph.tail(8).copy()
                disp["timestamp"]=disp["timestamp"].dt.strftime("%H:%M:%S")
                disp["win_prob_a"]=(disp["win_prob_a"]*100).round(1).astype(str)+"%"
                st.dataframe(disp[["timestamp","sport","team_a","team_b","score_a","score_b","win_prob_a"]],
                             use_container_width=True,height=220)

    with tab_weather:
        st.markdown("#### 🌦️ Weather — Temperature Prediction")
        wh2=st.session_state.weather_history
        retrain_button("weather","weather_history",min_rows=8)
        if len(wh2)>=3:
            w=wh2.iloc[-1]; prev=wh2.iloc[-2].to_dict() if len(wh2)>1 else w.to_dict()
            prev2=wh2.iloc[-3].to_dict() if len(wh2)>2 else prev
            result_w,err_w=predict_dedicated("weather",w.to_dict(),prev,prev2)
            ta_w=st.session_state.get("live_trained_at",{}).get("weather")
            wc1,wc2=st.columns(2)
            with wc1:
                icon="☀️" if "clear" in str(w.get("description","")).lower() else \
                     "🌧️" if "rain" in str(w.get("description","")).lower() else "⛅"
                sim=" (simulated)" if w.get("simulated") else ""
                st.markdown(f"""<div class="kpi">
                    <div style="font-size:2rem">{icon}</div>
                    <div class="kpi-val" style="color:#ff006e">{w['temp']}°C</div>
                    <div class="kpi-label">{w.get('city','—')} Current{sim}</div>
                    <div class="kpi-sub neutral">💧 {w['humidity']}% | 💨 {w['wind_speed']} m/s</div>
                </div>""", unsafe_allow_html=True)
            with wc2:
                if result_w is not None:
                    diff=result_w-w["temp"]; trend=f"▲ +{diff:.1f}°" if diff>0 else f"▼ {diff:.1f}°"
                    tc="#ef4444" if diff>0 else "#10b981"
                    st.markdown(pred_box(f"🌡️ {w.get('city','—')} — Next Temperature",
                        f"{result_w:.1f}°C <span style='color:{tc};font-size:1rem'>{trend}</span>",
                        ta_w,"#ff006e"), unsafe_allow_html=True)
                    save_prediction("Weather",w.get('city','Unknown'),"XGBoost (Dedicated)",
                        {"city":w.get('city'),"current_temp":float(w['temp']),
                         "humidity":int(w['humidity']),"wind_speed":float(w['wind_speed']),
                         "feels_like":float(w.get('feels_like',w['temp']))},
                        float(result_w),f"{result_w:.1f}°C",
                        {"trend":"RISING" if diff>0 else "FALLING","diff":round(diff,2)})
                else: st.info(f"⏳ {err_w}")

            if "weather" in st.session_state.get("live_models",{}) and len(wh2)>=5:
                wc=wh2.copy().reset_index(drop=True); wpreds=[]
                for i,row in wc.iterrows():
                    p=wc.iloc[i-1].to_dict() if i>0 else row.to_dict()
                    p2=wc.iloc[i-2].to_dict() if i>1 else p
                    r,_=predict_dedicated("weather",row.to_dict(),p,p2)
                    wpreds.append(r if r is not None else row["temp"])
                wc["pred_temp"]=wpreds
                _chart(wc,"timestamp","temp","pred_temp","🌡️ Temperature — Actual vs Predicted","#ff006e","#f59e0b")

    with tab_sales:
        st.markdown("#### 💳 Sales — Profit Prediction")
        sah=st.session_state.sales_history
        retrain_button("sales","sales_history",min_rows=10)
        if len(sah)>=3:
            sale=sah.iloc[-1]; prev=sah.iloc[-2].to_dict() if len(sah)>1 else sale.to_dict()
            prev2=sah.iloc[-3].to_dict() if len(sah)>2 else prev
            result_sa,err_sa=predict_dedicated("sales",sale.to_dict(),prev,prev2)
            ta_sa=st.session_state.get("live_trained_at",{}).get("sales")
            sa1,sa2=st.columns(2)
            with sa1:
                st.markdown(f"""<div class="kpi">
                    <div class="kpi-val" style="color:#10b981">₹{fmt(sale['amount'])}</div>
                    <div class="kpi-label">💳 Latest Sale</div>
                    <div class="kpi-sub neutral">{sale['category']} | {sale['region']}<br>
                    Qty: {sale['quantity']} | Discount: {sale['discount']*100:.0f}%<br>
                    Actual Profit: ₹{sale['profit']:,.2f}</div>
                </div>""", unsafe_allow_html=True)
            with sa2:
                if result_sa is not None:
                    err_pct=abs(result_sa-sale['profit'])/max(sale['profit'],1)*100
                    st.markdown(pred_box("🤖 Predicted Profit (next sale)",f"₹{result_sa:,.2f}",
                        ta_sa,"#10b981",accuracy=f"Error: {err_pct:.1f}%"), unsafe_allow_html=True)
                    save_prediction("Sales",f"Sales — {sale['category']}","XGBoost (Dedicated)",
                        {"category":sale['category'],"region":sale['region'],
                         "amount":float(sale['amount']),"quantity":int(sale['quantity']),
                         "discount":float(sale['discount'])},
                        float(result_sa),f"₹{result_sa:,.2f}",
                        {"actual_profit":float(sale['profit']),"error_pct":round(err_pct,2)})
                else: st.info(f"⏳ {err_sa}")

            if "sales" in st.session_state.get("live_models",{}) and len(sah)>=10:
                sb=sah.tail(20).copy().reset_index(drop=True); sb_preds=[]
                for i,row in sb.iterrows():
                    p=sb.iloc[i-1].to_dict() if i>0 else row.to_dict()
                    p2=sb.iloc[i-2].to_dict() if i>1 else p
                    r,_=predict_dedicated("sales",row.to_dict(),p,p2)
                    sb_preds.append(r if r is not None else row["profit"])
                sb["pred_profit"]=sb_preds
                rmse_val=np.sqrt(np.mean((sb["profit"]-sb["pred_profit"])**2))
                st.caption(f"📊 RMSE on last 20 sales: ₹{rmse_val:.2f}")
                fig_b=go.Figure()
                fig_b.add_trace(go.Bar(x=list(range(len(sb))),y=sb["profit"],
                                       name="Actual Profit",marker_color="#10b981",opacity=0.8))
                fig_b.add_trace(go.Scatter(x=list(range(len(sb))),y=sb["pred_profit"],
                                           name="Predicted",line=dict(color="#ff006e",width=2)))
                fig_b.update_layout(title="💳 Last 20 Sales — Actual vs Predicted Profit",
                                    template="plotly_dark",plot_bgcolor="#0d1117",
                                    paper_bgcolor="#0d1117",height=300,margin=dict(t=40,b=20,l=20,r=20))
                st.plotly_chart(fig_b,use_container_width=True)

            if len(sah)>0:
                st.markdown('<div class="section-title">📋 Live Transaction Feed</div>', unsafe_allow_html=True)
                display_df=sah.tail(10).copy()
                display_df["timestamp"]=display_df["timestamp"].dt.strftime("%H:%M:%S")
                display_df["amount"]=display_df["amount"].apply(lambda x:f"₹{x:,.2f}")
                display_df["profit"]=display_df["profit"].apply(lambda x:f"₹{x:,.2f}")
                st.dataframe(display_df,use_container_width=True,height=250)

# ══════════════════════════════════════════════════════════════════
# PAGE: 💹 STOCK & CRYPTO
# ══════════════════════════════════════════════════════════════════
elif page == "💹 Stock & Crypto":
    st.markdown("## 💹 Stock & Crypto Live Tracker")
    sc1, sc2 = st.columns(2)
    with sc1:
        stocks  = st.multiselect("📈 Stocks to Track",
            ["AAPL","GOOGL","MSFT","TSLA","AMZN","NVDA","META"], default=["AAPL","TSLA"])
    with sc2:
        cryptos = st.multiselect("💹 Cryptos to Track",
            ["bitcoin","ethereum","dogecoin","solana","bnb","cardano"], default=["bitcoin","ethereum"])

    if st.button("🔄 Fetch Latest Prices", use_container_width=True, type="primary"):
        stock_rows = []
        for sym in stocks:
            with st.spinner(f"Fetching {sym}..."):
                d = fetch_stock(sym)
                if d:
                    chg = ((d["price"]-d["prev_close"])/d["prev_close"]*100) if d["prev_close"] else 0
                    stock_rows.append({"Symbol":sym,"Price":f"${d['price']:,.2f}",
                        "Open":f"${d['open']:,.2f}","High":f"${d['high']:,.2f}",
                        "Low":f"${d['low']:,.2f}","Volume":fmt(d['volume']),
                        "Change %":f"{chg:+.2f}%","_chg":chg})
                    save_prediction("Stock", sym, "Live Fetch",
                        {"symbol":sym,"open":d['open'],"high":d['high'],"low":d['low'],"volume":d['volume']},
                        d['price'], f"${d['price']:,.2f}", {"change_pct":round(chg,2)})

        if stock_rows:
            df_stocks = pd.DataFrame(stock_rows)
            st.markdown("### 📈 Stock Prices")
            st.dataframe(df_stocks.drop(columns=["_chg"]), use_container_width=True)

        crypto_rows = []
        for sym in cryptos:
            with st.spinner(f"Fetching {sym}..."):
                d = fetch_crypto(sym)
                if d:
                    crypto_rows.append({"Coin":d["symbol"],"Price (USD)":f"${d['price']:,.4f}",
                        "24h Change":f"{d['change_24h']:+.2f}%","Market Cap":fmt(d['market_cap']),"_chg":d['change_24h']})
                    save_prediction("Crypto", d['symbol'], "Live Fetch",
                        {"symbol":d['symbol'],"market_cap":d['market_cap'],"change_24h":d['change_24h']},
                        d['price'], f"${d['price']:,.4f}", {"change_24h":round(d['change_24h'],2)})

        if crypto_rows:
            df_crypto = pd.DataFrame(crypto_rows)
            st.markdown("### 💹 Crypto Prices")
            st.dataframe(df_crypto.drop(columns=["_chg"]), use_container_width=True)

        if stock_rows:
            fig = px.bar(pd.DataFrame(stock_rows), x="Symbol", y="_chg",
                         title="Stock % Change Today", color="_chg",
                         color_continuous_scale="RdYlGn", template="plotly_dark")
            fig.update_layout(plot_bgcolor="#0d1117", paper_bgcolor="#0d1117")
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Click **Fetch Latest Prices** to get live data.")

    sh = st.session_state.stock_history
    if len(sh)>1:
        st.divider()
        st.markdown("### 📈 Price History (from Live Data page)")
        fig_h=px.line(sh,x="timestamp",y="price",title="Stock Price History",
                      template="plotly_dark",color_discrete_sequence=["#00f5ff"])
        fig_h.update_layout(plot_bgcolor="#0d1117",paper_bgcolor="#0d1117")
        st.plotly_chart(fig_h,use_container_width=True)

# ══════════════════════════════════════════════════════════════════
# PAGE: 🌦️ WEATHER
# ══════════════════════════════════════════════════════════════════
elif page == "🌦️ Weather":
    st.markdown("## 🌦️ Live Weather Dashboard")
    cities = st.multiselect("Select Cities",
        ["Chennai","Mumbai","Delhi","Bangalore","Hyderabad","Kolkata","Pune","London","New York","Tokyo"],
        default=["Chennai","Mumbai","Delhi"])

    if st.button("🌍 Get Weather", use_container_width=True, type="primary"):
        weather_rows = []
        for city in cities:
            d = fetch_weather(city, st.session_state.weather_api_key)
            if d:
                weather_rows.append(d)
                append_history("weather_history", d)
                save_prediction("Weather", city, "OpenWeatherMap",
                    {"city":city,"humidity":d['humidity'],"wind_speed":d['wind_speed'],"feels_like":d['feels_like']},
                    d['temp'], f"{d['temp']}°C",
                    {"description":d['description'],"simulated":d.get('simulated',True)})

        if weather_rows:
            cols = st.columns(len(weather_rows))
            for i, w in enumerate(weather_rows):
                sim=" *(sim)*" if w.get("simulated") else ""
                icon="☀️" if "clear" in w["description"].lower() else "🌧️" if "rain" in w["description"].lower() else "⛅"
                with cols[i]:
                    st.markdown(f"""<div class="kpi">
                        <div style="font-size:2rem">{icon}</div>
                        <div class="kpi-val" style="color:#ff006e">{w['temp']}°C</div>
                        <div class="kpi-label">{w['city']}{sim}</div>
                        <div class="kpi-sub neutral">{w['description']}<br>
                        💧 {w['humidity']}% | 💨 {w['wind_speed']} m/s<br>
                        Feels like {w['feels_like']}°C</div>
                    </div>""", unsafe_allow_html=True)

            st.divider()
            df_w = pd.DataFrame(weather_rows)
            col1,col2=st.columns(2)
            with col1:
                fig_temp=px.bar(df_w,x="city",y="temp",title="🌡️ Temperature Comparison",
                                color="temp",color_continuous_scale="RdYlBu_r",template="plotly_dark")
                fig_temp.update_layout(plot_bgcolor="#0d1117",paper_bgcolor="#0d1117")
                st.plotly_chart(fig_temp,use_container_width=True)
            with col2:
                fig_hum=px.bar(df_w,x="city",y="humidity",title="💧 Humidity Comparison",
                               color="humidity",color_continuous_scale="Blues",template="plotly_dark")
                fig_hum.update_layout(plot_bgcolor="#0d1117",paper_bgcolor="#0d1117")
                st.plotly_chart(fig_hum,use_container_width=True)

    wh=st.session_state.weather_history
    if len(wh)>2:
        st.divider()
        fig_wh=px.line(wh,x="timestamp",y="temp",title="Temperature Over Time",
                       template="plotly_dark",color_discrete_sequence=["#ff006e","#00f5ff","#7b2fff"])
        fig_wh.update_layout(plot_bgcolor="#0d1117",paper_bgcolor="#0d1117")
        st.plotly_chart(fig_wh,use_container_width=True)

# ══════════════════════════════════════════════════════════════════
# PAGE: 📊 DASHBOARD
# ══════════════════════════════════════════════════════════════════
elif page == "📊 Dashboard":
    st.markdown("## 📊 Data Dashboard")

    if st.session_state.df_raw is None:
        st.warning("⚠️ Load a dataset first from the 🤖 AI Predict page.")
        st.stop()

    df_raw   = st.session_state.df_raw.copy()
    num_cols = df_raw.select_dtypes(include=np.number).columns.tolist()
    cat_cols = df_raw.select_dtypes(include="object").columns.tolist()

    with st.expander("🔽 Filters", expanded=False):
        if cat_cols:
            fcols = st.columns(min(len(cat_cols),4))
            for i, col in enumerate(cat_cols[:4]):
                with fcols[i]:
                    opts = ["All"]+df_raw[col].dropna().unique().tolist()
                    sel  = st.selectbox(col,opts,key=f"filt_{col}")
                    if sel!="All": df_raw=df_raw[df_raw[col]==sel]

    st.caption(f"Showing **{len(df_raw):,}** rows")
    st.divider()

    st.markdown("### 📌 Key Metrics")
    kpi_default=num_cols.index(st.session_state.target_col) if st.session_state.target_col in num_cols else 0
    metric_col =st.selectbox("KPI Column",num_cols,index=kpi_default)

    k1,k2,k3,k4,k5=st.columns(5)
    for col_ui,(label,val,color) in zip([k1,k2,k3,k4,k5],[
        ("TOTAL",  fmt(df_raw[metric_col].sum()),   "#00f5ff"),
        ("AVERAGE",fmt(df_raw[metric_col].mean()),  "#7b2fff"),
        ("MEDIAN", fmt(df_raw[metric_col].median()),"#ff006e"),
        ("MAX",    fmt(df_raw[metric_col].max()),   "#10b981"),
        ("MIN",    fmt(df_raw[metric_col].min()),   "#f59e0b"),
    ]):
        col_ui.markdown(f"""<div class="kpi">
            <div class="kpi-val" style="color:{color}">{val}</div>
            <div class="kpi-label">{label}</div>
            <div class="kpi-sub" style="color:{color}">● {metric_col}</div>
        </div>""", unsafe_allow_html=True)

    st.divider(); r1,r2,r3=st.columns(3)
    r1.metric("Total Rows",f"{len(df_raw):,}"); r2.metric("Total Cols",df_raw.shape[1])
    r3.metric("Missing",int(df_raw.isnull().sum().sum()))
    st.divider()

    ch1,ch2=st.columns(2)
    with ch1:
        date_cols=[c for c in df_raw.columns if any(x in c.lower() for x in ["date","time","year","month"])]
        if date_cols:
            xa=st.selectbox("X Axis",date_cols,key="line_x")
            try:
                dl=df_raw[[xa,metric_col]].copy()
                dl[xa]=pd.to_datetime(dl[xa],errors="coerce")
                dl=dl.dropna().sort_values(xa).groupby(xa)[metric_col].mean().reset_index()
                fig=px.line(dl,x=xa,y=metric_col,title=f"{metric_col} Trend",
                            template="plotly_dark",color_discrete_sequence=["#00f5ff"])
                fig.update_layout(plot_bgcolor="#0d1117",paper_bgcolor="#0d1117")
                st.plotly_chart(fig,use_container_width=True)
            except: st.info("Could not render trend chart.")
        else:
            sdf=df_raw[metric_col].dropna().reset_index(); sdf.columns=["i",metric_col]
            if len(sdf)>500: sdf=sdf.iloc[::max(1,len(sdf)//500)]
            fig=px.line(sdf,x="i",y=metric_col,title=f"{metric_col} Trend",
                        template="plotly_dark",color_discrete_sequence=["#00f5ff"])
            fig.update_layout(plot_bgcolor="#0d1117",paper_bgcolor="#0d1117")
            st.plotly_chart(fig,use_container_width=True)
    with ch2:
        if cat_cols:
            bc=st.selectbox("Category",cat_cols,key="bar_cat")
            db=df_raw.groupby(bc)[metric_col].mean().reset_index().sort_values(metric_col,ascending=False).head(15)
            fig=px.bar(db,x=bc,y=metric_col,title=f"Avg {metric_col} by {bc}",
                       template="plotly_dark",color=metric_col,color_continuous_scale="Plasma")
            fig.update_layout(plot_bgcolor="#0d1117",paper_bgcolor="#0d1117")
            st.plotly_chart(fig,use_container_width=True)
        else:
            fig=px.histogram(df_raw,x=metric_col,title=f"{metric_col} Distribution",
                             template="plotly_dark",color_discrete_sequence=["#7b2fff"])
            fig.update_layout(plot_bgcolor="#0d1117",paper_bgcolor="#0d1117")
            st.plotly_chart(fig,use_container_width=True)

    st.divider(); ch3,ch4=st.columns(2)
    with ch3:
        if cat_cols:
            pc=st.selectbox("Pie Category",cat_cols,key="pie_cat")
            dp=df_raw[pc].value_counts().head(10).reset_index(); dp.columns=[pc,"count"]
            fig=px.pie(dp,names=pc,values="count",title=f"{pc} Breakdown",
                       template="plotly_dark",color_discrete_sequence=px.colors.sequential.Plasma_r)
            fig.update_layout(paper_bgcolor="#0d1117")
            st.plotly_chart(fig,use_container_width=True)
        else:
            fig=px.box(df_raw,y=metric_col,title=f"{metric_col} Box Plot",
                       template="plotly_dark",color_discrete_sequence=["#ff006e"])
            fig.update_layout(plot_bgcolor="#0d1117",paper_bgcolor="#0d1117")
            st.plotly_chart(fig,use_container_width=True)
    with ch4:
        if len(num_cols)>=2:
            sx=st.selectbox("Scatter X",num_cols,index=0,key="sc_x")
            sy=st.selectbox("Scatter Y",num_cols,index=min(1,len(num_cols)-1),key="sc_y")
            fig=px.scatter(df_raw.sample(min(2000,len(df_raw))),x=sx,y=sy,
                           color=cat_cols[0] if cat_cols else None,
                           title=f"{sx} vs {sy}",template="plotly_dark",opacity=0.7)
            fig.update_layout(plot_bgcolor="#0d1117",paper_bgcolor="#0d1117")
            st.plotly_chart(fig,use_container_width=True)

    st.divider()
    if len(num_cols)>=2:
        corr=df_raw[num_cols[:15]].corr()
        fig=px.imshow(corr,color_continuous_scale="RdBu_r",title="Correlation Matrix",
                      template="plotly_dark",text_auto=".2f")
        fig.update_layout(paper_bgcolor="#0d1117",height=500)
        st.plotly_chart(fig,use_container_width=True)

    if st.session_state.trained:
        st.divider(); st.markdown("### 🤖 ML Results")
        scores=st.session_state.scores; pt=st.session_state.problem_type
        best=st.session_state.best_model; preds=st.session_state.preds
        y_test=st.session_state.y_test
        sc1,sc2,sc3=st.columns(3)
        for col_ui,(name,score) in zip([sc1,sc2,sc3],scores.items()):
            is_best=name==best
            disp=f"{score*100:.2f}%" if pt=="classification" else f"{score:.4f}"
            color="#00f5ff" if is_best else "#6b7280"
            col_ui.markdown(f"""<div class="kpi" style="border:1px solid {color}">
                <div class="kpi-val" style="color:{color}">{disp}</div>
                <div class="kpi-label">{'⭐ ' if is_best else ''}{name}</div>
            </div>""", unsafe_allow_html=True)
        cdf=pd.DataFrame({"Actual":y_test.values,"Predicted":preds})
        mn,mx=cdf["Actual"].min(),cdf["Actual"].max()
        fig=px.scatter(cdf,x="Actual",y="Predicted",title=f"Actual vs Predicted — {best}",
                       template="plotly_dark",color_discrete_sequence=["#00f5ff"],opacity=0.6)
        fig.add_shape(type="line",x0=mn,y0=mn,x1=mx,y1=mx,line=dict(color="#ff006e",dash="dash",width=2))
        fig.update_layout(plot_bgcolor="#0d1117",paper_bgcolor="#0d1117")
        st.plotly_chart(fig,use_container_width=True)

    st.markdown("### 📋 Raw Data")
    st.dataframe(df_raw.head(50),use_container_width=True)

# ══════════════════════════════════════════════════════════════════
# PAGE: 🤖 AI PREDICT
# ══════════════════════════════════════════════════════════════════
elif page == "🤖 AI Predict":
    st.header("1. Load Dataset")
    t1,t2,t3,t4=st.tabs(["📁 Upload CSV","🌐 Web URL","🏆 Kaggle URL","💳 Live Sales Data"])

    with t1:
        f=st.file_uploader("Upload CSV",type=["csv"])
        if f:
            try:
                d=pd.read_csv(f)
                st.session_state.df_raw=d
                st.session_state.dataset_file_name=f.name
                st.success(f"{f.name} — {d.shape[0]:,} rows x {d.shape[1]} cols")
            except Exception as e: st.error(str(e))

    with t2:
        url=st.text_input("Raw CSV URL",placeholder="https://raw.githubusercontent.com/.../data.csv")
        with st.expander("Example URLs"):
            st.code("https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv")
            st.code("https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv")
        if url.strip() and st.button("Load from URL",use_container_width=True):
            try:
                r=requests.get(url.strip(),headers={"User-Agent":"Mozilla/5.0"},timeout=15)
                d=pd.read_csv(StringIO(r.text))
                st.session_state.df_raw=d
                st.session_state.dataset_file_name=url.split("/")[-1]
                st.success(f"{d.shape[0]:,} rows x {d.shape[1]} cols")
            except Exception as e: st.error(str(e))

    with t3:
        u,_=get_kaggle_creds()
        if u: st.success(f"Kaggle connected: `{u}`")
        else: st.error("kaggle.json not found")
        kurl=st.text_input("Kaggle URL",placeholder="https://www.kaggle.com/datasets/owner/dataset-name")
        with st.expander("Examples"):
            st.code("https://www.kaggle.com/datasets/aliiihussain/amazon-sales-dataset")
        if kurl.strip():
            ref=parse_kaggle_url(kurl.strip())
            if ref:
                st.info(f"Dataset: `{ref}`")
                if st.button("⚡ Load from Kaggle",use_container_width=True,type="primary"):
                    with st.spinner(f"Streaming {ref}..."):
                        d,msg=load_kaggle(ref)
                    if d is not None:
                        st.session_state.df_raw=d
                        st.session_state.dataset_file_name=ref
                        st.success(msg)
                    else: st.error(msg)

    with t4:
        st.markdown("**Generate live sales data for training**")
        n_samples=st.slider("Number of samples",200,2000,500)
        if st.button("🎲 Generate Sales Dataset",use_container_width=True):
            rows=[generate_sales_tick() for _ in range(n_samples)]
            d=pd.DataFrame(rows).drop(columns=["timestamp"])
            st.session_state.df_raw=d
            st.session_state.dataset_file_name=f"Live_Sales_{n_samples}rows"
            st.success(f"Generated {n_samples} sales records — train with **profit** as target!")
            st.dataframe(d.head(),use_container_width=True)

    if st.session_state.df_raw is None:
        st.info("Load a dataset above to continue."); st.stop()

    df=st.session_state.df_raw.copy()
    st.dataframe(df.head(5),use_container_width=True)
    c1,c2,c3,c4=st.columns(4)
    c1.metric("Rows",f"{df.shape[0]:,}"); c2.metric("Cols",df.shape[1])
    c3.metric("Numeric",df.select_dtypes(include=np.number).shape[1])
    c4.metric("Missing",int(df.isnull().sum().sum()))
    st.divider()

    st.header("2. Configure")
    target=st.selectbox("🎯 Target Column",df.columns)
    st.session_state.target_col=target
    detected=detect_type(df[target])
    problem_type=st.radio("Problem Type",["regression","classification"],
                          index=0 if detected=="regression" else 1,horizontal=True)
    if problem_type=="classification" and pd.api.types.is_float_dtype(df[target]):
        st.warning("Float target — Regression recommended!")
    st.caption(f"Auto-detected: **{detected}** | dtype: `{df[target].dtype}` | unique: `{df[target].nunique()}`")
    st.divider()

    if st.button("🚀 TRAIN & PREDICT",use_container_width=True,type="primary"):
        st.session_state.trained=False
        prog=st.progress(0,"Starting...")
        try:
            prog.progress(5,"Sampling...")
            df_w=df.copy(); orig=len(df_w)
            if orig>max_rows:
                df_w=df_w.sample(n=max_rows,random_state=42).reset_index(drop=True)
                st.info(f"Sampled {max_rows:,} from {orig:,} rows")
            prog.progress(15,"Cleaning..."); df_w=clean(df_w); pt=problem_type
            if pt=="classification" and pd.api.types.is_float_dtype(df_w[target]):
                pt="regression"; st.warning("Auto-corrected to Regression")
            if pt=="classification" and df_w[target].nunique()>50:
                pt="regression"; st.warning(f"Auto-corrected to Regression ({df_w[target].nunique()} unique)")
            prog.progress(25,"Encoding..."); df_w,les=encode(df_w)
            if enable_fe:
                prog.progress(35,"Feature engineering...")
                for c in list(df_w.select_dtypes(include=np.number).columns):
                    if c==target: continue
                    df_w[f"{c}_sq"]=df_w[c]**2
                    if (df_w[c]>0).all(): df_w[f"{c}_log"]=np.log1p(df_w[c])
            prog.progress(45,"Splitting...")
            X=df_w.drop(columns=[target]); y=df_w[target]
            if pt=="classification":
                try:
                    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=test_size,random_state=42,stratify=y)
                except:
                    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=test_size,random_state=42)
                y_le=LabelEncoder(); y_train=pd.Series(y_le.fit_transform(y_train))
                y_test_mapped=[]
                for val in y_test:
                    if val in y_le.classes_: y_test_mapped.append(y_le.transform([val])[0])
                    else: y_test_mapped.append(0)
                y_test=pd.Series(y_test_mapped,index=y_test.index)
                st.session_state.y_le=y_le
            else:
                X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=test_size,random_state=42)

            prog.progress(55,"Scaling...")
            sc=StandardScaler(); Xtr=sc.fit_transform(X_train); Xte=sc.transform(X_test)
            n=len(Xtr); trees=30 if n>15000 else 50

            if pt=="regression":
                ml={"XGBoost":XGBRegressor(n_estimators=trees,max_depth=6,random_state=42,verbosity=0,tree_method="hist",n_jobs=-1),
                    "LightGBM":LGBMRegressor(n_estimators=trees,max_depth=6,random_state=42,verbose=-1,n_jobs=-1),
                    "RandomForest":RandomForestRegressor(n_estimators=trees,max_depth=8,random_state=42,n_jobs=-1)}
            else:
                ml={"XGBoost":XGBClassifier(n_estimators=trees,max_depth=6,random_state=42,verbosity=0,tree_method="hist",eval_metric="logloss",n_jobs=-1),
                    "LightGBM":LGBMClassifier(n_estimators=trees,max_depth=6,random_state=42,verbose=-1,n_jobs=-1),
                    "RandomForest":RandomForestClassifier(n_estimators=trees,max_depth=8,random_state=42,n_jobs=-1)}

            scores,trained_m={},{}
            for i,(name,m) in enumerate(ml.items()):
                prog.progress(60+i*10,f"Training {name}...")
                m.fit(Xtr,y_train); p=m.predict(Xte)
                scores[name]=(np.sqrt(mean_squared_error(y_test,p)) if pt=="regression" else accuracy_score(y_test,p))
                trained_m[name]=m

            dl_model=None; dl_n_out=1
            if TORCH_AVAILABLE:
                prog.progress(90,"🧠 Training Deep Learning (PyTorch)...")
                try:
                    dl_model,dl_n_out=train_pytorch(Xtr,y_train.values,pt,epochs=15)
                    dl_preds=predict_pytorch(dl_model,Xte,pt,dl_n_out)
                    dl_score=(np.sqrt(mean_squared_error(y_test,dl_preds)) if pt=="regression"
                              else accuracy_score(y_test,dl_preds))
                    scores["DeepLearning"]=dl_score; trained_m["DeepLearning"]=dl_model
                    st.session_state.dl_n_out=dl_n_out
                except Exception as dl_e: st.warning(f"DeepLearning skipped: {dl_e}")
            else:
                st.warning("⚠️ PyTorch not installed")

            prog.progress(95,"Best model...")
            best=(min if pt=="regression" else max)(scores,key=scores.get)
            preds=(predict_pytorch(dl_model,Xte,pt,dl_n_out) if best=="DeepLearning" and dl_model is not None
                   else trained_m[best].predict(Xte))

            st.session_state.update({
                "trained":True,"model_store":trained_m,"scaler":sc,
                "feature_cols":list(X.columns),"problem_type":pt,
                "best_model":best,"scores":scores,"preds":preds,
                "y_test":y_test,"df_processed":df_w,"label_encoders":les,
                "enable_fe":enable_fe,"trained_at":datetime.now()
            })
            prog.progress(100,"Done!")
            st.balloons()
            st.success(f"✅ Best Model: **{best}** — Switch to 📊 Dashboard or 🔴 Live Data!")

            # Save training record to history
            dataset_name = st.session_state.dataset_file_name or "Unknown Dataset"
            best_score   = scores[best]
            save_prediction("ML/AI", dataset_name, best,
                {"dataset":dataset_name,"target":target,"problem_type":pt,
                 "rows":df.shape[0],"cols":df.shape[1],"features":list(X.columns[:10])},
                best_score,
                f"{'Accuracy: '+str(round(best_score*100,2))+'%' if pt=='classification' else 'RMSE: '+str(round(best_score,4))}",
                {"all_scores":{k:round(v,4) for k,v in scores.items()},
                 "best_model":best,"problem_type":pt,"target_col":target})

        except Exception as e:
            import traceback
            st.error(f"Training failed: {e}"); st.code(traceback.format_exc())

    if st.session_state.trained:
        scores=st.session_state.scores; pt=st.session_state.problem_type
        best=st.session_state.best_model; preds=st.session_state.preds
        y_test=st.session_state.y_test; target=st.session_state.target_col
        st.divider(); st.header("3. Model Performance")
        n_models=len(scores); cols=st.columns(n_models)
        for i,(name,score) in enumerate(scores.items()):
            is_best=name==best
            disp=f"{score*100:.2f}%" if pt=="classification" else f"{score:.4f}"
            icon="🧠" if name=="DeepLearning" else "🌲" if name=="RandomForest" else "⚡" if name=="XGBoost" else "💡"
            cols[i].markdown(f"""<div class="card" style="border-color:{'#00f5ff' if is_best else '#1f2937'};
                 box-shadow:{'0 0 20px #00f5ff33' if is_best else 'none'}">
                <div style="font-size:1.8rem;color:#00f5ff;font-weight:700;font-family:'Space Mono',monospace">{disp}</div>
                <div style="color:#aaa">{'⭐ ' if is_best else ''}{icon} {name}</div>
                <div style="color:#555;font-size:0.75rem">{'Accuracy' if pt=='classification' else 'RMSE'}</div>
            </div>""", unsafe_allow_html=True)
        st.success(f"🏆 Best Model: **{best}**"); st.divider()

        st.header("4. ⚡ Real-Time Prediction")
        now_r=datetime.now()
        st.markdown(f'<span class="ts">📅 {now_r.strftime("%Y-%m-%d")}</span>&nbsp;'
                    f'<span class="ts">⏰ {now_r.strftime("%H:%M:%S")}</span>&nbsp;'
                    f'<span class="ts">🌍 {now_r.strftime("%A")}</span>', unsafe_allow_html=True)
        orig_df=st.session_state.df_raw.copy()
        orig_cols=[c for c in orig_df.columns if c!=target]
        user_in={}; icols=st.columns(3)
        for i,col in enumerate(orig_cols):
            with icols[i%3]:
                cd=orig_df[col]
                if cd.dtype=="object":
                    user_in[col]=st.selectbox(col,cd.dropna().unique().tolist(),key=f"p_{col}")
                else:
                    user_in[col]=st.number_input(col,min_value=float(cd.min()),max_value=float(cd.max()),
                                                  value=float(cd.mean()),key=f"p_{col}")

        if st.button("⚡ PREDICT NOW",use_container_width=True,type="primary"):
            try:
                pt2=datetime.now(); inp=pd.DataFrame([user_in])
                les=st.session_state.label_encoders
                for col in inp.select_dtypes(include="object").columns:
                    if col in les:
                        le=les[col]; val=inp[col].values[0]
                        inp[col]=le.transform([val if val in le.classes_ else le.classes_[0]])
                    else: inp[col]=0
                if st.session_state.enable_fe:
                    for col in list(inp.select_dtypes(include=np.number).columns):
                        inp[f"{col}_sq"]=inp[col]**2
                        if (inp[col]>0).all(): inp[f"{col}_log"]=np.log1p(inp[col])
                for col in st.session_state.feature_cols:
                    if col not in inp.columns: inp[col]=0
                inp=inp[st.session_state.feature_cols]; inp_sc=st.session_state.scaler.transform(inp)
                if best=="DeepLearning" and TORCH_AVAILABLE:
                    result=predict_pytorch(st.session_state.model_store["DeepLearning"],
                                           inp_sc,pt,st.session_state.dl_n_out)[0]
                else: result=st.session_state.model_store[best].predict(inp_sc)[0]
                disp_r=round(float(result),4) if pt=="regression" else int(result)

                r1,r2=st.columns([2,1])
                with r1:
                    st.markdown(f"""<div class="result-box">
                        <div style="color:#888;font-size:0.9rem">PREDICTION RESULT</div>
                        <div class="result-val">{disp_r}</div>
                        <div style="color:#7b2fff;font-size:0.85rem">{best} | {pt2.strftime('%H:%M:%S')}</div>
                    </div>""", unsafe_allow_html=True)
                with r2:
                    st.markdown(f"""<div class="card">
                        <div style="color:#aaa;font-size:0.8rem;margin-bottom:6px">INFO</div>
                        <div style="color:#e0e0ff;font-size:0.85rem">Model: <b>{best}</b></div>
                        <div style="color:#e0e0ff;font-size:0.85rem">Type: <b>{pt}</b></div>
                        <div style="color:#e0e0ff;font-size:0.85rem">Date: <b>{pt2.strftime('%Y-%m-%d')}</b></div>
                        <div style="color:#e0e0ff;font-size:0.85rem">Time: <b>{pt2.strftime('%H:%M:%S')}</b></div>
                    </div>""", unsafe_allow_html=True)
                st.success(f"Predicted at {pt2.strftime('%Y-%m-%d %H:%M:%S')}")

                # Save this prediction to history
                dataset_name2=st.session_state.dataset_file_name or "Unknown Dataset"
                save_prediction("ML/AI", dataset_name2, best,
                    {col: user_in[col] for col in list(user_in.keys())[:15]},
                    float(disp_r), str(disp_r),
                    {"problem_type":pt,"target_col":target,"timestamp":pt2.strftime('%Y-%m-%d %H:%M:%S')})

            except Exception as e:
                import traceback; st.error(f"Prediction error: {e}"); st.code(traceback.format_exc())

# ══════════════════════════════════════════════════════════════════
# PAGE: 📈 YAHOO FINANCE
# ══════════════════════════════════════════════════════════════════
elif page == "📈 Yahoo Finance":
    st.markdown("## 📈 Yahoo Finance — Live Stock Tracker")
    yf_col1,yf_col2,yf_col3=st.columns([2,2,1])
    with yf_col1:
        popular=["AAPL","TSLA","GOOGL","MSFT","NVDA","AMZN","META","NFLX","AMD","INTC"]
        sym_select=st.selectbox("📌 Popular Symbols",popular,
                                index=popular.index(st.session_state.yf_symbol)
                                if st.session_state.yf_symbol in popular else 0)
    with yf_col2:
        sym_custom=st.text_input("✏️ Or type any symbol",value="",placeholder="e.g. INFY, TCS, RELIANCE.NS")
    with yf_col3:
        st.markdown("<br>",unsafe_allow_html=True)
        manual_fetch=st.button("🔄 Fetch Now",use_container_width=True,type="primary")

    active_sym=sym_custom.upper().strip() if sym_custom.strip() else sym_select
    if active_sym!=st.session_state.yf_symbol:
        st.session_state.yf_symbol=active_sym
        st.session_state.yf_history=pd.DataFrame()
        st.session_state.yf_model=None; st.session_state.yf_scaler=None
        st.session_state.yf_trained_at=None; st.session_state.yf_last_refresh=None

    now_ts=datetime.now(); last_yf=st.session_state.yf_last_refresh
    need_refresh=(last_yf is None or (now_ts-last_yf).total_seconds()>=60 or manual_fetch)

    if need_refresh:
        with st.spinner(f"📡 Fetching {active_sym}..."):
            tick=fetch_yf_live(active_sym)
            if tick:
                hist=st.session_state.yf_history
                hist=pd.concat([hist,pd.DataFrame([tick])],ignore_index=True).tail(120)
                st.session_state.yf_history=hist
                st.session_state.yf_last_refresh=now_ts
                if len(hist)>=12: train_yf_model(hist)
                save_prediction("Yahoo",active_sym,"Yahoo Finance API",
                    {"symbol":active_sym,"open":tick['open'],"high":tick['high'],
                     "low":tick['low'],"volume":tick['volume'],"prev_close":tick['prev_close']},
                    tick['price'],f"{tick['currency']} {tick['price']:,.2f}",
                    {"change":tick['change'],"change_pct":tick['change_pct'],
                     "exchange":tick['exchange'],"52w_high":tick['52w_high'],"52w_low":tick['52w_low']})
            else: st.error(f"❌ Could not fetch {active_sym}")

    last_yf2=st.session_state.yf_last_refresh
    if last_yf2:
        elapsed=int((now_ts-last_yf2).total_seconds()); remaining=max(0,60-elapsed)
        pct=int((elapsed/60)*100)
        rc1,rc2,rc3=st.columns([3,1,1])
        with rc1: st.progress(pct,f"⏱️ Next auto-refresh in {remaining}s | Last: {last_yf2.strftime('%H:%M:%S')}")
        with rc2:
            n_pts=len(st.session_state.yf_history); ta=st.session_state.yf_trained_at
            st.success(f"✅ Model ({n_pts} pts)") if ta else st.info(f"⏳ {n_pts}/12 pts")
        with rc3:
            if st.button("🔁 Retrain",use_container_width=True):
                ok=train_yf_model(st.session_state.yf_history)
                st.success("Retrained!" if ok else "Need more data"); st.rerun()

    if last_yf2 and (now_ts-last_yf2).total_seconds()>=60:
        time.sleep(0.5); st.rerun()

    hist_df=st.session_state.yf_history; sym=active_sym
    if len(hist_df)==0: st.info(f"Click 🔄 Fetch Now to load {sym} data."); st.stop()

    latest=hist_df.iloc[-1]; prev_yf=hist_df.iloc[-2] if len(hist_df)>1 else latest
    st.markdown('<div class="section-title">📊 Live Snapshot</div>',unsafe_allow_html=True)
    k1,k2,k3,k4,k5=st.columns(5)
    chg=latest["change"]; chg_pct=latest["change_pct"]
    chg_cls="up" if chg>=0 else "down"; arrow="▲" if chg>=0 else "▼"

    with k1:
        st.markdown(f"""<div class="kpi">
            <div class="kpi-val" style="color:#00f5ff">{latest['currency']} {fmt(latest['price'])}</div>
            <div class="kpi-label">💰 {sym} Price</div>
            <div class="kpi-sub"><span class="{chg_cls}">{arrow} {latest['currency']} {abs(chg):.2f} ({abs(chg_pct):.2f}%)</span></div>
        </div>""", unsafe_allow_html=True)
    with k2:
        st.markdown(f"""<div class="kpi">
            <div class="kpi-val" style="color:#10b981">{latest['currency']} {fmt(latest['high'])}</div>
            <div class="kpi-label">📈 Day High</div>
            <div class="kpi-sub neutral">Low: {latest['currency']} {fmt(latest['low'])}</div>
        </div>""", unsafe_allow_html=True)
    with k3:
        st.markdown(f"""<div class="kpi">
            <div class="kpi-val" style="color:#7b2fff">{latest['currency']} {fmt(latest['open'])}</div>
            <div class="kpi-label">🔔 Open</div>
            <div class="kpi-sub neutral">Prev Close: {latest['currency']} {fmt(latest['prev_close'])}</div>
        </div>""", unsafe_allow_html=True)
    with k4:
        st.markdown(f"""<div class="kpi">
            <div class="kpi-val" style="color:#f59e0b">{fmt(latest['volume'])}</div>
            <div class="kpi-label">📦 Volume</div>
            <div class="kpi-sub neutral">{latest.get('exchange','')}</div>
        </div>""", unsafe_allow_html=True)
    with k5:
        pred_next=predict_yf_next(hist_df)
        if pred_next:
            dir_next="▲" if pred_next>latest["price"] else "▼"
            col_next="#10b981" if pred_next>latest["price"] else "#ef4444"
            diff_next=pred_next-latest["price"]
            st.markdown(f"""<div class="kpi">
                <div class="kpi-val" style="color:{col_next}">{latest['currency']} {fmt(pred_next)}</div>
                <div class="kpi-label">🤖 ML Next Predicted</div>
                <div class="kpi-sub"><span style="color:{col_next}">{dir_next} {abs(diff_next):.2f}</span></div>
            </div>""", unsafe_allow_html=True)
            save_prediction("Yahoo",active_sym,"XGBoost + Lag Features",
                {"symbol":active_sym,"current_price":float(latest['price']),"change_pct":float(chg_pct)},
                pred_next,f"{latest['currency']} {pred_next:,.2f}",
                {"direction":"UP" if pred_next>latest["price"] else "DOWN","change":round(diff_next,4)})
        else:
            st.markdown(f"""<div class="kpi">
                <div class="kpi-val" style="color:#6b7280">—</div>
                <div class="kpi-label">🤖 ML Predicting...</div>
                <div class="kpi-sub neutral">Collecting data</div>
            </div>""", unsafe_allow_html=True)

    st.divider()
    if len(hist_df)>=3:
        hc=hist_df.copy().reset_index(drop=True); preds_all=[]
        for i in range(len(hc)):
            sub=hc.iloc[:i+1]
            p=predict_yf_next(sub) if len(sub)>=4 else None
            preds_all.append(p)
        hc["ml_pred"]=preds_all
        fig_live=go.Figure()
        fig_live.add_trace(go.Scatter(x=hc["timestamp"],y=hc["price"],name="Actual Price",
            line=dict(color="#00f5ff",width=2.5),fill="tozeroy",fillcolor="rgba(0,245,255,0.04)"))
        pred_valid=hc[hc["ml_pred"].notna()]
        if len(pred_valid)>0:
            fig_live.add_trace(go.Scatter(x=pred_valid["timestamp"],y=pred_valid["ml_pred"],
                name="ML Predicted",line=dict(color="#ff006e",width=2,dash="dot")))
        fig_live.update_layout(title=f"📈 {sym} — Live Price + ML Prediction",
            template="plotly_dark",plot_bgcolor="#0d1117",paper_bgcolor="#0d1117",
            height=360,margin=dict(t=50,b=30,l=30,r=30),legend=dict(orientation="h",y=1.12))
        st.plotly_chart(fig_live,use_container_width=True)

    if len(hist_df)>=5:
        fig_candle=go.Figure(data=[go.Candlestick(
            x=hist_df["timestamp"],open=hist_df["open"],high=hist_df["high"],
            low=hist_df["low"],close=hist_df["price"],
            increasing_line_color="#10b981",decreasing_line_color="#ef4444",name=sym)])
        fig_candle.update_layout(title=f"🕯️ {sym} — Candlestick (60s)",template="plotly_dark",
            plot_bgcolor="#0d1117",paper_bgcolor="#0d1117",height=300,
            margin=dict(t=50,b=30,l=30,r=30),xaxis_rangeslider_visible=False)
        st.plotly_chart(fig_candle,use_container_width=True)

    st.divider()
    st.markdown('<div class="section-title">📅 Today · Yesterday · Tomorrow</div>',unsafe_allow_html=True)
    tab_today,tab_yest,tab_tom=st.tabs(["📅 Today","📆 Yesterday","🔮 Tomorrow (ML Prediction)"])
    daily_rows=fetch_yf_daily(sym,days=7)
    today_str=datetime.now().strftime("%Y-%m-%d")
    yesterday_str=(datetime.now()-timedelta(days=1)).strftime("%Y-%m-%d")
    tomorrow_str=(datetime.now()+timedelta(days=1)).strftime("%Y-%m-%d")

    with tab_today:
        st.markdown(f"#### 📅 {sym} — Today ({today_str})")
        if len(hist_df)>=2:
            td1,td2,td3,td4=st.columns(4)
            with td1:
                st.markdown(f"""<div class="kpi">
                    <div class="kpi-val" style="color:#00f5ff">{latest['currency']} {fmt(latest['price'])}</div>
                    <div class="kpi-label">💰 Current Price</div>
                    <div class="kpi-sub"><span class="{chg_cls}">{arrow} {abs(chg_pct):.2f}% today</span></div>
                </div>""", unsafe_allow_html=True)
            with td2:
                st.markdown(f"""<div class="kpi">
                    <div class="kpi-val" style="color:#10b981">{latest['currency']} {fmt(latest['high'])}</div>
                    <div class="kpi-label">📈 Day High</div>
                    <div class="kpi-sub neutral">as of {latest['timestamp'].strftime('%H:%M')}</div>
                </div>""", unsafe_allow_html=True)
            with td3:
                st.markdown(f"""<div class="kpi">
                    <div class="kpi-val" style="color:#ef4444">{latest['currency']} {fmt(latest['low'])}</div>
                    <div class="kpi-label">📉 Day Low</div>
                    <div class="kpi-sub neutral">Range: {latest['currency']} {fmt(latest['high']-latest['low'])}</div>
                </div>""", unsafe_allow_html=True)
            with td4:
                pred_td=predict_yf_next(hist_df)
                if pred_td:
                    d_t="▲" if pred_td>latest["price"] else "▼"
                    c_t="#10b981" if pred_td>latest["price"] else "#ef4444"
                    st.markdown(f"""<div class="kpi">
                        <div class="kpi-val" style="color:{c_t}">{latest['currency']} {fmt(pred_td)}</div>
                        <div class="kpi-label">🤖 Next 60s Predicted</div>
                        <div class="kpi-sub"><span style="color:{c_t}">{d_t} {abs(pred_td-latest['price']):.2f}</span></div>
                    </div>""", unsafe_allow_html=True)
        if len(hist_df)>=5:
            v_colors=["#10b981" if hist_df["price"].iloc[i]>=hist_df["price"].iloc[max(i-1,0)] else "#ef4444"
                      for i in range(len(hist_df))]
            fig_vol=go.Figure(go.Bar(x=hist_df["timestamp"],y=hist_df["volume"],marker_color=v_colors,name="Volume"))
            fig_vol.update_layout(title=f"📦 {sym} — Volume Today",template="plotly_dark",
                plot_bgcolor="#0d1117",paper_bgcolor="#0d1117",height=220,margin=dict(t=40,b=20,l=20,r=20))
            st.plotly_chart(fig_vol,use_container_width=True)
        disp=hist_df.tail(15).copy()
        disp["timestamp"]=disp["timestamp"].dt.strftime("%H:%M:%S")
        disp["change_pct"]=disp["change_pct"].apply(lambda x:f"{'▲' if x>=0 else '▼'} {abs(x):.2f}%")
        st.dataframe(disp[["timestamp","price","open","high","low","volume","change_pct"]],
                     use_container_width=True,height=280)

    with tab_yest:
        st.markdown(f"#### 📆 {sym} — Yesterday ({yesterday_str})")
        yest_data=next((r for r in reversed(daily_rows) if r["date"]==yesterday_str),None)
        if not yest_data and daily_rows:
            yest_data=daily_rows[-2] if len(daily_rows)>=2 else daily_rows[-1]
        if yest_data:
            chg_y=yest_data["close"]-yest_data["open"]
            pct_y=chg_y/max(yest_data["open"],1)*100
            cls_y="up" if chg_y>=0 else "down"; arr_y="▲" if chg_y>=0 else "▼"
            y1,y2,y3,y4,y5=st.columns(5)
            with y1:
                st.markdown(f"""<div class="kpi">
                    <div class="kpi-val" style="color:#00f5ff">{fmt(yest_data['close'])}</div>
                    <div class="kpi-label">📌 Closing Price</div>
                    <div class="kpi-sub"><span class="{cls_y}">{arr_y} {abs(pct_y):.2f}% on day</span></div>
                </div>""", unsafe_allow_html=True)
            with y2:
                st.markdown(f"""<div class="kpi">
                    <div class="kpi-val" style="color:#7b2fff">{fmt(yest_data['open'])}</div>
                    <div class="kpi-label">🔔 Open</div>
                    <div class="kpi-sub neutral">{yest_data['date']}</div>
                </div>""", unsafe_allow_html=True)
            with y3:
                st.markdown(f"""<div class="kpi">
                    <div class="kpi-val" style="color:#10b981">{fmt(yest_data['high'])}</div>
                    <div class="kpi-label">📈 High</div>
                    <div class="kpi-sub neutral">Low: {fmt(yest_data['low'])}</div>
                </div>""", unsafe_allow_html=True)
            with y4:
                st.markdown(f"""<div class="kpi">
                    <div class="kpi-val" style="color:#f59e0b">{fmt(yest_data['volume'])}</div>
                    <div class="kpi-label">📦 Volume</div>
                </div>""", unsafe_allow_html=True)
            with y5:
                rng_y=yest_data["high"]-yest_data["low"]
                st.markdown(f"""<div class="kpi">
                    <div class="kpi-val" style="color:#ff006e">{fmt(rng_y)}</div>
                    <div class="kpi-label">↕️ Day Range</div>
                    <div class="kpi-sub neutral">{fmt(yest_data['low'])} — {fmt(yest_data['high'])}</div>
                </div>""", unsafe_allow_html=True)
            ybc1,ybc2=st.columns(2)
            with ybc1:
                fig_y=go.Figure(go.Bar(x=["Open","High","Low","Close"],
                    y=[yest_data["open"],yest_data["high"],yest_data["low"],yest_data["close"]],
                    marker_color=["#7b2fff","#10b981","#ef4444","#00f5ff"]))
                fig_y.update_layout(title=f"📊 {sym} Yesterday OHLC",template="plotly_dark",
                    plot_bgcolor="#0d1117",paper_bgcolor="#0d1117",height=280,margin=dict(t=50,b=20,l=20,r=20))
                st.plotly_chart(fig_y,use_container_width=True)
            with ybc2:
                if daily_rows:
                    df_daily=pd.DataFrame(daily_rows).tail(5)
                    df_daily["change"]=df_daily["close"]-df_daily["open"]
                    df_daily["change%"]=((df_daily["change"]/df_daily["open"])*100).round(2).astype(str)+"%"
                    st.dataframe(df_daily[["date","open","high","low","close","volume","change%"]],
                                 use_container_width=True,height=220)

    with tab_tom:
        st.markdown(f"#### 🔮 {sym} — Tomorrow Prediction ({tomorrow_str})")
        if st.session_state.yf_model is None:
            st.warning("⏳ Model not trained yet.")
        else:
            pred_tom=predict_yf_tomorrow(hist_df,daily_rows)
            current_price=latest["price"]; ta_yf=st.session_state.yf_trained_at
            if pred_tom:
                diff_tom=pred_tom-current_price; pct_tom=diff_tom/max(current_price,1)*100
                col_tom="#10b981" if diff_tom>0 else "#ef4444"
                arr_tom="▲" if diff_tom>0 else "▼"
                bull_bear="🟢 BULLISH" if diff_tom>0 else "🔴 BEARISH"
                st.markdown(f"""<div class="result-box" style="margin:16px 0;padding:30px">
                    <div style="color:#888;font-size:0.9rem;letter-spacing:2px">
                        🤖 ML PREDICTED CLOSING PRICE — TOMORROW
                    </div>
                    <div style="font-size:3.5rem;font-weight:800;font-family:'Space Mono',monospace;color:{col_tom}">
                        {latest['currency']} {pred_tom:,.2f}
                    </div>
                    <div style="font-size:1.3rem;color:{col_tom};margin:8px 0">
                        {arr_tom} {latest['currency']} {abs(diff_tom):.2f} &nbsp;|&nbsp;
                        {arr_tom} {abs(pct_tom):.2f}% &nbsp;|&nbsp; {bull_bear}
                    </div>
                    <div style="color:#6b7280;font-size:0.82rem;margin-top:10px">
                        XGBoost + Lag Features + Rolling Stats &nbsp;|&nbsp;
                        Trained: {ta_yf.strftime('%H:%M:%S') if ta_yf else '—'} &nbsp;|&nbsp;
                        Based on {len(hist_df)} live ticks + {len(daily_rows)} daily bars
                    </div>
                </div>""", unsafe_allow_html=True)

                save_prediction("Yahoo",active_sym,"XGBoost Tomorrow",
                    {"symbol":active_sym,"current_price":float(current_price),
                     "daily_bars":len(daily_rows),"live_ticks":len(hist_df)},
                    pred_tom,f"Tomorrow: {latest['currency']} {pred_tom:,.2f}",
                    {"direction":"UP" if diff_tom>0 else "DOWN",
                     "pct_change":round(pct_tom,2),"sentiment":bull_bear})

                if len(hist_df)>=10:
                    recent_prices=hist_df["price"].tail(10).values
                    price_std=float(np.std(recent_prices))
                    low_bound=pred_tom-price_std*1.5; high_bound=pred_tom+price_std*1.5
                    cr1,cr2,cr3=st.columns(3)
                    with cr1:
                        st.markdown(f"""<div class="kpi">
                            <div class="kpi-val" style="color:#ef4444">{latest['currency']} {low_bound:,.2f}</div>
                            <div class="kpi-label">📉 Lower Bound</div>
                            <div class="kpi-sub neutral">-1.5σ confidence</div>
                        </div>""", unsafe_allow_html=True)
                    with cr2:
                        st.markdown(f"""<div class="kpi">
                            <div class="kpi-val" style="color:{col_tom}">{latest['currency']} {pred_tom:,.2f}</div>
                            <div class="kpi-label">🎯 Target Prediction</div>
                            <div class="kpi-sub neutral">ML Best Estimate</div>
                        </div>""", unsafe_allow_html=True)
                    with cr3:
                        st.markdown(f"""<div class="kpi">
                            <div class="kpi-val" style="color:#10b981">{latest['currency']} {high_bound:,.2f}</div>
                            <div class="kpi-label">📈 Upper Bound</div>
                            <div class="kpi-sub neutral">+1.5σ confidence</div>
                        </div>""", unsafe_allow_html=True)

                    if len(daily_rows)>=3:
                        hist_prices=[daily_rows[-3]["close"],daily_rows[-2]["close"],current_price,pred_tom]
                    else:
                        hist_prices=[current_price*0.99,current_price*0.995,current_price,pred_tom]
                    days_label=["2 days ago","Yesterday","Today","Tomorrow (Predicted)"]
                    fig_tom=go.Figure()
                    fig_tom.add_trace(go.Scatter(x=days_label[:3],y=hist_prices[:3],name="Historical",
                        line=dict(color="#00f5ff",width=3),mode="lines+markers",marker=dict(size=10)))
                    fig_tom.add_trace(go.Scatter(x=[days_label[2],days_label[3]],
                        y=[hist_prices[2],hist_prices[3]],name="Prediction",
                        line=dict(color=col_tom,width=3,dash="dash"),mode="lines+markers",
                        marker=dict(size=14,symbol="star")))
                    fig_tom.update_layout(title=f"🔮 {sym} — Historical + Tomorrow Prediction",
                        template="plotly_dark",plot_bgcolor="#0d1117",paper_bgcolor="#0d1117",
                        height=340,margin=dict(t=50,b=30,l=30,r=30))
                    st.plotly_chart(fig_tom,use_container_width=True)
            else:
                st.warning("Prediction failed. Fetch more data.")
        st.caption("⚠️ ML prediction only. Not financial advice.")

# ══════════════════════════════════════════════════════════════════
# PAGE: 🛢️ CRUDE OIL
# ══════════════════════════════════════════════════════════════════
elif page == "🛢️ Crude Oil":
    st.markdown("## 🛢️ Crude Oil Live Tracker — Ensemble ML Prediction")
    oc1,oc2,oc3=st.columns([2,2,1])
    with oc1:
        oil_choice=st.selectbox("🛢️ Oil Type",list(OIL_SYMBOLS.keys()),
                                index=list(OIL_SYMBOLS.keys()).index(st.session_state.oil_type)
                                if st.session_state.oil_type in OIL_SYMBOLS else 0)
    with oc2:
        oil_sym=OIL_SYMBOLS[oil_choice]
        st.markdown(f"<br><span style='color:#f59e0b;font-weight:700'>Symbol: `{oil_sym}`</span>",unsafe_allow_html=True)
    with oc3:
        st.markdown("<br>",unsafe_allow_html=True)
        oil_manual=st.button("🔄 Fetch Now",use_container_width=True,type="primary")

    if oil_choice!=st.session_state.oil_type:
        st.session_state.oil_type=oil_choice; st.session_state.oil_history=pd.DataFrame()
        st.session_state.oil_model=None; st.session_state.oil_scaler=None
        st.session_state.oil_trained_at=None; st.session_state.oil_train_rmse=None
        st.session_state.oil_last_refresh=None; st.session_state.oil_daily_cache={}

    oil_now=datetime.now(); oil_last=st.session_state.oil_last_refresh
    oil_elapsed=int((oil_now-oil_last).total_seconds()) if oil_last else 61
    oil_need_rf=oil_elapsed>=60 or oil_manual
    oil_remain=max(0,60-oil_elapsed); oil_pct=int(min(oil_elapsed/60*100,100))
    st.progress(oil_pct,f"⏱️ Next refresh in {oil_remain}s | Last: {oil_last.strftime('%H:%M:%S') if oil_last else '—'}")

    if oil_need_rf:
        with st.spinner(f"📡 Fetching {oil_choice} ({oil_sym})..."):
            oil_tick=fetch_stock(oil_sym)
        if oil_tick:
            oh=st.session_state.oil_history
            oh=pd.concat([oh,pd.DataFrame([oil_tick])],ignore_index=True).tail(150)
            st.session_state.oil_history=oh; st.session_state.oil_last_refresh=oil_now
            if len(oh)>=20 and st.session_state.oil_model is None:
                with st.spinner("🧠 Training XGB+LGB+RF ensemble..."):
                    _train_oil_ensemble(oh)
            elif len(oh)>=20 and len(oh)%15==0:
                with st.spinner("🔁 Auto-retraining..."): _train_oil_ensemble(oh)
            save_prediction("Oil",oil_choice,"Yahoo Finance API",
                {"symbol":oil_sym,"oil_type":oil_choice,"open":oil_tick['open'],
                 "high":oil_tick['high'],"low":oil_tick['low'],"volume":oil_tick['volume']},
                oil_tick['price'],f"${oil_tick['price']:,.2f}",
                {"prev_close":oil_tick['prev_close']})
        else: st.error(f"❌ Could not fetch {oil_sym}. Market may be closed.")

    if oil_sym not in st.session_state.oil_daily_cache:
        oil_daily=fetch_yf_daily(oil_sym,days=60)
        st.session_state.oil_daily_cache[oil_sym]=oil_daily
    else: oil_daily=st.session_state.oil_daily_cache[oil_sym]

    oil_hist=st.session_state.oil_history
    if len(oil_hist)==0: st.info("⏳ Waiting for data. Click 🔄 Fetch Now"); st.stop()

    oil_lat=oil_hist.iloc[-1]; oil_cur=float(oil_lat["price"])
    oil_chg=float(oil_lat.get("change",oil_cur-oil_lat.get("prev_close",oil_cur)))
    oil_pct2=float(oil_lat.get("change_pct",0))
    oil_arr="▲" if oil_chg>=0 else "▼"; oil_cls="up" if oil_chg>=0 else "down"
    oil_pred=_predict_oil_next(oil_hist)

    ms1,ms2,ms3=st.columns([3,2,1])
    with ms1:
        if st.session_state.oil_model:
            ta_o=st.session_state.oil_trained_at; rm_o=st.session_state.oil_train_rmse; n_o=len(oil_hist)
            st.success(f"✅ Ensemble Ready (XGBoost+LightGBM+RandomForest) | {n_o} ticks | RMSE: ${rm_o:.4f}")
        else: st.warning(f"⏳ Training after 20 ticks — {len(oil_hist)}/20 collected")
    with ms3:
        if len(oil_hist)>=20:
            if st.button("🔁 Retrain",use_container_width=True):
                ok=_train_oil_ensemble(oil_hist)
                st.success("✅ Retrained!" if ok else "❌ Failed"); st.rerun()

    st.divider()
    st.markdown(f'<div class="section-title">🛢️ {oil_choice} ({oil_sym}) Live Snapshot</div>',unsafe_allow_html=True)
    yk1,yk2,yk3,yk4,yk5,yk6=st.columns(6)
    with yk1:
        st.markdown(f"""<div class="kpi">
            <div class="kpi-val" style="color:#f59e0b">{cfmt(oil_cur)}</div>
            <div class="kpi-label">💰 {oil_choice} Price</div>
            <div class="kpi-sub"><span class="{oil_cls}">{oil_arr} {csym()}{abs(cv(oil_chg)):.2f} ({abs(oil_pct2):.2f}%)</span></div>
        </div>""", unsafe_allow_html=True)
    with yk2:
        st.markdown(f"""<div class="kpi">
            <div class="kpi-val" style="color:#7b2fff">{cfmt(float(oil_lat.get('open',oil_cur)))}</div>
            <div class="kpi-label">🔔 Open</div>
            <div class="kpi-sub neutral">Prev: ${float(oil_lat.get('prev_close',oil_cur)):,.2f}</div>
        </div>""", unsafe_allow_html=True)
    with yk3:
        st.markdown(f"""<div class="kpi">
            <div class="kpi-val" style="color:#10b981">{cfmt(float(oil_lat.get('high',oil_cur)))}</div>
            <div class="kpi-label">📈 Day High</div>
            <div class="kpi-sub neutral">Low: ${float(oil_lat.get('low',oil_cur)):,.2f}</div>
        </div>""", unsafe_allow_html=True)
    oil_rng=float(oil_lat.get("high",oil_cur))-float(oil_lat.get("low",oil_cur))
    with yk4:
        st.markdown(f"""<div class="kpi">
            <div class="kpi-val" style="color:#ef4444">{cfmt(oil_rng)}</div>
            <div class="kpi-label">↕️ Day Range</div>
            <div class="kpi-sub neutral">{len(oil_hist)} ticks collected</div>
        </div>""", unsafe_allow_html=True)
    with yk5:
        rm_o2=st.session_state.oil_train_rmse
        col_r2="#10b981" if rm_o2 and rm_o2<0.5 else "#f59e0b" if rm_o2 and rm_o2<2 else "#6b7280"
        st.markdown(f"""<div class="kpi">
            <div class="kpi-val" style="color:{col_r2}">{'$'+f'{rm_o2:.4f}' if rm_o2 else '—'}</div>
            <div class="kpi-label">📐 Model RMSE</div>
            <div class="kpi-sub neutral">Ensemble accuracy</div>
        </div>""", unsafe_allow_html=True)
    with yk6:
        if oil_pred:
            diff_p=oil_pred-oil_cur; p_arr="▲" if diff_p>=0 else "▼"; p_cls="up" if diff_p>=0 else "down"
            st.markdown(f"""<div class="kpi" style="border-color:#f59e0b44">
                <div class="kpi-val" style="color:#f59e0b">{cfmt(oil_pred)}</div>
                <div class="kpi-label">🤖 ML Next 60s</div>
                <div class="kpi-sub"><span class="{p_cls}">{p_arr} {csym()}{abs(cv(diff_p)):.2f}</span></div>
            </div>""", unsafe_allow_html=True)
            save_prediction("Oil",oil_choice,"XGB+LGB+RF Ensemble",
                {"symbol":oil_sym,"oil_type":oil_choice,"current_price":float(oil_cur)},
                oil_pred,f"${oil_pred:,.2f}",
                {"direction":"UP" if diff_p>=0 else "DOWN","rmse":rm_o2})
        else:
            st.markdown(f"""<div class="kpi">
                <div class="kpi-val" style="color:#6b7280">⏳</div>
                <div class="kpi-label">🤖 Training...</div>
                <div class="kpi-sub neutral">{len(oil_hist)}/20 ticks</div>
            </div>""", unsafe_allow_html=True)

    # Technical Indicators
    if len(oil_hist)>=10:
        st.markdown('<div class="section-title">📐 Technical Indicators</div>',unsafe_allow_html=True)
        d_ind,_=_build_oil_features(oil_hist); li=d_ind.iloc[-1]
        ti1,ti2,ti3,ti4,ti5=st.columns(5)
        rsi_v=float(li.get("rsi14",50))
        rsi_c="#ef4444" if rsi_v>70 else "#10b981" if rsi_v<30 else "#f59e0b"
        rsi_t="OVERBOUGHT 🔴" if rsi_v>70 else "OVERSOLD 🟢" if rsi_v<30 else "NEUTRAL ⚪"
        with ti1:
            st.markdown(f"""<div class="kpi">
                <div class="kpi-val" style="color:{rsi_c}">{rsi_v:.1f}</div>
                <div class="kpi-label">RSI (14)</div>
                <div class="kpi-sub" style="color:{rsi_c}">{rsi_t}</div>
            </div>""", unsafe_allow_html=True)
        macd_v=float(li.get("macd",0)); mac_s=float(li.get("macd_signal",0))
        mac_c="#10b981" if macd_v>mac_s else "#ef4444"; mac_t="BULLISH 📈" if macd_v>mac_s else "BEARISH 📉"
        with ti2:
            st.markdown(f"""<div class="kpi">
                <div class="kpi-val" style="color:{mac_c}">{macd_v:.3f}</div>
                <div class="kpi-label">MACD</div>
                <div class="kpi-sub" style="color:{mac_c}">{mac_t}</div>
            </div>""", unsafe_allow_html=True)
        bb_p=float(li.get("bb_pos",0.5))
        bb_c="#ef4444" if bb_p>0.85 else "#10b981" if bb_p<0.15 else "#f59e0b"
        bb_t="Upper Band 🔴" if bb_p>0.7 else "Lower Band 🟢" if bb_p<0.3 else "Mid Band ⚪"
        with ti3:
            st.markdown(f"""<div class="kpi">
                <div class="kpi-val" style="color:{bb_c}">{bb_p:.2f}</div>
                <div class="kpi-label">Bollinger Position</div>
                <div class="kpi-sub" style="color:{bb_c}">{bb_t}</div>
            </div>""", unsafe_allow_html=True)
        atr_v=float(li.get("atr5",0))
        with ti4:
            st.markdown(f"""<div class="kpi">
                <div class="kpi-val" style="color:#06b6d4">{cfmt(atr_v,dec=3)}</div>
                <div class="kpi-label">ATR (5)</div>
                <div class="kpi-sub neutral">Volatility</div>
            </div>""", unsafe_allow_html=True)
        mom5_v=float(li.get("mom5",0)); m_c="#10b981" if mom5_v>0 else "#ef4444"; m_a="▲" if mom5_v>0 else "▼"
        with ti5:
            st.markdown(f"""<div class="kpi">
                <div class="kpi-val" style="color:{m_c}">{m_a} ${abs(mom5_v):.3f}</div>
                <div class="kpi-label">Momentum (5)</div>
                <div class="kpi-sub" style="color:{m_c}">{'Uptrend 📈' if mom5_v>0 else 'Downtrend 📉'}</div>
            </div>""", unsafe_allow_html=True)

    st.divider()
    if len(oil_hist)>=3:
        lc1,lc2=st.columns([3,2])
        with lc1:
            d_ch,_=_build_oil_features(oil_hist); batch_p=_oil_batch_predict(oil_hist)
            fig_oil=go.Figure()
            if "bb_upper" in d_ch.columns and len(d_ch)>=5:
                fig_oil.add_trace(go.Scatter(x=oil_hist["timestamp"],y=d_ch["bb_upper"],
                    line=dict(color="rgba(245,158,11,0.25)",width=1,dash="dot"),showlegend=False))
                fig_oil.add_trace(go.Scatter(x=oil_hist["timestamp"],y=d_ch["bb_lower"],
                    line=dict(color="rgba(245,158,11,0.25)",width=1,dash="dot"),
                    fill="tonexty",fillcolor="rgba(245,158,11,0.04)",showlegend=False))
            fig_oil.add_trace(go.Scatter(x=oil_hist["timestamp"],y=oil_hist["price"],
                name="Actual",line=dict(color="#f59e0b",width=2.5)))
            if len(batch_p)>=3:
                fig_oil.add_trace(go.Scatter(x=oil_hist["timestamp"].iloc[-len(batch_p):],y=batch_p,
                    name="ML Predicted",line=dict(color="#00f5ff",width=2,dash="dot")))
            fig_oil.update_layout(title=f"🛢️ {oil_choice} Price + ML Predicted + Bollinger Bands",
                template="plotly_dark",plot_bgcolor="#0d1117",paper_bgcolor="#0d1117",
                height=340,margin=dict(t=50,b=30,l=30,r=30),legend=dict(orientation="h",y=1.15),
                xaxis=dict(gridcolor="#1f2937"),yaxis=dict(gridcolor="#1f2937"))
            st.plotly_chart(fig_oil,use_container_width=True)
        with lc2:
            if len(oil_hist)>=10:
                d_r,_=_build_oil_features(oil_hist)
                fig_rsi2=go.Figure()
                fig_rsi2.add_trace(go.Scatter(x=oil_hist["timestamp"],y=d_r["rsi14"],
                    line=dict(color="#7b2fff",width=2),name="RSI (14)"))
                fig_rsi2.add_hline(y=70,line_dash="dash",line_color="#ef4444")
                fig_rsi2.add_hline(y=30,line_dash="dash",line_color="#10b981")
                fig_rsi2.update_layout(title="RSI",template="plotly_dark",
                    plot_bgcolor="#0d1117",paper_bgcolor="#0d1117",
                    height=165,margin=dict(t=35,b=10,l=20,r=20),yaxis=dict(range=[0,100]))
                st.plotly_chart(fig_rsi2,use_container_width=True)
                d_r["macd_h_col"]=["#10b981" if v>=0 else "#ef4444" for v in d_r["macd_hist"]]
                fig_macd2=go.Figure()
                fig_macd2.add_trace(go.Bar(x=oil_hist["timestamp"],y=d_r["macd_hist"],
                    marker_color=d_r["macd_h_col"],name="Histogram"))
                fig_macd2.add_trace(go.Scatter(x=oil_hist["timestamp"],y=d_r["macd"],
                    line=dict(color="#00f5ff",width=1.5),name="MACD"))
                fig_macd2.add_trace(go.Scatter(x=oil_hist["timestamp"],y=d_r["macd_signal"],
                    line=dict(color="#ff006e",width=1.5,dash="dash"),name="Signal"))
                fig_macd2.update_layout(title="MACD",template="plotly_dark",
                    plot_bgcolor="#0d1117",paper_bgcolor="#0d1117",
                    height=165,margin=dict(t=35,b=10,l=20,r=20))
                st.plotly_chart(fig_macd2,use_container_width=True)

    # Tomorrow prediction for oil
    st.divider()
    tomorrow_str2=(datetime.now()+timedelta(days=1)).strftime("%Y-%m-%d")
    if st.session_state.oil_model and oil_daily and len(oil_daily)>=10:
        st.markdown(f'<div class="section-title">🔮 Tomorrow Prediction — {tomorrow_str2}</div>',unsafe_allow_html=True)
        pred_tom2=_predict_oil_tomorrow(oil_hist,oil_daily)
        if pred_tom2:
            diff_t2=pred_tom2-oil_cur; pct_t2=diff_t2/max(oil_cur,0.001)*100
            col_t2="#10b981" if diff_t2>=0 else "#ef4444"
            arr_t2="▲" if diff_t2>=0 else "▼"
            sent_t2="🟢 BULLISH — Price may rise" if diff_t2>0 else "🔴 BEARISH — Price may fall"
            rm_t2=st.session_state.oil_train_rmse or 0; ta_t2=st.session_state.oil_trained_at
            st.markdown(f"""<div style="background:linear-gradient(135deg,#1a0f00,#0d1117);
                 border:2px solid #f59e0b;border-radius:18px;padding:28px;text-align:center;margin:12px 0">
                <div style="color:#6b7280;font-size:0.85rem;letter-spacing:2px;margin-bottom:8px">
                    🛢️ {oil_choice} — ENSEMBLE ML PREDICTED PRICE TOMORROW ({tomorrow_str2})
                </div>
                <div style="font-size:3.4rem;font-weight:800;font-family:'Space Mono',monospace;color:{col_t2}">
                    {cfmt(pred_tom2)}
                </div>
                <div style="font-size:1.3rem;color:{col_t2};margin:10px 0;font-weight:700">
                    {arr_t2} {csym()} {abs(cv(diff_t2)):.2f} &nbsp;·&nbsp; {arr_t2} {abs(pct_t2):.2f}% &nbsp;·&nbsp; {sent_t2}
                </div>
                <div style="color:#6b7280;font-size:0.8rem;margin-top:8px">
                    XGBoost + LightGBM + RandomForest · RSI · MACD · Bollinger · ATR ·
                    RMSE: {cfmt(rm_t2,dec=4)} · Trained: {ta_t2.strftime('%H:%M:%S') if ta_t2 else '—'}
                </div>
            </div>""", unsafe_allow_html=True)
            save_prediction("Oil",f"{oil_choice} Tomorrow","XGB+LGB+RF Ensemble",
                {"symbol":oil_sym,"oil_type":oil_choice,"current_price":float(oil_cur)},
                pred_tom2,f"Tomorrow: {cfmt(pred_tom2)}",
                {"direction":"UP" if diff_t2>=0 else "DOWN","pct_change":round(pct_t2,2),
                 "sentiment":sent_t2,"rmse":rm_t2})
    else:
        st.info("Need 20+ live ticks and 10+ daily bars for tomorrow prediction.")

    if oil_last and (datetime.now()-oil_last).total_seconds()>=60:
        time.sleep(0.5); st.rerun()

# ══════════════════════════════════════════════════════════════════
# PAGE: 📚 PREDICTION HISTORY — PERSISTENT STORE
# ══════════════════════════════════════════════════════════════════
elif page == "📚 Prediction History":
    st.markdown("## 📚 Prediction History")
    st.caption("All predictions are saved to disk — they persist even after restarting the app")

    records = load_history()

    if not records:
        st.info("No predictions saved yet. Make predictions from any page and they'll appear here!")
        st.stop()

    # ── Top KPIs ──
    st.markdown('<div class="section-title">📊 Overview</div>', unsafe_allow_html=True)
    total  = len(records)
    cats   = {}
    for r in records:
        c = r.get("category","Other"); cats[c] = cats.get(c,0)+1

    today_count = sum(1 for r in records if r.get("date")==datetime.now().strftime("%Y-%m-%d"))
    top_cat     = max(cats, key=cats.get) if cats else "—"

    ov1,ov2,ov3,ov4 = st.columns(4)
    with ov1:
        st.markdown(f"""<div class="kpi">
            <div class="kpi-val" style="color:#00f5ff">{total}</div>
            <div class="kpi-label">📚 Total Predictions</div>
            <div class="kpi-sub neutral">All time</div>
        </div>""", unsafe_allow_html=True)
    with ov2:
        st.markdown(f"""<div class="kpi">
            <div class="kpi-val" style="color:#10b981">{today_count}</div>
            <div class="kpi-label">📅 Today</div>
            <div class="kpi-sub neutral">{datetime.now().strftime('%Y-%m-%d')}</div>
        </div>""", unsafe_allow_html=True)
    with ov3:
        st.markdown(f"""<div class="kpi">
            <div class="kpi-val" style="color:#7b2fff">{len(cats)}</div>
            <div class="kpi-label">🏷️ Categories</div>
            <div class="kpi-sub neutral">Unique types</div>
        </div>""", unsafe_allow_html=True)
    with ov4:
        cfg_ = CATEGORY_CONFIG.get(top_cat,{"color":"#6b7280","icon":"●"})
        st.markdown(f"""<div class="kpi">
            <div class="kpi-val" style="color:{cfg_['color']}">{cfg_['icon']} {top_cat}</div>
            <div class="kpi-label">🏆 Most Used</div>
            <div class="kpi-sub neutral">{cats.get(top_cat,0)} predictions</div>
        </div>""", unsafe_allow_html=True)

    st.divider()

    # ── Charts ──
    col_chart1, col_chart2 = st.columns(2)
    with col_chart1:
        # Category distribution pie
        cat_df = pd.DataFrame(list(cats.items()), columns=["Category","Count"])
        cat_colors = [CATEGORY_CONFIG.get(c,{"color":"#6b7280"})["color"] for c in cat_df["Category"]]
        fig_pie = go.Figure(go.Pie(labels=cat_df["Category"], values=cat_df["Count"],
                                   marker=dict(colors=cat_colors), hole=0.4,
                                   textinfo="label+percent"))
        fig_pie.update_layout(title="🏷️ Predictions by Category",template="plotly_dark",
                              paper_bgcolor="#0d1117",height=350,margin=dict(t=50,b=20,l=20,r=20))
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_chart2:
        # Daily count bar chart
        date_counts = {}
        for r in records:
            d = r.get("date","Unknown"); date_counts[d] = date_counts.get(d,0)+1
        date_df = pd.DataFrame(list(date_counts.items()),columns=["Date","Count"])
        date_df  = date_df.sort_values("Date").tail(14)
        fig_bar  = px.bar(date_df, x="Date", y="Count",
                          title="📅 Daily Prediction Count (Last 14 Days)",
                          template="plotly_dark", color="Count",
                          color_continuous_scale="Viridis")
        fig_bar.update_layout(plot_bgcolor="#0d1117",paper_bgcolor="#0d1117",
                              height=350,margin=dict(t=50,b=20,l=20,r=20))
        st.plotly_chart(fig_bar, use_container_width=True)

    st.divider()

    # ── Filters ──
    st.markdown('<div class="section-title">🔍 Filter & Browse</div>', unsafe_allow_html=True)
    f1,f2,f3,f4 = st.columns(4)
    with f1:
        all_cats = ["All"] + sorted(list(cats.keys()))
        sel_cat  = st.selectbox("Category", all_cats)
    with f2:
        all_dates = sorted(list(set(r.get("date","") for r in records)), reverse=True)
        sel_date  = st.selectbox("Date", ["All"]+all_dates)
    with f3:
        all_ds    = sorted(list(set(r.get("dataset_name","") for r in records)))
        sel_ds    = st.selectbox("Dataset/Symbol", ["All"]+all_ds)
    with f4:
        search_kw = st.text_input("🔍 Search (dataset/model/category)", placeholder="e.g. AAPL, XGBoost")

    # Apply filters
    filtered = records
    if sel_cat  != "All": filtered = [r for r in filtered if r.get("category")==sel_cat]
    if sel_date != "All": filtered = [r for r in filtered if r.get("date")==sel_date]
    if sel_ds   != "All": filtered = [r for r in filtered if r.get("dataset_name")==sel_ds]
    if search_kw.strip():
        kw = search_kw.strip().lower()
        filtered = [r for r in filtered if
                    kw in r.get("category","").lower() or
                    kw in r.get("dataset_name","").lower() or
                    kw in r.get("model_name","").lower() or
                    kw in r.get("prediction_label","").lower()]

    st.caption(f"Showing **{len(filtered)}** of {total} predictions")
    st.divider()

    # ── Category-wise sections ──
    if sel_cat == "All":
        # Show by category
        for cat_name in sorted(cats.keys()):
            cat_records = [r for r in filtered if r.get("category")==cat_name]
            if not cat_records: continue
            cfg_ = CATEGORY_CONFIG.get(cat_name, {"color":"#6b7280","icon":"●"})
            color = cfg_["color"]; icon = cfg_["icon"]

            with st.expander(f"{icon} {cat_name} — {len(cat_records)} predictions", expanded=(cat_name in ["ML/AI","Stock","Yahoo"])):
                _show_category_records(cat_records, color) if False else None

                # Show records for this category
                for rec in cat_records[:20]:   # show max 20 per category
                    extra = rec.get("extra_info",{})
                    inputs_str = ", ".join([f"{k}: {v}" for k,v in list(rec.get("inputs",{}).items())[:5]])

                    direction = extra.get("direction","")
                    dir_color = "#10b981" if direction=="UP" or direction=="RISING" else \
                                "#ef4444" if direction=="DOWN" or direction=="FALLING" else "#6b7280"
                    dir_icon  = "▲" if direction in ["UP","RISING"] else \
                                "▼" if direction in ["DOWN","FALLING"] else "●"

                    st.markdown(f"""
                    <div style="background:linear-gradient(135deg,#0d1117,#0a0f1e);
                         border:1px solid {color}33; border-left:4px solid {color};
                         border-radius:12px; padding:16px; margin:8px 0;">
                        <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:8px">
                            <div>
                                <span style="background:{color}22;color:{color};padding:2px 10px;
                                      border-radius:10px;font-size:0.72rem;font-weight:700">{icon} {cat_name}</span>
                                &nbsp;
                                <span style="color:#e0e0ff;font-weight:700;font-size:1rem">
                                    {rec.get('dataset_name','—')}
                                </span>
                                <span style="color:#6b7280;font-size:0.78rem;margin-left:8px">
                                    {rec.get('model_name','—')}
                                </span>
                            </div>
                            <div style="text-align:right">
                                <span style="font-family:'Space Mono',monospace;color:{color};font-size:1.15rem;font-weight:700">
                                    {rec.get('prediction_label','—')}
                                </span>
                                &nbsp;
                                <span style="color:{dir_color};font-weight:700">{dir_icon} {direction}</span>
                            </div>
                        </div>
                        <div style="color:#6b7280;font-size:0.75rem;margin-top:8px">
                            📥 <b>Inputs:</b> {inputs_str or '—'}
                        </div>
                        <div style="display:flex;justify-content:space-between;margin-top:6px">
                            <span style="color:#4b5563;font-size:0.72rem">
                                🕐 {rec.get('timestamp','—')} &nbsp;|&nbsp; {rec.get('day','—')}
                            </span>
                            <span style="color:#4b5563;font-size:0.72rem">ID: #{rec.get('id','—')}</span>
                        </div>
                    </div>""", unsafe_allow_html=True)

                if len(cat_records)>20:
                    st.caption(f"Showing 20 of {len(cat_records)} — use filters to narrow down")
    else:
        # Show flat list for filtered results
        for rec in filtered[:50]:
            cat_name = rec.get("category","Other")
            cfg_     = CATEGORY_CONFIG.get(cat_name,{"color":"#6b7280","icon":"●"})
            color    = cfg_["color"]; icon = cfg_["icon"]
            extra    = rec.get("extra_info",{})
            inputs_str = ", ".join([f"{k}: {v}" for k,v in list(rec.get("inputs",{}).items())[:5]])
            direction  = extra.get("direction","")
            dir_color  = "#10b981" if direction=="UP" or direction=="RISING" else \
                         "#ef4444" if direction=="DOWN" or direction=="FALLING" else "#6b7280"
            dir_icon   = "▲" if direction in ["UP","RISING"] else \
                         "▼" if direction in ["DOWN","FALLING"] else "●"

            st.markdown(f"""
            <div style="background:linear-gradient(135deg,#0d1117,#0a0f1e);
                 border:1px solid {color}33; border-left:4px solid {color};
                 border-radius:12px; padding:16px; margin:8px 0;">
                <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:8px">
                    <div>
                        <span style="background:{color}22;color:{color};padding:2px 10px;
                              border-radius:10px;font-size:0.72rem;font-weight:700">{icon} {cat_name}</span>
                        &nbsp;
                        <span style="color:#e0e0ff;font-weight:700;font-size:1rem">{rec.get('dataset_name','—')}</span>
                        <span style="color:#6b7280;font-size:0.78rem;margin-left:8px">{rec.get('model_name','—')}</span>
                    </div>
                    <div style="text-align:right">
                        <span style="font-family:'Space Mono',monospace;color:{color};font-size:1.15rem;font-weight:700">
                            {rec.get('prediction_label','—')}
                        </span>
                        &nbsp;
                        <span style="color:{dir_color};font-weight:700">{dir_icon} {direction}</span>
                    </div>
                </div>
                <div style="color:#6b7280;font-size:0.75rem;margin-top:8px">
                    📥 <b>Inputs:</b> {inputs_str or '—'}
                </div>
                <div style="display:flex;justify-content:space-between;margin-top:6px">
                    <span style="color:#4b5563;font-size:0.72rem">
                        🕐 {rec.get('timestamp','—')} &nbsp;|&nbsp; {rec.get('day','—')}
                    </span>
                    <span style="color:#4b5563;font-size:0.72rem">ID: #{rec.get('id','—')}</span>
                </div>
            </div>""", unsafe_allow_html=True)

    st.divider()

    # ── Data Table View ──
    with st.expander("📋 Table View — All Filtered Records", expanded=False):
        if filtered:
            tbl_data = []
            for r in filtered:
                tbl_data.append({
                    "ID":r.get("id",""),
                    "Date":r.get("date",""),
                    "Time":r.get("time",""),
                    "Category":r.get("category",""),
                    "Dataset/Symbol":r.get("dataset_name",""),
                    "Model":r.get("model_name",""),
                    "Prediction":r.get("prediction_label",""),
                    "Direction":r.get("extra_info",{}).get("direction",""),
                })
            tbl_df = pd.DataFrame(tbl_data)
            st.dataframe(tbl_df, use_container_width=True, height=400)

            # Download as CSV
            csv_data = tbl_df.to_csv(index=False).encode("utf-8")
            st.download_button("⬇️ Download as CSV", csv_data,
                               file_name=f"prediction_history_{datetime.now().strftime('%Y%m%d')}.csv",
                               mime="text/csv")

    st.divider()

    # ── Prediction value charts by category ──
    st.markdown('<div class="section-title">📈 Prediction Value Trends by Category</div>',unsafe_allow_html=True)

    numeric_records = [r for r in filtered if r.get("prediction_value") is not None]
    if numeric_records:
        chart_cat = st.selectbox("Select Category to Chart",
                                 sorted(list(set(r["category"] for r in numeric_records))))
        cat_for_chart = [r for r in numeric_records if r["category"]==chart_cat]
        if len(cat_for_chart)>=2:
            chart_df = pd.DataFrame([{
                "timestamp": r.get("timestamp",""),
                "dataset":   r.get("dataset_name",""),
                "value":     r.get("prediction_value",0),
                "label":     r.get("prediction_label",""),
            } for r in reversed(cat_for_chart)])  # oldest first
            chart_df["timestamp"] = pd.to_datetime(chart_df["timestamp"], errors="coerce")
            chart_df = chart_df.dropna(subset=["timestamp"]).sort_values("timestamp")

            cfg_ = CATEGORY_CONFIG.get(chart_cat,{"color":"#00f5ff","icon":"●"})
            fig_trend = px.line(chart_df, x="timestamp", y="value",
                                title=f"{cfg_['icon']} {chart_cat} — Prediction Values Over Time",
                                template="plotly_dark", color_discrete_sequence=[cfg_["color"]],
                                hover_data=["dataset","label"])
            fig_trend.update_traces(mode="lines+markers", marker=dict(size=6))
            fig_trend.update_layout(plot_bgcolor="#0d1117",paper_bgcolor="#0d1117",
                                    height=350,margin=dict(t=50,b=30,l=30,r=30))
            st.plotly_chart(fig_trend, use_container_width=True)
        else:
            st.info(f"Need at least 2 records in {chart_cat} to show trend.")
    else:
        st.info("No numeric predictions found in current filter.")

    st.divider()

    # ── Danger Zone ──
    with st.expander("⚠️ Danger Zone — Delete History", expanded=False):
        st.warning("These actions cannot be undone!")
        del1, del2 = st.columns(2)
        with del1:
            del_cat = st.selectbox("Delete by Category", ["Select..."]+sorted(list(cats.keys())))
            if del_cat!="Select..." and st.button(f"🗑️ Delete all {del_cat} records", type="primary"):
                all_rec = load_history()
                kept    = [r for r in all_rec if r.get("category")!=del_cat]
                save_history_file(kept)
                st.success(f"Deleted all {del_cat} records ({len(all_rec)-len(kept)} removed)")
                st.rerun()
        with del2:
            st.markdown("<br>",unsafe_allow_html=True)
            if st.button("🗑️ Delete ALL History (clear everything)", type="primary"):
                save_history_file([])
                st.success("All history cleared!"); st.rerun()
