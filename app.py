"""
Ankara Kentsel Isı Adası — U-Net Canlı Demo
Çalıştırma:  streamlit run app.py

Sayfalar (sol menü):
  🏠 Ana Sayfa · 🏙️ Yoğun Yapılaşma · 🌳 Yeşil Alan · 🏘️ Karma Bölge · 🎲 Rastgele Bölge · 📤 Kendi Yamanı Test Et
Her bölge sayfasında iki sekme vardır: 🔍 Bölge Analizi ve 🌳 Yeşil Alan Simülasyonu.
"""
from __future__ import annotations

import io
import time
from pathlib import Path

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from data import ankara_places as AP
from data import generate_ankara_data as G
from data.dataset import crop, heldout_fraction, load_maps
from model.predict import MODEL_PATH, load_model, predict
from ui.maps import (CAT_STYLE, extremes, heat_figure, heat_scale, overview_figure, patch_geometry,
                     satellite_figure, satellite_rgb)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"

VEG_EM = np.array([0.78, -0.32, 0.17], np.float32)   # bitki örtüsü bileşeni: NDVI, NDBI, Albedo
MAX_GREEN = 0.60   # bir 30 m pikselin en fazla %60'ı yeşile dönüştürülebilir (yol, bina payı)
BLUE, ORANGE, INK2 = "#257de0", "#f47230", "#666666"

PAGE_HOME, PAGE_RANDOM, PAGE_UPLOAD = "🏠 Ana Sayfa", "🎲 Rastgele Bölge", "📤 Kendi Yamanı Test Et"
CAT_PAGES = {AP.CATEGORIES[k]: k for k in ("dense", "green", "mixed")}
PAGES = [PAGE_HOME, *CAT_PAGES, PAGE_RANDOM, PAGE_UPLOAD]

st.set_page_config(page_title="Ankara Isı Adası · U-Net", page_icon="🌡️", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root {
  --bg:#F7F9FC; --card:#FFFFFF; --line:#E2E8F0; --ink:#0F172A; --ink2:#475569; --ink3:#64748B;
  --hot:#EA580C; --hot-d:#C2410C; --hot-l:#FFF7ED; --cool:#059669; --cool-d:#047857; --cool-l:#ECFDF5;
  --shadow:0 1px 2px rgba(15,23,42,.04), 0 4px 14px rgba(15,23,42,.06); --r:12px;
}
html, body, [class*="css"], .stApp, .stMarkdown, button, input, textarea, select,
[data-testid="stMetricValue"], [data-testid="stMetricLabel"] {font-family:'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif !important;}
.stApp {background: var(--bg);}
[data-testid="stHeader"] {background: transparent;}
[data-testid="stAppDeployButton"], [data-testid="stDecoration"] {display:none;}
.block-container {padding-top: 1.4rem; padding-bottom: 2.5rem; max-width: 1640px;}
h1, h2, h3, h4 {color: var(--ink); letter-spacing: -.015em;}
h3 {font-weight: 700 !important; font-size: 1.35rem !important;}
h4 {font-weight: 700 !important; font-size: 1.1rem !important;}
[data-testid="stCaptionContainer"], .small {color: var(--ink3) !important; font-size: .9rem;}
hr {border-color: var(--line) !important; margin: 14px 0 !important;}

/* ---------- Hero ---------- */
.hero {position: relative; overflow: hidden; border-radius: 18px; padding: 28px 34px 26px 34px; margin-bottom: 20px;
       background: radial-gradient(circle at 88% 20%, rgba(234,88,12,.55) 0%, rgba(234,88,12,0) 42%),
                   radial-gradient(circle at 70% 120%, rgba(5,150,105,.45) 0%, rgba(5,150,105,0) 45%),
                   linear-gradient(115deg, #0F172A 0%, #1E293B 55%, #334155 100%);
       box-shadow: 0 10px 30px rgba(15,23,42,.18); color: #fff;}
.hero h1 {color:#fff !important; font-size: 2.15rem !important; font-weight: 800 !important; margin: 0 0 6px 0 !important;
          padding: 0 !important; letter-spacing: -.02em; line-height: 1.2;}
.hero p {color:#CBD5E1; margin: 0 0 14px 0; font-size: 1.08rem; max-width: 1100px;}
.chips {display:flex; gap:8px; flex-wrap: wrap;}
.chip {display:inline-flex; align-items:center; gap:6px; padding: 5px 12px; border-radius: 999px; font-size: .86rem;
       font-weight: 600; background: rgba(255,255,255,.10); border: 1px solid rgba(255,255,255,.22); color:#F1F5F9;}
.chip.hot {background: rgba(234,88,12,.22); border-color: rgba(251,146,60,.55);}
.chip.cool {background: rgba(5,150,105,.22); border-color: rgba(52,211,153,.5);}

/* ---------- Sayfa başlığı (bölge sayfaları) ---------- */
.page-head {background: var(--card); border: 1px solid var(--line); border-radius: 16px; box-shadow: var(--shadow);
            padding: 18px 26px 14px 26px; margin-bottom: 14px; border-left: 6px solid var(--ink);}
.page-head h2 {margin: 0 !important; padding: 0 !important; font-size: 2rem !important; font-weight: 800 !important;}
.loc {font-size: 1.05rem; color: var(--ink2); margin: 4px 0 8px 0;}
.loc b {color: var(--ink);}
.badge {display:inline-block; border-radius: 999px; padding: 4px 13px; font-size: .86rem; font-weight: 600; margin: 2px 0 2px 0;}
.badge-ok {background: var(--cool-l); color: var(--cool-d); border: 1px solid #A7F3D0;}
.badge-warn {background: #FFFBEB; color: #92400E; border: 1px solid #FDE68A;}

/* ---------- Kartlar ---------- */
div[data-testid="stMetric"] {background: var(--card); border: 1px solid var(--line); border-radius: var(--r);
       padding: 16px 20px 14px 20px; box-shadow: var(--shadow); border-top: 4px solid var(--ink);}
div[data-testid="stColumn"]:nth-child(5) div[data-testid="stMetric"] {border-top-color: var(--hot);}
div[data-testid="stMetricLabel"] p {color: var(--ink3) !important; font-size: .86rem !important; font-weight: 600 !important;
       text-transform: uppercase; letter-spacing: .04em;}
div[data-testid="stMetricValue"] {color: var(--ink) !important; font-weight: 800 !important; font-size: 2.1rem !important;}
div[data-testid="stPlotlyChart"] {background: var(--card); border: 1px solid var(--line); border-radius: var(--r);
       box-shadow: var(--shadow); padding: 10px 10px 4px 10px;}
div[data-testid="stExpander"] details {background: var(--card); border: 1px solid var(--line) !important;
       border-radius: var(--r) !important; box-shadow: var(--shadow);}
div[data-testid="stExpander"] summary p {font-weight: 600; color: var(--ink);}
div[data-testid="stAlert"] {border-radius: var(--r);}
.stMarkdown table {border-collapse: separate !important; border-spacing: 0; width: 100%; background: var(--card);
       border: 1px solid var(--line); border-radius: var(--r); overflow: hidden; box-shadow: var(--shadow);}
.stMarkdown th {background: #F1F5F9 !important; color: var(--ink2) !important; font-weight: 700 !important;
       font-size: .88rem; border: none !important; border-bottom: 1px solid var(--line) !important;}
.stMarkdown td {border: none !important; border-bottom: 1px solid #F1F5F9 !important; font-variant-numeric: tabular-nums;}
.stMarkdown tr:last-child td {border-bottom: none !important;}

.summary {background: var(--card); border: 1px solid var(--line); border-left: 6px solid var(--hot); border-radius: var(--r);
          box-shadow: var(--shadow); padding: 18px 26px; font-size: 1.2rem; line-height: 1.75; color: var(--ink); margin: 10px 0 14px 0;}
.summary-h {font-weight: 800; font-size: .92rem; color: var(--hot-d); letter-spacing: .06em; text-transform: uppercase; margin-bottom: 4px;}
.summary b.hot {color:#B2182B;} .summary b.cold {color:#2166AC;}
.summary-sub {font-size: .98rem; color: var(--ink2);}
.note {background: var(--cool-l); border: 1px solid #A7F3D0; border-left: 6px solid var(--cool); border-radius: var(--r);
       padding: 12px 18px; font-size: 1rem; color: #064E3B; margin: 0 0 14px 0;}
.step {background: var(--card); border: 1px solid var(--line); border-radius: var(--r); padding: 11px 16px; margin-bottom: 8px;
       box-shadow: 0 1px 2px rgba(15,23,42,.04); color: var(--ink2);}
.step b {color: var(--ink);}
.plist {background: var(--card); border: 1px solid var(--line); border-radius: var(--r); box-shadow: var(--shadow);
        padding: 12px 18px; margin-bottom: 14px;}
.plist-h {font-weight: 700; margin: 8px 0 2px 0; color: var(--ink); font-size: .95rem;}
.plist-row {display:flex; justify-content:space-between; gap: 12px; line-height: 1.8; font-size: .98rem; color: var(--ink2);
            border-bottom: 1px dashed #EEF2F7;}
.plist-row span.t {white-space: nowrap; color: var(--ink); font-weight: 600; font-variant-numeric: tabular-nums;}

/* ---------- Simülasyon vurgusu ---------- */
.bigwin {background: linear-gradient(115deg, #064E3B 0%, #047857 55%, #059669 100%); border-radius: 16px;
         padding: 22px 30px 20px 30px; text-align: center; margin: 8px 0 16px 0; box-shadow: 0 10px 28px rgba(5,150,105,.25);}
.bigwin-num {font-size: 3.1rem; font-weight: 800; color: #FFFFFF; line-height: 1.15; letter-spacing: -.02em;}
.bigwin-sub {display:flex; flex-wrap: wrap; justify-content:center; gap: 8px; margin-top: 12px;}
.bigwin-sub span {background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.28); color: #ECFDF5;
         padding: 5px 14px; border-radius: 999px; font-size: 1.02rem;}
.bigwin-sub b {color: #FFFFFF;}
.ba {display:flex; align-items:center; gap: 12px; margin: 4px 0 8px 2px;}
.ba-tag {font-weight: 800; font-size: 1.15rem; letter-spacing: .08em; padding: 6px 16px; border-radius: 10px; color:#fff;}
.ba-tag.before {background: var(--hot);} .ba-tag.after {background: var(--cool);}
.ba-val {font-size: 1.6rem; font-weight: 800; color: var(--ink); font-variant-numeric: tabular-nums;}
.ba-lbl {font-size: 1rem; color: var(--ink3); font-weight: 500;}

/* ---------- Sekmeler (hap) ---------- */
div:has(> [role="tablist"]) {border-bottom: none !important; box-shadow: none !important;}
[role="tablist"] {gap: 6px; background: #E9EEF5; padding: 5px; border-radius: 999px; width: fit-content !important;
       margin-bottom: 10px; border: none !important;}
[data-testid="stTab"] {border-radius: 999px !important; padding: 9px 22px !important; height: auto !important;
       background: transparent; border: none !important; transition: background .12s ease;}
[data-testid="stTab"]:hover {background: rgba(255,255,255,.6);}
[data-testid="stTab"] p {font-size: 1.04rem !important; font-weight: 600 !important; color: var(--ink2) !important;}
[data-testid="stTab"][aria-selected="true"] {background: var(--card) !important; box-shadow: 0 1px 5px rgba(15,23,42,.14);}
[data-testid="stTab"][aria-selected="true"] p {color: var(--ink) !important;}
.react-aria-SelectionIndicator {display: none !important;}

/* ---------- Butonlar ---------- */
.stButton > button, .stDownloadButton > button {border-radius: 10px; border: 1px solid var(--line); background: var(--card);
       color: var(--ink); font-weight: 600; padding: .55rem 1rem; box-shadow: 0 1px 2px rgba(15,23,42,.05);
       transition: all .15s ease;}
.stButton > button:hover, .stDownloadButton > button:hover {border-color: var(--hot); color: var(--hot-d);
       box-shadow: 0 6px 16px rgba(234,88,12,.18); transform: translateY(-1px);}
[data-testid="stSidebar"] .stButton > button {background: var(--ink); color: #fff; border-color: var(--ink);}
[data-testid="stSidebar"] .stButton > button:hover {background: var(--hot); border-color: var(--hot); color: #fff;}
[data-testid="stSidebar"] .stButton > button p {color: inherit;}

/* ---------- Kenar çubuğu ---------- */
section[data-testid="stSidebar"] {background: #FFFFFF; border-right: 1px solid var(--line);}
.brand {display:flex; align-items:center; gap: 10px; margin: 2px 0 14px 0;}
.brand-logo {width: 38px; height: 38px; border-radius: 10px; display:flex; align-items:center; justify-content:center;
       font-size: 1.25rem; background: linear-gradient(135deg, #0F172A, #EA580C);}
.brand-t {font-weight: 800; font-size: 1.12rem; color: var(--ink); line-height: 1.1;}
.brand-s {font-size: .8rem; color: var(--ink3);}
.side-h {font-size: .74rem; font-weight: 700; color: var(--ink3); text-transform: uppercase; letter-spacing: .08em; margin: 4px 0 6px 2px;}
[data-testid="stSidebar"] [data-testid="stRadioGroup"] {gap: 3px !important; width: 100%;}
[data-testid="stSidebar"] [data-testid="stRadioGroup"] > div {width: 100%;}
[data-testid="stSidebar"] [data-testid="stRadioOption"] {width: 100%; margin: 0; padding: 8px 12px; border-radius: 10px;
       border: 1px solid transparent; transition: background .12s ease; cursor: pointer;}
[data-testid="stSidebar"] [data-testid="stRadioOption"]:hover {background: #F1F5F9;}
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] {background: var(--hot-l); border-color: #FED7AA;
       box-shadow: inset 4px 0 0 var(--hot);}
[data-testid="stSidebar"] [data-testid="stRadioOption"] p {font-size: .98rem; color: var(--ink2);}
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] p {color: var(--hot-d); font-weight: 700;}
[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child {display: none;}
</style>""", unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Yükleme (önbellekli)
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Model yükleniyor…")
def get_model():
    return load_model(MODEL_PATH)


@st.cache_resource(show_spinner="Ankara uydu verisi hazırlanıyor…")
def get_data():
    d = load_maps()
    maps, split, meta = d["maps"], d["tile_split"], d["meta"]
    P = meta["patch"]
    lst1 = maps[1, 3].astype(np.float32)
    f = 4
    overview = lst1.reshape(lst1.shape[0] // f, f, lst1.shape[1] // f, f).mean(axis=(1, 3))
    test_px = np.kron(split == 2, np.ones((P, P), bool))
    mid = float(round(lst1.mean()))
    vmin, vmax = heat_scale(maps[:, 3][:, test_px].astype(np.float32), mid)
    places = {p["key"]: p for p in meta["places"]}
    temps = {}
    for k, p in places.items():
        _, y = crop(maps, 1, *p["origin"], p["size"])
        temps[k] = float(y.mean())
    return {"maps": maps, "split": split, "meta": meta, "overview": overview, "ov_factor": f,
            "mid": mid, "vmin": vmin, "vmax": vmax, "places": places, "place_temps": temps}


if not MODEL_PATH.exists():
    st.error("Eğitilmiş model bulunamadı. Önce modeli eğitin:")
    st.code("python model/train.py")
    st.stop()

model, ckpt = get_model()
D = get_data()
M = ckpt["metrics"]["unet"]
HOT = ckpt["hot_threshold"]
VMIN, VMAX, MID = D["vmin"], D["vmax"], D["mid"]
META = D["meta"]
SCENES = META["scenes"]


@st.cache_resource(show_spinner=False)
def infer_speed_ms() -> float:
    """Tek ve tutarlı süre kaynağı: 128×128 kesitte 2 ısınma + 15 ölçümün medyanı (CPU)."""
    p = next(iter(D["places"].values()))
    x = crop(D["maps"], 1, *p["origin"], META["patch"])[0]
    for _ in range(2):
        predict(model, ckpt, x)
    ts = []
    for _ in range(15):
        t = time.perf_counter(); predict(model, ckpt, x); ts.append((time.perf_counter() - t) * 1000)
    return float(np.median(ts))


SPEED_TXT = lambda: f"~{infer_speed_ms():.0f} ms"


def run(x):
    t = time.perf_counter()
    p = predict(model, ckpt, x)
    return p, (time.perf_counter() - t) * 1000


@st.cache_resource(max_entries=96, show_spinner=False)
def region_sat_figure(scene: int, r0: int, c0: int, n: int, must: tuple = ()):
    """Uydu görünümü pahalı (7.5 m süper örnekleme) -> kesit başına önbellek."""
    x, _ = crop(D["maps"], scene, r0, c0, n)
    return satellite_figure(x, patch_geometry((r0, c0), n, n, must=must), "🛰️ Bölge Görünümü (Uydu + Yer İsimleri)",
                            height=700, seed=r0 * 7 + c0)


# --------------------------------------------------------------------------- #
# Ortak yardımcılar
# --------------------------------------------------------------------------- #
def heat(img, title, scale, zmin=None, zmax=None, unit="°C", zmid=None, height=420):
    fig = px.imshow(img, color_continuous_scale=scale, zmin=zmin, zmax=zmax, aspect="equal",
                    color_continuous_midpoint=zmid)
    fig.update_traces(hovertemplate=f"<b>%{{z:.2f}} {unit}</b><extra></extra>")
    fig.update_layout(title=dict(text=title, font=dict(size=14), x=0.01), height=height,
                      margin=dict(l=4, r=4, t=36, b=4),
                      coloraxis_colorbar=dict(thickness=12, len=0.85, title=dict(text=unit, side="right")))
    fig.update_xaxes(visible=False); fig.update_yaxes(visible=False)
    return fig


def show(fig, col=None):
    (col or st).plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def minus(v: float, nd: int = 1) -> str:
    """Düşüşü Unicode eksi ile yaz (−2.6); sıfıra çok yakınsa 0.0."""
    return f"−{v:.{nd}f}" if v >= 0.5 * 10 ** -nd else f"{0:.{nd}f}"


def apply_green(x, budget, mode, base_pred):
    """Yeşil alan müdahalesi: her pikselin w kadarı bitki örtüsüne dönüştürülür
    (doğrusal karışım) -> NDVI artar, NDBI orantılı azalır, albedo bitkiye yaklaşır.
    'Öncelikli' modda AYNI toplam yeşil alan bütçesi en sıcak piksellerden başlanarak dağıtılır."""
    land = (x[0] > 0.0).astype(np.float32)                  # su yüzeyine ağaç dikilmez
    if mode == "uniform":
        w = budget * land
    else:
        frac = min(1.0, budget / MAX_GREEN)
        if frac <= 0:
            return x.copy()
        mask = (base_pred >= np.percentile(base_pred, 100 * (1 - frac))).astype(np.float32)
        w = MAX_GREEN * mask * land
    return x + w[None] * (VEG_EM[:, None, None] - x)


def center_km(r0, c0, n):
    x, y = G.px_to_km(r0 + n / 2, c0 + n / 2)
    return float(x), float(y)


def heldout_badge(r0, c0, n):
    f = heldout_fraction(D["split"], r0, c0, n, META["patch"])
    if f >= 0.999:
        return "<span class='badge badge-ok'>✅ Model bu alanı eğitimde hiç görmedi (test bölgesi)</span>"
    return (f"<span class='badge badge-warn'>ℹ️ Eğitimde hiç kullanılmayan test bölgesi payı: %{f * 100:.0f} "
            f"· kalan kısım eğitim verisindeydi</span>")


# --------------------------------------------------------------------------- #
# Bölge sayfası: 🔍 Bölge Analizi + 🌳 Yeşil Alan Simülasyonu
# --------------------------------------------------------------------------- #
def analysis_view(x, y, pred, geo, sat_fig):
    c = st.columns(2, gap="medium")
    show(sat_fig, c[0])
    show(heat_figure(pred, x[0], geo, VMIN, VMAX, MID, "🌡️ U-Net Isı Adası Haritası (°C)", height=700), c[1])

    ex = extremes(pred)
    hot_v, cold_v = ex["hot"][2], ex["cold"][2]
    diff_city = pred.mean() - MID
    err_txt = (f"U-Net bu haritayı ortalama <b>{np.abs(y - pred).mean():.2f} °C</b> hata ile tahmin etti."
               if y is not None else
               "Bu görüntü için gerçek sıcaklık ölçümü yok; harita tamamen U-Net tahminidir.")
    st.markdown(
        f"""<div class="summary"><div class="summary-h">📋 Tek Bakışta Özet</div>
        Bu bölgede ortalama sıcaklık <b>{pred.mean():.1f} °C</b>.
        En sıcak nokta (<b class="hot">{hot_v:.1f} °C</b>) ile en serin nokta (<b class="cold">{cold_v:.1f} °C</b>)
        arasında <b>{hot_v - cold_v:.1f} °C</b> fark var. {err_txt}<br>
        <span class="summary-sub">Bölge, Ankara ortalamasından ({MID:.0f} °C) <b>{abs(diff_city):.1f} °C daha
        {'sıcak' if diff_city >= 0 else 'serin'}</b> · ısı adası alanı (≥ {HOT:.1f} °C):
        <b>%{(pred >= HOT).mean() * 100:.0f}</b> · tüm test setinde ortalama hata {M['MAE']:.2f} °C</span></div>""",
        unsafe_allow_html=True)

    with st.expander("🔬 Teknik Detaylar ve Model Girdileri"):
        st.markdown("**① Model girdileri** — U-Net yalnızca bu üç uydu kanalını görür.")
        c = st.columns(3)
        show(heat(x[0], "NDVI · bitki örtüsü (koyu yeşil = yoğun ağaç)", "Greens", -0.1, 0.8, "NDVI"), c[0])
        show(heat(x[1], "NDBI · yapılaşma (koyu mor = yoğun beton)", "Purples", -0.35, 0.3, "NDBI"), c[1])
        show(heat(x[2], "Albedo · yüzey yansıtıcılığı", "Greys", 0.05, 0.35, "albedo"), c[2])
        if y is not None:
            err = np.abs(y - pred)
            st.markdown("**② Doğrulama** — uydunun ölçtüğü gerçek sıcaklık ve modelin hatası")
            c = st.columns(2)
            show(heat_figure(y, x[0], geo, VMIN, VMAX, MID, "Gerçek LST (Ground Truth, °C)", height=520,
                             labels=False), c[0])
            show(heat(err, f"Hata haritası |Gerçek − Tahmin| · ort. {err.mean():.2f} °C", "Greys", 0, 2.0,
                      height=520), c[1])
            s = st.columns(4)
            s[0].metric("Bu bölgede MAE", f"{err.mean():.2f} °C")
            s[1].metric("Ortalama sıcaklık (gerçek → tahmin)", f"{y.mean():.1f} → {pred.mean():.1f} °C")
            s[2].metric("En sıcak nokta (gerçek → tahmin)", f"{extremes(y)['hot'][2]:.1f} → {hot_v:.1f} °C")
            s[3].metric("Isı adası alanı (gerçek → tahmin)",
                        f"%{(y >= HOT).mean() * 100:.0f} → %{(pred >= HOT).mean() * 100:.0f}")


@st.fragment
def simulation_view(x, pred, geo, key):
    cc = st.columns([3, 2])
    budget = cc[0].slider("Bu bölgedeki yeşil alan oranını (NDVI) %0 ile %50 arasında artır",
                          0, 50, 20, step=5, format="%d%%", key=f"budget_{key}") / 100
    mode_lbl = cc[1].radio("Uygulama biçimi", ["Tüm bölgeye homojen", "Sıcak noktalara öncelikli"],
                           key=f"mode_{key}", horizontal=True,
                           help="Öncelikli modda aynı toplam yeşil alan bütçesi en sıcak piksellerden "
                                "başlanarak (çatı bahçesi, cep parkı, sokak ağacı) dağıtılır.")
    mode = "uniform" if mode_lbl.startswith("Tüm") else "targeted"

    xm = apply_green(x, budget, mode, pred)
    new, _ = run(xm)
    delta = new - pred
    mean_drop, max_drop = max(0.0, float(-delta.mean())), max(0.0, float(-delta.min()))
    area0, area1 = (pred >= HOT).mean() * 100, (new >= HOT).mean() * 100
    h0, h1 = extremes(pred)["hot"][2], extremes(new)["hot"][2]

    st.markdown(
        f"""<div class="bigwin">
        <div class="bigwin-num">🌳 Ortalama {minus(mean_drop)} °C serinleme</div>
        <div class="bigwin-sub"><span>Yeşil alan <b>+%{budget * 100:.0f}</b></span>
        <span>En sıcak nokta <b>{h0:.1f} → {h1:.1f} °C</b></span>
        <span>Maks. sıcak nokta düşüşü <b>{minus(max_drop)} °C</b></span>
        <span>Isı adası alanı <b>%{area0:.0f} → %{area1:.0f}</b></span></div></div>""", unsafe_allow_html=True)

    g = st.columns(2, gap="medium")
    for col, tag, cls, val, lst in [(g[0], "ÖNCE", "before", pred.mean(), pred), (g[1], "SONRA", "after", new.mean(), new)]:
        col.markdown(f"<div class='ba'><span class='ba-tag {cls}'>{tag}</span><span class='ba-lbl'>ortalama</span>"
                     f"<span class='ba-val'>{val:.1f} °C</span></div>", unsafe_allow_html=True)
        show(heat_figure(lst, x[0], geo, VMIN, VMAX, MID, "", height=640), col)
    st.caption("Her iki harita aynı renk ölçeğini kullanır. Değiştirilen girdi U-Net'e canlı olarak yeniden "
               "verildi. Maksimum düşüş: tek bir 30×30 m pikseldeki en büyük soğuma.")

    levels = np.arange(0, 51, 5) / 100                     # doz-yanıt eğrisi (tek toplu çıkarım)
    preds = predict(model, ckpt, np.stack([apply_green(x, b, mode, pred) for b in levels]))
    means = [float(pred.mean() - p.mean()) for p in preds]
    maxes = [float((pred - p).max()) for p in preds]
    fig = go.Figure()
    for name, vals, col in [("Ortalama serinleme", means, BLUE), ("Maks. sıcak nokta serinlemesi", maxes, ORANGE)]:
        fig.add_trace(go.Scatter(x=levels * 100, y=vals, name=name, mode="lines+markers",
                                 line=dict(color=col, width=3), marker=dict(size=9),
                                 hovertemplate="%{x:.0f}% yeşil → −%{y:.2f} °C<extra>" + name + "</extra>"))
    fig.add_trace(go.Scatter(x=[budget * 100], y=[mean_drop], mode="markers", showlegend=False, hoverinfo="skip",
                             marker=dict(size=16, color=BLUE, line=dict(color="white", width=3))))
    fig.add_annotation(x=budget * 100, y=mean_drop, text=f"<b>{minus(mean_drop, 2)} °C</b>", ax=0, ay=-34,
                       font=dict(size=15, color="#191919"), bgcolor="white", bordercolor=BLUE, arrowcolor=BLUE)
    fig.update_layout(height=360, margin=dict(l=10, r=24, t=78, b=10), hovermode="x unified", plot_bgcolor="white", paper_bgcolor="white",
                      font=dict(family="Inter, system-ui, Segoe UI, sans-serif", color="#0F172A"),
                      title=dict(text="Ne kadar yeşil, o kadar serin: yeşil alan artışına göre soğuma (°C)",
                                 font=dict(size=16), x=0.01),
                      legend=dict(orientation="h", y=1.02, x=0, xanchor="left", yanchor="bottom", font=dict(size=13),
                                  bgcolor="rgba(0,0,0,0)"),
                      xaxis=dict(title="Yeşil alan artışı (%)", gridcolor="#f0f0f0", tickfont=dict(size=13)),
                      yaxis=dict(title="Serinleme (°C)", gridcolor="#f0f0f0", rangemode="tozero", tickfont=dict(size=13)))
    show(fig)

    with st.expander("🔬 Teknik detaylar: girdideki değişim ve fark haritası"):
        m = st.columns(4)
        m[0].metric("Ortalama NDVI", f"{xm[0].mean():.3f}", f"{xm[0].mean() - x[0].mean():+.3f}")
        m[1].metric("Ortalama NDBI", f"{xm[1].mean():.3f}", f"{xm[1].mean() - x[1].mean():+.3f}", delta_color="inverse")
        m[2].metric("Ortalama LST", f"{new.mean():.2f} °C", f"{new.mean() - pred.mean():+.2f} °C", delta_color="inverse")
        m[3].metric(f"Isı adası alanı (≥ {HOT:.1f} °C)", f"%{area1:.1f}", f"{area1 - area0:+.1f} puan",
                    delta_color="inverse")
        g = st.columns(2)
        show(heat(xm[0], "Müdahale sonrası NDVI", "Greens", -0.1, 0.8, "NDVI"), g[0])
        lim = max(0.5, float(np.abs(delta).max()))
        show(heat(delta, "Fark haritası (Sonra − Önce)", "RdBu_r", -lim, lim, "Δ°C", zmid=0), g[1])
        st.caption("Müdahale: her pikselin seçilen oranı bitki örtüsüne dönüştürülür (doğrusal karışım) → "
                   "NDVI artar, NDBI orantılı azalır. Bir 30 m pikselin en fazla %60'ı yeşile dönüşebilir; "
                   "su yüzeylerine dokunulmaz.")


def region_page(title, location, badge_html, x, y, geo, sat_fig, key, note=""):
    st.markdown(f"<div class='page-head'><h2>📍 {title}</h2><div class='loc'>{location}</div>{badge_html}</div>",
                unsafe_allow_html=True)
    pred, _ = run(x)
    t1, t2 = st.tabs(["🔍 Bölge Analizi", "🌳 Yeşil Alan Simülasyonu"])
    with t1:
        if note:
            st.markdown(f"<div class='note'>{note}</div>", unsafe_allow_html=True)
        analysis_view(x, y, pred, geo, sat_fig)
        st.caption(f"U-Net tahmin süresi {SPEED_TXT()} (CPU, 128×128 kesit, medyan) · bu kesit "
                   f"{x.shape[1]}×{x.shape[2]} piksel ≈ {x.shape[2] * 0.03:.2f} × {x.shape[1] * 0.03:.2f} km")
    with t2:
        simulation_view(x, pred, geo, key)


def scene_picker():
    name = st.sidebar.selectbox("Uydu geçiş tarihi (Landsat-8)", SCENES, index=min(1, len(SCENES) - 1), key="scene")
    return SCENES.index(name)


# --------------------------------------------------------------------------- #
# Kenar çubuğu
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown("<div class='brand'><div class='brand-logo'>🌡️</div><div><div class='brand-t'>Ankara Isı Adası</div>"
                "<div class='brand-s'>U-Net · uydu tabanlı LST tahmini</div></div></div>"
                "<div class='side-h'>Sayfalar</div>", unsafe_allow_html=True)
    page = st.radio("Sayfa", PAGES, index=0, key="page", label_visibility="collapsed")


# --------------------------------------------------------------------------- #
# 🏠 Ana Sayfa
# --------------------------------------------------------------------------- #
def home_page():
    st.markdown("""<div class="hero"><h1>U-Net ile Ankara Kentsel Isı Adası Tahmini</h1>
    <p>Uydu indekslerinden (NDVI · NDBI · Albedo) yüzey sıcaklığını tahmin eden ve yeşil alanın kenti kaç derece
    serinleteceğini canlı hesaplayan derin öğrenme modeli.</p>
    <div class="chips"><span class="chip">📍 Ankara</span><span class="chip hot">🧠 U-Net</span>
    <span class="chip cool">🛰️ Landsat-8 · 30 m</span><span class="chip">🎓 BSM411</span></div></div>""",
                unsafe_allow_html=True)
    k = st.columns(5)
    k[0].metric("Ortalama hata (MAE)", f"{M['MAE']:.2f} °C", help="Ortalama mutlak hata — test bölgeleri, tüm pikseller")
    k[1].metric("RMSE", f"{M['RMSE']:.2f} °C", help="Kök ortalama kare hata")
    k[2].metric("R² (açıklanan varyans)", f"{M['R2']:.3f}", help="1'e ne kadar yakınsa o kadar iyi")
    k[3].metric("Isı adası tespiti (IoU)", f"{M['IoU']:.3f}", help=f"LST ≥ {HOT:.1f} °C bölgeleri için kesişim/birleşim")
    k[4].metric("Tahmin süresi", SPEED_TXT(), help="128×128 kesit (3.84 × 3.84 km) için CPU'da ölçülen medyan "
                                                   "çıkarım süresi (15 ölçüm). Tüm sayfalarda aynı ölçüm gösterilir.")

    left, right = st.columns([3, 2], gap="large")
    plist = list(D["places"].values())
    with left:
        st.markdown("### 🗺️ Genel Ankara Haritası")
        st.caption("Temmuz 2024 sahnesi · 12 hazır yer numaralı (■ yoğun yapılaşma, ● yeşil alan, ◆ karma bölge). "
                   "Fareyle üzerine gelin; yerlere sol menüden gidebilirsiniz.")
        show(overview_figure(D["overview"], D["ov_factor"], plist, D["place_temps"], VMIN, VMAX, MID, height=700))
    with right:
        st.markdown("### 📍 12 Hazır Yer")
        rows = ""
        for cat in ("dense", "green", "mixed"):
            rows += f"<div class='plist-h'>{AP.CATEGORIES[cat]}</div>"
            rows += "".join(f"<div class='plist-row'><span><b>{i + 1}.</b> {p['name']}</span>"
                            f"<span class='t'>{D['place_temps'][p['key']]:.1f}&nbsp;°C</span></div>"
                            for i, p in enumerate(plist) if p["category"] == cat)
        st.markdown(f"<div class='plist'>{rows}<div class='small' style='margin-top:6px'>Gerçek (ölçülen) ortalama "
                    f"yüzey sıcaklığı · Temmuz · 3.84 × 3.84 km kesit</div></div>", unsafe_allow_html=True)
        st.markdown("### 🧠 Model Özeti & Karşılaştırma")
        B = ckpt["metrics"]["linear_baseline"]
        st.markdown(f"""
| Model | MAE (°C) | RMSE (°C) | R² | IoU |
|---|---:|---:|---:|---:|
| **U-Net (uzamsal bağlam)** | **{M['MAE']:.3f}** | **{M['RMSE']:.3f}** | **{M['R2']:.3f}** | **{M['IoU']:.3f}** |
| Doğrusal regresyon (piksel) | {B['MAE']:.3f} | {B['RMSE']:.3f} | {B['R2']:.3f} | {B['IoU']:.3f} |
""")
        st.caption(f"U-Net hatayı doğrusal modele göre %{(1 - M['MAE'] / B['MAE']) * 100:.0f} azaltır. Test bölgeleri "
                   "(12 hazır yerin tamamı dahil) eğitimde hiç kullanılmadı.")
        st.markdown("#### ⚙️ Nasıl çalışır?")
        for t in ["<b>1 · Uydu verisi</b> — Her 30 m'lik piksel için NDVI (bitki), NDBI (beton) ve Albedo "
                  "(yansıtıcılık) hesaplanır.",
                  "<b>2 · U-Net</b> — Kodlayıcı görüntüyü 128→8 piksele sıkıştırıp ~1.5 km'lik çevre bağlamını öğrenir; "
                  "kod çözücü ve skip bağlantıları ayrıntıyı geri getirir.",
                  f"<b>3 · Isı haritası</b> — Model 3.84 km'lik bir bölgenin her pikseli için yüzey sıcaklığını "
                  f"(°C) {SPEED_TXT()}'de tahmin eder.",
                  "<b>4 · Simülasyon</b> — Girdideki yeşil alan artırılıp model yeniden çalıştırılır; "
                  "aradaki fark tahmini serinlemedir."]:
            st.markdown(f"<div class='step'>{t}</div>", unsafe_allow_html=True)
        m = ckpt["metrics"]
        st.caption(f"{m['params']:,} parametre · {m['n_train']} eğitim yaması · {m['epochs']} epoch · "
                   f"{m['train_time_s'] / 60:.1f} dk eğitim ({m['device'].upper()})")
    with st.expander("📈 Eğitim grafikleri ve örnek tahminler"):
        g = st.columns([3, 2])
        if (OUT / "training_curves.png").exists():
            g[0].image(str(OUT / "training_curves.png"), caption="Eğitim / doğrulama eğrileri")
        if (OUT / "pred_vs_true.png").exists():
            g[1].image(str(OUT / "pred_vs_true.png"), caption="Test seti: gerçek ve tahmin")
        if (OUT / "sample_prediction.png").exists():
            st.image(str(OUT / "sample_prediction.png"), caption="Örnek test tahminleri")
        st.code("Girdi 3×128×128 (NDVI, NDBI, Albedo)\n"
                "  Enc1 16 ─────────────────────────┐ skip\n"
                "   Enc2 32 ─────────────────────┐  │\n"
                "    Enc3 64 ─────────────────┐  │  │\n"
                "     Enc4 128 ────────────┐  │  │  │\n"
                "       Darboğaz 256 (8×8) │  │  │  │\n"
                "     Dec4 128 ←───────────┘  │  │  │\n"
                "    Dec3 64 ←────────────────┘  │  │\n"
                "   Dec2 32 ←────────────────────┘  │\n"
                "  Dec1 16 ←────────────────────────┘\n"
                "Çıktı 1×128×128 (LST °C)", language=None)


# --------------------------------------------------------------------------- #
# 🏙️ 🌳 🏘️ Kategori sayfaları
# --------------------------------------------------------------------------- #
def category_page(cat):
    places = [p for p in D["places"].values() if p["category"] == cat]
    with st.sidebar:
        st.divider()
        st.markdown(f"<div class='side-h'>{AP.CATEGORIES[cat]} — yer seçin</div>", unsafe_allow_html=True)
        name = st.radio("Yer", [p["name"] for p in places], key=f"place_{cat}", label_visibility="collapsed")
        scene = scene_picker()
    p = next(q for q in places if q["name"] == name)
    (r0, c0), n = p["origin"], p["size"]
    x, y = crop(D["maps"], scene, r0, c0, n)
    g = AP.reverse_geocode(*center_km(r0, c0, n))
    location = f"<b>{g['ilce']}, {g['mahalle']}</b> · {p['desc']} · {SCENES[scene]}"
    region_page(p["name"], location, heldout_badge(r0, c0, n), x, y,
                patch_geometry((r0, c0), n, n, must=tuple(p.get("must", ()))),
                region_sat_figure(scene, r0, c0, n, tuple(p.get("must", ()))), key=p["key"], note=p.get("note", ""))


# --------------------------------------------------------------------------- #
# 🎲 Rastgele bölge: 45+ referans noktalık havuz + jitter, ilçe/mahalle/yakın nokta etiketi
# --------------------------------------------------------------------------- #
def new_random():
    rng = np.random.default_rng()
    i = int(rng.integers(len(AP.POIS)))
    jx, jy = rng.uniform(-0.8, 0.8, 2)
    st.session_state.rand = (i, float(jx), float(jy))


def random_page():
    with st.sidebar:
        st.divider()
        st.button("🔄 Yeni rastgele bölge", width="stretch", on_click=new_random)
        st.caption(f"Havuz: Ankara'nın {len(AP.POIS)} referans noktası (AVM, üniversite, hastane, meydan, park, "
                   f"OSB...) çevresinden rastgele bir 3.84 × 3.84 km'lik kesit.")
        scene = scene_picker()
    if "rand" not in st.session_state:
        new_random()
    i, jx, jy = st.session_state.rand
    cx, cy = AP.POIS[i]["xy"][0] + jx, AP.POIS[i]["xy"][1] + jy
    n = META["patch"]
    r0, c0 = G.crop_origin(cx, cy, n)
    x, y = crop(D["maps"], scene, r0, c0, n)
    kx, ky = center_km(r0, c0, n)
    lat, lon = AP.km2ll(kx, ky)
    title = AP.describe_location(kx, ky)
    gc = AP.reverse_geocode(kx, ky)
    must = tuple(m for m in (gc["mahalle"] if gc["mahalle_km"] <= 3.5 else None, gc["poi"]) if m)
    location = f"Rastgele bölge · {lat:.4f}° K, {lon:.4f}° D · {SCENES[scene]}"
    region_page(title, location, heldout_badge(r0, c0, n), x, y, patch_geometry((r0, c0), n, n, must=must),
                region_sat_figure(scene, r0, c0, n, must), key="random")


# --------------------------------------------------------------------------- #
# 📤 Kendi yamanı test et
# --------------------------------------------------------------------------- #
def rgb_to_indices(img: np.ndarray) -> np.ndarray:
    """Sıradan RGB fotoğraftan YAKLAŞIK vekil indeksler (gerçek NIR/SWIR bandı yok)."""
    r, g, b = [img[..., i] for i in range(3)]
    vari = np.clip((g - r) / (g + r - b + 1e-3), -1, 1)          # görünür bant bitki indeksi
    veg = np.clip(vari * 2.5, 0, 1)
    sat = img.max(-1) - img.min(-1)
    built = np.clip(1 - sat * 3, 0, 1) * (1 - veg)
    water = np.clip((b - np.maximum(r, g)) * 4, 0, 1)
    ndvi = 0.12 + 0.66 * veg - 0.07 * built - 0.37 * water
    ndbi = 0.05 - 0.37 * veg + 0.23 * built - 0.55 * water
    albedo = np.clip(0.06 + 0.30 * img.mean(-1), 0.04, 0.4)
    return np.stack([ndvi, ndbi, albedo]).astype(np.float32)


@st.cache_data(show_spinner=False)
def sample_files():
    p = D["places"]["batikent"]
    x, y = crop(D["maps"], 1, *p["origin"], p["size"])
    buf = io.BytesIO()
    np.save(buf, np.concatenate([x, y[None]]).astype(np.float32))
    from PIL import Image
    img = io.BytesIO()
    Image.fromarray(satellite_rgb(x, tuple(p["origin"]), seed=1)).resize((256, 256)).save(img, format="PNG")
    return buf.getvalue(), img.getvalue()


def parse_upload(up):
    """-> (x (3,H,W), gt veya None, fotoğraf RGB veya None, açıklama)"""
    if up.name.lower().endswith(".npy"):
        arr = np.load(io.BytesIO(up.getvalue()), allow_pickle=False).astype(np.float32)
        if arr.ndim == 3 and arr.shape[-1] in (3, 4) and arr.shape[0] not in (3, 4):
            arr = arr.transpose(2, 0, 1)
        if arr.ndim != 3 or arr.shape[0] not in (3, 4):
            raise ValueError(f"Beklenmeyen şekil {arr.shape}; (3,H,W) veya (4,H,W) olmalı.")
        if min(arr.shape[1:]) < 32:
            raise ValueError("Görüntü en az 32×32 piksel olmalı.")
        arr = arr[:, :512, :512]
        return arr[:3], (arr[3] if arr.shape[0] == 4 else None), None, f"NumPy yaması {arr.shape}"
    from PIL import Image
    im = Image.open(up).convert("RGB")
    im.thumbnail((384, 384))
    rgb = np.asarray(im, np.uint8)
    return rgb_to_indices(rgb.astype(np.float32) / 255), None, rgb, f"RGB görüntü {rgb.shape[1]}×{rgb.shape[0]}"


def upload_page():
    st.markdown("<div class='page-head'><h2>📤 Kendi Yamanı Test Et</h2><div class='loc'>Kendi uydu yamanı yükle; "
                "hazır Ankara bölgelerindeki gibi <b>Bölge Analizi</b> ve <b>Yeşil Alan Simülasyonu</b> çalışır.</div>"
                "</div>", unsafe_allow_html=True)
    c = st.columns([3, 2])
    up = c[0].file_uploader("`.npy` (3×H×W veya H×W×3: NDVI, NDBI, Albedo; 4. kanal varsa gerçek LST °C) ya da "
                            "`.png/.jpg` uydu görüntüsü", type=["npy", "png", "jpg", "jpeg"], key="uploader")
    npy_bytes, png_bytes = sample_files()
    with c[1]:
        st.markdown("<span class='small'>Denemek için örnek dosyalar (Batıkent kesiti):</span>", unsafe_allow_html=True)
        st.download_button("⬇️ Örnek çok bantlı yama (.npy, gerçek LST dahil)", npy_bytes,
                           "ornek_batikent_yama.npy", width="stretch")
        st.download_button("⬇️ Örnek uydu görüntüsü (.png)", png_bytes, "ornek_batikent_uydu.png", width="stretch")
    if up is None:
        st.info("Bir dosya yükleyin. `.npy` dosyası gerçek çok bantlı veriyle en doğru sonucu verir; "
                "sıradan RGB görüntüde NDVI/NDBI renklerden **yaklaşık** türetilir.")
        return
    try:
        x, gt, rgb, desc = parse_upload(up)
    except Exception as e:  # kullanıcı dosyası -> nazik hata
        st.error(f"Dosya işlenemedi: {e}")
        return
    if rgb is not None:
        st.warning("RGB görüntüde yakın kızılötesi (NIR) ve SWIR bantları yok; NDVI/NDBI renklerden yaklaşık "
                   "türetildi. Sonuç niteldir.")
    badge = ("<span class='badge badge-ok'>✅ Gerçek LST kanalı bulundu — hata hesaplanacak</span>" if gt is not None
             else "<span class='badge badge-warn'>ℹ️ Gerçek sıcaklık kanalı yok — yalnızca tahmin gösterilir</span>")
    sat = satellite_figure(x, None, "🛰️ Bölge Görünümü (yüklenen görüntü)", height=700, rgb=rgb)
    region_page(up.name, f"{desc} · {x.shape[2] * 0.03:.2f} × {x.shape[1] * 0.03:.2f} km (30 m/piksel varsayımı)",
                badge, x, gt, None, sat, key="upload")


# --------------------------------------------------------------------------- #
if page == PAGE_HOME:
    home_page()
elif page in CAT_PAGES:
    category_page(CAT_PAGES[page])
elif page == PAGE_RANDOM:
    random_page()
else:
    upload_page()

with st.sidebar:
    st.divider()
    with st.expander("ℹ️ Model hakkında"):
        m = ckpt["metrics"]
        st.markdown(f"- **Mimari:** U-Net (4 seviye, {m['params']:,} parametre)\n"
                    f"- **Girdi:** NDVI · NDBI · Albedo\n- **Çıktı:** LST yüzey sıcaklığı (°C)\n"
                    f"- **Test MAE:** {M['MAE']:.2f} °C · **R²:** {M['R2']:.3f}\n"
                    f"- **Isı adası eşiği:** ≥ {HOT:.1f} °C (en sıcak %10)\n"
                    f"- **Veri:** {'sentetik Ankara (gerçek koordinatlı)' if META.get('source') == 'synthetic' else META.get('source')}")
