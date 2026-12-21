"""
Sunum odaklı harita görselleri (Plotly).

- satellite_figure : uydu benzeri bölge görünümü + yol ağı + park sınırları + yer adları
- heat_figure      : °C ısı haritası + "En Sıcak / En Serin Nokta" işaretleri + okunaklı renk skalası
- overview_figure  : Ana Sayfa için tüm Ankara sıcaklık haritası + 12 hazır yer

Şehir katmanı (yollar, parklar, mahalle ve referans nokta adları) data/ankara_places.py
sözlüğünden gelir. Kullanıcının yüklediği görüntülerde (geo=None) katman çizilmez.
"""
from __future__ import annotations

import math

import numpy as np
import plotly.graph_objects as go
from scipy.ndimage import gaussian_filter, zoom

from data import ankara_places as AP
from data import generate_ankara_data as G

UP = 4                                   # uydu görünümü süper örnekleme (30 m -> 7.5 m)
HOT_C, COLD_C, INK = "#b2182b", "#2166ac", "#0F172A"
# Serin (mavi) -> Ankara ortalaması (nötr gri) -> Sıcak (kırmızı)
HEAT_SCALE = [[0.0, "#2166ac"], [0.25, "#92c5de"], [0.5, "#f0f0f0"], [0.75, "#f4a582"], [1.0, "#b2182b"]]
CAT_STYLE = {"dense": ("square", "Yoğun Yapılaşma"), "green": ("circle", "Yeşil Alan"),
             "mixed": ("diamond", "Karma Bölge")}


# --------------------------------------------------------------------------- #
# Geometri (kesit = genel haritada sol-üst köşe (r0, c0), boyut H x W)
# --------------------------------------------------------------------------- #
def _local(origin, H, W, xs_km, ys_km):
    rows, cols = G.km_to_px(np.asarray(xs_km, float), np.asarray(ys_km, float))
    r, c = rows - origin[0] - 0.5, cols - origin[1] - 0.5
    inside = (r >= -0.5) & (r <= H - 0.5) & (c >= -0.5) & (c <= W - 0.5)
    return np.where(inside, r, np.nan), np.where(inside, c, np.nan)


def _dense_polyline(pts_km, step_km=0.02):
    xs, ys = [], []
    for (x0, y0), (x1, y1) in zip(pts_km[:-1], pts_km[1:]):
        n = max(2, int(math.hypot(x1 - x0, y1 - y0) / step_km))
        t = np.linspace(0, 1, n)
        xs.append(x0 + t * (x1 - x0)); ys.append(y0 + t * (y1 - y0))
    return np.concatenate(xs), np.concatenate(ys)


def patch_geometry(origin, H: int = 128, W: int = 128, max_labels: int = 9, must=()) -> dict:
    """Bir kesit için yol çizgileri ve etiketler (yerel piksel koordinatı).
    must: kesitin kendi adını taşıyan yerler (ör. "Ümitköy", "Çayyolu") — varsa önce ve bütçe dışı etiketlenir."""
    roads = []
    for name, pts in AP.ROADS:
        r, c = _local(origin, H, W, *_dense_polyline(G.polyline_km(pts)))
        if np.isfinite(r).sum() > 10:
            roads.append((name, r, c))
    a = np.linspace(0, 2 * np.pi, 8000)
    cx, cy = AP.RING["center"]
    r, c = _local(origin, H, W, cx + AP.RING["rx"] * np.cos(a), cy + AP.RING["ry"] * np.sin(a))
    if np.isfinite(r).sum() > 10:
        roads.append((AP.RING["name"], r, c))

    # Aday etiketler (öncelik sırasıyla): su, park, mahalle, referans nokta
    cand = [(n, *AP.ll2km(la, lo), "water") for n, la, lo, *_ in AP.WATER]
    cand += [(n, *AP.ll2km(la, lo), "park") for n, la, lo, sx, sy, *_ in sorted(AP.PARKS, key=lambda p: -p[3] * p[4])]
    for n, a_, b_, *_ in AP.CORRIDORS:
        (x0, y0), (x1, y1) = AP.ll2km(*a_), AP.ll2km(*b_)
        cand += [(n, x0 + t * (x1 - x0), y0 + t * (y1 - y0), "park") for t in (0.5, 0.3, 0.7, 0.15, 0.85)]
    cand += [(m["mahalle"], *m["xy"], "district") for m in AP.MAHALLELER]
    cand += [(p["name"], *p["xy"], "poi") for p in AP.POIS]
    must = {m.split(" (")[0] for m in must}
    cand.sort(key=lambda c: c[0].split(" (")[0] not in must)        # kararlı sıralama: önce 'must'

    labels, used = [], set()
    for name, x, y, kind in cand:
        base = name.split(" (")[0]
        if any(base in u or u in base for u in used):     # "Eymir" ~ "Eymir Gölü": aynı adı iki kez yazma
            continue
        r, c = _local(origin, H, W, [x], [y])
        if not (np.isfinite(r[0]) and 3 <= r[0] <= H - 4 and 3 <= c[0] <= W - 4):
            continue
        if any(abs(r[0] - l[1]) + abs(c[0] - l[2]) < 7 for l in labels):   # aynı noktaya ikinci ad koyma
            continue
        labels.append((name, float(r[0]), float(c[0]), kind)); used.add(base)
    # Etiket bütçesi: tür başına sınır
    limits = {"water": 2, "park": 4, "district": 3, "poi": 2}
    out, cnt = [], {}
    for l in labels:
        if l[0].split(" (")[0] in must:
            out.append(l)
        elif cnt.get(l[3], 0) < limits[l[3]] and len(out) < max_labels:
            out.append(l); cnt[l[3]] = cnt.get(l[3], 0) + 1
    return {"roads": roads, "labels": out, "origin": tuple(origin), "H": H, "W": W}


# --------------------------------------------------------------------------- #
# Uydu benzeri görünüm
# --------------------------------------------------------------------------- #
def _hash(i: np.ndarray, j: np.ndarray) -> np.ndarray:
    h = (i * 73856093) ^ (j * 19349663)
    h = (h ^ (h >> 13)) * 1274126177
    return ((h ^ (h >> 16)) & 0xFFFF) / 65536.0


def satellite_rgb(x: np.ndarray, origin=None, seed: int = 0) -> np.ndarray:
    """NDVI/NDBI/Albedo'dan 7.5 m çözünürlüklü, uydu fotoğrafı benzeri RGB (görselleştirme)."""
    ndvi, ndbi, alb = [zoom(gaussian_filter(ch, 0.6), UP, order=1) for ch in x]
    H, W = ndvi.shape
    rng = np.random.default_rng(seed)
    noise = lambda s: (lambda z: (z - z.mean()) / (z.std() + 1e-6))(
        gaussian_filter(rng.standard_normal((H, W)), s))

    veg = np.clip((ndvi - 0.18) / 0.45, 0, 1)
    water = np.clip((-ndvi - 0.02) / 0.12, 0, 1)
    built = np.clip((ndbi + 0.02) / 0.25, 0, 1) * (1 - veg)

    canopy = np.clip(0.5 + 0.35 * noise(1.2), 0, 1)[..., None]           # ağaç taçları
    green = (1 - canopy) * np.array([0.47, 0.58, 0.30]) + canopy * np.array([0.13, 0.31, 0.14])
    soil = np.array([0.80, 0.73, 0.57]) * (0.95 + 0.05 * noise(6))[..., None]
    st = None
    if origin is not None:  # bina bazında çatılar + mahalle sokak ızgarası
        rr, cc = np.mgrid[0:H, 0:W].astype(np.float32)
        X, Y = G.px_to_km(origin[0] + (rr + 0.5) / UP, origin[1] + (cc + 0.5) / UP)
        g = G.STREET_GRID
        a = np.deg2rad(g["angle"])
        xr, yr = X * np.cos(a) + Y * np.sin(a), -X * np.sin(a) + Y * np.cos(a)
        bx, by = xr / (g["px"] / 3), yr / (g["py"] / 2)     # blok başına 3x2 bina
        bi, bj = np.floor(bx).astype(np.int64), np.floor(by).astype(np.int64)
        u = _hash(bi, bj)
        sub = _hash(np.floor(xr / g["px"]).astype(np.int64), np.floor(yr / g["py"]).astype(np.int64) + 7)
        gap = ((bx - bi) < 0.16) | ((by - bj) < 0.14)        # binalar arası avlu/kaldırım
        urban = (gaussian_filter(built, 4) > 0.35) & (veg < 0.35)
        st = (G.street_mask(X, Y) > 0) & urban
    else:
        u, sub = np.clip(noise(3.0) * 0.3 + 0.5, 0, 0.999), np.clip(noise(1.0) * 0.3 + 0.5, 0, 1)
        gap = np.zeros((H, W), bool)
    roof = np.where((u < 0.13)[..., None], [0.67, 0.48, 0.41],              # kiremit / koyu / açık / beton
           np.where((u > 0.88)[..., None], [0.52, 0.52, 0.55],
           np.where((u > 0.55)[..., None], [0.84, 0.83, 0.80], [0.74, 0.73, 0.70])))
    roof = roof * (0.94 + 0.10 * sub)[..., None]
    roof[gap] = np.array([0.62, 0.60, 0.55])
    rgb = (soil * (1 - veg - built)[..., None] + green * veg[..., None] + roof * built[..., None])
    rgb *= (0.85 + 0.9 * (alb - 0.17))[..., None]
    if st is not None:
        rgb[st] = np.array([0.40, 0.40, 0.42])
    rgb = rgb * (1 - water[..., None]) + np.array([0.13, 0.30, 0.48]) * water[..., None]
    return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)


# --------------------------------------------------------------------------- #
# Figür yardımcıları
# --------------------------------------------------------------------------- #
def _base(fig, H, W, height, title, bottom=4):
    fig.update_layout(
        height=height, margin=dict(l=10, r=26, t=44 if title else 4, b=bottom),   # sağ pay: web fontu ölçüm farkı
        title=dict(text=title, font=dict(size=18, color=INK), x=0.01, y=0.985) if title else None,
        plot_bgcolor="white", paper_bgcolor="white", showlegend=False, dragmode=False,
        font=dict(family="Inter, system-ui, Segoe UI, sans-serif", color=INK),
        hoverlabel=dict(font_size=14, font_family="Inter, system-ui, sans-serif"))
    fig.update_xaxes(visible=False, range=[-0.5, W - 0.5], constrain="domain")
    fig.update_yaxes(visible=False, range=[H - 0.5, -0.5], scaleanchor="x", constrain="domain")
    return fig


def _plot_px(H, W, height, title, bottom, width_px=760):
    """Çizim alanının yaklaşık ekran ölçeği (piksel / veri birimi)."""
    avail_h = height - (44 if title else 4) - bottom
    return min(avail_h / H, width_px / W)


def _park_outline(fig, ndvi, color, width, dash="solid"):
    fig.add_trace(go.Contour(
        z=gaussian_filter(ndvi, 1.2), contours=dict(start=0.42, end=0.42, size=1, coloring="none"),
        line=dict(color=color, width=width, dash=dash), showscale=False, hoverinfo="skip"))


def _roads(fig, geo, style):
    for name, r, c in geo["roads"]:
        if style == "map":
            fig.add_trace(go.Scatter(x=c, y=r, mode="lines", line=dict(color="white", width=8), hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=c, y=r, mode="lines", line=dict(color="#f6c445", width=4.5),
                                     hovertemplate=f"<b>{name}</b><extra></extra>"))
        else:
            fig.add_trace(go.Scatter(x=c, y=r, mode="lines", line=dict(color="rgba(255,255,255,0.75)", width=2),
                                     hovertemplate=f"{name}<extra></extra>"))


class _Placer:
    """Etiketleri birbirine ve kenarlara çarpmadan yerleştirir (ekran pikseli yaklaşımı)."""

    def __init__(self, scale, H, W):
        self.s, self.Wpx, self.Hpx, self.boxes = scale, W * scale, H * scale, []

    def place(self, r, c, text, size, candidates, lines=1):
        sx, sy = (c + 0.5) * self.s, (r + 0.5) * self.s
        w, h = 0.62 * size * len(text) + 14, lines * (size + 6) + 12
        for ax, ay in candidates:
            cx, cy = sx + ax, sy + ay
            if cx - w / 2 < 2 or cx + w / 2 > self.Wpx - 2 or cy - h / 2 < 2 or cy + h / 2 > self.Hpx - 2:
                continue
            if all(abs(cx - bx) > (w + bw) / 2 or abs(cy - by) > (h + bh) / 2 for bx, by, bw, bh in self.boxes):
                self.boxes.append((cx, cy, w, h))
                return ax, ay
        return None

    def place_always(self, r, c, text, size, candidates, lines=1):
        """Önemli etiket (en sıcak / en serin nokta): temiz yer yoksa çerçeve içinde EN AZ çakışan
        adayı seçer; her durumda kutuyu kaydeder ki sonraki yer adları üstüne binmesin."""
        pos = self.place(r, c, text, size, candidates, lines)
        if pos is not None:
            return pos
        sx, sy = (c + 0.5) * self.s, (r + 0.5) * self.s
        w, h = 0.62 * size * len(text) + 14, lines * (size + 6) + 12
        best, best_cost = None, None
        for ax, ay in candidates:
            cx = min(max(sx + ax, w / 2 + 2), self.Wpx - w / 2 - 2)          # çerçeve içine it
            cy = min(max(sy + ay, h / 2 + 2), self.Hpx - h / 2 - 2)
            cost = sum(max(0, (w + bw) / 2 - abs(cx - bx)) * max(0, (h + bh) / 2 - abs(cy - by))
                       for bx, by, bw, bh in self.boxes)
            if best_cost is None or cost < best_cost:
                best, best_cost = (cx - sx, cy - sy), cost
        self.boxes.append((sx + best[0], sy + best[1], w, h))
        return best

    def reserve(self, r, c, w=16, h=16):
        self.boxes.append(((c + 0.5) * self.s, (r + 0.5) * self.s, w, h))

    def reserve_screen(self, cx, cy, w, h):
        self.boxes.append((cx, cy, w, h))


AROUND = [(0, -34), (0, 34), (-70, -26), (70, -26), (70, 26), (-70, 26), (0, -64), (0, 64),
          (-110, 0), (110, 0)]
# Uç nokta kutuları (iki satır, büyük) için daha geniş aday halkası
EXTREME_AROUND = [(round(rad * math.cos(a)), round(rad * math.sin(a)))
                  for rad in (52, 84, 120) for a in np.deg2rad([-90, 90, -35, -145, 35, 145, 0, 180])]
LABEL_STYLE = {"district": ("#191919", 15, "#191919", True), "park": ("#1b5e20", 14, "#2e7d32", True),
               "water": ("#0d47a1", 14, "#1565c0", True), "poi": ("#4a148c", 12, "#6a1b9a", False)}


def _labels(fig, geo, placer, small=False):
    for _, r, c, _ in geo["labels"]:          # önce tüm işaret noktalarını rezerve et
        placer.reserve(r, c, 14, 14)
    for name, r, c, kind in geo["labels"]:
        color, size, border, bold = LABEL_STYLE[kind]
        size = size - 2 if small else size
        txt = f"<b>{name}</b>" if bold else f"📍 {name}"
        pos = placer.place(r, c, name + ("  " if not bold else ""), size, AROUND)
        if pos is None:
            continue
        fig.add_trace(go.Scatter(x=[c], y=[r], mode="markers", hoverinfo="skip",
                                 marker=dict(size=9, color=border, line=dict(color="white", width=2))))
        fig.add_annotation(x=c, y=r, text=txt, ax=pos[0], ay=pos[1], showarrow=True, arrowhead=0,
                           arrowwidth=1.5, arrowcolor=border, font=dict(size=size, color=color),
                           bgcolor="rgba(255,255,255,0.9)", bordercolor=border, borderwidth=1, borderpad=4)


def _road_labels(fig, geo, placer):
    H, W = geo["H"], geo["W"]
    for name, r, c in geo["roads"]:
        ok = np.where(np.isfinite(r) & (r > 8) & (r < H - 8) & (c > 8) & (c < W - 8))[0]
        if len(ok) < 60:
            continue
        for frac in (0.5, 0.3, 0.7):
            k = ok[int(len(ok) * frac)]
            k2 = min(k + 5, len(r) - 1)
            if not np.isfinite(r[k2]):
                continue
            ang = np.degrees(np.arctan2(r[k2] - r[k], c[k2] - c[k]))
            ang = ang - 180 if ang > 90 else ang + 180 if ang < -90 else ang
            if placer.place(r[k], c[k], name, 11, [(0, 0)]) is not None:
                fig.add_annotation(x=c[k], y=r[k], text=f"<i>{name}</i>", showarrow=False, textangle=ang,
                                   font=dict(size=11, color="#5d4300"), bgcolor="rgba(255,248,225,0.85)",
                                   borderpad=2)
                break


def extremes(lst: np.ndarray, border: int = 4) -> dict:
    """En sıcak / en serin nokta (yaklaşık 100 m ölçeğinde yumuşatılmış haritada)."""
    sm = gaussian_filter(lst, 1.5)
    b = min(border, (min(lst.shape) - 2) // 2)
    inner = sm[b:lst.shape[0] - b, b:lst.shape[1] - b]
    hr, hc = np.unravel_index(np.argmax(inner), inner.shape)
    cr, cc = np.unravel_index(np.argmin(inner), inner.shape)
    hr, hc, cr, cc = hr + b, hc + b, cr + b, cc + b
    return {"hot": (int(hr), int(hc), float(sm[hr, hc])), "cold": (int(cr), int(cc), float(sm[cr, cc]))}


def heat_scale(Y_all: np.ndarray, mid: float):
    half = max(mid - np.percentile(Y_all, 1), np.percentile(Y_all, 99) - mid)
    half = float(np.ceil(half))
    return mid - half, mid + half


# --------------------------------------------------------------------------- #
# Ana figürler
# --------------------------------------------------------------------------- #
def _scale_bar_geom(H, W, km=1.0):
    px = km * 1000 / G.PIXEL_M
    if px > 0.6 * W:
        km, px = 0.5, 500 / G.PIXEL_M
    return km, px, 4, H - 5


def _scale_bar(fig, H, W, km=1.0):
    km, px, x0, y = _scale_bar_geom(H, W, km)
    fig.add_trace(go.Scatter(x=[x0, x0 + px], y=[y, y], mode="lines", hoverinfo="skip",
                             line=dict(color="white", width=7)))
    fig.add_trace(go.Scatter(x=[x0, x0 + px], y=[y, y], mode="lines", hoverinfo="skip",
                             line=dict(color=INK, width=3)))
    fig.add_annotation(x=x0 + px / 2, y=y - 1.5, text=f"<b>{km:g} km</b>", showarrow=False, yanchor="bottom",
                       font=dict(size=12, color=INK), bgcolor="rgba(255,255,255,0.8)")


def satellite_figure(x, geo=None, title="", height=600, seed=0, legend=True, rgb=None):
    """x: (3, H, W) indeksler. rgb verilirse (kullanıcı fotoğrafı) doğrudan o gösterilir."""
    H, W = x.shape[-2:]
    bottom = 104 if legend else 4
    if rgb is None:
        rgb = satellite_rgb(x, geo["origin"] if geo else None, seed)
    f = rgb.shape[0] / H
    fig = go.Figure(go.Image(z=rgb, x0=-0.5 + 0.5 / f, dx=1 / f, y0=-0.5 + 0.5 / f, dy=1 / f, hoverinfo="skip"))
    _park_outline(fig, x[0], "#0b3d12", 2.5)
    if geo:
        _roads(fig, geo, "map")
        placer = _Placer(_plot_px(H, W, height, title, bottom), H, W)
        _, sb_px, sb_x0, sb_y = _scale_bar_geom(H, W)               # ölçek çubuğu alanı etiketlere kapalı
        placer.reserve_screen((sb_x0 + sb_px / 2 + 0.5) * placer.s, (sb_y - 1) * placer.s, sb_px * placer.s + 24, 40)
        _labels(fig, geo, placer)
        _road_labels(fig, geo, placer)
        _scale_bar(fig, H, W)
    fig = _base(fig, H, W, height, title, bottom)
    if legend:
        sw = lambda col, ch="■": f"<span style='color:{col}; font-size:20px'>{ch}</span>"
        items = [(sw("#2f5d23"), "Park / yeşil alan"), (sw("#f6c445", "━"), "Ana yol"),
                 (sw("#b9b6b0"), "Bina blokları"), (sw("#cdbb92"), "Bozkır / açık alan"), (sw("#21507a"), "Su")]
        if not geo:
            items = [(sw("#2f5d23", "◯"), "Yeşil alan sınırı (NDVI > 0.42)")]
        fig.add_annotation(x=0.5, xref="paper", y=0, yref="paper", yanchor="top", yshift=-22,
                           text="&nbsp;&nbsp;&nbsp;".join(f"{s} {t}" for s, t in items), showarrow=False,
                           font=dict(size=14, color=INK))
    return fig


def _colorbar_annotations(fig, vmin, vmax):
    for xp, anchor, text, col in [(0.0, "left", f"Serin ({vmin:.0f} °C)", COLD_C),
                                  (1.0, "right", f"Sıcak ({vmax:.0f} °C)", HOT_C)]:
        fig.add_annotation(x=xp, xref="paper", xanchor=anchor, y=0, yref="paper", yanchor="top",
                           yshift=-50, text=f"<b>{text}</b>", showarrow=False, font=dict(size=16, color=col))


def heat_figure(lst, ndvi, geo=None, vmin=30.0, vmax=50.0, mid=40.0, title="", height=600,
                mark=True, labels=True, colorbar=True):
    H, W = lst.shape
    bottom = 104 if colorbar else 4
    fig = go.Figure(go.Heatmap(
        z=lst, zmin=vmin, zmax=vmax, colorscale=HEAT_SCALE, zsmooth="best", showscale=colorbar,
        hovertemplate="<b>%{z:.1f} °C</b><extra></extra>",
        colorbar=dict(orientation="h", x=0.5, xanchor="center", y=-0.01, yanchor="top",
                      thickness=22, len=0.98, outlinewidth=0, tickvals=[mid],
                      ticktext=[f"Ankara ortalaması {mid:.0f} °C"], tickfont=dict(size=14, color=INK),
                      title=dict(text="<b>Yüzey sıcaklığı</b>", side="top", font=dict(size=14)))))
    _park_outline(fig, ndvi, "#1b5e20", 2, dash="dot")
    placer = _Placer(_plot_px(H, W, height, title, bottom), H, W)
    if geo:
        _roads(fig, geo, "heat")
        if labels:                                   # yer adı noktaları uç nokta kutularının altında kalmasın
            for _, r, c, _ in geo["labels"]:
                placer.reserve(r, c, 14, 14)
    if mark:
        ex = extremes(lst)
        for key, color, icon, label in [("hot", HOT_C, "🔥", "En Sıcak Nokta"), ("cold", COLD_C, "❄️", "En Serin Nokta")]:
            r, c, v = ex[key]
            placer.reserve(r, c, 24, 24)
            fig.add_trace(go.Scatter(x=[c], y=[r], mode="markers", hoverinfo="skip",
                                     marker=dict(size=22, color=color, line=dict(color="white", width=4))))
            pos = placer.place_always(r, c, f"{icon} {label}  ", 15, EXTREME_AROUND, lines=2)
            fig.add_annotation(x=c, y=r, text=f"{icon} <b>{label}</b><br><b>{v:.1f} °C</b>", ax=pos[0], ay=pos[1],
                               showarrow=True, arrowhead=0, arrowwidth=2.5, arrowcolor=color,
                               font=dict(size=15, color="white"), bgcolor=color, bordercolor="white",
                               borderwidth=2, borderpad=6, align="center")
    if geo and labels:
        _labels(fig, geo, placer, small=True)
    fig = _base(fig, H, W, height, title, bottom)
    if colorbar:
        _colorbar_annotations(fig, vmin, vmax)
    return fig


def overview_figure(lst_small, factor, places, place_temps, vmin, vmax, mid, height=720, margin_km=5.0):
    """Ana Sayfa: Ankara sıcaklık haritası (12 yerin çevresine yakınlaştırılmış) + numaralı yer simgeleri.
    Numara = places listesindeki sıra (1..12); simge şekli = kategori."""
    ctr = np.array([[(p["origin"][0] + p["size"] / 2) / factor, (p["origin"][1] + p["size"] / 2) / factor]
                    for p in places])
    m = margin_km * 1000 / G.PIXEL_M / factor
    r_lo, c_lo = np.maximum(0, np.floor(ctr.min(0) - m)).astype(int)
    r_hi, c_hi = np.minimum(lst_small.shape, np.ceil(ctr.max(0) + m)).astype(int)
    z = lst_small[r_lo:r_hi, c_lo:c_hi]
    H, W = z.shape
    to_local = lambda rows, cols: (np.asarray(rows) / factor - 0.5 - r_lo, np.asarray(cols) / factor - 0.5 - c_lo)
    fig = go.Figure(go.Heatmap(
        z=z, zmin=vmin, zmax=vmax, colorscale=HEAT_SCALE, zsmooth="best", showlegend=False,
        hovertemplate="<b>%{z:.1f} °C</b><extra></extra>",
        colorbar=dict(orientation="h", x=0.5, xanchor="center", y=-0.01, yanchor="top", thickness=20,
                      len=0.98, outlinewidth=0, tickvals=[mid], ticktext=[f"Ankara ortalaması {mid:.0f} °C"],
                      tickfont=dict(size=14, color=INK),
                      title=dict(text="<b>Yüzey sıcaklığı (Temmuz)</b>", side="top", font=dict(size=14)))))
    for name, pts in AP.ROADS:                                   # ana yollar (bağlam için)
        xs, ys = _dense_polyline(G.polyline_km(pts), 0.2)
        rr, cc = to_local(*G.km_to_px(xs, ys))
        ok = (rr >= -0.5) & (rr <= H - 0.5) & (cc >= -0.5) & (cc <= W - 0.5)
        fig.add_trace(go.Scatter(x=np.where(ok, cc, np.nan), y=np.where(ok, rr, np.nan), mode="lines",
                                 showlegend=False, line=dict(color="rgba(255,255,255,0.75)", width=1.5),
                                 hovertemplate=f"{name}<extra></extra>"))
    for cat, (symbol, cname) in CAT_STYLE.items():
        idx = [i for i, p in enumerate(places) if p["category"] == cat]
        rr, cc = ctr[idx, 0] - 0.5 - r_lo, ctr[idx, 1] - 0.5 - c_lo
        fig.add_trace(go.Scatter(
            x=cc, y=rr, mode="markers+text", name=cname, text=[str(i + 1) for i in idx],
            textfont=dict(color="white", size=12, family="Arial Black"), textposition="middle center",
            marker=dict(symbol=symbol, size=25, color=INK, line=dict(color="white", width=2.5)),
            customdata=[[i + 1, places[i]["name"], place_temps.get(places[i]["key"], float("nan")), cname] for i in idx],
            hovertemplate="<b>%{customdata[0]}. %{customdata[1]}</b><br>%{customdata[3]} · ort. %{customdata[2]:.1f} °C"
                          "<extra></extra>"))
    fig = _base(fig, H, W, height, "", 104)
    fig.update_layout(showlegend=True, margin=dict(t=36),
                      legend=dict(orientation="h", x=0, y=1.0, yanchor="bottom", font=dict(size=13),
                                  bgcolor="rgba(255,255,255,0.8)", itemsizing="constant"))
    _colorbar_annotations(fig, vmin, vmax)
    return fig
