"""
Sentetik Ankara uydu verisi üreticisi
====================================

Gerçek enlem/boylamlara (data/ankara_places.py) oturan, ~46 x 46 km'lik (30 m/piksel,
Landsat-8 benzeri) bir Ankara yaz öğleden sonrası sahnesi üretir.

Fiziksel model (sunumda anlatılabilir):
  1. Her piksel 4 "yüzey bileşeninin" karışımıdır (Doğrusal Spektral Karışım Modeli):
        bitki örtüsü (f_v), geçirimsiz yüzey/beton-asfalt (f_i),
        çıplak bozkır toprağı (f_s), su (f_w)       ->  f_v + f_i + f_s + f_w = 1
  2. Uydu indeksleri bileşenlerin ağırlıklı ortalamasıdır:
        NDVI   = sum f_k * NDVI_k   (+ sensör gürültüsü)
        NDBI   = sum f_k * NDBI_k
        Albedo = sum f_k * Albedo_k (+ çatı malzemesi farkı; ör. OSTİM metal çatıları)
  3. Yüzey sıcaklığı (LST):
        LST_yerel = sum f_k * T_k  - 35 * (albedo sapması)          [enerji dengesi]
        LST = 0.6 * LST_yerel + 0.4 * Blur(LST_yerel)                 [yanal ısı difüzyonu]
              + 2.5 * (Blur_1.5km(f_i) - ort.)                       [kentsel ısı birikimi]
              + sensör gürültüsü
     -> Yüksek NDBI + düşük NDVI = yüksek sıcaklık (kentsel ısı adası).

Üç tarih (Haziran / Temmuz / Ağustos): tarım alanları ve bozkır yaz boyunca kurur,
parklar sulandığı için yeşil kalır.

Bölme (sızıntısız): harita 12x12 karoya (3.84 km) ayrılır. Arayüzdeki 12 hazır yerin
128x128 kesitine değen TÜM karolar test kümesidir; kalanlar %15 doğrulama / gerisi eğitim.

Çıktı: data/ankara_uhi_dataset.npz
    maps       (3 sahne, 4 kanal [NDVI, NDBI, Albedo, LST], 1536, 1536)  float16
    tile_split (12, 12) int8   0 = eğitim, 1 = doğrulama, 2 = test
    meta       JSON (kanallar, sahneler, 12 yerin kesit konumları ...)

Çalıştırma:  python data/generate_ankara_data.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, zoom
from scipy.special import ndtri

DATA_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DATA_DIR.parent))
from data import ankara_places as AP  # noqa: E402

DEFAULT_OUT = DATA_DIR / "ankara_uhi_dataset.npz"

PIXEL_M = 30.0            # Landsat-8 çözünürlüğü
MAP_SIZE = 1536           # 1536 px * 30 m = 46 km
PATCH = 128               # 128 px * 30 m = 3.84 km
ORIGIN = (740, 832)       # Kızılay'ın piksel konumu (satır, sütun)
CHANNELS = ["NDVI", "NDBI", "Albedo"]

SCENES = [  # (ad, tarım alanı yeşilliği, bozkır bitki oranı)
    ("2024-06-20 (Haziran)", 1.00, 0.22),
    ("2024-07-22 (Temmuz)", 0.80, 0.14),
    ("2024-08-15 (Ağustos)", 0.55, 0.08),
]
EM = {          # NDVI   NDBI   Albedo  LST(°C)   — yüzey bileşenleri, Ankara yaz öğleden sonrası
    "veg":   (0.78, -0.32, 0.17, 31.0),
    "imp":   (0.05,  0.28, 0.13, 46.0),
    "soil":  (0.12,  0.05, 0.27, 41.0),
    "water": (-0.25, -0.50, 0.06, 24.0),
}
# Mahalle sokak ızgarası: dönüş açısı (°), blok aralığı x/y (km), çizgi eşiği
STREET_GRID = {"angle": 18.0, "px": 0.21, "py": 0.27, "w": 0.12}


# --------------------------------------------------------------------------- #
# Koordinat yardımcıları
# --------------------------------------------------------------------------- #
def km_to_px(x_km, y_km):
    """(doğu, kuzey) km -> (satır, sütun) piksel (genel harita)."""
    return ORIGIN[0] - np.asarray(y_km) * 1000 / PIXEL_M, ORIGIN[1] + np.asarray(x_km) * 1000 / PIXEL_M


def px_to_km(row, col):
    return (np.asarray(col) - ORIGIN[1]) * PIXEL_M / 1000, (ORIGIN[0] - np.asarray(row)) * PIXEL_M / 1000


def crop_origin(x_km: float, y_km: float, n: int = PATCH) -> tuple[int, int]:
    """Bir noktayı ortalayan n x n kesitin sol-üst pikseli (harita sınırına kırpılmış)."""
    r, c = km_to_px(x_km, y_km)
    r0 = int(np.clip(round(float(r) - n / 2), 0, MAP_SIZE - n))
    c0 = int(np.clip(round(float(c) - n / 2), 0, MAP_SIZE - n))
    return r0, c0


def smooth(img: np.ndarray, sigma_px: float) -> np.ndarray:
    """Büyük sigma'lı Gauss bulanıklaştırmayı alt örnekleme ile hızlı yapar."""
    f = int(max(1, sigma_px // 6))
    if f == 1:
        return gaussian_filter(img, sigma_px, mode="reflect")
    h, w = img.shape
    small = img[: h - h % f, : w - w % f].reshape(h // f, f, w // f, f).mean(axis=(1, 3))
    small = gaussian_filter(small, sigma_px / f, mode="reflect")
    out = zoom(small, (h / small.shape[0], w / small.shape[1]), order=1)
    return out[:h, :w]


def fbm(rng: np.random.Generator, shape, scales_px, weights=None) -> np.ndarray:
    """Çok ölçekli (fraktal) gürültü, std ~ 1."""
    out = np.zeros(shape, np.float32)
    weights = weights or [1.0] * len(scales_px)
    for s, w in zip(scales_px, weights):
        n = smooth(rng.standard_normal(shape).astype(np.float32), s)
        out += w * n / (n.std() + 1e-8)
    return out / (out.std() + 1e-8)


def blob(X, Y, x0, y0, sx, sy=None, angle_deg=0.0, power=1.0) -> np.ndarray:
    """(Süper) Gauss leke. power>1 -> keskin kenarlı park/göl."""
    sy = sx if sy is None else sy
    a = np.deg2rad(angle_deg)
    dx, dy = X - x0, Y - y0
    u = dx * np.cos(a) + dy * np.sin(a)
    v = -dx * np.sin(a) + dy * np.cos(a)
    return np.exp(-(((u / sx) ** 2 + (v / sy) ** 2) ** power)).astype(np.float32)


def seg_dist(X, Y, p0, p1) -> np.ndarray:
    """Noktaların bir doğru parçasına uzaklığı (km)."""
    (x0, y0), (x1, y1) = p0, p1
    dx, dy = x1 - x0, y1 - y0
    t = np.clip(((X - x0) * dx + (Y - y0) * dy) / (dx * dx + dy * dy), 0, 1)
    return np.hypot(X - (x0 + t * dx), Y - (y0 + t * dy))


def polyline_km(points_ll):
    return [AP.ll2km(la, lo) for la, lo in points_ll]


def street_mask(X, Y) -> np.ndarray:
    """Mahalle sokak ızgarası (km koordinatlarında)."""
    g = STREET_GRID
    a = np.deg2rad(g["angle"])
    xr, yr = X * np.cos(a) + Y * np.sin(a), -X * np.sin(a) + Y * np.cos(a)
    return ((np.abs(np.sin(np.pi * xr / g["px"])) < g["w"]) |
            (np.abs(np.sin(np.pi * yr / g["py"])) < g["w"])).astype(np.float32)


def soft_union(layers) -> np.ndarray:
    out = np.ones_like(layers[0])
    for l in layers:
        out *= 1 - np.clip(l, 0, 1)
    return 1 - out


# --------------------------------------------------------------------------- #
# Kent geometrisi (tüm tarihler için sabit)
# --------------------------------------------------------------------------- #
def build_city(rng: np.random.Generator):
    rows, cols = np.mgrid[0:MAP_SIZE, 0:MAP_SIZE].astype(np.float32)
    X, Y = px_to_km(rows, cols)
    X, Y = X.astype(np.float32), Y.astype(np.float32)

    # --- Yapılaşma yoğunluğu ------------------------------------------------
    U = soft_union([w * blob(X, Y, *AP.ll2km(la, lo), s) for _, la, lo, w, s in AP.URBAN_CENTERS])
    U = np.maximum(U, 0.35 * blob(X, Y, -5.0, 2.0, 16.0, 10.0, angle_deg=8))      # kent zarfı
    texture = fbm(rng, U.shape, [1, 3, 8], [0.5, 0.35, 0.4])
    U = U * (0.82 + 0.22 * texture) + 0.10 * street_mask(X, Y) * U

    # --- Ana yollar ----------------------------------------------------------
    road = np.zeros_like(X)
    for _, pts in AP.ROADS:
        P = polyline_km(pts)
        for p0, p1 in zip(P[:-1], P[1:]):
            road = np.maximum(road, np.exp(-(seg_dist(X, Y, p0, p1) / 0.045) ** 2))
    cx, cy = AP.RING["center"]
    ring_r = np.hypot((X - cx) / AP.RING["rx"], (Y - cy) / AP.RING["ry"])
    road = np.maximum(road, np.exp(-((ring_r - 1.0) * 12.0 / 0.05) ** 2))

    # --- Yeşil alanlar --------------------------------------------------------
    park_layers = [s * blob(X, Y, *AP.ll2km(la, lo), sx, sy, ang, power=2.0)
                   for _, la, lo, sx, sy, ang, s in AP.PARKS]
    park_layers += [s * np.exp(-(seg_dist(X, Y, AP.ll2km(*a), AP.ll2km(*b)) / w) ** 2)
                    for _, a, b, w, s in AP.CORRIDORS]
    Vpark = soft_union(park_layers)
    Vpark = np.clip(Vpark * (0.85 + 0.15 * fbm(rng, U.shape, [1, 4])), 0, 1)   # ağaç/çim/yol dokusu
    aoc = next(p for p in AP.PARKS if p[0] == "AOÇ")
    aoc_fields = blob(X, Y, *AP.ll2km(aoc[1], aoc[2]), aoc[3], aoc[4], aoc[5], power=2.0) \
        * (fbm(rng, U.shape, [6]) > 0.3)                                         # AOÇ tarla mozaiği
    Vstreet = 0.22 * np.clip(fbm(rng, U.shape, [1, 2]), 0, None) * np.clip(U, 0, 1)   # sokak ağaçları
    # Bahçeli konut dokusu: semtin "ağaç payı" kadar alan, site bahçesi / avlu lekeleri olarak yeşillenir.
    # Yerel pay F(x) -> eşik = normal dağılım ters CDF'i (gürültünün F kadarı eşiği aşar).
    F = soft_union([f * blob(X, Y, *AP.ll2km(la, lo), s, power=1.5) for _, la, lo, s, f in AP.GARDENS])
    gnoise = fbm(rng, U.shape, [1.5, 3], [0.6, 0.4])
    Vgarden = (gnoise > ndtri(1 - np.clip(F, 1e-4, 0.95))).astype(np.float32)
    Vgarden = np.clip(gaussian_filter(Vgarden, 0.6) * 1.1, 0, 0.9) * (F > 0.02)
    rural = 1 - np.clip(smooth(U, 20) * 1.6, 0, 1)
    fields = ((fbm(rng, U.shape, [5, 12]) > 1.5).astype(np.float32) * rural * 0.65 + aoc_fields * 0.4)

    # --- Su -------------------------------------------------------------------
    water = np.zeros_like(X)
    for _, la, lo, sx, sy, ang in AP.WATER:
        water = np.maximum(water, blob(X, Y, *AP.ll2km(la, lo), sx, sy, ang, power=2.0))
    water = np.clip((water - 0.3) / 0.4, 0, 1)

    # --- Sanayi: yüksek yapılaşma, parlak metal çatılar -----------------------
    ind = np.zeros_like(X)
    for _, la, lo, sx, sy in AP.INDUSTRY:
        ind = np.maximum(ind, blob(X, Y, *AP.ll2km(la, lo), sx, sy, 0, power=2.0))
    U = np.maximum(U, 0.88 * ind)

    U = np.clip(np.maximum(U, 0.9 * road) * (1 - 0.92 * np.maximum(Vpark, Vgarden)), 0, 1)
    roof_var = 0.035 * fbm(rng, U.shape, [1, 3]) + 0.12 * ind
    return dict(U=U, Vpark=Vpark, Vstreet=Vstreet, Vgarden=Vgarden, fields=fields, rural=rural, water=water,
                road=road, roof_var=roof_var)


def render_scene(city: dict, field_green: float, steppe_veg: float, rng: np.random.Generator):
    """Bir tarih için [NDVI, NDBI, Albedo, LST] haritalarını üretir."""
    U, water = city["U"], city["water"]
    steppe = steppe_veg * (0.8 + 0.4 * np.clip(fbm(rng, U.shape, [3, 10]) * 0.5 + 0.5, 0, 1))
    V = np.clip(np.maximum(city["Vpark"], city["Vgarden"]) + city["Vstreet"] + city["fields"] * field_green
                + steppe * city["rural"], 0, 1)

    fw = water
    fv = V * (1 - fw)
    fi = U * (1 - fv) * (1 - fw)
    fs = np.clip(1 - fv - fi - fw, 0, 1)
    F = {"veg": fv, "imp": fi, "soil": fs, "water": fw}
    mix = lambda k: sum(F[n] * EM[n][k] for n in EM)
    sensor = lambda s: s * smooth(rng.standard_normal(U.shape).astype(np.float32), 0.7) / 0.35

    ndvi = mix(0) + sensor(0.020)
    ndbi = mix(1) + sensor(0.020)
    albedo_expected = mix(2) - 0.05 * city["road"] * fi
    albedo = albedo_expected + city["roof_var"] * fi + sensor(0.006)

    lst_local = mix(3) - 35.0 * (albedo - albedo_expected) + 2.0 * city["road"]
    lst = 0.6 * lst_local + 0.4 * smooth(lst_local, 3.0)
    uhi = smooth(fi, 50.0)                                   # ~1.5 km ölçekli ısı birikimi
    lst += 2.5 * (uhi - uhi.mean()) + sensor(0.30)
    return np.stack([np.clip(ndvi, -1, 1), np.clip(ndbi, -1, 1), np.clip(albedo, 0, 1), lst]).astype(np.float32)


# --------------------------------------------------------------------------- #
def make_split(rng: np.random.Generator, place_crops) -> np.ndarray:
    n_t = MAP_SIZE // PATCH
    split = np.zeros((n_t, n_t), np.int8)
    for r0, c0, n in place_crops:                            # yer kesitine değen karolar -> test
        split[r0 // PATCH:(r0 + n - 1) // PATCH + 1, c0 // PATCH:(c0 + n - 1) // PATCH + 1] = 2
    rest = np.argwhere(split == 0)
    rng.shuffle(rest)
    for r, c in rest[:round(0.15 * n_t * n_t)]:
        split[r, c] = 1
    return split


def generate(out_path: Path = DEFAULT_OUT, seed: int = 42, verbose: bool = True) -> Path:
    t0 = time.time()
    rng = np.random.default_rng(seed)
    city = build_city(rng)

    places = []
    for p in AP.PLACES:
        r0, c0 = crop_origin(*p["xy"], n=p["size"])
        places.append({k: p[k] for k in ("key", "category", "name", "desc", "size", "note", "must")}
                      | {"origin": [r0, c0]})
    split = make_split(rng, [(*p["origin"], p["size"]) for p in places])

    maps = []
    for si, (name, fg, sv) in enumerate(SCENES):
        m = render_scene(city, fg, sv, np.random.default_rng(seed + 100 + si))
        maps.append(m.astype(np.float16))
        if verbose:
            print(f"  sahne {name}: LST {m[3].min():.1f}–{m[3].max():.1f} °C, NDVI ort. {m[0].mean():.3f}")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path, maps=np.stack(maps), tile_split=split,
        meta=json.dumps({"channels": CHANNELS, "scenes": [s[0] for s in SCENES], "patch": PATCH,
                         "pixel_m": PIXEL_M, "map_size": MAP_SIZE, "origin_px": list(ORIGIN),
                         "places": places, "source": "synthetic"}, ensure_ascii=False))
    if verbose:
        n = split.size
        print(f"Kaydedildi: {out_path}  | karolar: eğitim {np.sum(split == 0)}, doğrulama {np.sum(split == 1)}, "
              f"test {np.sum(split == 2)} / {n}  (x{len(SCENES)} tarih)  [{time.time() - t0:.1f} sn]")
    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Sentetik Ankara UHI veri seti üret")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    generate(args.out, args.seed)
