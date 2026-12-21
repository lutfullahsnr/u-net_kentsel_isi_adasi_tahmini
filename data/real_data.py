"""
Gerçek uydu verisini (Landsat-8/9 veya Sentinel-2 + Landsat LST) projeye bağlama.

Beklenen girdi: aynı gridde (aynı CRS, çözünürlük, kapsam) 4 adet tek bantlı GeoTIFF
    ndvi.tif, ndbi.tif, albedo.tif, lst.tif (°C)
Bunlar Google Earth Engine'den kolayca dışa aktarılabilir (README.md'deki betiğe bakın).

Kullanım:
    pip install rasterio
    python data/real_data.py --ndvi ndvi.tif --ndbi ndbi.tif --albedo albedo.tif \
        --lst lst.tif --out data/ankara_real.npz
    python model/train.py --data data/ankara_real.npz
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def read_band(path: str) -> np.ndarray:
    import rasterio  # opsiyonel bağımlılık
    with rasterio.open(path) as src:
        a = src.read(1).astype(np.float32)
        if src.nodata is not None:
            a[a == src.nodata] = np.nan
    return a


def build_patches(ndvi, ndbi, albedo, lst, patch=128, max_nan_frac=0.02, seed=42):
    """Rasterları örtüşmeyen patch'lere böler, bulut/nodata içerenleri atar ve
    karo bazında %70/%15/%15 uzamsal bölme yapar."""
    stack = np.stack([ndvi, ndbi, albedo, lst])
    H, W = lst.shape
    Xs, Ys, tiles = [], [], []
    for r in range(H // patch):
        for c in range(W // patch):
            p = stack[:, r * patch:(r + 1) * patch, c * patch:(c + 1) * patch]
            nan = np.isnan(p).any(axis=0)
            if nan.mean() > max_nan_frac:
                continue
            if nan.any():  # küçük boşlukları kanal medyanıyla doldur
                for k in range(4):
                    p[k][nan] = np.nanmedian(p[k])
            Xs.append(p[:3]); Ys.append(p[3]); tiles.append((r, c))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(Xs))
    n = len(Xs)
    split = np.zeros(n, np.int8)
    split[order[int(0.70 * n):int(0.85 * n)]] = 1
    split[order[int(0.85 * n):]] = 2
    return np.stack(Xs), np.stack(Ys), np.array(tiles, np.int16), split


def main():
    ap = argparse.ArgumentParser()
    for k in ["ndvi", "ndbi", "albedo", "lst"]:
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--out", default="data/ankara_real.npz")
    ap.add_argument("--patch", type=int, default=128)
    a = ap.parse_args()
    X, Y, tiles, split = build_patches(read_band(a.ndvi), read_band(a.ndbi),
                                       read_band(a.albedo), read_band(a.lst), a.patch)
    np.savez_compressed(
        a.out, X=X.astype(np.float16), Y=Y.astype(np.float16), tile=tiles,
        scene=np.zeros(len(X), np.int8), split=split,
        meta=json.dumps({"channels": ["NDVI", "NDBI", "Albedo"], "scenes": ["gerçek"],
                         "patch": a.patch, "demo_regions": {}, "source": "real"},
                        ensure_ascii=False))
    print(f"{len(X)} patch kaydedildi -> {a.out}")


if __name__ == "__main__":
    main()
