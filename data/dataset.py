"""
Veri yükleme katmanı.

Sentetik veya gerçek (GeoTIFF'ten üretilmiş) veri aynı .npz formatını kullanır:
    X      : (N, 3, H, W)  float16/32   kanallar = [NDVI, NDBI, Albedo]
    Y      : (N, H, W)     float16/32   LST (°C)
    split  : (N,)          int8         0 = eğitim, 1 = doğrulama, 2 = test
    tile   : (N, 2)        int16        (satır, sütun) karo indeksi  [opsiyonel]
    scene  : (N,)          int8         sahne/tarih indeksi           [opsiyonel]
    meta   : JSON string                kanal adları, sahne adları, demo bölgeleri ...

Gerçek veri için bkz. data/real_data.py ve README.md.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = DATA_DIR / "ankara_uhi_dataset.npz"


def ensure_dataset(path: Path = DEFAULT_DATASET) -> Path:
    """Veri seti yoksa sentetik Ankara verisini üretir (deterministik, ~10 sn)."""
    path = Path(path)
    if not path.exists():
        from data.generate_ankara_data import generate
        generate(path, verbose=True)
    return path


def load_maps(path: Path = DEFAULT_DATASET) -> dict:
    """Tam harita formatı: maps (S, 4, H, W) float16 [NDVI, NDBI, Albedo, LST], tile_split, meta."""
    path = ensure_dataset(path)
    d = np.load(path, allow_pickle=False)
    if "maps" not in d.files:
        raise ValueError("Bu veri dosyası harita (maps) formatında değil.")
    return {"maps": d["maps"], "tile_split": d["tile_split"],
            "meta": json.loads(str(d["meta"])) if "meta" in d.files else {}}


def maps_to_patches(maps: np.ndarray, tile_split: np.ndarray, patch: int) -> dict:
    """Haritayı örtüşmeyen karolara böler (eğitim için)."""
    S, _, H, W = maps.shape
    X, Y, tile, scene, split = [], [], [], [], []
    for s in range(S):
        for r in range(H // patch):
            for c in range(W // patch):
                p = maps[s, :, r * patch:(r + 1) * patch, c * patch:(c + 1) * patch]
                X.append(p[:3]); Y.append(p[3]); tile.append((r, c)); scene.append(s)
                split.append(tile_split[r, c])
    return {"X": np.stack(X).astype(np.float32), "Y": np.stack(Y).astype(np.float32),
            "tile": np.array(tile, np.int16), "scene": np.array(scene, np.int8), "split": np.array(split, np.int8)}


def load_dataset(path: Path = DEFAULT_DATASET) -> dict:
    """Eğitim formatı: X (N,3,H,W), Y (N,H,W), split, tile, scene, meta.
    Hem harita (maps) hem yama (X/Y) biçimindeki .npz dosyalarını okur."""
    path = ensure_dataset(path)
    d = np.load(path, allow_pickle=False)
    meta = json.loads(str(d["meta"])) if "meta" in d.files else {}
    if "maps" in d.files:
        out = maps_to_patches(d["maps"], d["tile_split"], meta.get("patch", 128))
        out["maps"] = d["maps"]
    else:
        out = {k: d[k] for k in d.files if k != "meta"}
        out["X"] = out["X"].astype(np.float32)
        out["Y"] = out["Y"].astype(np.float32)
    out["meta"] = meta
    return out


def crop(maps: np.ndarray, scene: int, r0: int, c0: int, n: int = 128):
    """Haritadan (3, n, n) girdi ve (n, n) LST kesiti."""
    p = maps[scene, :, r0:r0 + n, c0:c0 + n].astype(np.float32)
    return p[:3], p[3]


def heldout_fraction(tile_split: np.ndarray, r0: int, c0: int, n: int = 128, patch: int = 128) -> float:
    """Kesitin ne kadarının eğitimde HİÇ kullanılmayan (test) karolara düştüğü (0-1)."""
    rows = np.arange(r0, r0 + n) // patch
    cols = np.arange(c0, c0 + n) // patch
    return float((tile_split[np.ix_(rows, cols)] == 2).mean())


def split_arrays(ds: dict, split_id: int):
    idx = np.where(ds["split"] == split_id)[0]
    return ds["X"][idx], ds["Y"][idx], idx


def compute_norm_stats(X: np.ndarray, Y: np.ndarray) -> dict:
    """Eğitim setinden kanal bazlı ortalama/std (yalnızca eğitim verisi!)."""
    return {
        "x_mean": X.mean(axis=(0, 2, 3)).tolist(),
        "x_std": (X.std(axis=(0, 2, 3)) + 1e-6).tolist(),
        "y_mean": float(Y.mean()),
        "y_std": float(Y.std() + 1e-6),
    }


def pseudo_rgb(ndvi: np.ndarray, ndbi: np.ndarray, albedo: np.ndarray) -> np.ndarray:
    """İndekslerden 'gerçek renk benzeri' görünüm (yalnızca görselleştirme için)."""
    veg = np.clip((ndvi - 0.1) / 0.6, 0, 1)
    built = np.clip((ndbi + 0.05) / 0.35, 0, 1)
    water = np.clip((-ndvi - 0.05) / 0.2, 0, 1)
    bright = np.clip((albedo - 0.05) / 0.25, 0, 1)
    soil = np.array([0.80, 0.70, 0.52])
    green = np.array([0.18, 0.45, 0.17])
    gray = np.array([0.55, 0.55, 0.58])
    blue = np.array([0.10, 0.22, 0.40])
    rgb = soil[None, None] * (1 - veg[..., None]) + green[None, None] * veg[..., None]
    rgb = rgb * (1 - built[..., None] * 0.8) + gray[None, None] * built[..., None] * 0.8
    rgb = rgb * (0.65 + 0.6 * bright[..., None])
    rgb = rgb * (1 - water[..., None]) + blue[None, None] * water[..., None]
    return np.clip(rgb, 0, 1)


try:  # torch yalnızca eğitimde gerekli
    import torch
    from torch.utils.data import Dataset

    class PatchDataset(Dataset):
        """Normalize edilmiş yamalar + (eğitimde) rastgele döndürme/çevirme artırımı.
        Isı fiziği yönden bağımsız olduğu için 8 simetri de geçerli artırımdır."""

        def __init__(self, X, Y, stats: dict, augment: bool = False):
            xm = np.array(stats["x_mean"], np.float32)[:, None, None]
            xs = np.array(stats["x_std"], np.float32)[:, None, None]
            self.X = torch.from_numpy(((X - xm) / xs).astype(np.float32))
            self.Y = torch.from_numpy(((Y - stats["y_mean"]) / stats["y_std"]).astype(np.float32))[:, None]
            self.augment = augment

        def __len__(self):
            return len(self.X)

        def __getitem__(self, i):
            x, y = self.X[i], self.Y[i]
            if self.augment:
                k = int(torch.randint(0, 4, (1,)))
                x, y = torch.rot90(x, k, (1, 2)), torch.rot90(y, k, (1, 2))
                if torch.rand(1) < 0.5:
                    x, y = x.flip(2), y.flip(2)
            return x, y
except ImportError:  # pragma: no cover
    PatchDataset = None
