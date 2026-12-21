"""Kaydedilmiş modeli yükleme ve tahmin (eğitim betiği ve app.py ortak kullanır)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model.unet import UNet

MODEL_PATH = Path(__file__).resolve().parent / "unet_ankara_uhi.pt"


def load_model(path: Path = MODEL_PATH, device: str = "cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = UNet(**ckpt["config"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def predict(model, ckpt: dict, x: np.ndarray, device: str = "cpu") -> np.ndarray:
    """x: (3, H, W) veya (N, 3, H, W) ham indeksler  ->  LST °C, (H, W) / (N, H, W).
    Herhangi bir boyut kabul edilir: 16'nın katına yansıtma ile doldurulur."""
    s = ckpt["norm"]
    single = x.ndim == 3
    xb = x[None] if single else x
    xm = np.array(s["x_mean"], np.float32)[None, :, None, None]
    xs = np.array(s["x_std"], np.float32)[None, :, None, None]
    t = torch.from_numpy(((xb - xm) / xs).astype(np.float32)).to(device)
    H, W = t.shape[-2:]
    ph, pw = (-H) % 16, (-W) % 16
    if ph or pw:
        t = F.pad(t, (0, pw, 0, ph), mode="reflect")
    out = model(t)[:, 0, :H, :W].cpu().numpy() * s["y_std"] + s["y_mean"]
    return out[0] if single else out
