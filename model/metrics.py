"""Değerlendirme metrikleri (°C cinsinden)."""
from __future__ import annotations

import numpy as np


def mae(y, p) -> float:
    return float(np.mean(np.abs(y - p)))


def rmse(y, p) -> float:
    return float(np.sqrt(np.mean((y - p) ** 2)))


def r2(y, p) -> float:
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - np.mean(y)) ** 2))


def hot_iou(y, p, thr: float) -> float:
    """Sıcak bölge IoU: LST >= eşik olan pikseller (ısı adası maskesi) için
    kesişim / birleşim."""
    gt, pr = y >= thr, p >= thr
    union = np.logical_or(gt, pr).sum()
    return float(np.logical_and(gt, pr).sum() / union) if union else 1.0


def all_metrics(y, p, thr: float) -> dict:
    return {"MAE": mae(y, p), "RMSE": rmse(y, p), "R2": r2(y, p), "IoU": hot_iou(y, p, thr)}
