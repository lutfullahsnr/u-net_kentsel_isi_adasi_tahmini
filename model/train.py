"""
U-Net eğitimi + test değerlendirmesi + grafikler.

    python model/train.py                 # varsayılan: 40 epoch, sentetik Ankara verisi
    python model/train.py --epochs 60 --data data/ankara_real.npz

Çıktılar:
    model/unet_ankara_uhi.pt         eğitilmiş model + normalizasyon + metrikler
    outputs/metrics.json             test metrikleri (U-Net ve doğrusal temel model)
    outputs/training_curves.png      eğitim/doğrulama kayıp ve MAE eğrileri
    outputs/sample_prediction.png    örnek tahmin karşılaştırması
    outputs/pred_vs_true.png         test seti gerçek-tahmin yoğunluk grafiği
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from data.dataset import (DEFAULT_DATASET, PatchDataset, compute_norm_stats, crop, load_dataset,
                          pseudo_rgb, split_arrays)
from model.metrics import all_metrics
from model.predict import MODEL_PATH, predict
from model.unet import UNet, count_params

OUT = ROOT / "outputs"
C_TRAIN, C_VAL = "#257de0", "#f47230"        # kategorik renkler (eğitim / doğrulama)
INK, INK2 = "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#cccccc", "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK,
                     "axes.spines.top": False, "axes.spines.right": False})


def linear_baseline(Xtr, Ytr, Xte):
    """Piksel bazlı doğrusal regresyon: LST ~ a*NDVI + b*NDBI + c*Albedo + d
    (uzamsal bağlam yok) — U-Net'in katkısını göstermek için."""
    A = np.c_[Xtr.transpose(0, 2, 3, 1).reshape(-1, 3), np.ones(Ytr.size)]
    coef, *_ = np.linalg.lstsq(A, Ytr.ravel(), rcond=None)
    B = np.c_[Xte.transpose(0, 2, 3, 1).reshape(-1, 3), np.ones(Xte[:, 0].size)]
    return (B @ coef).reshape(Xte.shape[0], *Xte.shape[2:]), coef


def evaluate_loader(model, loader, stats, device):
    model.eval()
    se, ae, n, loss = 0.0, 0.0, 0, 0.0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            p = model(x)
            loss += torch.mean((p - y) ** 2).item() * len(x)
            d = (p - y) * stats["y_std"]
            se += torch.sum(d ** 2).item(); ae += torch.sum(d.abs()).item(); n += d.numel()
    return loss / len(loader.dataset), ae / n, (se / n) ** 0.5


def plot_curves(hist, path):
    ep = np.arange(1, len(hist["train_loss"]) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ep, hist["train_loss"], color=C_TRAIN, lw=2, label="Eğitim")
    ax[0].plot(ep, hist["val_loss"], color=C_VAL, lw=2, label="Doğrulama")
    ax[0].set_yscale("log"); ax[0].set_title("Kayıp (MSE, normalize)", loc="left")
    ax[0].set_xlabel("Epoch"); ax[0].legend(frameon=False)
    ax[1].plot(ep, hist["train_mae"], color=C_TRAIN, lw=2, label="Eğitim")
    ax[1].plot(ep, hist["val_mae"], color=C_VAL, lw=2, label="Doğrulama")
    b = int(np.argmin(hist["val_mae"]))
    ax[1].scatter([b + 1], [hist["val_mae"][b]], s=60, color=C_VAL, edgecolor="white", lw=2, zorder=3)
    ax[1].annotate(f"en iyi: {hist['val_mae'][b]:.2f} °C", (b + 1, hist["val_mae"][b]),
                   textcoords="offset points", xytext=(-10, 12), ha="right", color=INK)
    ax[1].set_title("MAE (°C)", loc="left"); ax[1].set_xlabel("Epoch"); ax[1].legend(frameon=False)
    for a in ax:
        a.grid(axis="y", color="#eeeeee")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_samples(X, Y, P, titles, path):
    n = len(X)
    fig, ax = plt.subplots(n, 6, figsize=(19, 3.3 * n), squeeze=False)
    heads = ["NDVI", "NDBI", "RGB görünüm", "Gerçek LST (°C)", "U-Net tahmini (°C)", "|Hata| (°C)"]
    for i in range(n):
        vmin, vmax = np.percentile(Y[i], 1), np.percentile(Y[i], 99)
        ims = [ax[i, 0].imshow(X[i, 0], cmap="Greens", vmin=-0.1, vmax=0.8),
               ax[i, 1].imshow(X[i, 1], cmap="Purples", vmin=-0.35, vmax=0.3),
               ax[i, 2].imshow(pseudo_rgb(*X[i])),
               ax[i, 3].imshow(Y[i], cmap="OrRd", vmin=vmin, vmax=vmax),
               ax[i, 4].imshow(P[i], cmap="OrRd", vmin=vmin, vmax=vmax),
               ax[i, 5].imshow(np.abs(Y[i] - P[i]), cmap="Greys", vmin=0, vmax=2)]
        for j, im in enumerate(ims):
            ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
            if i == 0:
                ax[i, j].set_title(heads[j], color=INK)
            if j != 2:
                fig.colorbar(im, ax=ax[i, j], fraction=0.046, pad=0.03)
        ax[i, 0].set_ylabel(titles[i], color=INK, fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def plot_scatter(Y, P, path):
    fig, ax = plt.subplots(figsize=(5, 5))
    hb = ax.hexbin(Y.ravel(), P.ravel(), gridsize=70, cmap="Blues", bins="log", mincnt=1)
    lo, hi = np.percentile(Y, 0.1), np.percentile(Y, 99.9)
    ax.plot([lo, hi], [lo, hi], color=INK2, lw=1, ls="--")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("Gerçek LST (°C)"); ax.set_ylabel("Tahmin LST (°C)")
    ax.set_title("Test seti: gerçek ve tahmin", loc="left")
    fig.colorbar(hb, ax=ax, label="piksel sayısı (log)", fraction=0.046)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DEFAULT_DATASET)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--base", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(max(1, torch.get_num_threads()))
    OUT.mkdir(exist_ok=True)

    ds = load_dataset(args.data)
    Xtr, Ytr, _ = split_arrays(ds, 0)
    Xva, Yva, _ = split_arrays(ds, 1)
    Xte, Yte, te_idx = split_arrays(ds, 2)
    stats = compute_norm_stats(Xtr, Ytr)
    hot_thr = float(np.percentile(Ytr, 90))   # en sıcak %10 = ısı adası bölgesi
    print(f"Cihaz: {device} | eğitim {len(Xtr)}, doğrulama {len(Xva)}, test {len(Xte)} | "
          f"sıcak bölge eşiği {hot_thr:.2f} °C")

    tr_loader = DataLoader(PatchDataset(Xtr, Ytr, stats, augment=True), batch_size=args.batch, shuffle=True)
    tr_eval = DataLoader(PatchDataset(Xtr, Ytr, stats), batch_size=32)
    va_loader = DataLoader(PatchDataset(Xva, Yva, stats), batch_size=32)

    config = {"in_ch": 3, "out_ch": 1, "base": args.base, "depth": 4}
    model = UNet(**config).to(device)
    print(f"U-Net parametre sayısı: {count_params(model):,}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, epochs=args.epochs,
                                                steps_per_epoch=len(tr_loader))
    loss_fn = torch.nn.MSELoss()

    hist = {k: [] for k in ["train_loss", "val_loss", "train_mae", "val_mae", "val_rmse"]}
    best, best_state = 1e9, None
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        for x, y in tr_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward(); opt.step(); sched.step()
        tl, tmae, _ = evaluate_loader(model, tr_eval, stats, device)
        vl, vmae, vrmse = evaluate_loader(model, va_loader, stats, device)
        for k, v in zip(hist, [tl, vl, tmae, vmae, vrmse]):
            hist[k].append(v)
        if vmae < best:
            best = vmae
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"Epoch {ep:3d}/{args.epochs} | train loss {tl:.4f} | val loss {vl:.4f} | "
              f"val MAE {vmae:.3f} °C | val RMSE {vrmse:.3f} °C | {time.time() - t0:.0f} sn", flush=True)
    train_time = time.time() - t0

    # ---- Test değerlendirmesi (en iyi model, CPU) ------------------------
    model = UNet(**config)
    model.load_state_dict(best_state)
    model.eval()
    ckpt = {"config": config, "state_dict": best_state, "norm": stats, "hot_threshold": hot_thr,
            "channels": ds["meta"].get("channels", ["NDVI", "NDBI", "Albedo"])}
    P = predict(model, ckpt, Xte)
    unet_m = all_metrics(Yte, P, hot_thr)
    Pb, coef = linear_baseline(Xtr, Ytr, Xte)
    base_m = all_metrics(Yte, Pb, hot_thr)

    torch.set_num_threads(4)
    x1 = Xte[:1]
    for _ in range(5):
        predict(model, ckpt, x1)
    t1 = time.perf_counter()
    for _ in range(30):
        predict(model, ckpt, x1)
    infer_ms = (time.perf_counter() - t1) / 30 * 1000

    metrics = {
        "unet": {**unet_m, "inference_ms_cpu": infer_ms},
        "linear_baseline": base_m,
        "hot_threshold_c": hot_thr,
        "n_train": int(len(Xtr)), "n_val": int(len(Xva)), "n_test": int(len(Xte)),
        "epochs": args.epochs, "best_val_mae": best, "train_time_s": train_time,
        "device": device, "params": count_params(model), "data_source": ds["meta"].get("source", "?"),
        "linear_coef": {"NDVI": coef[0], "NDBI": coef[1], "Albedo": coef[2], "sabit": coef[3]},
    }
    ckpt["metrics"] = metrics
    torch.save(ckpt, MODEL_PATH)
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    plot_curves(hist, OUT / "training_curves.png")
    plot_scatter(Yte, P, OUT / "pred_vs_true.png")
    # Örnek görsel: her kategoriden bir hazır yer (Temmuz sahnesi), yoksa ilk test yamaları
    places = {p["key"]: p for p in ds["meta"].get("places", [])}
    keys = [k for k in ("kizilay", "aoc", "cankaya") if k in places]
    if keys and "maps" in ds:
        Xs, Ys = zip(*[crop(ds["maps"], 1, *places[k]["origin"], places[k].get("size", 128)) for k in keys])
        Xs, Ys, titles = np.stack(Xs), np.stack(Ys), [places[k]["name"].split(" (")[0] for k in keys]
        Ps = predict(model, ckpt, Xs)
    else:
        sel = list(range(min(3, len(Xte))))
        Xs, Ys, Ps, titles = Xte[sel], Yte[sel], P[sel], [f"Test #{i}" for i in sel]
    plot_samples(Xs, Ys, Ps, titles, OUT / "sample_prediction.png")

    print("\n================ TEST SONUÇLARI ================")
    print(f"{'Model':<22}{'MAE °C':>9}{'RMSE °C':>9}{'R²':>8}{'IoU':>8}")
    for n, m in [("U-Net", unet_m), ("Doğrusal (piksel)", base_m)]:
        print(f"{n:<22}{m['MAE']:>9.3f}{m['RMSE']:>9.3f}{m['R2']:>8.4f}{m['IoU']:>8.3f}")
    print(f"Tek yama tahmin süresi (CPU): {infer_ms:.1f} ms | eğitim süresi: {train_time / 60:.1f} dk")
    print(f"Model kaydedildi: {MODEL_PATH}")


if __name__ == "__main__":
    main()
