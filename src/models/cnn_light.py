"""Main model 2: LightCNN (depthwise-separable convs) from scratch on log-mel, official 5-fold CV.

Usage:
  python -m src.models.cnn_light --quick         # 1 fold, 2 epochs, nothing saved
  python -m src.models.cnn_light                 # all 5 folds, saves results + out-of-fold probabilities
  python -m src.models.cnn_light --width 1.5 --name cnn_light_w15    # wider variant (ablation)
"""
import argparse
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.cache_audio import load_cache
from src.evaluate import cv_summary, kpi_report, plot_confusion, save_results
from src.models.cnn_small import dev, USE_AMP, logmel, augment, fmask, tmask


def dsconv(i, o):
    """depthwise 3x3 + pointwise 1x1"""
    return nn.Sequential(
        nn.Conv2d(i, i, 3, padding=1, groups=i, bias=False), nn.BatchNorm2d(i), nn.ReLU(inplace=True),
        nn.Conv2d(i, o, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


def block(i, o):
    return nn.Sequential(dsconv(i, o), dsconv(o, o), nn.AvgPool2d(2))


class LightCNN(nn.Module):
    def __init__(self, n_classes=50, width=1.0):
        super().__init__()
        c = [max(8, int(round(v * width))) for v in (32, 64, 128, 256, 256)]
        self.bn0 = nn.BatchNorm2d(1)
        self.stem = nn.Sequential(nn.Conv2d(1, c[0], 3, padding=1, bias=False),
                                  nn.BatchNorm2d(c[0]), nn.ReLU(inplace=True))
        self.blocks = nn.Sequential(block(c[0], c[1]), block(c[1], c[2]),
                                    block(c[2], c[3]), block(c[3], c[4]))
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(c[4], n_classes)

    def forward(self, x):
        x = self.blocks(self.stem(self.bn0(x)))
        x = x.mean(2)                                   # average over frequency -> (B, C, T)
        x = x.max(2).values + x.mean(2)                 # pool over time
        return self.fc(self.drop(x))


def run_fold(k, Xg, yg, fold, epochs, width, bs=32):
    tr = np.where(fold != k)[0]
    te = np.where(fold == k)[0]
    model = LightCNN(width=width).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    steps = epochs * int(np.ceil(len(tr) / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)
    scaler = torch.amp.GradScaler(dev, enabled=USE_AMP)
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = np.random.permutation(tr)
        total = 0.0
        for i in range(0, len(perm), bs):
            idx = torch.from_numpy(perm[i:i + bs]).to(dev)
            if len(idx) < 2:
                continue
            x = tmask(fmask(logmel(augment(Xg[idx]))))
            with torch.autocast(device_type=dev, dtype=torch.float16, enabled=USE_AMP):
                loss = F.cross_entropy(model(x), yg[idx], label_smoothing=0.1)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item() * len(idx)
        if (ep + 1) % 10 == 0 or ep == 0 or ep + 1 == epochs:
            print(f"  fold {k} epoch {ep + 1}/{epochs} train_loss={total / len(tr):.3f} "
                  f"({time.time() - t0:.0f}s)")
    train_s = time.time() - t0
    peak_mb = torch.cuda.max_memory_allocated() / 1e6 if dev == "cuda" else 0.0

    # evaluate once, after the last epoch (no peeking at the test fold during training)
    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(te), 64):
            idx = torch.from_numpy(te[i:i + 64]).to(dev)
            x = logmel(Xg[idx])
            with torch.autocast(device_type=dev, dtype=torch.float16, enabled=USE_AMP):
                out = model(x)
            probs.append(F.softmax(out.float(), 1).cpu())
    return yg[te].cpu().numpy(), torch.cat(probs).numpy(), train_s, peak_mb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--width", type=float, default=1.0, help="channel multiplier")
    ap.add_argument("--name", default="cnn_light")
    ap.add_argument("--quick", action="store_true", help="1 fold, 2 epochs, nothing saved")
    args = ap.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)
    print("device:", dev, torch.cuda.get_device_name(0) if dev == "cuda" else "")
    n_params = sum(p.numel() for p in LightCNN(width=args.width).parameters())
    print(f"LightCNN width {args.width}: {n_params / 1e6:.3f} M params")

    X, y, fold, classes = load_cache()
    Xg = torch.from_numpy(X).to(dev)
    yg = torch.from_numpy(y).long().to(dev)

    folds = [1] if args.quick else args.folds
    epochs = 2 if args.quick else args.epochs
    fold_preds, times, peaks = {}, [], []
    probs_all = np.zeros((len(y), len(classes)), np.float32)
    for k in folds:
        t, p, secs, peak = run_fold(k, Xg, yg, fold, epochs, args.width)
        fold_preds[k] = (t, p.argmax(1))
        probs_all[fold == k] = p
        times.append(round(secs, 1))
        peaks.append(round(peak))
        print(f"fold {k}: acc={np.mean(t == p.argmax(1)):.4f}  train {secs:.0f}s  peak GPU {peak:.0f} MB")

    if args.quick or len(folds) < 5:
        print("partial run (nothing saved)")
        return
    m = cv_summary(fold_preds, classes)
    kpi_report(m)
    save_results(args.name, m, extra={
        "model": f"LightCNN (depthwise-separable, width {args.width}), log-mel 64, from scratch",
        "epochs": epochs, "width": args.width, "params_m": round(n_params / 1e6, 3),
        "train_time_s_per_fold": times, "peak_gpu_mem_mb_per_fold": peaks})
    plot_confusion(m["confusion_matrix"], classes, f"figures/cm_{args.name}.png")
    np.savez_compressed(f"results/oof_{args.name}.npz", probs=probs_all, y=y, fold=fold)
    print(f"saved results/{args.name}.json, figures/cm_{args.name}.png, results/oof_{args.name}.npz")


if __name__ == "__main__":
    main()