"""Baseline 2: small CNN from scratch on log-mel, official 5-fold CV on ESC-50."""
import argparse
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.transforms as T

from src.data.cache_audio import load_cache, SR
from src.evaluate import cv_summary, kpi_report, plot_confusion, save_results

dev = "cuda" if torch.cuda.is_available() else "cpu"
USE_AMP = dev == "cuda"

mel = T.MelSpectrogram(sample_rate=SR, n_fft=1024, hop_length=320, n_mels=64,
                       f_min=50, f_max=14000, power=2.0).to(dev)
fmask = T.FrequencyMasking(8, iid_masks=True).to(dev)
tmask = T.TimeMasking(50, iid_masks=True).to(dev)


def logmel(w):
    """waveform (B, N) -> normalised log-mel (B, 1, 64, T). Always fp32, per-clip dB floor."""
    with torch.autocast(device_type=dev, enabled=False):
        S = mel(w.float())                                                  # (B, 64, T)
        db = 10.0 * torch.log10(S.clamp(min=1e-10))
        db = torch.maximum(db, db.amax(dim=(1, 2), keepdim=True) - 80.0)    # floor per clip
    return ((db + 40.0) / 20.0).unsqueeze(1)


def augment(w):
    B = w.size(0)
    shifts = torch.randint(0, w.size(1), (B,)).tolist()
    w = torch.stack([torch.roll(w[i], shifts[i]) for i in range(B)])        # circular time shift
    gain_db = torch.empty(B, 1, device=w.device).uniform_(-6, 6)
    return w * (10 ** (gain_db / 20))


def block(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
        nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
        nn.AvgPool2d(2))


class SmallCNN(nn.Module):
    def __init__(self, n_classes=50):
        super().__init__()
        self.bn0 = nn.BatchNorm2d(1)
        self.blocks = nn.Sequential(block(1, 32), block(32, 64), block(64, 128), block(128, 256))
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(256, n_classes)

    def forward(self, x):
        x = self.blocks(self.bn0(x))
        x = x.mean(2)                                   # average over frequency -> (B, C, T)
        x = x.max(2).values + x.mean(2)                 # pool over time
        return self.fc(self.drop(x))


def run_fold(k, Xg, yg, fold, epochs, bs=32):
    tr = np.where(fold != k)[0]
    te = np.where(fold == k)[0]
    model = SmallCNN().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    steps = epochs * int(np.ceil(len(tr) / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)
    scaler = torch.amp.GradScaler(dev, enabled=USE_AMP)
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = np.random.permutation(tr)
        total = 0.0
        for i in range(0, len(perm), bs):
            idx = torch.from_numpy(perm[i:i + bs]).to(dev)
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

    # evaluate once, after the last epoch (no peeking at the test fold during training)
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(te), 64):
            idx = torch.from_numpy(te[i:i + 64]).to(dev)
            x = logmel(Xg[idx])                                  # fp32 features
            with torch.autocast(device_type=dev, dtype=torch.float16, enabled=USE_AMP):
                preds.append(model(x).argmax(1).cpu())
    return yg[te].cpu().numpy(), torch.cat(preds).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--quick", action="store_true", help="smoke test: 1 fold, 2 epochs, nothing saved")
    args = ap.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)
    print("device:", dev, torch.cuda.get_device_name(0) if dev == "cuda" else "")

    X, y, fold, classes = load_cache()
    Xg = torch.from_numpy(X).to(dev)                    # about 1.3 GB, fits in 6 GB
    yg = torch.from_numpy(y).long().to(dev)

    folds = [1] if args.quick else args.folds
    epochs = 2 if args.quick else args.epochs
    fold_preds = {}
    for k in folds:
        t, p = run_fold(k, Xg, yg, fold, epochs)
        fold_preds[k] = (t, p)
        print(f"fold {k}: acc={np.mean(t == p):.4f}")

    if args.quick or len(folds) < 5:
        print("partial run (nothing saved)")
        return
    m = cv_summary(fold_preds, classes)
    kpi_report(m)
    save_results("cnn_small", m, extra={"model": "SmallCNN 4x2conv, log-mel 64, from scratch",
                                        "epochs": epochs})
    plot_confusion(m["confusion_matrix"], classes, "figures/cm_cnn_small.png")


if __name__ == "__main__":
    main()