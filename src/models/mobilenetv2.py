"""Main model 3: PANNs MobileNetV2 (AudioSet-pretrained, 32 kHz) fine-tuned on ESC-50, official 5-fold CV.

Usage:
  python -m src.models.mobilenetv2 --check      # load weights, one forward pass, then exit
  python -m src.models.mobilenetv2 --quick      # 1 fold, 2 epochs, nothing saved
  python -m src.models.mobilenetv2              # all 5 folds, saves results + out-of-fold probabilities
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchlibrosa.augmentation import SpecAugmentation
from torchlibrosa.stft import LogmelFilterBank, Spectrogram

from src.data.cache_audio import load_cache, SR
from src.evaluate import cv_summary, kpi_report, plot_confusion, save_results
from src.models.cnn14 import augment, count_params, dev, USE_AMP

CKPT = Path("checkpoints/MobileNetV2_32k.pth")
FRONT_PREFIX = ("spectrogram_extractor", "logmel_extractor")


class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride, t):
        super().__init__()
        hid = round(inp * t)
        self.use_res = stride == 1 and inp == oup
        if t == 1:
            layers = [nn.Conv2d(hid, hid, 3, 1, 1, groups=hid, bias=False), nn.AvgPool2d(stride),
                      nn.BatchNorm2d(hid), nn.ReLU6(inplace=True),
                      nn.Conv2d(hid, oup, 1, 1, 0, bias=False), nn.BatchNorm2d(oup)]
        else:
            layers = [nn.Conv2d(inp, hid, 1, 1, 0, bias=False), nn.BatchNorm2d(hid), nn.ReLU6(inplace=True),
                      nn.Conv2d(hid, hid, 3, 1, 1, groups=hid, bias=False), nn.AvgPool2d(stride),
                      nn.BatchNorm2d(hid), nn.ReLU6(inplace=True),
                      nn.Conv2d(hid, oup, 1, 1, 0, bias=False), nn.BatchNorm2d(oup)]
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        return x + self.conv(x) if self.use_res else self.conv(x)


class MobileNetV2(nn.Module):
    """Layer layout follows the PANNs MobileNetV2 so the checkpoint should load directly."""

    def __init__(self, n_classes=527):
        super().__init__()
        self.spectrogram_extractor = Spectrogram(
            n_fft=1024, hop_length=320, win_length=1024, window="hann",
            center=True, pad_mode="reflect", freeze_parameters=True)
        self.logmel_extractor = LogmelFilterBank(
            sr=SR, n_fft=1024, n_mels=64, fmin=50, fmax=14000,
            ref=1.0, amin=1e-10, top_db=None, freeze_parameters=True)
        self.spec_augmenter = SpecAugmentation(
            time_drop_width=64, time_stripes_num=2, freq_drop_width=8, freq_stripes_num=2)
        self.bn0 = nn.BatchNorm2d(64)

        setting = [[1, 16, 1, 1], [6, 24, 2, 2], [6, 32, 3, 2], [6, 64, 4, 2],
                   [6, 96, 3, 1], [6, 160, 3, 2], [6, 320, 1, 1]]
        inp = 32
        feats = [nn.Sequential(nn.Conv2d(1, inp, 3, 1, 1, bias=False), nn.AvgPool2d(2),
                               nn.BatchNorm2d(inp), nn.ReLU6(inplace=True))]
        for t, c, n, s in setting:
            for i in range(n):
                feats.append(InvertedResidual(inp, c, s if i == 0 else 1, t))
                inp = c
        feats.append(nn.Sequential(nn.Conv2d(inp, 1280, 1, 1, 0, bias=False),
                                   nn.BatchNorm2d(1280), nn.ReLU6(inplace=True)))
        self.features = nn.Sequential(*feats)
        self.fc1 = nn.Linear(1280, 1024)
        self.fc_audioset = nn.Linear(1024, n_classes)

    def forward(self, wav):
        with torch.autocast(device_type=dev, enabled=False):          # features always fp32
            x = self.spectrogram_extractor(wav.float())
            x = self.logmel_extractor(x)                              # (B, 1, T, 64)
        x = self.bn0(x.transpose(1, 3)).transpose(1, 3)
        if self.training:
            x = self.spec_augmenter(x)
        x = self.features(x)
        x = x.mean(3)                                                 # average over mel axis
        x = x.max(2).values + x.mean(2)                               # pool over time
        x = F.dropout(x, 0.5, self.training)
        x = F.relu(self.fc1(x))
        x = F.dropout(x, 0.5, self.training)
        return self.fc_audioset(x)


def build(n_classes=50, pretrained=True):
    m = MobileNetV2(527)
    if pretrained:
        if not CKPT.exists():
            raise SystemExit(f"checkpoint not found: {CKPT}")
        try:
            sd = torch.load(CKPT, map_location="cpu", weights_only=True)
        except Exception:
            sd = torch.load(CKPT, map_location="cpu", weights_only=False)   # trusted file we downloaded
        sd = sd["model"] if "model" in sd else sd
        err, res = None, None
        try:
            res = m.load_state_dict(sd, strict=False)
        except RuntimeError as e:
            err = str(e)
        bad = err is not None or res.missing_keys or res.unexpected_keys
        if bad:
            print("ARCHITECTURE DOES NOT MATCH THE CHECKPOINT")
            if err:
                print(err[:1500])
            else:
                print("missing   :", res.missing_keys[:10])
                print("unexpected:", res.unexpected_keys[:10])
            ck = [k for k in sd if not k.startswith(FRONT_PREFIX)]
            mk = [k for k in m.state_dict() if not k.startswith(FRONT_PREFIX)]
            print("checkpoint keys (first 12):", ck[:12])
            print("model keys      (first 12):", mk[:12])
            raise SystemExit("paste this whole output")
        print("checkpoint loaded: 0 missing keys, 0 unexpected keys")
    m.fc_audioset = nn.Linear(1024, n_classes)
    return m


def run_fold(k, X, y, fold, epochs, bs, lr, mixup):
    tr = np.where(fold != k)[0]
    te = np.where(fold == k)[0]
    model = build().to(dev)
    head = list(model.fc_audioset.parameters())
    head_ids = {id(p) for p in head}
    backbone = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
    opt = torch.optim.AdamW([{"params": backbone, "lr": lr}, {"params": head, "lr": lr * 10}],
                            weight_decay=1e-2)
    steps = epochs * int(np.ceil(len(tr) / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[lr, lr * 10], total_steps=steps,
                                                pct_start=0.15)
    scaler = torch.amp.GradScaler(dev, enabled=USE_AMP)
    yg = torch.from_numpy(y).long().to(dev)
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = np.random.permutation(tr)
        total, te0 = 0.0, time.time()
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            if len(idx) < 2:
                continue
            w = augment(torch.from_numpy(X[idx]).to(dev))
            yb = yg[torch.from_numpy(idx).to(dev)]
            with torch.autocast(device_type=dev, dtype=torch.float16, enabled=USE_AMP):
                if mixup > 0:
                    lam = float(np.random.beta(mixup, mixup))
                    p2 = torch.randperm(len(idx), device=dev)
                    out = model(lam * w + (1 - lam) * w[p2])
                    loss = (lam * F.cross_entropy(out, yb, label_smoothing=0.1)
                            + (1 - lam) * F.cross_entropy(out, yb[p2], label_smoothing=0.1))
                else:
                    loss = F.cross_entropy(model(w), yb, label_smoothing=0.1)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item() * len(idx)
        if ep < 2 or (ep + 1) % 5 == 0 or ep + 1 == epochs:
            print(f"  fold {k} epoch {ep + 1}/{epochs} train_loss={total / len(tr):.3f} "
                  f"({time.time() - te0:.1f}s/epoch, {time.time() - t0:.0f}s total)")
    train_s = time.time() - t0
    peak_mb = torch.cuda.max_memory_allocated() / 1e6 if dev == "cuda" else 0.0

    # evaluate once, after the last epoch (no peeking at the test fold during training)
    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(te), 32):
            w = torch.from_numpy(X[te[i:i + 32]]).to(dev)
            with torch.autocast(device_type=dev, dtype=torch.float16, enabled=USE_AMP):
                out = model(w)
            probs.append(F.softmax(out.float(), 1).cpu())
    del model, opt
    if dev == "cuda":
        torch.cuda.empty_cache()
    return y[te], torch.cat(probs).numpy(), train_s, peak_mb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4, help="backbone lr (head uses 10x)")
    ap.add_argument("--mixup", type=float, default=0.0, help="mixup alpha, 0 = off")
    ap.add_argument("--name", default="mobilenetv2")
    ap.add_argument("--quick", action="store_true", help="1 fold, 2 epochs, nothing saved")
    ap.add_argument("--check", action="store_true", help="load weights + one forward pass, then exit")
    args = ap.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)
    print("device:", dev, torch.cuda.get_device_name(0) if dev == "cuda" else "")

    if args.check:
        m = build().to(dev).eval()
        with torch.no_grad():
            out = m(torch.randn(2, SR * 5, device=dev) * 0.1)
        print("output shape:", tuple(out.shape), "| finite:", bool(torch.isfinite(out).all()))
        print(f"params (without STFT/mel front-end): {count_params(m) / 1e6:.2f} M")
        return

    X, y, fold, classes = load_cache()
    folds = [1] if args.quick else args.folds
    epochs = 2 if args.quick else args.epochs

    fold_preds, times, peaks = {}, [], []
    probs_all = np.zeros((len(y), len(classes)), np.float32)
    for k in folds:
        t, p, secs, peak = run_fold(k, X, y, fold, epochs, args.bs, args.lr, args.mixup)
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
    n_params = count_params(build(pretrained=False))
    save_results(args.name, m, extra={
        "model": "PANNs MobileNetV2 (AudioSet-pretrained) fine-tuned, log-mel 64 @32 kHz",
        "epochs": epochs, "batch_size": args.bs, "lr_backbone": args.lr, "mixup": args.mixup,
        "params_m": round(n_params / 1e6, 3), "train_time_s_per_fold": times,
        "peak_gpu_mem_mb_per_fold": peaks})
    plot_confusion(m["confusion_matrix"], classes, f"figures/cm_{args.name}.png")
    np.savez_compressed(f"results/oof_{args.name}.npz", probs=probs_all, y=y, fold=fold)
    print(f"saved results/{args.name}.json, figures/cm_{args.name}.png, results/oof_{args.name}.npz")


if __name__ == "__main__":
    main()