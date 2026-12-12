"""Latency benchmark: end-to-end ms per clip (batch size 1), including preprocessing.

For each model, two pipelines:
  from_waveform : 5 s waveform already in RAM @32 kHz -> features -> model -> class id
  from_file     : .wav on disk -> decode -> resample -> pad/crop -> features -> model -> class id
Models: SmallCNN, LightCNN, PANNs MobileNetV2, PANNs CNN14 (CPU + GPU, random-init weights:
        latency does not depend on weight values)
        MFCC+SVM (CPU, fitted on all 2000 clips only to get a realistic support-vector count)
Results are merged into results/latency.json

Usage:
  python -m src.benchmark_latency                      # all models
  python -m src.benchmark_latency --only mobilenetv2   # just one (others stay in the json)
"""
import argparse
import copy
import io
import json
import os
import pickle
import platform
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio.transforms as T
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.data.cache_audio import load_cache, SR
from src.models.cnn14 import build as build_cnn14, count_params as cnn14_params
from src.models.cnn_light import LightCNN
from src.models.cnn_small import SmallCNN
from src.models.mfcc_svm import extract, FEAT
from src.models.mobilenetv2 import build as build_mnv2

AUDIO_DIR = Path("data/ESC-50/audio")
OUT = Path("results/latency.json")
N_SAMPLES = SR * 5
KPI_MS = 50.0
MODEL_NAMES = ["cnn_small", "cnn_light", "mobilenetv2", "cnn14", "mfcc_svm"]

_resamplers = {}


def read_file(path):
    """wav on disk -> mono float32 numpy, 32 kHz, exactly 5 s."""
    w, sr = sf.read(str(path), dtype="float32", always_2d=True)
    w = torch.from_numpy(w.mean(1))
    if sr != SR:
        if sr not in _resamplers:
            _resamplers[sr] = T.Resample(sr, SR)
        w = _resamplers[sr](w)
    if w.numel() < N_SAMPLES:
        w = torch.nn.functional.pad(w, (0, N_SAMPLES - w.numel()))
    return w[:N_SAMPLES].numpy()


def make_front(device):
    mel = T.MelSpectrogram(sample_rate=SR, n_fft=1024, hop_length=320, n_mels=64,
                           f_min=50, f_max=14000, power=2.0).to(device)

    def front(w):                                   # (B, N) -> (B, 1, 64, T)
        S = mel(w.float())
        db = 10.0 * torch.log10(S.clamp(min=1e-10))
        db = torch.maximum(db, db.amax(dim=(1, 2), keepdim=True) - 80.0)
        return ((db + 40.0) / 20.0).unsqueeze(1)
    return front


def bench(fn, inputs, runs=200, warmup=20, sync=None):
    times = []
    for i in range(warmup + runs):
        inp = inputs[i % len(inputs)]
        if sync:
            sync()
        t0 = time.perf_counter()
        fn(inp)
        if sync:
            sync()
        dt = (time.perf_counter() - t0) * 1000.0
        if i >= warmup:
            times.append(dt)
    t = np.array(times)
    return {"median_ms": round(float(np.median(t)), 2),
            "p95_ms": round(float(np.percentile(t, 95)), 2),
            "mean_ms": round(float(t.mean()), 2),
            "runs": runs}


def pipelines(model, device, front=None):
    """front=None -> the model takes a raw waveform (PANNs models have their own STFT/mel front-end)."""
    use_amp = device == "cuda"

    def predict(w_np):
        x = torch.from_numpy(w_np)[None].to(device)           # (1, N), transfer included
        if front is not None:
            x = front(x)
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
            out = model(x)
        return int(out.argmax(1).item())

    return predict, (lambda path: predict(read_file(path)))


def model_size_mb(model):
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell() / 1e6


def bench_torch_model(cpu_model, n_params, front_factory, waves, files, has_gpu, runs, warmup, note,
                      cpu_runs=None, cpu_warmup=None):
    """front_factory=None -> model has its own front-end and takes raw waveforms."""
    r = {"params_m": round(n_params / 1e6, 3), "size_mb": round(model_size_mb(cpu_model), 2),
         "note": note}
    cpu_runs = cpu_runs or runs
    cpu_warmup = cpu_warmup if cpu_warmup is not None else warmup
    with torch.inference_mode():
        fw, ff = pipelines(cpu_model, "cpu", front_factory("cpu") if front_factory else None)
        r["cpu"] = {"from_waveform": bench(fw, waves, cpu_runs, cpu_warmup),
                    "from_file": bench(ff, files, cpu_runs, cpu_warmup)}
        if has_gpu:
            gpu_model = copy.deepcopy(cpu_model).to("cuda").eval()
            fw, ff = pipelines(gpu_model, "cuda", front_factory("cuda") if front_factory else None)
            sync = torch.cuda.synchronize
            r["gpu"] = {"from_waveform": bench(fw, waves, runs, warmup, sync),
                        "from_file": bench(ff, files, runs, warmup, sync)}
            del gpu_model
            torch.cuda.empty_cache()
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--heavy_runs", type=int, default=60, help="timed runs for CNN14 on CPU (it is slow)")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--threads", type=int, default=None, help="torch CPU threads (default: torch default)")
    ap.add_argument("--only", nargs="+", choices=MODEL_NAMES, default=MODEL_NAMES)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    has_gpu = torch.cuda.is_available()
    hw = {"cpu": platform.processor(), "logical_cores": os.cpu_count(),
          "torch_threads": torch.get_num_threads(),
          "gpu": torch.cuda.get_device_name(0) if has_gpu else None,
          "torch": torch.__version__, "python": platform.python_version(),
          "os": platform.platform(), "batch_size": 1,
          "runs": args.runs, "warmup": args.warmup,
          "gpu_precision": "fp16 autocast", "cpu_precision": "fp32"}
    print("hardware:", json.dumps(hw, indent=1))

    X, y, fold, classes = load_cache()
    waves = [X[i] for i in range(50)]                          # 50 real clips, 32 kHz
    files = sorted(AUDIO_DIR.glob("*.wav"))[:50]
    assert len(files) == 50, f"audio not found in {AUDIO_DIR}"

    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    res["_hardware"] = hw
    note_rand = "random-init weights (latency is independent of weight values)"
    note_front = ("random-init weights; params exclude the frozen STFT/mel front-end; "
                  "front-end is inside the timed model")

    if "cnn_small" in args.only:
        print("\nSmallCNN (CPU, GPU) ...")
        torch.manual_seed(0)
        m = SmallCNN().eval()
        n = sum(p.numel() for p in m.parameters())
        res["cnn_small"] = bench_torch_model(m, n, make_front, waves, files, has_gpu,
                                             args.runs, args.warmup, note_rand)

    if "cnn_light" in args.only:
        print("\nLightCNN (CPU, GPU) ...")
        torch.manual_seed(0)
        m = LightCNN().eval()
        n = sum(p.numel() for p in m.parameters())
        res["cnn_light"] = bench_torch_model(m, n, make_front, waves, files, has_gpu,
                                             args.runs, args.warmup, note_rand)

    if "mobilenetv2" in args.only:
        print("\nPANNs MobileNetV2 (CPU, GPU) ...")
        torch.manual_seed(0)
        m = build_mnv2(50, pretrained=False).eval()
        res["mobilenetv2"] = bench_torch_model(m, cnn14_params(m), None, waves, files, has_gpu,
                                               args.runs, args.warmup, note_front)
        del m

    if "cnn14" in args.only:
        print("\nCNN14 (CPU is slow, using fewer timed runs there) ...")
        torch.manual_seed(0)
        m = build_cnn14(50, pretrained=False).eval()
        res["cnn14"] = bench_torch_model(m, cnn14_params(m), None, waves, files, has_gpu,
                                         args.runs, args.warmup, note_front,
                                         cpu_runs=args.heavy_runs, cpu_warmup=5)
        del m

    if "mfcc_svm" in args.only:
        print("\nMFCC+SVM on CPU (fitting on all 2000 clips just to size the model) ...")
        F = np.load(FEAT) if FEAT.exists() else np.stack([extract(w) for w in X])
        clf = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10, gamma="scale"))
        clf.fit(F, y)

        def svm_wave(w_np):
            return int(clf.predict(extract(w_np)[None])[0])

        def svm_file(path):
            return svm_wave(read_file(path))

        res["mfcc_svm"] = {
            "params_m": None,
            "n_support_vectors": int(clf[-1].n_support_.sum()),
            "size_mb": round(len(pickle.dumps(clf)) / 1e6, 2),
            "cpu": {"from_waveform": bench(svm_wave, waves, args.runs, args.warmup),
                    "from_file": bench(svm_file, files, args.runs, args.warmup)}}

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(res, indent=2))
    print(f"\nsaved {OUT}")

    # ---------------- summary ----------------
    print(f"\n{'model':<13}{'device':<8}{'pipeline':<16}{'median ms':>10}{'p95 ms':>9}   vs {KPI_MS:.0f} ms")
    for name in MODEL_NAMES:
        if name not in res:
            continue
        for dv in ["cpu", "gpu"]:
            if dv not in res[name]:
                continue
            for pipe in ["from_waveform", "from_file"]:
                r = res[name][dv][pipe]
                ok = "PASS" if r["median_ms"] <= KPI_MS else "FAIL"
                print(f"{name:<13}{dv:<8}{pipe:<16}{r['median_ms']:>10.2f}{r['p95_ms']:>9.2f}   {ok}")
    for name in MODEL_NAMES:
        if name in res:
            r = res[name]
            extra = (f"{r['params_m']} M params" if r.get("params_m")
                     else f"{r.get('n_support_vectors')} support vectors")
            print(f"{name:<13}: {extra}, {r['size_mb']} MB")


if __name__ == "__main__":
    main()