"""Latency benchmark for CLAP (frozen audio tower + linear head), batch size 1, end to end.

Pipeline: 32 kHz waveform -> resample to 48 kHz -> ClapFeatureExtractor (CPU) -> audio tower
          -> projection -> normalise -> 50-way linear head -> class id
from_file additionally includes wav decoding. fp32 on both devices. Random linear head
(latency does not depend on weight values). Merged into results/latency.json as 'clap_linear'.

Usage: python -m src.benchmark_clap
"""
import argparse
import copy
import json

import torch
import torch.nn.functional as F
import torchaudio.functional as AF
from transformers import ClapFeatureExtractor, ClapModel

from src.benchmark_latency import AUDIO_DIR, KPI_MS, OUT, bench, read_file
from src.data.cache_audio import SR, load_cache
from src.models.clap_probe import CLAP_SR, NAME, as_embedding


def make_pipelines(model, fe, head, device):
    pd = model.config.projection_dim

    def predict(w_np):
        w = AF.resample(torch.from_numpy(w_np), SR, CLAP_SR).numpy()
        inp = fe([w], sampling_rate=CLAP_SR, return_tensors="pt")
        inp = {k: v.to(device) for k, v in inp.items()}
        e = as_embedding(model.get_audio_features(**inp), model.audio_projection, pd, "audio")
        e = F.normalize(e.float(), dim=-1)
        return int((e @ head).argmax(1).item())

    return predict, (lambda path: predict(read_file(path)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=100, help="timed runs on GPU")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--cpu_runs", type=int, default=30, help="timed runs on CPU (slow model)")
    ap.add_argument("--cpu_warmup", type=int, default=3)
    args = ap.parse_args()

    has_gpu = torch.cuda.is_available()
    X, y, fold, classes = load_cache()
    waves = [X[i] for i in range(50)]
    files = sorted(AUDIO_DIR.glob("*.wav"))[:50]
    assert len(files) == 50, f"audio not found in {AUDIO_DIR}"

    model = ClapModel.from_pretrained(NAME).eval()
    fe = ClapFeatureExtractor.from_pretrained(NAME)
    pd = model.config.projection_dim
    n_params = sum(p.numel() for n, p in model.named_parameters()
                   if n.startswith(("audio_model", "audio_projection")))
    r = {"params_m": round(n_params / 1e6, 3), "size_mb": round(n_params * 4 / 1e6, 2),
         "note": "audio tower + projection only (text tower not needed at inference after prompts are "
                 "embedded); fp32 on CPU and GPU; random linear head; CLAP feature extractor runs on CPU"}

    with torch.inference_mode():
        head = torch.randn(pd, len(classes))
        fw, ff = make_pipelines(model, fe, head, "cpu")
        print("CLAP on CPU ...")
        r["cpu"] = {"from_waveform": bench(fw, waves, args.cpu_runs, args.cpu_warmup),
                    "from_file": bench(ff, files, args.cpu_runs, args.cpu_warmup)}
        if has_gpu:
            g = copy.deepcopy(model).to("cuda").eval()
            fw, ff = make_pipelines(g, fe, head.to("cuda"), "cuda")
            print("CLAP on GPU ...")
            r["gpu"] = {"from_waveform": bench(fw, waves, args.runs, args.warmup, torch.cuda.synchronize),
                        "from_file": bench(ff, files, args.runs, args.warmup, torch.cuda.synchronize)}

    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    res["clap_linear"] = r
    OUT.write_text(json.dumps(res, indent=2))
    print(f"\nsaved {OUT}")

    print(f"\n{'device':<8}{'pipeline':<16}{'median ms':>10}{'p95 ms':>9}   vs {KPI_MS:.0f} ms")
    for dv in ["cpu", "gpu"]:
        if dv in r:
            for pipe in ["from_waveform", "from_file"]:
                t = r[dv][pipe]
                ok = "PASS" if t["median_ms"] <= KPI_MS else "FAIL"
                print(f"{dv:<8}{pipe:<16}{t['median_ms']:>10.2f}{t['p95_ms']:>9.2f}   {ok}")
    print(f"CLAP audio tower: {r['params_m']} M params, {r['size_mb']} MB (fp32)")


if __name__ == "__main__":
    main()