"""Main model 4: CLAP (frozen, laion/clap-htsat-unfused). Zero-shot and linear probe on ESC-50, official 5 folds.

Usage:
  python -m src.models.clap_probe --check     # load model, embed 4 clips + class prompts, then exit
  python -m src.models.clap_probe             # embed all 2000 clips (cached), run zero-shot + linear probe, save results
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio.functional as AF
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from transformers import AutoTokenizer, ClapFeatureExtractor, ClapModel

from src.data.cache_audio import load_cache, SR
from src.evaluate import cv_summary, kpi_report, plot_confusion, save_results

NAME = "laion/clap-htsat-unfused"
CLAP_SR = 48000
EMB = Path("cache/clap_audio_emb.npy")
TEMPLATE = "This is a sound of {}."
dev = "cuda" if torch.cuda.is_available() else "cpu"


def as_embedding(o, projection, proj_dim, what):
    """Works for old (tensor) and new (BaseModelOutputWithPooling) transformers APIs.
    Returns the projected embedding of size proj_dim."""
    if isinstance(o, torch.Tensor):
        e = o
    else:
        e = getattr(o, "pooler_output", None)
        if e is None:
            raise SystemExit(f"{what}: output {type(o).__name__} has no pooler_output - paste this line")
    if e.shape[-1] != proj_dim:                       # pooled hidden state, not yet projected
        e = projection(e)
    if e.shape[-1] != proj_dim:
        raise SystemExit(f"{what}: embedding size {e.shape[-1]} != {proj_dim} - paste this line")
    return e


@torch.no_grad()
def embed_audio(model, fe, X, bs=16):
    out = []
    pd = model.config.projection_dim
    for i in range(0, len(X), bs):
        w = AF.resample(torch.from_numpy(X[i:i + bs]), SR, CLAP_SR)
        inp = fe([a.numpy() for a in w], sampling_rate=CLAP_SR, return_tensors="pt")
        inp = {k: v.to(dev) for k, v in inp.items()}
        e = as_embedding(model.get_audio_features(**inp), model.audio_projection, pd, "audio")
        out.append(F.normalize(e.float(), dim=-1).cpu())
        if (i // bs) % 25 == 0:
            print(f"  embedded {min(i + bs, len(X))}/{len(X)}")
    return torch.cat(out).numpy()


@torch.no_grad()
def embed_text(model, tok, classes):
    prompts = [TEMPLATE.format(c.replace("_", " ")) for c in classes]
    t = tok(prompts, padding=True, return_tensors="pt").to(dev)
    e = as_embedding(model.get_text_features(**t), model.text_projection,
                     model.config.projection_dim, "text")
    return F.normalize(e.float(), dim=-1).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    print("device:", dev)

    model = ClapModel.from_pretrained(NAME).to(dev).eval()
    fe = ClapFeatureExtractor.from_pretrained(NAME)
    tok = AutoTokenizer.from_pretrained(NAME)
    n_params = sum(p.numel() for n, p in model.named_parameters()
                   if n.startswith(("audio_model", "audio_projection")))
    print(f"audio tower params: {n_params / 1e6:.1f} M | projection dim: {model.config.projection_dim}")

    X, y, fold, classes = load_cache()
    if args.check:
        e = embed_audio(model, fe, X[:4], bs=4)
        t = embed_text(model, tok, classes)
        print("audio emb:", e.shape, "| text emb:", t.shape, "| finite:", bool(np.isfinite(e).all()))
        print("zero-shot on 4 clips (true -> pred):",
              [(classes[y[i]], classes[int(p)]) for i, p in enumerate((e @ t.T).argmax(1))])
        return

    if EMB.exists():
        E = np.load(EMB)
        embed_s = None
    else:
        print("embedding 2000 clips (frozen CLAP) ...")
        t0 = time.time()
        E = embed_audio(model, fe, X)
        embed_s = round(time.time() - t0, 1)
        np.save(EMB, E)
        print(f"done in {embed_s}s")
    T = embed_text(model, tok, classes)
    n_cls = len(classes)

    zs_preds, lin_preds = {}, {}
    zs_probs = np.zeros((len(y), n_cls), np.float32)
    lin_probs = np.zeros((len(y), n_cls), np.float32)
    for k in range(1, 6):
        tr, te = fold != k, fold == k
        logits = 100.0 * E[te] @ T.T                                  # zero-shot: no labels used
        p = torch.softmax(torch.from_numpy(logits), 1).numpy()
        zs_probs[te] = p
        zs_preds[k] = (y[te], p.argmax(1))
        sc = StandardScaler().fit(E[tr])                              # linear probe: train folds only
        clf = LogisticRegression(C=1.0, max_iter=3000).fit(sc.transform(E[tr]), y[tr])
        p = clf.predict_proba(sc.transform(E[te]))
        lin_probs[te] = p
        lin_preds[k] = (y[te], p.argmax(1))
        print(f"fold {k}: zero-shot acc={np.mean(zs_preds[k][0] == zs_preds[k][1]):.4f}  "
              f"linear acc={np.mean(lin_preds[k][0] == lin_preds[k][1]):.4f}")

    for name, preds, probs, desc in [
            ("clap_zeroshot", zs_preds, zs_probs, f"CLAP zero-shot, prompt '{TEMPLATE}' (no ESC-50 labels used)"),
            ("clap_linear", lin_preds, lin_probs, "CLAP frozen embeddings + logistic regression (C=1)")]:
        print(f"\n=== {name} ===")
        m = cv_summary(preds, classes)
        kpi_report(m)
        save_results(name, m, extra={"model": desc, "params_m": round(n_params / 1e6, 2),
                                     "embed_time_s_all_clips": embed_s, "backbone": NAME})
        plot_confusion(m["confusion_matrix"], classes, f"figures/cm_{name}.png")
        np.savez_compressed(f"results/oof_{name}.npz", probs=probs, y=y, fold=fold)


if __name__ == "__main__":
    main()