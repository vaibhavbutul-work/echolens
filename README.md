\# EchoLens: Environmental Sound Recognition + Generative Augmentation (ESC-50)



Deep-learning pipeline for recognising 50 environmental sound classes on ESC-50

(2000 clips, 5 official folds), plus a generative model used for data augmentation.

All results use the official 5-fold cross-validation. Folds are never re-split.

Metrics are computed on predictions pooled over all 5 folds (40 clips per class).



\## Results



<!-- RESULTS:START -->
| Model | Acc % (std over folds) | Macro-F1 % | Min class recall % | Classes < 75% recall | All KPIs met |
|---|---|---|---|---|---|
| CLAP frozen embeddings + logistic regression (C=1) | 96.9 (+-0.9) | 96.9 | 80.0 | 0 | yes |
| CLAP zero-shot, prompt 'This is a sound of {}.' (no ESC-50 labels used) | 90.3 (+-0.7) | 89.8 | 32.5 | 6 | no |
| PANNs CNN14 (AudioSet-pretrained) fine-tuned, log-mel 64 @32 kHz | 95.4 (+-1.6) | 95.4 | 65.0 | 1 | no |
| LightCNN (depthwise-separable, width 1.0), log-mel 64, from scratch | 85.8 (+-1.2) | 85.6 | 52.5 | 7 | no |
| SmallCNN 4x2conv, log-mel 64, from scratch | 86.8 (+-2.0) | 86.7 | 52.5 | 6 | no |
| Ensemble (mean of class probabilities): cnn14, mobilenetv2 | 94.8 (+-0.9) | 94.8 | 60.0 | 1 | no |
| Ensemble (mean of class probabilities): mobilenetv2, clap_linear | 97.4 (+-0.9) | 97.3 | 77.5 | 0 | yes |
| MFCC stats + SVM(rbf, C=10) | 56.4 (+-3.1) | 55.6 | 15.0 | 40 | no |
| PANNs MobileNetV2 (AudioSet-pretrained) fine-tuned, log-mel 64 @32 kHz | 92.0 (+-1.4) | 92.0 | 62.5 | 2 | no |
<!-- RESULTS:END -->



KPI targets: Macro-F1 >= 85%, Accuracy >= 87%, per-class recall >= 75%, inference <= 50 ms/clip.



\## Setup (Windows, Python 3.12)



&#x20;   python -m venv .venv

&#x20;   .venv\\Scripts\\activate

&#x20;   pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124

&#x20;   pip install -r requirements.txt



Dataset: clone https://github.com/karolpiczak/ESC-50 into `data\\ESC-50`.



\## Reproduce



&#x20;   python src\\data\\check\_data.py

&#x20;   python src\\data\\cache\_audio.py

&#x20;   python -m src.models.mfcc\_svm

&#x20;   python -m src.models.cnn\_small

&#x20;   python src\\make\_table.py



\## Notes

\- The first CNN run was wrong (18.6% accuracy): spectrogram features were computed in fp16 and

&#x20; the dB floor depended on the batch. Fixed in commit dbd6f6a.

\- The CNN baseline nearly meets accuracy and macro-F1 but not per-class recall

&#x20; (helicopter, engine, wind, washing\_machine, airplane).



\## Status

\- \[x] Dataset check, EDA, shared evaluation code

\- \[x] Baselines: MFCC + SVM, small CNN

\- \[ ] Pretrained model (PANNs CNN14) fine-tuning

\- \[ ] Latency benchmark

\- \[ ] Generative model + augmentation ablation

\- \[ ] Demo and report

