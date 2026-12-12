| Model | Acc % (std over folds) | Macro-F1 % | Min class recall % | Classes < 75% recall | All KPIs met |
|---|---|---|---|---|---|
| PANNs CNN14 (AudioSet-pretrained) fine-tuned, log-mel 64 @32 kHz | 95.4 (+-1.6) | 95.4 | 65.0 | 1 | no |
| LightCNN (depthwise-separable, width 1.0), log-mel 64, from scratch | 85.8 (+-1.2) | 85.6 | 52.5 | 7 | no |
| SmallCNN 4x2conv, log-mel 64, from scratch | 86.8 (+-2.0) | 86.7 | 52.5 | 6 | no |
| MFCC stats + SVM(rbf, C=10) | 56.4 (+-3.1) | 55.6 | 15.0 | 40 | no |
| PANNs MobileNetV2 (AudioSet-pretrained) fine-tuned, log-mel 64 @32 kHz | 92.0 (+-1.4) | 92.0 | 62.5 | 2 | no |
