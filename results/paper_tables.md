## Table 3 (re-trained rows). Official ISIC 2018 test set (1,000 images), same protocol for all models

| Model | Held-out fold Dice | Test Dice, fold models | Test IoU, fold models | Ensemble Dice | Ensemble IoU | Dataset-wise Dice, fold models | Dataset-wise Dice, ensemble | Images with Dice < 0.5 (ensemble) |
|---|---|---|---|---|---|---|---|---|
| HaRS-Mamba | 0.9040 ± 0.0021 | 0.8891 ± 0.0043 | 0.8191 ± 0.0067 | 0.8980 | 0.8303 | 0.8842 | 0.8938 | 18 |
| U-Net | 0.8954 ± 0.0036 | 0.8786 ± 0.0022 | 0.8018 ± 0.0030 | 0.8858 | 0.8112 | 0.8760 | 0.8827 | 22 |
| EGE-UNet | 0.8954 ± 0.0034 | 0.8836 ± 0.0018 | 0.8100 ± 0.0034 | 0.8896 | 0.8183 | 0.8816 | 0.8893 | 25 |
| UltraLight VM-UNet | 0.8888 ± 0.0032 | 0.8779 ± 0.0036 | 0.8031 ± 0.0050 | 0.8871 | 0.8156 | 0.8704 | 0.8813 | 32 |

### HaRS-Mamba ensemble vs re-trained baseline ensembles (paired, image-wise Dice)

| Comparison | Δ Dice mean (95% CI) / median | Better / worse | Folds better | p | Hair-heavy (n = 200) | Border band (n = 200) | Crossing hair (n = 109) |
|---|---|---|---|---|---|---|---|
| HaRS-Mamba vs U-Net | +0.0122 (0.0083–0.0162) / +0.0052 | 652 / 344 | 5 / 5 | < 0.0001 | +0.0065 / +0.0032, 132/67 (< 0.0001) | +0.0098 / +0.0032, 126/73 (0.00088) | +0.0106 / +0.0026, 71/38 (0.017) |
| HaRS-Mamba vs EGE-UNet | +0.0084 (0.0039–0.0130) / +0.0035 | 603 / 394 | 4 / 5 | < 0.0001 | +0.0042 / +0.0014, 112/87 (0.019) | -0.0007 / +0.0023, 114/85 (0.023) | +0.0083 / +0.0025, 64/44 (0.0082) |
| HaRS-Mamba vs UltraLight VM-UNet | +0.0110 (0.0058–0.0164) / +0.0017 | 552 / 446 | 5 / 5 | 0.00042 | +0.0113 / +0.0018, 114/86 (0.039) | +0.0172 / +0.0029, 117/83 (0.0026) | +0.0226 / +0.0042, 65/44 (0.0012) |
| HaRS-Mamba vs w/o AGSS | +0.0062 (0.0030–0.0095) / +0.0031 | 637 / 353 | — | < 0.0001 | +0.0045 / +0.0038, 142/56 (< 0.0001) | +0.0004 / +0.0030, 131/66 (< 0.0001) | +0.0049 / +0.0038, 79/29 (< 0.0001) |

## Table 7. External validation on PH2 (200 images, no fine-tuning)

| Model | Dice, fold models | Ensemble Dice | Ensemble IoU | Ensemble Dice, original resolution | Δ vs HaRS-Mamba ensemble, mean (95% CI) | Better / worse | p | Crossing hair (n = 55), Δ (p) |
|---|---|---|---|---|---|---|---|---|
| HaRS-Mamba | 0.9196 ± 0.0039 | 0.9241 | 0.8637 | 0.9239 | — | — | — | — |
| w/o AGSS | 0.9136 ± 0.0085 | 0.9186 | 0.8553 | 0.9184 | +0.0054 (0.0026–0.0083) | 134 / 65 | < 0.0001 | +0.0095 (0.00027) |
| w/o synthetic hair | 0.9195 ± 0.0032 | 0.9250 | 0.8649 | 0.9247 | -0.0009 (-0.0031–0.0012) | 97 / 98 | 0.66 | +0.0007 (0.16) |
| w/o boundary loss | 0.9161 ± 0.0041 | 0.9213 | 0.8591 | 0.9211 | +0.0028 (0.0008–0.0047) | 128 / 71 | < 0.0001 | +0.0060 (< 0.0001) |
| w/o deep supervision | 0.9208 ± 0.0035 | 0.9252 | 0.8659 | 0.9250 | -0.0011 (-0.0032–0.0011) | 67 / 132 | 0.00056 | +0.0022 (0.96) |
| U-Net | 0.9028 ± 0.0084 | 0.9109 | 0.8438 | 0.9107 | +0.0132 (0.0060–0.0216) | 123 / 77 | 0.0053 | +0.0323 (0.00049) |
| EGE-UNet | 0.9156 ± 0.0067 | 0.9209 | 0.8592 | 0.9208 | +0.0032 (-0.0014–0.0087) | 110 / 90 | 0.29 | +0.0043 (0.061) |
| UltraLight VM-UNet | 0.9127 ± 0.0033 | 0.9198 | 0.8572 | 0.9197 | +0.0043 (-0.0011–0.0105) | 112 / 87 | 0.13 | +0.0108 (0.0034) |

Δ = HaRS-Mamba minus the row (positive: HaRS-Mamba better).

## Table 8. Inference time, ms per image at 256×256 (median of 3 sessions; NVIDIA GeForce RTX 2080 Super with Max-Q Design)

| Model | Params (M) | GMAC | batch 1, fp32 (range) | batch 1, fp16 | batch 16, fp32 | batch 16, fp16 |
|---|---|---|---|---|---|---|
| HaRS-Mamba | 2.968 | 4.914 | 56.7 (56.1–61.3) | 69.0 | 8.0 | 5.8 |
| unet | 31.038 | 48.167 | 27.6 (27.5–27.6) | 7.9 | 10.1 | 5.7 |
| egeunet | 0.053 | 0.072 | 34.5 (33.1–35.6) | 47.2 | 2.1 | 2.8 |
| ultralight | 0.049 | 0.094 | 37.1 (34.2–39.2) | 43.4 | 4.7 | 4.9 |
