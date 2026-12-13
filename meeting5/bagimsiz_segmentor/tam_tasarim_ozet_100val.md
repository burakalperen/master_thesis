# Tam tasarım — eşleşmiş farklar (görüntü düzeyi; bootstrap %95 GA; Wilcoxon)

## Bölge ortalamaları

| model | SAM-IoU | M2F SAM'siz zincir | M2F pseudo-GT | FastSAM SAM'siz zincir | FastSAM nokta pGT | FastSAM en-iyi | PSNR | LPIPS |
|---|---|---|---|---|---|---|---|---|
| Gri giriş | 0.7696 | 0.8500 | 0.1605 | 0.8205 | 0.3959 | 0.5958 | 24.67 | 0.2118 |
| GT-RGB | 0.8116 | 1.0000 | 0.1644 | 1.0000 | 0.4333 | 0.6368 | – | – |
| Baseline (yalnız MSE) | 0.6343 | 0.7766 | 0.1514 | 0.6527 | 0.3293 | 0.5031 | 23.39 | 0.1778 |
| + Consistency (pseudo-GT) | 0.6727 | 0.7822 | 0.1492 | 0.6341 | 0.3245 | 0.4873 | 23.24 | 0.2001 |
| + Consistency (kapalı döngü) | 0.6712 | 0.7857 | 0.1517 | 0.6426 | 0.3349 | 0.5012 | 23.34 | 0.2018 |
| Tam tasarım, yalnız MSE | 0.6380 | 0.7802 | 0.1501 | 0.6292 | 0.3343 | 0.5005 | 23.72 | 0.1818 |
| Tam tasarım + SC | 0.6626 | 0.7858 | 0.1498 | 0.6375 | 0.3362 | 0.5049 | 23.88 | 0.2057 |
| Tam tasarım + SC v2 (hedef GT) | 0.6546 | 0.7922 | 0.1505 | 0.6546 | 0.3205 | 0.4904 | 23.56 | 0.2003 |
| Tam tasarım, yalnız MSE (seed 1) | 0.6381 | 0.7750 | 0.1488 | 0.6538 | 0.3383 | 0.5007 | 23.68 | 0.1850 |
| Tam tasarım + SC v2 (seed 1) | 0.6415 | 0.7764 | 0.1492 | 0.6337 | 0.3266 | 0.4828 | 23.69 | 0.2001 |
| Tam tasarım, yalnız MSE (seed 2) | 0.6343 | 0.7647 | 0.1496 | 0.6420 | 0.3464 | 0.5026 | 23.55 | 0.1871 |
| Tam tasarım + SC v2 (seed 2) | 0.6558 | 0.7795 | 0.1478 | 0.6593 | 0.3290 | 0.4987 | 23.50 | 0.2011 |

## Farklar

| karşılaştırma | metrik | Δ | %95 GA | p | Δ>0 % |
|---|---|---|---|---|---|
| maske girişi etkisi (yalnız MSE) | SAM-IoU | +0.0037 | [-0.0047, +0.0128] | 7.5e-01 | 45 |
| maske girişi etkisi (yalnız MSE) | M2F SAM'siz zincir | +0.0036 | [-0.0113, +0.0171] | 4.2e-01 | 51 |
| maske girişi etkisi (yalnız MSE) | M2F pseudo-GT | -0.0013 | [-0.0065, +0.0037] | 7.3e-01 | 52 |
| maske girişi etkisi (yalnız MSE) | FastSAM SAM'siz zincir | **-0.0235** | [-0.0491, -0.0007] | 3.1e-02 | 37 |
| maske girişi etkisi (yalnız MSE) | FastSAM nokta pGT | +0.0049 | [-0.0117, +0.0235] | 8.2e-01 | 46 |
| maske girişi etkisi (yalnız MSE) | FastSAM en-iyi | -0.0027 | [-0.0168, +0.0126] | 4.9e-01 | 46 |
| maske girişi etkisi (yalnız MSE) | PSNR / LPIPS | +0.326 dB / +0.0040 | | | |
| loss etkisi: Tam tasarım + SC − kontrol | SAM-IoU | **+0.0246** | [+0.0150, +0.0338] | 1.2e-06 | 73 |
| loss etkisi: Tam tasarım + SC − kontrol | M2F SAM'siz zincir | +0.0056 | [-0.0066, +0.0184] | 1.1e-01 | 64 |
| loss etkisi: Tam tasarım + SC − kontrol | M2F pseudo-GT | -0.0003 | [-0.0050, +0.0047] | 6.6e-01 | 51 |
| loss etkisi: Tam tasarım + SC − kontrol | FastSAM SAM'siz zincir | +0.0083 | [-0.0161, +0.0366] | 6.5e-01 | 54 |
| loss etkisi: Tam tasarım + SC − kontrol | FastSAM nokta pGT | +0.0019 | [-0.0123, +0.0162] | 4.9e-01 | 57 |
| loss etkisi: Tam tasarım + SC − kontrol | FastSAM en-iyi | +0.0044 | [-0.0113, +0.0195] | 3.2e-01 | 57 |
| loss etkisi: Tam tasarım + SC − kontrol | PSNR / LPIPS | +0.167 dB / +0.0239 | | | |
| Tam tasarım + SC − Deney C baseline | SAM-IoU | **+0.0283** | [+0.0183, +0.0392] | 3.3e-07 | 75 |
| Tam tasarım + SC − Deney C baseline | M2F SAM'siz zincir | +0.0092 | [-0.0053, +0.0229] | 5.5e-02 | 60 |
| Tam tasarım + SC − Deney C baseline | M2F pseudo-GT | -0.0016 | [-0.0066, +0.0037] | 4.3e-01 | 49 |
| Tam tasarım + SC − Deney C baseline | FastSAM SAM'siz zincir | -0.0152 | [-0.0378, +0.0066] | 3.3e-01 | 47 |
| Tam tasarım + SC − Deney C baseline | FastSAM nokta pGT | +0.0069 | [-0.0092, +0.0242] | 6.0e-01 | 54 |
| Tam tasarım + SC − Deney C baseline | FastSAM en-iyi | +0.0018 | [-0.0131, +0.0160] | 2.2e-01 | 59 |
| Tam tasarım + SC − Deney C baseline | PSNR / LPIPS | +0.494 dB / +0.0279 | | | |
| Tam tasarım + SC − Deney C +SC | SAM-IoU | -0.0101 | [-0.0225, +0.0021] | 1.2e-01 | 45 |
| Tam tasarım + SC − Deney C +SC | M2F SAM'siz zincir | +0.0036 | [-0.0069, +0.0144] | 4.7e-01 | 53 |
| Tam tasarım + SC − Deney C +SC | M2F pseudo-GT | +0.0006 | [-0.0041, +0.0055] | 6.4e-01 | 51 |
| Tam tasarım + SC − Deney C +SC | FastSAM SAM'siz zincir | +0.0034 | [-0.0145, +0.0220] | 4.6e-01 | 57 |
| Tam tasarım + SC − Deney C +SC | FastSAM nokta pGT | +0.0117 | [-0.0044, +0.0295] | 2.2e-01 | 55 |
| Tam tasarım + SC − Deney C +SC | FastSAM en-iyi | **+0.0176** | [+0.0036, +0.0323] | 2.0e-02 | 61 |
| Tam tasarım + SC − Deney C +SC | PSNR / LPIPS | +0.647 dB / +0.0056 | | | |
| loss etkisi: Tam tasarım + SC v2 (hedef GT) − kontrol | SAM-IoU | **+0.0166** | [+0.0069, +0.0269] | 3.9e-04 | 67 |
| loss etkisi: Tam tasarım + SC v2 (hedef GT) − kontrol | M2F SAM'siz zincir | +0.0119 | [-0.0040, +0.0294] | 1.1e-01 | 66 |
| loss etkisi: Tam tasarım + SC v2 (hedef GT) − kontrol | M2F pseudo-GT | +0.0004 | [-0.0055, +0.0063] | 8.6e-01 | 52 |
| loss etkisi: Tam tasarım + SC v2 (hedef GT) − kontrol | FastSAM SAM'siz zincir | **+0.0254** | [+0.0034, +0.0515] | 7.1e-02 | 57 |
| loss etkisi: Tam tasarım + SC v2 (hedef GT) − kontrol | FastSAM nokta pGT | -0.0137 | [-0.0346, +0.0056] | 5.0e-01 | 50 |
| loss etkisi: Tam tasarım + SC v2 (hedef GT) − kontrol | FastSAM en-iyi | -0.0101 | [-0.0255, +0.0047] | 8.6e-01 | 55 |
| loss etkisi: Tam tasarım + SC v2 (hedef GT) − kontrol | PSNR / LPIPS | -0.160 dB / +0.0185 | | | |
| Tam tasarım + SC v2 (hedef GT) − Deney C baseline | SAM-IoU | **+0.0203** | [+0.0097, +0.0316] | 1.8e-04 | 68 |
| Tam tasarım + SC v2 (hedef GT) − Deney C baseline | M2F SAM'siz zincir | **+0.0155** | [+0.0025, +0.0292] | 1.2e-01 | 60 |
| Tam tasarım + SC v2 (hedef GT) − Deney C baseline | M2F pseudo-GT | -0.0009 | [-0.0060, +0.0043] | 7.3e-01 | 55 |
| Tam tasarım + SC v2 (hedef GT) − Deney C baseline | FastSAM SAM'siz zincir | +0.0019 | [-0.0158, +0.0191] | 7.0e-01 | 52 |
| Tam tasarım + SC v2 (hedef GT) − Deney C baseline | FastSAM nokta pGT | -0.0088 | [-0.0220, +0.0041] | 1.6e-01 | 42 |
| Tam tasarım + SC v2 (hedef GT) − Deney C baseline | FastSAM en-iyi | -0.0128 | [-0.0290, +0.0035] | 1.6e-01 | 48 |
| Tam tasarım + SC v2 (hedef GT) − Deney C baseline | PSNR / LPIPS | +0.166 dB / +0.0224 | | | |
| Tam tasarım + SC v2 (hedef GT) − Deney C +SC | SAM-IoU | **-0.0181** | [-0.0310, -0.0044] | 2.3e-03 | 37 |
| Tam tasarım + SC v2 (hedef GT) − Deney C +SC | M2F SAM'siz zincir | +0.0100 | [-0.0041, +0.0250] | 9.6e-02 | 59 |
| Tam tasarım + SC v2 (hedef GT) − Deney C +SC | M2F pseudo-GT | +0.0013 | [-0.0041, +0.0068] | 4.0e-02 | 61 |
| Tam tasarım + SC v2 (hedef GT) − Deney C +SC | FastSAM SAM'siz zincir | **+0.0205** | [+0.0046, +0.0377] | 3.7e-02 | 58 |
| Tam tasarım + SC v2 (hedef GT) − Deney C +SC | FastSAM nokta pGT | -0.0039 | [-0.0193, +0.0111] | 4.2e-01 | 47 |
| Tam tasarım + SC v2 (hedef GT) − Deney C +SC | FastSAM en-iyi | +0.0030 | [-0.0109, +0.0168] | 6.8e-01 | 52 |
| Tam tasarım + SC v2 (hedef GT) − Deney C +SC | PSNR / LPIPS | +0.319 dB / +0.0002 | | | |
| loss etkisi: Tam tasarım + SC v2 (seed 1) − kontrol | SAM-IoU | +0.0034 | [-0.0077, +0.0145] | 4.6e-01 | 55 |
| loss etkisi: Tam tasarım + SC v2 (seed 1) − kontrol | M2F SAM'siz zincir | +0.0014 | [-0.0138, +0.0160] | 5.9e-01 | 50 |
| loss etkisi: Tam tasarım + SC v2 (seed 1) − kontrol | M2F pseudo-GT | +0.0005 | [-0.0050, +0.0065] | 2.3e-01 | 43 |
| loss etkisi: Tam tasarım + SC v2 (seed 1) − kontrol | FastSAM SAM'siz zincir | -0.0201 | [-0.0441, +0.0047] | 2.6e-01 | 51 |
| loss etkisi: Tam tasarım + SC v2 (seed 1) − kontrol | FastSAM nokta pGT | -0.0117 | [-0.0281, +0.0048] | 9.7e-01 | 57 |
| loss etkisi: Tam tasarım + SC v2 (seed 1) − kontrol | FastSAM en-iyi | **-0.0179** | [-0.0342, -0.0015] | 7.8e-02 | 42 |
| loss etkisi: Tam tasarım + SC v2 (seed 1) − kontrol | PSNR / LPIPS | +0.015 dB / +0.0151 | | | |
| Tam tasarım + SC v2 (seed 1) − Deney C baseline | SAM-IoU | +0.0072 | [-0.0027, +0.0172] | 1.4e-01 | 59 |
| Tam tasarım + SC v2 (seed 1) − Deney C baseline | M2F SAM'siz zincir | -0.0002 | [-0.0186, +0.0161] | 3.8e-01 | 57 |
| Tam tasarım + SC v2 (seed 1) − Deney C baseline | M2F pseudo-GT | -0.0022 | [-0.0078, +0.0035] | 6.9e-01 | 51 |
| Tam tasarım + SC v2 (seed 1) − Deney C baseline | FastSAM SAM'siz zincir | -0.0190 | [-0.0418, +0.0036] | 8.9e-02 | 41 |
| Tam tasarım + SC v2 (seed 1) − Deney C baseline | FastSAM nokta pGT | -0.0027 | [-0.0217, +0.0160] | 6.6e-01 | 52 |
| Tam tasarım + SC v2 (seed 1) − Deney C baseline | FastSAM en-iyi | **-0.0203** | [-0.0374, -0.0050] | 2.3e-02 | 42 |
| Tam tasarım + SC v2 (seed 1) − Deney C baseline | PSNR / LPIPS | +0.300 dB / +0.0223 | | | |
| Tam tasarım + SC v2 (seed 1) − Deney C +SC | SAM-IoU | **-0.0312** | [-0.0467, -0.0157] | 4.1e-05 | 30 |
| Tam tasarım + SC v2 (seed 1) − Deney C +SC | M2F SAM'siz zincir | -0.0058 | [-0.0193, +0.0064] | 8.1e-01 | 51 |
| Tam tasarım + SC v2 (seed 1) − Deney C +SC | M2F pseudo-GT | +0.0000 | [-0.0053, +0.0054] | 2.3e-01 | 56 |
| Tam tasarım + SC v2 (seed 1) − Deney C +SC | FastSAM SAM'siz zincir | -0.0004 | [-0.0164, +0.0161] | 4.6e-01 | 46 |
| Tam tasarım + SC v2 (seed 1) − Deney C +SC | FastSAM nokta pGT | +0.0022 | [-0.0102, +0.0158] | 6.5e-01 | 44 |
| Tam tasarım + SC v2 (seed 1) − Deney C +SC | FastSAM en-iyi | -0.0045 | [-0.0176, +0.0093] | 3.3e-01 | 44 |
| Tam tasarım + SC v2 (seed 1) − Deney C +SC | PSNR / LPIPS | +0.453 dB / -0.0000 | | | |
| loss etkisi: Tam tasarım + SC v2 (seed 2) − kontrol | SAM-IoU | **+0.0215** | [+0.0096, +0.0330] | 3.9e-05 | 70 |
| loss etkisi: Tam tasarım + SC v2 (seed 2) − kontrol | M2F SAM'siz zincir | +0.0148 | [-0.0004, +0.0302] | 3.6e-02 | 62 |
| loss etkisi: Tam tasarım + SC v2 (seed 2) − kontrol | M2F pseudo-GT | -0.0017 | [-0.0082, +0.0042] | 9.9e-01 | 52 |
| loss etkisi: Tam tasarım + SC v2 (seed 2) − kontrol | FastSAM SAM'siz zincir | +0.0173 | [-0.0062, +0.0403] | 1.2e-01 | 58 |
| loss etkisi: Tam tasarım + SC v2 (seed 2) − kontrol | FastSAM nokta pGT | -0.0174 | [-0.0377, +0.0009] | 2.1e-01 | 46 |
| loss etkisi: Tam tasarım + SC v2 (seed 2) − kontrol | FastSAM en-iyi | -0.0038 | [-0.0223, +0.0158] | 2.0e-01 | 43 |
| loss etkisi: Tam tasarım + SC v2 (seed 2) − kontrol | PSNR / LPIPS | -0.051 dB / +0.0140 | | | |
| Tam tasarım + SC v2 (seed 2) − Deney C baseline | SAM-IoU | **+0.0215** | [+0.0105, +0.0338] | 6.7e-05 | 68 |
| Tam tasarım + SC v2 (seed 2) − Deney C baseline | M2F SAM'siz zincir | +0.0029 | [-0.0115, +0.0162] | 5.7e-01 | 54 |
| Tam tasarım + SC v2 (seed 2) − Deney C baseline | M2F pseudo-GT | -0.0036 | [-0.0093, +0.0023] | 3.0e-01 | 52 |
| Tam tasarım + SC v2 (seed 2) − Deney C baseline | FastSAM SAM'siz zincir | +0.0066 | [-0.0158, +0.0291] | 5.9e-01 | 53 |
| Tam tasarım + SC v2 (seed 2) − Deney C baseline | FastSAM nokta pGT | -0.0003 | [-0.0199, +0.0186] | 9.5e-01 | 49 |
| Tam tasarım + SC v2 (seed 2) − Deney C baseline | FastSAM en-iyi | -0.0044 | [-0.0225, +0.0135] | 3.9e-01 | 50 |
| Tam tasarım + SC v2 (seed 2) − Deney C baseline | PSNR / LPIPS | +0.112 dB / +0.0233 | | | |
| Tam tasarım + SC v2 (seed 2) − Deney C +SC | SAM-IoU | **-0.0168** | [-0.0292, -0.0034] | 3.9e-03 | 38 |
| Tam tasarım + SC v2 (seed 2) − Deney C +SC | M2F SAM'siz zincir | -0.0027 | [-0.0136, +0.0092] | 4.2e-01 | 56 |
| Tam tasarım + SC v2 (seed 2) − Deney C +SC | M2F pseudo-GT | -0.0014 | [-0.0066, +0.0035] | 7.3e-01 | 50 |
| Tam tasarım + SC v2 (seed 2) − Deney C +SC | FastSAM SAM'siz zincir | **+0.0252** | [+0.0095, +0.0418] | 4.9e-03 | 62 |
| Tam tasarım + SC v2 (seed 2) − Deney C +SC | FastSAM nokta pGT | +0.0046 | [-0.0101, +0.0191] | 8.3e-01 | 45 |
| Tam tasarım + SC v2 (seed 2) − Deney C +SC | FastSAM en-iyi | +0.0114 | [-0.0022, +0.0252] | 8.8e-02 | 56 |
| Tam tasarım + SC v2 (seed 2) − Deney C +SC | PSNR / LPIPS | +0.265 dB / +0.0010 | | | |
