# A3 — gri-256 karşılaştırması, doygunluk, toplama düzeyi

## (a) model − gri-256 (ilk 100 val, 786 bölge; görüntü düzeyi bootstrap %95 GA)

| model − gri-256 | SAM-IoU | M2F SAM'siz | FastSAM SAM'siz | FastSAM nokta pGT | FastSAM en-iyi |
|---|---|---|---|---|---|
| Baseline (yalnız MSE) | **-0.030 [-0.041, -0.019] | **-0.020 [-0.034, -0.007] | -0.004 [-0.026, +0.018] | **-0.025 [-0.045, -0.007] | **-0.028 [-0.042, -0.015] |
| + Consistency (pseudo-GT) | +0.009 [-0.003, +0.021] | **-0.015 [-0.029, -0.002] | -0.023 [-0.045, +0.000] | **-0.030 [-0.052, -0.010] | **-0.044 [-0.060, -0.029] |
| + Consistency (kapalı döngü) | **+0.007 [+0.000, +0.015] | -0.011 [-0.025, +0.001] | -0.014 [-0.038, +0.010] | **-0.020 [-0.039, -0.001] | **-0.030 [-0.049, -0.010] |
| Tam tasarım, yalnız MSE | **-0.026 [-0.036, -0.016] | **-0.017 [-0.032, -0.003] | **-0.028 [-0.058, -0.001] | **-0.020 [-0.037, -0.004] | **-0.031 [-0.046, -0.017] |
| Tam tasarım + SC v2 (hedef GT) | -0.009 [-0.019, +0.001] | -0.005 [-0.020, +0.010] | -0.002 [-0.025, +0.021] | **-0.034 [-0.054, -0.016] | **-0.041 [-0.055, -0.027] |
| Maskesiz, yalnız MSE | **-0.029 [-0.040, -0.018] | **-0.022 [-0.039, -0.007] | -0.017 [-0.042, +0.008] | **-0.025 [-0.045, -0.007] | **-0.028 [-0.045, -0.010] |
| Maskesiz + SC v2 (hedef GT) | -0.004 [-0.012, +0.005] | -0.007 [-0.021, +0.006] | -0.008 [-0.032, +0.017] | **-0.030 [-0.051, -0.012] | **-0.037 [-0.052, -0.023] |

Raporun 'baseline üç puanlayıcıda da grinin altında' cümlesi FastSAM için tablodaki SAM'siz zinciri değil
'en-iyi' okumasını kullanıyor; SAM'siz zincir sütunu yukarıda.

## (b) Doygunluk (HSV S ortalaması, n=40 val; eşleşmiş fark, bootstrap %95 GA)

| karşılaştırma | ne sınıyor | Δ doygunluk |
|---|---|---|
| Deney C pGT − Deney C baseline | GT hedefli SC, giriş Y | **+0.037 [+0.017, +0.058] |
| Deney C kapalı döngü − Deney C baseline | **gri hedefli** SC, giriş Y | **+0.031 [+0.011, +0.053] |
| v1 − tam tasarım MSE | **gri hedefli** SC, giriş [Y,m1] | +0.002 [-0.008, +0.011] |
| v2 − tam tasarım MSE (seed 42) | GT hedefli SC, giriş [Y,m1] | **+0.055 [+0.044, +0.066] |
| v2 − kontrol (seed 1) |  | **+0.033 [+0.021, +0.046] |
| v2 − kontrol (seed 2) |  | **+0.085 [+0.070, +0.099] |
| maskesiz v2 − maskesiz MSE | GT hedefli SC, giriş Y (ızgara) | -0.002 [-0.016, +0.013] |
| tam tasarım MSE − maskesiz MSE | maske girişi, yalnız MSE | **-0.039 [-0.052, -0.026] |
| tam tasarım MSE − Deney C baseline | maske girişi + ızgara reçetesi, yalnız MSE | **-0.051 [-0.065, -0.036] |

Mutlak değerler: Gri giriş 0.000, GT-RGB 0.272, Baseline (yalnız MSE) 0.228, + Consistency (pseudo-GT) 0.265, + Consistency (kapalı döngü) 0.259, Tam tasarım, yalnız MSE 0.177, Tam tasarım + SC 0.179, Tam tasarım + SC v2 (hedef GT) 0.232, Tam tasarım, yalnız MSE (seed 1) 0.142, Tam tasarım + SC v2 (seed 1) 0.175, Tam tasarım, yalnız MSE (seed 2) 0.161, Tam tasarım + SC v2 (seed 2) 0.245, Maskesiz, yalnız MSE 0.216, Maskesiz + SC v2 (hedef GT) 0.215

## (c) Toplama düzeyi (madde 15)

| model (ilk 100 val, SAM-IoU) | bölge ortalaması | görüntü ortalaması |
|---|---|---|
| Gri giriş | 0.7681 | 0.7696 |
| GT-RGB | 0.8105 | 0.8116 |
| Baseline (yalnız MSE) | 0.6344 | 0.6343 |
| + Consistency (pseudo-GT) | 0.6752 | 0.6727 |
| + Consistency (kapalı döngü) | 0.6719 | 0.6712 |

Rapordaki tablo satırları bölge ortalaması, Δ sütunları görüntü düzeyi eşleşmiş fark: +0.041 (satır farkı) ≠ +0.038 (Δ).
Deney C tablosu (0.720 / 0.647 / 0.620, PSNR 23.11) Colab notebook'unun kendi değerlendirmesinden; lokal script aynı
görüntülerde farklı sayı veriyor (baseline 0.634, PSNR 23.39) ve fark görüntü sayısından değil (200 görüntüde de 0.642).
İki tablo farklı değerlendirme kodundan; mutlak değerler kıyaslanmamalı, Δ'lar tutarlı (+0.044 / +0.038).
