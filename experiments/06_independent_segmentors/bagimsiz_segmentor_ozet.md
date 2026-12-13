# Bağımsız segmentör testi (Mask2Former Swin-B COCO panoptic) — n=100 görüntü, 786 bölge

## Model × metrik (bölge ortalaması; PSNR/LPIPS görüntü ortalaması)

| model | SAM-IoU | M2F-IoU (hedef: pseudo-GT) | M2F-IoU (hedef: M2F@GT) | PSNR | LPIPS |
|---|---|---|---|---|---|
| Gri giriş | 0.7681 | 0.1582 | 0.8499 | 24.67 | 0.2118 |
| GT-RGB | 0.8105 | 0.1616 | 1.0000 | – | – |
| Baseline (yalnız MSE) | 0.6344 | 0.1490 | 0.7763 | 23.39 | 0.1778 |
| + Consistency (pseudo-GT) | 0.6752 | 0.1467 | 0.7816 | 23.24 | 0.2001 |
| + Consistency (kapalı döngü) | 0.6719 | 0.1493 | 0.7852 | 23.34 | 0.2018 |
| Tam tasarım, yalnız MSE | 0.6378 | 0.1473 | 0.7799 | 23.72 | 0.1818 |
| Tam tasarım + SC | 0.6629 | 0.1474 | 0.7858 | 23.88 | 0.2057 |
| Tam tasarım + SC v2 (hedef GT) | 0.6539 | 0.1478 | 0.7909 | 23.56 | 0.2003 |

## Δ(+SC − baseline), görüntü-düzeyinde eşleşmiş; bootstrap %95 GA; Wilcoxon p

| varyant | metrik | Δ | %95 GA | p | görüntülerin %'sinde Δ>0 |
|---|---|---|---|---|---|
| + Consistency (pseudo-GT) | SAM-IoU | +0.0384 | [+0.0234, +0.0542] | 1.2e-06 | 72 |
| + Consistency (pseudo-GT) | M2F-IoU (hedef: pseudo-GT) | -0.0022 | [-0.0072, +0.0024] | 4.8e-01 | 46 |
| + Consistency (pseudo-GT) | M2F-IoU (hedef: M2F@GT) | +0.0055 | [-0.0079, +0.0188] | 3.6e-01 | 55 |
| + Consistency (kapalı döngü) | SAM-IoU | +0.0369 | [+0.0253, +0.0493] | 2.4e-08 | 76 |
| + Consistency (kapalı döngü) | M2F-IoU (hedef: pseudo-GT) | +0.0003 | [-0.0046, +0.0051] | 8.8e-01 | 51 |
| + Consistency (kapalı döngü) | M2F-IoU (hedef: M2F@GT) | +0.0090 | [-0.0046, +0.0220] | 2.2e-01 | 56 |

## Bölge başına ΔSAM ile ΔM2F uyumu (baseline → +SC)

| varyant | M2F hedefi | Spearman ρ | p | işaret uyumu % (Δ≠0 bölgeler) | n |
|---|---|---|---|---|---|
| + Consistency (pseudo-GT) | M2F-IoU (hedef: pseudo-GT) | +0.017 | 6.4e-01 | 51 | 786 |
| + Consistency (pseudo-GT) | M2F-IoU (hedef: M2F@GT) | -0.046 | 1.9e-01 | 46 | 786 |
| + Consistency (kapalı döngü) | M2F-IoU (hedef: pseudo-GT) | -0.024 | 5.0e-01 | 50 | 786 |
| + Consistency (kapalı döngü) | M2F-IoU (hedef: M2F@GT) | -0.037 | 3.1e-01 | 51 | 786 |

Segmentör@GT referansının pseudo-GT ile örtüşmesi: ort 0.162, medyan 0.039, <0.5 olan bölge %88 (bu bölgelerde iki segmentör aynı nesneyi farklı bölüyor).
