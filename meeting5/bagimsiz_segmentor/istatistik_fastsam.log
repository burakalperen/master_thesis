# Bağımsız segmentör testi (FastSAM-x (YOLOv8-seg CNN)) — n=100 görüntü, 786 bölge

## Model × metrik (bölge ortalaması; PSNR/LPIPS görüntü ortalaması)

| model | SAM-IoU | FastSAM nokta (hedef: pseudo-GT) | FastSAM nokta (hedef: FastSAM@GT) | FastSAM en-iyi-örtüşen (hedef: pseudo-GT) | PSNR | LPIPS |
|---|---|---|---|---|---|---|
| Gri giriş | 0.7681 | 0.3957 | 0.8212 | 0.5972 | 24.67 | 0.2118 |
| GT-RGB | 0.8105 | 0.4315 | 1.0000 | 0.6367 | – | – |
| Baseline (yalnız MSE) | 0.6344 | 0.3283 | 0.6576 | 0.5052 | 23.39 | 0.1778 |
| + Consistency (pseudo-GT) | 0.6752 | 0.3253 | 0.6392 | 0.4910 | 23.24 | 0.2001 |
| + Consistency (kapalı döngü) | 0.6719 | 0.3349 | 0.6460 | 0.5041 | 23.34 | 0.2018 |
| Tam tasarım, yalnız MSE | 0.6378 | 0.3326 | 0.6317 | 0.5016 | 23.72 | 0.1818 |
| Tam tasarım + SC | 0.6629 | 0.3351 | 0.6409 | 0.5068 | 23.88 | 0.2057 |
| Tam tasarım + SC v2 (hedef GT) | 0.6539 | 0.3191 | 0.6591 | 0.4920 | 23.56 | 0.2003 |

## Δ(+SC − baseline), görüntü-düzeyinde eşleşmiş; bootstrap %95 GA; Wilcoxon p

| varyant | metrik | Δ | %95 GA | p | görüntülerin %'sinde Δ>0 |
|---|---|---|---|---|---|
| + Consistency (pseudo-GT) | SAM-IoU | +0.0384 | [+0.0234, +0.0542] | 1.2e-06 | 72 |
| + Consistency (pseudo-GT) | FastSAM nokta (hedef: pseudo-GT) | -0.0049 | [-0.0246, +0.0148] | 9.8e-01 | 51 |
| + Consistency (pseudo-GT) | FastSAM nokta (hedef: FastSAM@GT) | -0.0186 | [-0.0401, +0.0038] | 2.6e-01 | 46 |
| + Consistency (pseudo-GT) | FastSAM en-iyi-örtüşen (hedef: pseudo-GT) | -0.0158 | [-0.0326, +0.0006] | 2.0e-01 | 46 |
| + Consistency (kapalı döngü) | SAM-IoU | +0.0369 | [+0.0253, +0.0493] | 2.4e-08 | 76 |
| + Consistency (kapalı döngü) | FastSAM nokta (hedef: pseudo-GT) | +0.0056 | [-0.0145, +0.0261] | 6.5e-01 | 53 |
| + Consistency (kapalı döngü) | FastSAM nokta (hedef: FastSAM@GT) | -0.0101 | [-0.0330, +0.0125] | 4.6e-01 | 51 |
| + Consistency (kapalı döngü) | FastSAM en-iyi-örtüşen (hedef: pseudo-GT) | -0.0019 | [-0.0206, +0.0185] | 8.1e-01 | 51 |

## Bölge başına ΔSAM ile ΔM2F uyumu (baseline → +SC)

| varyant | M2F hedefi | Spearman ρ | p | işaret uyumu % (Δ≠0 bölgeler) | n |
|---|---|---|---|---|---|
| + Consistency (pseudo-GT) | FastSAM nokta (hedef: pseudo-GT) | -0.013 | 7.2e-01 | 50 | 786 |
| + Consistency (pseudo-GT) | FastSAM nokta (hedef: FastSAM@GT) | -0.064 | 8.1e-02 | 49 | 733 |
| + Consistency (pseudo-GT) | FastSAM en-iyi-örtüşen (hedef: pseudo-GT) | -0.005 | 8.8e-01 | 50 | 786 |
| + Consistency (kapalı döngü) | FastSAM nokta (hedef: pseudo-GT) | -0.001 | 9.8e-01 | 54 | 786 |
| + Consistency (kapalı döngü) | FastSAM nokta (hedef: FastSAM@GT) | -0.047 | 2.1e-01 | 51 | 733 |
| + Consistency (kapalı döngü) | FastSAM en-iyi-örtüşen (hedef: pseudo-GT) | +0.063 | 7.9e-02 | 55 | 786 |

Segmentör@GT referansının pseudo-GT ile örtüşmesi: ort 0.463, medyan 0.404, <0.5 olan bölge %53 (bu bölgelerde iki segmentör aynı nesneyi farklı bölüyor).
