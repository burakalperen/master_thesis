# Chroma bulanıklık testi (SAM-IoU, orijinal SAM) — n=100 görüntü, 786 bölge

Yalnızca Cb/Cr Gaussian ile bulanık (σ px, 1024 ölçeği), Y aynen. Bölge IoU ortalaması.

| model | σ=0 | σ=2 | σ=6 |
|---|---|---|---|
| Gri giriş | 0.7681 | 0.7681 | 0.7681 |
| GT-RGB | 0.8105 | 0.8040 | 0.7803 |
| Baseline (yalnız MSE) | 0.6344 | 0.6378 | 0.6404 |
| + Consistency (pseudo-GT) | 0.6752 | 0.6700 | 0.6636 |
| + Consistency (kapalı döngü) | 0.6719 | 0.6665 | 0.6658 |

## Δ(+SC − baseline), görüntü-düzeyi eşleşmiş, bootstrap %95 GA

| varyant | σ=0 | σ=2 | σ=6 |
|---|---|---|---|
| + Consistency (pseudo-GT) | +0.0384 [+0.0234, +0.0542] | +0.0312 [+0.0194, +0.0426] | +0.0227 [+0.0136, +0.0315] |
| + Consistency (kapalı döngü) | +0.0369 [+0.0248, +0.0504] | +0.0283 [+0.0179, +0.0391] | +0.0245 [+0.0148, +0.0342] |
