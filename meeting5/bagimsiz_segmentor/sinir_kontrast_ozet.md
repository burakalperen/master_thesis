# Sınır chroma kontrastı testi — n=100 görüntü, 786 bölge, W=6px

Chroma ölçeği 0–255. Bölge ortalaması.

| model | sınır kontrastı (iç−dış, ±6px) | iç std | şerit gradyanı | SAM-IoU |
|---|---|---|---|---|
| Gri giriş | 0.00 | 0.00 | 0.00 | 0.7681 |
| GT-RGB | 10.40 | 4.80 | 3.37 | 0.8105 |
| Baseline (yalnız MSE) | 2.23 | 1.63 | 0.61 | 0.6344 |
| + Consistency (pseudo-GT) | 0.71 | 1.69 | 1.40 | 0.6752 |
| + Consistency (kapalı döngü) | 0.87 | 1.28 | 1.02 | 0.6719 |

## Δ(+SC − baseline), görüntü-düzeyi eşleşmiş, bootstrap %95 GA

| varyant | sınır kontrastı (iç−dış, ±6px) | iç std | şerit gradyanı |
|---|---|---|---|
| + Consistency (pseudo-GT) | -1.52 [-1.67, -1.37] | +0.06 [+0.00, +0.12] | +0.79 [+0.76, +0.81] |
| + Consistency (kapalı döngü) | -1.36 [-1.48, -1.25] | -0.35 [-0.41, -0.29] | +0.41 [+0.39, +0.43] |

## Bölge başına Δölçüm ile ΔSAM-IoU (baseline → +SC) Spearman

| varyant | sınır kontrastı (iç−dış, ±6px) | iç std | şerit gradyanı |
|---|---|---|---|
| + Consistency (pseudo-GT) | ρ=+0.043 (p=2.3e-01, n=786) | ρ=+0.041 (p=2.6e-01, n=786) | ρ=+0.088 (p=1.4e-02, n=786) |
| + Consistency (kapalı döngü) | ρ=+0.040 (p=2.6e-01, n=786) | ρ=+0.109 (p=2.3e-03, n=786) | ρ=+0.083 (p=2.1e-02, n=786) |

## Kontrastın GT'ye oranı (bölge ort.)

- Gri giriş: 0.00
- GT-RGB: 1.00
- Baseline (yalnız MSE): 0.30
- + Consistency (pseudo-GT): 0.10
- + Consistency (kapalı döngü): 0.12
