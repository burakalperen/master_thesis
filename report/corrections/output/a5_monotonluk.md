# A5 — Doz merdiveni: monotonluk referansı, Spearman yönü, bölge dağılımı

Rastgele sıra altında 5 dozda kesin monoton düşüş olasılığı: 1/120 = %0.83 (simülasyon %0.79).

Spearman `spearmanr(dB, skor)`: dB küçüldükçe (doz arttıkça) skor düşüyorsa ρ > 0 → **beklenen yön**.

## SC (bölge IoU)

| varyant | n | kesin monoton % | ort ρ (ρ>0 = beklenen) | ρ>0 bölge % | 26 dB − orijinal: ort [%95 GA] | medyan | düşen bölge % | Wilcoxon p |
|---|---|---|---|---|---|---|---|---|
| diffusion (taşma) | 50 | 32 | +0.33 | 66 | +0.023 [-0.013, +0.066] | -0.0029 | 64 | 3.6e-01 |
| alt-örnekleme (taşma) | 50 | 30 | +0.32 | 70 | +0.006 [-0.050, +0.064] | -0.0042 | 68 | 1.8e-01 |
| A′ sızıntı (taşma) | 50 | 20 | +0.30 | 63 | +0.013 [-0.014, +0.045] | -0.0033 | 72 | 1.0e-01 |
| global kayma (kontrol) | 50 | 26 | -0.02 | 44 | +0.017 [-0.000, +0.041] | +0.0000 | 50 | 7.4e-01 |
| ton döndürme (kontrol) | 50 | 20 | -0.06 | 46 | +0.008 [-0.013, +0.029] | +0.0001 | 44 | 4.9e-01 |
| iç-bölge (kontrol) | 50 | 26 | +0.23 | 60 | +0.011 [-0.018, +0.041] | -0.0005 | 66 | 1.3e-01 |
| bant kaydırma (kontrol) | 50 | 12 | -0.17 | 38 | +0.024 [-0.002, +0.053] | +0.0008 | 38 | 2.0e-01 |

## Boundary-IoU

| varyant | n | kesin monoton % | ort ρ (ρ>0 = beklenen) | ρ>0 bölge % | 26 dB − orijinal: ort [%95 GA] | medyan | düşen bölge % | Wilcoxon p |
|---|---|---|---|---|---|---|---|---|
| diffusion (taşma) | 50 | 28 | +0.34 | 72 | -0.008 [-0.050, +0.035] | -0.0132 | 68 | 1.0e-01 |
| alt-örnekleme (taşma) | 50 | 18 | +0.31 | 64 | -0.033 [-0.086, +0.019] | -0.0130 | 70 | 4.4e-02 |
| A′ sızıntı (taşma) | 50 | 20 | +0.30 | 67 | +0.003 [-0.026, +0.034] | -0.0083 | 74 | 6.8e-02 |
| global kayma (kontrol) | 50 | 24 | -0.05 | 47 | +0.013 [-0.002, +0.030] | -0.0001 | 52 | 4.1e-01 |
| ton döndürme (kontrol) | 50 | 14 | -0.04 | 49 | +0.006 [-0.019, +0.030] | +0.0002 | 42 | 5.9e-01 |
| iç-bölge (kontrol) | 50 | 30 | +0.24 | 59 | -0.012 [-0.040, +0.015] | -0.0020 | 62 | 1.2e-01 |
| bant kaydırma (kontrol) | 50 | 14 | -0.07 | 45 | +0.050 [+0.015, +0.091] | +0.0006 | 44 | 1.8e-01 |

Okuma: 'kesin monoton %' rastgele düzeyin (%0.8) çok üstünde ve taşma ile kontrol varyantlarında benzer; doğru kıyas kontrollerle.
Ortalama ile medyan ayrışıyorsa, ortalamayı az sayıda büyük sıçrama (maskenin başka bölgeye atlaması/geri dönmesi) belirliyor demektir.
