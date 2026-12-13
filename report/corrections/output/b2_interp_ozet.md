# B2 — Kriter (4): gerçek hata yönünde interpolasyon (458 bölge; GT chroma → Deney C baseline chroma, Y = GT)

| metrik | α=0 (orijinal) | α=0.25 | α=0.5 | α=0.75 | α=1 | α=1 − orijinal [%95 GA] | kesin monoton % (α 0→1) | ort ρ(α, skor) (<0 beklenen) |
|---|---|---|---|---|---|---|---|---|
| iou | 0.830 | 0.829 | 0.828 | 0.830 | 0.799 | **-0.031 [-0.051, -0.012] | 29 | -0.31 |
| biou | 0.724 | 0.723 | 0.721 | 0.722 | 0.678 | **-0.045 [-0.064, -0.027] | 24 | -0.29 |

| | α=0.25 | α=0.5 | α=0.75 | α=1 |
|---|---|---|---|---|
| yerel PSNR (dB) | 31.9 | 25.8 | 22.3 | 19.8 |
| LPIPS | 0.015 | 0.063 | 0.147 | 0.242 |

Rastgele sıra altında 5 noktada kesin monoton düşüş olasılığı %0.83. Kriter (4): ortalama SC α ile monoton düşer.
