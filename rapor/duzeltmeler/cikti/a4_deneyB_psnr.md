# A4 — Deney B eşit-PSNR kontrolü yeniden hesap (500 görüntü, SAM yok)

| r | taşma PSNR (ort, inf hariç) | kontrol PSNR (ort) | fark | eşleme hatası > %1 olan görüntü | Δ tavanı (0.5) | gidiş-dönüş tabanı > hedef |
|---|---|---|---|---|---|---|
| 2 | 44.48 | 43.70 | -0.78 | %3.4 | %0.0 | %3.2 |
| 4 | 40.60 | 39.81 | -0.78 | %3.4 | %0.0 | %3.0 |
| 8 | 37.08 | 36.29 | -0.78 | %3.4 | %0.0 | %2.8 |
| 16 | 33.99 | 33.21 | -0.78 | %3.4 | %0.0 | %2.6 |
| 32 | 31.35 | 30.56 | -0.78 | %3.4 | %0.0 | %3.0 |

Notebook'un raporladığı: taşma 44.48 / 40.60 / 37.08 / 33.99 / 31.35, kontrol 43.70 / 39.81 / 36.29 / 33.21 / 30.56.
