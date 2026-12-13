# A4b — Deney B PSNR, düzeltilmiş (taşmanın etkisiz kaldığı görüntüler hariç)

| r | rapordaki taşma / kontrol | etkisiz görüntü (MSE<1e-10) | düzeltilmiş ort taşma / kontrol | medyan taşma / kontrol | max |taşma−kontrol| (geçerli görüntü, dB) |
|---|---|---|---|---|---|
| 2 | 44.5 / 43.7 | 17 / 500 | 40.70 / 40.70 | 40.31 / 40.31 | 0.003 |
| 4 | 40.6 / 39.8 | 17 / 500 | 36.67 / 36.67 | 36.25 / 36.25 | 0.003 |
| 8 | 37.1 / 36.3 | 17 / 500 | 33.03 / 33.03 | 32.55 / 32.55 | 0.001 |
| 16 | 34.0 / 33.2 | 17 / 500 | 29.83 / 29.83 | 29.34 / 29.34 | 0.001 |
| 32 | 31.4 / 30.6 | 17 / 500 | 27.10 / 27.10 | 26.37 / 26.37 | 0.000 |

Sonuç: eşleme geçerli görüntülerde birebir (fark ~0); rapordaki 0.8 dB fark ve PSNR sütununun ~4 dB şişkinliği,
taşmanın hiçbir piksel değiştirmediği görüntülerin (~150 dB taşma, ~129 dB kontrol) ortalamaya katılmasından.
