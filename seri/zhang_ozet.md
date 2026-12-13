# K1 — Zhang tabaninda dort satir (kontrol farklari; bootstrap %95 GA; kalin = GA sifiri dışlıyor)

| varyant | kontrol | COCO Δ (tümü) | COCO Δ (çözülebilir) | M2F SAM'siz Δ | CDR Δ | SAM-IoU pGT Δ | ΔPSNR / ΔLPIPS | Δrenklilik |
|---|---|---|---|---|---|---|---|---|
| Seri region_mse_gri [region/mse λ=0.0] | Maskesiz, yalnız MSE | **+0.0075** [+0.0017, +0.0137] p=1.0e-03 n=289 | +0.0089 [-0.0014, +0.0190] p=9.4e-04 n=218 | +0.0034 [-0.0039, +0.0104] p=1.8e-01 n=299 | **+0.0010** [+0.0003, +0.0018] p=1.7e-02 n=300 | **+0.0082** [+0.0029, +0.0136] p=2.9e-03 n=300 | -0.11 dB / -0.0031 | – |
| Test-zamanı bölge medyanı (maskesiz MSE) | Maskesiz, yalnız MSE | +0.0047 [-0.0054, +0.0160] p=7.6e-02 n=289 | **+0.0254** [+0.0122, +0.0404] p=1.2e-05 n=218 | **+0.0086** [+0.0009, +0.0162] p=1.4e-04 n=299 | **-0.0010** [-0.0019, -0.0001] p=2.0e-02 n=300 | **+0.0448** [+0.0380, +0.0519] p=2.7e-31 n=300 | +0.05 dB / +0.0018 | – |

## Düzeyler

| model | COCO (tümü) | COCO (çözülebilir) | M2F SAM'siz | CDR | SAM-IoU pGT | PSNR | LPIPS | renklilik |
|---|---|---|---|---|---|---|---|---|
| Gri giriş 256→1024 | 0.4203 | 0.6415 | 0.7968 | 0.9786 | 0.6611 | 24.26 | 0.2114 | – |
| GT-RGB 256→1024 | 0.4485 | 0.7140 | 0.8762 | 0.9931 | 0.7358 | nan | 0.0000 | – |
| Maskesiz, yalnız MSE | 0.4400 | 0.6511 | 0.7810 | 0.9759 | 0.6305 | 23.59 | 0.1807 | – |
| Maskesiz + SC v2 (hedef GT) | 0.4272 | 0.6569 | 0.7950 | 0.9776 | 0.6555 | 23.47 | 0.2059 | – |
