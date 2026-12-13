# Tam-tasarım loss tabanı — n=40 val görüntüsü, 8×8 ızgara, BCE+Dice (low-res 256)

| görüntü | loss (hedef: LoRA ep7 gri dal = notebook) | loss (hedef: orijinal SAM @ gri) | doygunluk (HSV S) |
|---|---|---|---|
| Gri giriş | 0.4415 | 0.4746 | 0.000 |
| GT-RGB | 0.4555 | 0.5370 | 0.272 |
| Baseline (yalnız MSE) | 0.5685 | 0.6228 | 0.228 |
| + Consistency (pseudo-GT) | 0.4951 | 0.6225 | 0.265 |
| + Consistency (kapalı döngü) | 0.5099 | 0.6198 | 0.259 |
| Tam tasarım, yalnız MSE | 0.5616 | 0.6251 | 0.177 |
| Tam tasarım + SC | 0.5190 | 0.6078 | 0.179 |
| Tam tasarım + SC v2 (hedef GT) | 0.5167 | 0.5902 | 0.232 |
| Tam tasarım, yalnız MSE (seed 1) | 0.5568 | 0.6194 | 0.142 |
| Tam tasarım + SC v2 (seed 1) | 0.5259 | 0.5903 | 0.175 |
| Tam tasarım, yalnız MSE (seed 2) | 0.5494 | 0.6242 | 0.161 |
| Tam tasarım + SC v2 (seed 2) | 0.5044 | 0.5850 | 0.245 |
| Maskesiz, yalnız MSE | 0.5741 | 0.6253 | 0.216 |
| Maskesiz + SC v2 (hedef GT) | 0.5217 | 0.5925 | 0.215 |
