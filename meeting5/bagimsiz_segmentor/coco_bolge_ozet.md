# COCO insan-maskesi hedefli SAM-IoU (I7 dairesellik kontrolü) — 289 val görüntüsü, 1086 instance (K≤8, alan ≥ 32²)

Bölgeler SAM pseudo-GT'den değil COCO anotasyonundan; prompt instance içinden rastgele piksel; hedef COCO maskesi.
Tek nokta prompt'u parça/bütün belirsizliği taşır: SAM GT-RGB'de instance'ların yalnız %41'inde IoU ≥ 0.5, %27'inde ≥ 0.7 alıyor. Bu yüzden iki katman: tüm instance'lar ve SAM'in GT'de çözebildiği (GT-RGB IoU ≥ 0.5) instance'lar.

## Düzeyler (tüm instance'lar)

| model | SAM-IoU, hedef COCO | hedef COCO, GT-IoU≥0.5 alt kümesi | SAM-IoU, hedef pseudo-GT (mevcut protokol) |
|---|---|---|---|
| Gri giriş | 0.4239 | 0.7145 | 0.7691 |
| GT-RGB | 0.4376 | 0.7740 | 0.8245 |
| Baseline (yalnız MSE) | 0.4406 | 0.6514 | 0.6319 |
| + Consistency (pseudo-GT) | 0.3841 | 0.6153 | 0.6805 |
| + Consistency (kapalı döngü) | 0.3930 | 0.6215 | 0.6702 |
| Tam tasarım, yalnız MSE | 0.4427 | 0.6569 | 0.6315 |
| Tam tasarım + SC | 0.4179 | 0.6433 | 0.6610 |
| Tam tasarım + SC v2 (hedef GT) | 0.4316 | 0.6620 | 0.6534 |
| Tam tasarım, yalnız MSE (seed 1) | 0.4407 | 0.6525 | 0.6296 |
| Tam tasarım + SC v2 (seed 1) | 0.4411 | 0.6614 | 0.6397 |
| Tam tasarım, yalnız MSE (seed 2) | 0.4351 | 0.6482 | 0.6332 |
| Tam tasarım + SC v2 (seed 2) | 0.4340 | 0.6636 | 0.6556 |
| Maskesiz, yalnız MSE | 0.4400 | 0.6511 | 0.6305 |
| Maskesiz + SC v2 (hedef GT) | 0.4272 | 0.6569 | 0.6555 |
| Gri giriş 256→1024 | 0.4203 | 0.6415 | 0.6611 |
| GT-RGB 256→1024 | 0.4485 | 0.7140 | 0.7358 |
| Seri nomask_bolge_l03 [unet/bolge λ=0.3] | 0.4397 | 0.6531 | 0.6352 |
| Seri nomask_bolge_l1 [unet/bolge λ=1.0] | 0.4376 | 0.6515 | 0.6407 |
| Seri nomask_bolge_l3 [unet/bolge λ=3.0] | 0.4390 | 0.6538 | 0.6392 |
| Seri nomask_vgg_l002 [unet/vgg λ=0.02] | 0.4476 | 0.6443 | 0.6152 |
| Seri region_bolge_l1 [region/bolge λ=1.0] | 0.4487 | 0.6700 | 0.6722 |
| Seri region_mse [region/mse λ=0.0] | 0.4466 | 0.6611 | 0.6467 |
| Tam tasarım + SC v3 (ızgara) | 0.4263 | 0.6637 | 0.6557 |
| Tam tasarım + SC v3 (bölge) | 0.4130 | 0.6509 | 0.6673 |
| Seri region_bolge_l1_gri [region/bolge λ=1.0] | 0.4481 | 0.6661 | 0.6514 |
| Seri region_mse_gri [region/mse λ=0.0] | 0.4475 | 0.6601 | 0.6387 |
| Seri nomask_mse_s1 [unet/mse λ=0.0] | 0.4461 | 0.6543 | 0.6289 |
| Seri nomask_mse_s2 [unet/mse λ=0.0] | 0.4372 | 0.6471 | 0.6339 |
| Seri region_mse_gri_s1 [region/mse λ=0.0] | 0.4493 | 0.6589 | 0.6353 |
| Seri region_mse_gri_s2 [region/mse λ=0.0] | 0.4433 | 0.6610 | 0.6483 |
| Test-zamanı bölge medyanı (maskesiz MSE) | 0.4447 | 0.6765 | 0.6753 |
| Test-zamanı bölge medyanı ½ (maskesiz MSE) | 0.4405 | 0.6617 | 0.6560 |

## Eşleşmiş farklar (görüntü düzeyi) — tüm instance'lar

| karşılaştırma | Δ hedef COCO | %95 GA | p | p_Holm | Δ>0 % | n | Δ hedef pseudo-GT | GA |
|---|---|---|---|---|---|---|---|---|
| loss etkisi: + Consistency (pseudo-GT) − kontrol | **-0.0565** | [-0.0684, -0.0445] | 1.8e-20 | 2.7e-19 | 26 | 289 | +0.0485 | [+0.0399, +0.0574] |
| loss etkisi: + Consistency (kapalı döngü) − kontrol | **-0.0476** | [-0.0593, -0.0371] | 1.9e-22 | 3.1e-21 | 23 | 289 | +0.0383 | [+0.0307, +0.0457] |
| loss etkisi: Tam tasarım + SC − kontrol | **-0.0248** | [-0.0340, -0.0153] | 1.8e-10 | 2.4e-09 | 34 | 289 | +0.0295 | [+0.0230, +0.0362] |
| loss etkisi: Tam tasarım + SC v2 (hedef GT) − kontrol | **-0.0110** | [-0.0187, -0.0035] | 2.2e-02 | 1.7e-01 | 47 | 289 | +0.0219 | [+0.0153, +0.0282] |
| loss etkisi: Tam tasarım + SC v2 (seed 1) − kontrol | +0.0004 | [-0.0081, +0.0085] | 5.1e-01 | 1.0e+00 | 52 | 289 | +0.0101 | [+0.0027, +0.0175] |
| loss etkisi: Tam tasarım + SC v2 (seed 2) − kontrol | -0.0010 | [-0.0100, +0.0071] | 1.7e-01 | 1.0e+00 | 54 | 289 | +0.0224 | [+0.0156, +0.0294] |
| loss etkisi: Maskesiz + SC v2 (hedef GT) − kontrol | **-0.0128** | [-0.0200, -0.0054] | 5.7e-04 | 6.3e-03 | 45 | 289 | +0.0250 | [+0.0197, +0.0307] |
| loss etkisi: Tam tasarım + SC v3 (ızgara) − kontrol | **-0.0164** | [-0.0255, -0.0084] | 1.7e-02 | 1.6e-01 | 45 | 289 | +0.0242 | [+0.0170, +0.0320] |
| loss etkisi: Tam tasarım + SC v3 (bölge) − kontrol | **-0.0297** | [-0.0410, -0.0191] | 1.8e-08 | 2.2e-07 | 37 | 289 | +0.0358 | [+0.0285, +0.0430] |
| maske etkisi (MSE) | +0.0027 | [-0.0045, +0.0102] | 9.6e-01 | 1.0e+00 | 48 | 289 | +0.0010 | [-0.0050, +0.0070] |
| maske etkisi (SC) | +0.0044 | [-0.0002, +0.0096] | 1.6e-01 | 1.0e+00 | 52 | 289 | -0.0021 | [-0.0057, +0.0014] |
| baseline − gri-256 | **+0.0203** | [+0.0111, +0.0288] | 7.7e-11 | 1.1e-09 | 64 | 289 | -0.0292 | [-0.0363, -0.0225] |
| baseline − gri-1024 | +0.0167 | [-0.0012, +0.0338] | 1.5e-01 | 1.0e+00 | 52 | 289 | -0.1372 | [-0.1491, -0.1259] |
| GT-256 − GT | +0.0108 | [-0.0021, +0.0248] | 8.0e-01 | 1.0e+00 | 47 | 289 | -0.0887 | [-0.0981, -0.0793] |
| GT − gri | **+0.0137** | [+0.0033, +0.0244] | 1.8e-03 | 1.8e-02 | 60 | 289 | +0.0554 | [+0.0463, +0.0644] |
| v2 havuz (3 seed) − kontrol | -0.0039 | [-0.0089, +0.0008] | 9.3e-01 | 1.0e+00 | 51 | 867 | – | – |

## Eşleşmiş farklar (görüntü düzeyi) — SAM'in GT'de çözebildiği instance'lar (GT-RGB IoU ≥ 0.5)

| karşılaştırma | Δ hedef COCO | %95 GA | p | p_Holm | Δ>0 % | n | Δ hedef pseudo-GT | GA |
|---|---|---|---|---|---|---|---|---|
| loss etkisi: + Consistency (pseudo-GT) − kontrol | **-0.0361** | [-0.0555, -0.0186] | 9.1e-05 | 1.1e-03 | 41 | 218 | +0.0485 | [+0.0403, +0.0573] |
| loss etkisi: + Consistency (kapalı döngü) − kontrol | **-0.0299** | [-0.0460, -0.0155] | 2.8e-06 | 3.6e-05 | 33 | 218 | +0.0383 | [+0.0307, +0.0462] |
| loss etkisi: Tam tasarım + SC − kontrol | **-0.0136** | [-0.0274, -0.0004] | 7.3e-02 | 4.4e-01 | 44 | 218 | +0.0295 | [+0.0228, +0.0360] |
| loss etkisi: Tam tasarım + SC v2 (hedef GT) − kontrol | +0.0051 | [-0.0070, +0.0169] | 3.4e-01 | 1.0e+00 | 51 | 218 | +0.0219 | [+0.0157, +0.0286] |
| loss etkisi: Tam tasarım + SC v2 (seed 1) − kontrol | +0.0089 | [-0.0015, +0.0208] | 4.8e-02 | 3.3e-01 | 57 | 218 | +0.0101 | [+0.0025, +0.0176] |
| loss etkisi: Tam tasarım + SC v2 (seed 2) − kontrol | **+0.0154** | [+0.0021, +0.0279] | 4.7e-04 | 4.7e-03 | 61 | 218 | +0.0224 | [+0.0162, +0.0298] |
| loss etkisi: Maskesiz + SC v2 (hedef GT) − kontrol | +0.0058 | [-0.0045, +0.0161] | 2.8e-01 | 1.0e+00 | 54 | 218 | +0.0250 | [+0.0196, +0.0306] |
| loss etkisi: Tam tasarım + SC v3 (ızgara) − kontrol | +0.0068 | [-0.0059, +0.0186] | 3.9e-02 | 3.1e-01 | 53 | 218 | +0.0242 | [+0.0168, +0.0313] |
| loss etkisi: Tam tasarım + SC v3 (bölge) − kontrol | -0.0060 | [-0.0208, +0.0086] | 6.1e-01 | 1.0e+00 | 50 | 218 | +0.0358 | [+0.0288, +0.0433] |
| maske etkisi (MSE) | +0.0058 | [-0.0054, +0.0173] | 5.7e-01 | 1.0e+00 | 52 | 218 | +0.0010 | [-0.0049, +0.0070] |
| maske etkisi (SC) | +0.0051 | [-0.0022, +0.0125] | 4.7e-01 | 1.0e+00 | 50 | 218 | -0.0021 | [-0.0054, +0.0016] |
| baseline − gri-256 | +0.0099 | [-0.0007, +0.0200] | 1.5e-02 | 1.4e-01 | 58 | 218 | -0.0292 | [-0.0359, -0.0230] |
| baseline − gri-1024 | **-0.0631** | [-0.0893, -0.0382] | 3.0e-10 | 4.5e-09 | 31 | 218 | -0.1372 | [-0.1491, -0.1263] |
| GT-256 − GT | **-0.0600** | [-0.0802, -0.0420] | 9.3e-10 | 1.3e-08 | 31 | 218 | -0.0887 | [-0.0985, -0.0789] |
| GT − gri | **+0.0595** | [+0.0409, +0.0805] | 6.7e-11 | 1.1e-09 | 72 | 218 | +0.0554 | [+0.0461, +0.0647] |
| v2 havuz (3 seed) − kontrol | **+0.0098** | [+0.0029, +0.0169] | 1.6e-04 | 1.7e-03 | 56 | 654 | – | – |

## Görüntü düzeyi korelasyon (hedef COCO vs hedef pseudo-GT, tüm instance'lar)

| model | Spearman ρ | n |
|---|---|---|
| Gri giriş | +0.04 | 289 |
| GT-RGB | +0.06 | 289 |
| Baseline (yalnız MSE) | -0.01 | 289 |
| + Consistency (pseudo-GT) | +0.03 | 289 |
| + Consistency (kapalı döngü) | +0.02 | 289 |
| Tam tasarım, yalnız MSE | -0.02 | 289 |
| Tam tasarım + SC | +0.03 | 289 |
| Tam tasarım + SC v2 (hedef GT) | +0.04 | 289 |
| Tam tasarım, yalnız MSE (seed 1) | -0.00 | 289 |
| Tam tasarım + SC v2 (seed 1) | -0.00 | 289 |
| Tam tasarım, yalnız MSE (seed 2) | -0.01 | 289 |
| Tam tasarım + SC v2 (seed 2) | +0.05 | 289 |
| Maskesiz, yalnız MSE | -0.01 | 289 |
| Maskesiz + SC v2 (hedef GT) | +0.02 | 289 |
| Gri giriş 256→1024 | +0.02 | 289 |
| GT-RGB 256→1024 | +0.09 | 289 |
| Seri nomask_bolge_l03 [unet/bolge λ=0.3] | -0.00 | 289 |
| Seri nomask_bolge_l1 [unet/bolge λ=1.0] | +0.00 | 289 |
| Seri nomask_bolge_l3 [unet/bolge λ=3.0] | -0.00 | 289 |
| Seri nomask_vgg_l002 [unet/vgg λ=0.02] | -0.05 | 289 |
| Seri region_bolge_l1 [region/bolge λ=1.0] | +0.02 | 289 |
| Seri region_mse [region/mse λ=0.0] | -0.03 | 289 |
| Tam tasarım + SC v3 (ızgara) | +0.05 | 289 |
| Tam tasarım + SC v3 (bölge) | +0.04 | 289 |
| Seri region_bolge_l1_gri [region/bolge λ=1.0] | +0.03 | 289 |
| Seri region_mse_gri [region/mse λ=0.0] | +0.01 | 289 |
| Seri nomask_mse_s1 [unet/mse λ=0.0] | -0.03 | 289 |
| Seri nomask_mse_s2 [unet/mse λ=0.0] | -0.01 | 289 |
| Seri region_mse_gri_s1 [region/mse λ=0.0] | -0.04 | 289 |
| Seri region_mse_gri_s2 [region/mse λ=0.0] | -0.03 | 289 |
| Test-zamanı bölge medyanı (maskesiz MSE) | +0.03 | 289 |
| Test-zamanı bölge medyanı ½ (maskesiz MSE) | +0.01 | 289 |
