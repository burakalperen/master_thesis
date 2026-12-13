# Model çıktılarında CDR (I7d, 08.12.2026) — 300 val görüntüsü, 1024 çözünürlük (Bölüm 4 protokolü); yüksek iyi

| model | CDR ort |
|---|---|
| Gri giriş | 0.9795 |
| GT-RGB | 1.0000 |
| Baseline (yalnız MSE) | 0.9762 |
| + Consistency (pseudo-GT) | 0.9774 |
| + Consistency (kapalı döngü) | 0.9762 |
| Tam tasarım, yalnız MSE | 0.9756 |
| Tam tasarım + SC | 0.9758 |
| Tam tasarım + SC v2 (hedef GT) | 0.9781 |
| Tam tasarım, yalnız MSE (seed 1) | 0.9752 |
| Tam tasarım + SC v2 (seed 1) | 0.9768 |
| Tam tasarım, yalnız MSE (seed 2) | 0.9749 |
| Tam tasarım + SC v2 (seed 2) | 0.9777 |
| Maskesiz, yalnız MSE | 0.9759 |
| Maskesiz + SC v2 (hedef GT) | 0.9776 |
| Gri giriş 256→1024 | 0.9786 |
| GT-RGB 256→1024 | 0.9931 |
| Seri nomask_bolge_l03 [unet/bolge λ=0.3] | 0.9770 |
| Seri nomask_bolge_l1 [unet/bolge λ=1.0] | 0.9768 |
| Seri nomask_bolge_l3 [unet/bolge λ=3.0] | 0.9767 |
| Seri nomask_vgg_l002 [unet/vgg λ=0.02] | 0.9779 |
| Seri region_bolge_l1 [region/bolge λ=1.0] | 0.9771 |
| Seri region_mse [region/mse λ=0.0] | 0.9766 |
| Tam tasarım + SC v3 (ızgara) | 0.9781 |
| Tam tasarım + SC v3 (bölge) | 0.9781 |
| Seri region_bolge_l1_gri [region/bolge λ=1.0] | 0.9767 |
| Seri region_mse_gri [region/mse λ=0.0] | 0.9770 |
| Seri nomask_mse_s1 [unet/mse λ=0.0] | 0.9766 |
| Seri nomask_mse_s2 [unet/mse λ=0.0] | 0.9764 |
| Seri region_mse_gri_s1 [region/mse λ=0.0] | 0.9766 |
| Seri region_mse_gri_s2 [region/mse λ=0.0] | 0.9763 |
| Test-zamanı bölge medyanı (maskesiz MSE) | 0.9749 |
| Test-zamanı bölge medyanı ½ (maskesiz MSE) | 0.9761 |

| karşılaştırma | Δ CDR | %95 GA | p | Δ>0 % | n |
|---|---|---|---|---|---|
| loss etkisi: + Consistency (pseudo-GT) − kontrol | **+0.0012** | [+0.0002, +0.0022] | 1.8e-02 | 52 | 300 |
| loss etkisi: + Consistency (kapalı döngü) − kontrol | -0.0000 | [-0.0010, +0.0010] | 6.3e-01 | 52 | 300 |
| loss etkisi: Tam tasarım + SC − kontrol | +0.0002 | [-0.0007, +0.0011] | 3.7e-01 | 54 | 300 |
| loss etkisi: Tam tasarım + SC v2 (hedef GT) − kontrol | **+0.0026** | [+0.0018, +0.0034] | 7.5e-10 | 65 | 300 |
| loss etkisi: Tam tasarım + SC v2 (seed 1) − kontrol | **+0.0017** | [+0.0008, +0.0025] | 1.5e-05 | 60 | 300 |
| loss etkisi: Tam tasarım + SC v2 (seed 2) − kontrol | **+0.0028** | [+0.0021, +0.0036] | 2.8e-12 | 65 | 300 |
| loss etkisi: Maskesiz + SC v2 (hedef GT) − kontrol | **+0.0017** | [+0.0008, +0.0026] | 4.3e-04 | 57 | 300 |
| loss etkisi: Tam tasarım + SC v3 (ızgara) − kontrol | **+0.0025** | [+0.0017, +0.0033] | 3.2e-09 | 64 | 300 |
| loss etkisi: Tam tasarım + SC v3 (bölge) − kontrol | **+0.0025** | [+0.0018, +0.0033] | 5.3e-10 | 64 | 300 |
| maske etkisi (MSE) | -0.0003 | [-0.0012, +0.0005] | 3.9e-01 | 50 | 300 |
| maske etkisi (SC) | +0.0005 | [-0.0001, +0.0012] | 1.2e-01 | 50 | 300 |
| baseline − gri-256 | **-0.0024** | [-0.0034, -0.0014] | 7.9e-06 | 38 | 300 |
| GT − baseline | **+0.0238** | [+0.0225, +0.0251] | 1.9e-50 | 99 | 300 |
| v2 havuz (3 seed, görüntü-küme) − kontrol | **+0.0023** | [+0.0017, +0.0030] | 4.0e-16 | 71 | 300 |
