# Tam tasarım — eşleşmiş farklar (görüntü düzeyi; bootstrap %95 GA; Wilcoxon)

## Bölge ortalamaları

| model | SAM-IoU | M2F SAM'siz zincir | M2F pseudo-GT | FastSAM SAM'siz zincir | FastSAM nokta pGT | FastSAM en-iyi | PSNR | LPIPS |
|---|---|---|---|---|---|---|---|---|
| Gri giriş | 0.7691 | 0.8410 | 0.1675 | 0.8035 | 0.4210 | 0.6099 | 24.26 | 0.2114 |
| GT-RGB | 0.8245 | 1.0000 | 0.1727 | 1.0000 | 0.4634 | 0.6576 | – | – |
| Baseline (yalnız MSE) | 0.6319 | 0.7827 | 0.1565 | 0.6107 | 0.3447 | 0.4915 | 23.24 | 0.1822 |
| + Consistency (pseudo-GT) | 0.6805 | 0.7866 | 0.1568 | 0.6039 | 0.3377 | 0.4763 | 23.05 | 0.2037 |
| + Consistency (kapalı döngü) | 0.6702 | 0.7906 | 0.1578 | 0.6086 | 0.3471 | 0.4914 | 23.15 | 0.2056 |
| Tam tasarım, yalnız MSE | 0.6315 | 0.7756 | 0.1569 | 0.6101 | 0.3507 | 0.4946 | 23.65 | 0.1823 |
| Tam tasarım + SC | 0.6610 | 0.7892 | 0.1575 | 0.6088 | 0.3504 | 0.4913 | 23.70 | 0.2073 |
| Tam tasarım + SC v2 (hedef GT) | 0.6534 | 0.7943 | 0.1594 | 0.6165 | 0.3404 | 0.4859 | 23.38 | 0.2028 |
| Tam tasarım, yalnız MSE (seed 1) | 0.6296 | 0.7727 | 0.1532 | 0.6141 | 0.3538 | 0.4963 | 23.65 | 0.1853 |
| Tam tasarım + SC v2 (seed 1) | 0.6397 | 0.7836 | 0.1564 | 0.5952 | 0.3387 | 0.4720 | 23.55 | 0.2009 |
| Tam tasarım, yalnız MSE (seed 2) | 0.6332 | 0.7692 | 0.1561 | 0.6088 | 0.3542 | 0.4946 | 23.50 | 0.1874 |
| Tam tasarım + SC v2 (seed 2) | 0.6556 | 0.7858 | 0.1555 | 0.6242 | 0.3419 | 0.4896 | 23.33 | 0.2042 |
| Maskesiz, yalnız MSE | 0.6305 | 0.7810 | 0.1574 | 0.6122 | 0.3495 | 0.4989 | 23.59 | 0.1807 |
| Maskesiz + SC v2 (hedef GT) | 0.6555 | 0.7950 | 0.1576 | 0.6162 | 0.3423 | 0.4882 | 23.47 | 0.2059 |
| Gri giriş 256→1024 | 0.6611 | 0.7968 | 0.1602 | 0.6279 | 0.3703 | 0.5203 | 24.26 | 0.2114 |
| GT-RGB 256→1024 | 0.7358 | 0.8762 | 0.1684 | 0.7804 | 0.4317 | 0.6011 | inf | 0.0000 |
| Seri nomask_bolge_l03 [unet/bolge λ=0.3] | 0.6352 | 0.7873 | 0.1575 | – | – | – | 23.55 | 0.1799 |
| Seri nomask_bolge_l1 [unet/bolge λ=1.0] | 0.6407 | 0.7866 | 0.1577 | – | – | – | 23.62 | 0.1842 |
| Seri nomask_bolge_l3 [unet/bolge λ=3.0] | 0.6392 | 0.7868 | 0.1594 | – | – | – | 23.56 | 0.1882 |
| Seri nomask_vgg_l002 [unet/vgg λ=0.02] | 0.6152 | 0.7828 | 0.1566 | – | – | – | 23.70 | 0.1764 |
| Seri region_bolge_l1 [region/bolge λ=1.0] | 0.6722 | 0.7921 | 0.1586 | – | – | – | 23.49 | 0.1798 |
| Seri region_mse [region/mse λ=0.0] | 0.6467 | 0.7854 | 0.1577 | – | – | – | 23.48 | 0.1773 |
| Tam tasarım + SC v3 (ızgara) | 0.6557 | 0.7858 | 0.1571 | – | – | – | 23.63 | 0.1939 |
| Tam tasarım + SC v3 (bölge) | 0.6673 | 0.7878 | 0.1575 | – | – | – | 23.48 | 0.1999 |
| Seri region_bolge_l1_gri [region/bolge λ=1.0] | 0.6514 | 0.7891 | 0.1577 | – | – | – | 23.43 | 0.1810 |
| Seri region_mse_gri [region/mse λ=0.0] | 0.6387 | 0.7845 | 0.1590 | – | – | – | 23.48 | 0.1776 |
| Seri nomask_mse_s1 [unet/mse λ=0.0] | 0.6289 | 0.7814 | 0.1581 | – | – | – | 23.76 | 0.1792 |
| Seri nomask_mse_s2 [unet/mse λ=0.0] | 0.6339 | 0.7839 | 0.1579 | – | – | – | 23.22 | 0.1835 |
| Seri region_mse_gri_s1 [region/mse λ=0.0] | 0.6353 | 0.7767 | 0.1568 | – | – | – | 23.69 | 0.1780 |
| Seri region_mse_gri_s2 [region/mse λ=0.0] | 0.6483 | 0.7856 | 0.1557 | – | – | – | 23.37 | 0.1814 |
| Test-zamanı bölge medyanı (maskesiz MSE) | 0.6753 | 0.7896 | 0.1602 | – | – | – | 23.64 | 0.1824 |
| Test-zamanı bölge medyanı ½ (maskesiz MSE) | 0.6560 | 0.7886 | 0.1589 | – | – | – | 23.65 | 0.1818 |

## Farklar

† birincil karşılaştırma (loss etkisi × SAM-IoU / M2F SAM'siz / FastSAM SAM'siz; 19 test). p_Holm: tüm 114 test içinde; p_Holm†: yalnız birincil aile içinde.

| karşılaştırma | metrik | Δ | %95 GA | p | p_Holm | p_Holm† | Δ>0 % |
|---|---|---|---|---|---|---|---|
| maske girişi etkisi (yalnız MSE) | SAM-IoU | -0.0004 | [-0.0065, +0.0057] | 1.4e-01 | 1.0e+00 |  | 43 |
| maske girişi etkisi (yalnız MSE) | M2F SAM'siz zincir | -0.0072 | [-0.0167, +0.0018] | 1.7e-01 | 1.0e+00 |  | 48 |
| maske girişi etkisi (yalnız MSE) | M2F pseudo-GT | +0.0004 | [-0.0032, +0.0043] | 8.3e-01 | 1.0e+00 |  | 48 |
| maske girişi etkisi (yalnız MSE) | FastSAM SAM'siz zincir | -0.0006 | [-0.0135, +0.0129] | 4.2e-01 | 1.0e+00 |  | 46 |
| maske girişi etkisi (yalnız MSE) | FastSAM nokta pGT | +0.0060 | [-0.0035, +0.0154] | 9.2e-01 | 1.0e+00 |  | 48 |
| maske girişi etkisi (yalnız MSE) | FastSAM en-iyi | +0.0031 | [-0.0059, +0.0122] | 8.2e-01 | 1.0e+00 |  | 50 |
| maske girişi etkisi (yalnız MSE) | PSNR / LPIPS | +0.408 dB / +0.0001 | | | | | |
| loss etkisi: Tam tasarım + SC − kontrol | SAM-IoU † | **+0.0295** | [+0.0228, +0.0362] | 6.2e-17 | 6.8e-15 | 1.1e-15 | 73 |
| loss etkisi: Tam tasarım + SC − kontrol | M2F SAM'siz zincir † | **+0.0136** | [+0.0050, +0.0224] | 7.3e-05 | 6.8e-03 | 8.7e-04 | 63 |
| loss etkisi: Tam tasarım + SC − kontrol | M2F pseudo-GT | +0.0006 | [-0.0029, +0.0041] | 2.4e-01 | 1.0e+00 |  | 54 |
| loss etkisi: Tam tasarım + SC − kontrol | FastSAM SAM'siz zincir † | -0.0013 | [-0.0155, +0.0121] | 4.8e-01 | 1.0e+00 | 9.7e-01 | 54 |
| loss etkisi: Tam tasarım + SC − kontrol | FastSAM nokta pGT | -0.0004 | [-0.0091, +0.0092] | 9.4e-01 | 1.0e+00 |  | 52 |
| loss etkisi: Tam tasarım + SC − kontrol | FastSAM en-iyi | -0.0033 | [-0.0125, +0.0054] | 6.5e-01 | 1.0e+00 |  | 52 |
| loss etkisi: Tam tasarım + SC − kontrol | PSNR / LPIPS | +0.044 dB / +0.0250 | | | | | |
| Tam tasarım + SC − Deney C baseline | SAM-IoU | **+0.0291** | [+0.0228, +0.0359] | 2.2e-16 | 2.4e-14 |  | 71 |
| Tam tasarım + SC − Deney C baseline | M2F SAM'siz zincir | +0.0064 | [-0.0021, +0.0146] | 1.5e-02 | 1.0e+00 |  | 58 |
| Tam tasarım + SC − Deney C baseline | M2F pseudo-GT | +0.0010 | [-0.0024, +0.0044] | 9.1e-01 | 1.0e+00 |  | 51 |
| Tam tasarım + SC − Deney C baseline | FastSAM SAM'siz zincir | -0.0019 | [-0.0143, +0.0105] | 9.2e-01 | 1.0e+00 |  | 52 |
| Tam tasarım + SC − Deney C baseline | FastSAM nokta pGT | +0.0056 | [-0.0036, +0.0154] | 7.6e-01 | 1.0e+00 |  | 51 |
| Tam tasarım + SC − Deney C baseline | FastSAM en-iyi | -0.0002 | [-0.0085, +0.0080] | 6.8e-01 | 1.0e+00 |  | 52 |
| Tam tasarım + SC − Deney C baseline | PSNR / LPIPS | +0.452 dB / +0.0252 | | | | | |
| Tam tasarım + SC − Deney C +SC | SAM-IoU | **-0.0195** | [-0.0263, -0.0127] | 1.9e-07 | 1.9e-05 |  | 39 |
| Tam tasarım + SC − Deney C +SC | M2F SAM'siz zincir | +0.0026 | [-0.0043, +0.0091] | 9.7e-03 | 7.7e-01 |  | 58 |
| Tam tasarım + SC − Deney C +SC | M2F pseudo-GT | +0.0007 | [-0.0019, +0.0033] | 7.3e-01 | 1.0e+00 |  | 50 |
| Tam tasarım + SC − Deney C +SC | FastSAM SAM'siz zincir | +0.0048 | [-0.0062, +0.0153] | 4.6e-02 | 1.0e+00 |  | 56 |
| Tam tasarım + SC − Deney C +SC | FastSAM nokta pGT | **+0.0126** | [+0.0044, +0.0207] | 3.8e-03 | 3.2e-01 |  | 58 |
| Tam tasarım + SC − Deney C +SC | FastSAM en-iyi | **+0.0150** | [+0.0074, +0.0225] | 9.8e-05 | 9.0e-03 |  | 59 |
| Tam tasarım + SC − Deney C +SC | PSNR / LPIPS | +0.644 dB / +0.0036 | | | | | |
| loss etkisi: Tam tasarım + SC v2 (hedef GT) − kontrol | SAM-IoU † | **+0.0219** | [+0.0154, +0.0285] | 1.1e-10 | 1.1e-08 | 1.5e-09 | 67 |
| loss etkisi: Tam tasarım + SC v2 (hedef GT) − kontrol | M2F SAM'siz zincir † | **+0.0187** | [+0.0098, +0.0282] | 2.3e-06 | 2.2e-04 | 2.9e-05 | 65 |
| loss etkisi: Tam tasarım + SC v2 (hedef GT) − kontrol | M2F pseudo-GT | +0.0025 | [-0.0012, +0.0062] | 6.3e-02 | 1.0e+00 |  | 54 |
| loss etkisi: Tam tasarım + SC v2 (hedef GT) − kontrol | FastSAM SAM'siz zincir † | +0.0065 | [-0.0070, +0.0201] | 1.5e-01 | 1.0e+00 | 4.6e-01 | 53 |
| loss etkisi: Tam tasarım + SC v2 (hedef GT) − kontrol | FastSAM nokta pGT | **-0.0103** | [-0.0196, -0.0006] | 2.1e-01 | 1.0e+00 |  | 50 |
| loss etkisi: Tam tasarım + SC v2 (hedef GT) − kontrol | FastSAM en-iyi | -0.0087 | [-0.0183, +0.0003] | 3.4e-01 | 1.0e+00 |  | 50 |
| loss etkisi: Tam tasarım + SC v2 (hedef GT) − kontrol | PSNR / LPIPS | -0.266 dB / +0.0205 | | | | | |
| Tam tasarım + SC v2 (hedef GT) − Deney C baseline | SAM-IoU | **+0.0215** | [+0.0147, +0.0281] | 2.0e-10 | 2.0e-08 |  | 69 |
| Tam tasarım + SC v2 (hedef GT) − Deney C baseline | M2F SAM'siz zincir | **+0.0116** | [+0.0041, +0.0193] | 4.6e-03 | 3.8e-01 |  | 60 |
| Tam tasarım + SC v2 (hedef GT) − Deney C baseline | M2F pseudo-GT | +0.0029 | [-0.0003, +0.0063] | 1.1e-01 | 1.0e+00 |  | 55 |
| Tam tasarım + SC v2 (hedef GT) − Deney C baseline | FastSAM SAM'siz zincir | +0.0059 | [-0.0059, +0.0170] | 2.6e-01 | 1.0e+00 |  | 53 |
| Tam tasarım + SC v2 (hedef GT) − Deney C baseline | FastSAM nokta pGT | -0.0043 | [-0.0128, +0.0040] | 1.1e-01 | 1.0e+00 |  | 46 |
| Tam tasarım + SC v2 (hedef GT) − Deney C baseline | FastSAM en-iyi | -0.0056 | [-0.0148, +0.0028] | 1.9e-01 | 1.0e+00 |  | 51 |
| Tam tasarım + SC v2 (hedef GT) − Deney C baseline | PSNR / LPIPS | +0.141 dB / +0.0206 | | | | | |
| Tam tasarım + SC v2 (hedef GT) − Deney C +SC | SAM-IoU | **-0.0270** | [-0.0341, -0.0199] | 9.3e-13 | 1.0e-10 |  | 33 |
| Tam tasarım + SC v2 (hedef GT) − Deney C +SC | M2F SAM'siz zincir | **+0.0077** | [+0.0005, +0.0151] | 1.7e-03 | 1.5e-01 |  | 58 |
| Tam tasarım + SC v2 (hedef GT) − Deney C +SC | M2F pseudo-GT | +0.0026 | [-0.0001, +0.0056] | 3.0e-02 | 1.0e+00 |  | 54 |
| Tam tasarım + SC v2 (hedef GT) − Deney C +SC | FastSAM SAM'siz zincir | **+0.0126** | [+0.0020, +0.0234] | 2.8e-03 | 2.4e-01 |  | 57 |
| Tam tasarım + SC v2 (hedef GT) − Deney C +SC | FastSAM nokta pGT | +0.0027 | [-0.0057, +0.0107] | 3.9e-01 | 1.0e+00 |  | 53 |
| Tam tasarım + SC v2 (hedef GT) − Deney C +SC | FastSAM en-iyi | **+0.0096** | [+0.0025, +0.0168] | 1.5e-02 | 1.0e+00 |  | 55 |
| Tam tasarım + SC v2 (hedef GT) − Deney C +SC | PSNR / LPIPS | +0.334 dB / -0.0009 | | | | | |
| loss etkisi: Tam tasarım + SC v2 (seed 1) − kontrol | SAM-IoU † | **+0.0101** | [+0.0025, +0.0178] | 1.6e-04 | 1.5e-02 | 1.8e-03 | 62 |
| loss etkisi: Tam tasarım + SC v2 (seed 1) − kontrol | M2F SAM'siz zincir † | **+0.0109** | [+0.0018, +0.0197] | 2.9e-02 | 1.0e+00 | 1.4e-01 | 53 |
| loss etkisi: Tam tasarım + SC v2 (seed 1) − kontrol | M2F pseudo-GT | +0.0033 | [-0.0001, +0.0068] | 9.6e-01 | 1.0e+00 |  | 48 |
| loss etkisi: Tam tasarım + SC v2 (seed 1) − kontrol | FastSAM SAM'siz zincir † | **-0.0189** | [-0.0313, -0.0069] | 2.7e-02 | 1.0e+00 | 1.4e-01 | 48 |
| loss etkisi: Tam tasarım + SC v2 (seed 1) − kontrol | FastSAM nokta pGT | **-0.0150** | [-0.0251, -0.0053] | 1.2e-02 | 9.2e-01 |  | 46 |
| loss etkisi: Tam tasarım + SC v2 (seed 1) − kontrol | FastSAM en-iyi | **-0.0243** | [-0.0335, -0.0153] | 2.3e-06 | 2.2e-04 |  | 40 |
| loss etkisi: Tam tasarım + SC v2 (seed 1) − kontrol | PSNR / LPIPS | -0.093 dB / +0.0157 | | | | | |
| Tam tasarım + SC v2 (seed 1) − Deney C baseline | SAM-IoU | **+0.0078** | [+0.0010, +0.0146] | 6.2e-03 | 4.9e-01 |  | 58 |
| Tam tasarım + SC v2 (seed 1) − Deney C baseline | M2F SAM'siz zincir | +0.0008 | [-0.0079, +0.0089] | 4.6e-01 | 1.0e+00 |  | 53 |
| Tam tasarım + SC v2 (seed 1) − Deney C baseline | M2F pseudo-GT | -0.0000 | [-0.0031, +0.0030] | 8.1e-01 | 1.0e+00 |  | 50 |
| Tam tasarım + SC v2 (seed 1) − Deney C baseline | FastSAM SAM'siz zincir | **-0.0155** | [-0.0276, -0.0027] | 2.2e-02 | 1.0e+00 |  | 45 |
| Tam tasarım + SC v2 (seed 1) − Deney C baseline | FastSAM nokta pGT | -0.0060 | [-0.0167, +0.0041] | 5.2e-02 | 1.0e+00 |  | 43 |
| Tam tasarım + SC v2 (seed 1) − Deney C baseline | FastSAM en-iyi | **-0.0195** | [-0.0291, -0.0104] | 1.7e-05 | 1.6e-03 |  | 40 |
| Tam tasarım + SC v2 (seed 1) − Deney C baseline | PSNR / LPIPS | +0.309 dB / +0.0188 | | | | | |
| Tam tasarım + SC v2 (seed 1) − Deney C +SC | SAM-IoU | **-0.0408** | [-0.0501, -0.0315] | 1.7e-17 | 1.9e-15 |  | 27 |
| Tam tasarım + SC v2 (seed 1) − Deney C +SC | M2F SAM'siz zincir | -0.0030 | [-0.0092, +0.0030] | 6.6e-01 | 1.0e+00 |  | 50 |
| Tam tasarım + SC v2 (seed 1) − Deney C +SC | M2F pseudo-GT | -0.0004 | [-0.0030, +0.0021] | 9.1e-01 | 1.0e+00 |  | 49 |
| Tam tasarım + SC v2 (seed 1) − Deney C +SC | FastSAM SAM'siz zincir | -0.0088 | [-0.0194, +0.0013] | 3.6e-01 | 1.0e+00 |  | 48 |
| Tam tasarım + SC v2 (seed 1) − Deney C +SC | FastSAM nokta pGT | +0.0010 | [-0.0063, +0.0087] | 7.0e-01 | 1.0e+00 |  | 48 |
| Tam tasarım + SC v2 (seed 1) − Deney C +SC | FastSAM en-iyi | -0.0043 | [-0.0114, +0.0031] | 1.9e-01 | 1.0e+00 |  | 45 |
| Tam tasarım + SC v2 (seed 1) − Deney C +SC | PSNR / LPIPS | +0.502 dB / -0.0028 | | | | | |
| loss etkisi: Tam tasarım + SC v2 (seed 2) − kontrol | SAM-IoU † | **+0.0224** | [+0.0154, +0.0293] | 1.9e-11 | 2.1e-09 | 3.1e-10 | 70 |
| loss etkisi: Tam tasarım + SC v2 (seed 2) − kontrol | M2F SAM'siz zincir † | **+0.0166** | [+0.0077, +0.0264] | 2.5e-04 | 2.2e-02 | 2.5e-03 | 59 |
| loss etkisi: Tam tasarım + SC v2 (seed 2) − kontrol | M2F pseudo-GT | -0.0006 | [-0.0039, +0.0028] | 8.8e-01 | 1.0e+00 |  | 51 |
| loss etkisi: Tam tasarım + SC v2 (seed 2) − kontrol | FastSAM SAM'siz zincir † | **+0.0154** | [+0.0024, +0.0278] | 5.8e-03 | 4.7e-01 | 3.5e-02 | 58 |
| loss etkisi: Tam tasarım + SC v2 (seed 2) − kontrol | FastSAM nokta pGT | **-0.0123** | [-0.0230, -0.0022] | 9.7e-02 | 1.0e+00 |  | 48 |
| loss etkisi: Tam tasarım + SC v2 (seed 2) − kontrol | FastSAM en-iyi | -0.0050 | [-0.0155, +0.0054] | 2.0e-01 | 1.0e+00 |  | 47 |
| loss etkisi: Tam tasarım + SC v2 (seed 2) − kontrol | PSNR / LPIPS | -0.178 dB / +0.0168 | | | | | |
| Tam tasarım + SC v2 (seed 2) − Deney C baseline | SAM-IoU | **+0.0237** | [+0.0166, +0.0304] | 7.4e-12 | 7.9e-10 |  | 68 |
| Tam tasarım + SC v2 (seed 2) − Deney C baseline | M2F SAM'siz zincir | +0.0031 | [-0.0048, +0.0110] | 8.1e-02 | 1.0e+00 |  | 57 |
| Tam tasarım + SC v2 (seed 2) − Deney C baseline | M2F pseudo-GT | -0.0009 | [-0.0042, +0.0025] | 4.8e-01 | 1.0e+00 |  | 51 |
| Tam tasarım + SC v2 (seed 2) − Deney C baseline | FastSAM SAM'siz zincir | **+0.0136** | [+0.0000, +0.0263] | 4.1e-02 | 1.0e+00 |  | 55 |
| Tam tasarım + SC v2 (seed 2) − Deney C baseline | FastSAM nokta pGT | -0.0029 | [-0.0131, +0.0079] | 3.5e-01 | 1.0e+00 |  | 47 |
| Tam tasarım + SC v2 (seed 2) − Deney C baseline | FastSAM en-iyi | -0.0019 | [-0.0113, +0.0082] | 6.8e-01 | 1.0e+00 |  | 52 |
| Tam tasarım + SC v2 (seed 2) − Deney C baseline | PSNR / LPIPS | +0.083 dB / +0.0221 | | | | | |
| Tam tasarım + SC v2 (seed 2) − Deney C +SC | SAM-IoU | **-0.0248** | [-0.0320, -0.0176] | 8.3e-11 | 8.6e-09 |  | 34 |
| Tam tasarım + SC v2 (seed 2) − Deney C +SC | M2F SAM'siz zincir | -0.0007 | [-0.0083, +0.0062] | 2.7e-01 | 1.0e+00 |  | 53 |
| Tam tasarım + SC v2 (seed 2) − Deney C +SC | M2F pseudo-GT | -0.0012 | [-0.0040, +0.0014] | 9.1e-01 | 1.0e+00 |  | 50 |
| Tam tasarım + SC v2 (seed 2) − Deney C +SC | FastSAM SAM'siz zincir | **+0.0203** | [+0.0098, +0.0305] | 1.1e-05 | 1.0e-03 |  | 63 |
| Tam tasarım + SC v2 (seed 2) − Deney C +SC | FastSAM nokta pGT | +0.0042 | [-0.0038, +0.0121] | 1.5e-01 | 1.0e+00 |  | 54 |
| Tam tasarım + SC v2 (seed 2) − Deney C +SC | FastSAM en-iyi | **+0.0133** | [+0.0058, +0.0213] | 5.2e-04 | 4.6e-02 |  | 58 |
| Tam tasarım + SC v2 (seed 2) − Deney C +SC | PSNR / LPIPS | +0.276 dB / +0.0005 | | | | | |
| loss etkisi: Tam tasarım + SC v3 (ızgara) − kontrol | SAM-IoU † | **+0.0242** | [+0.0174, +0.0313] | 7.5e-11 | 7.9e-09 | 1.1e-09 | 66 |
| loss etkisi: Tam tasarım + SC v3 (ızgara) − kontrol | M2F SAM'siz zincir † | **+0.0102** | [+0.0021, +0.0179] | 1.2e-03 | 1.1e-01 | 1.0e-02 | 60 |
| loss etkisi: Tam tasarım + SC v3 (ızgara) − kontrol | M2F pseudo-GT | +0.0003 | [-0.0033, +0.0037] | 1.2e-01 | 1.0e+00 |  | 53 |
| loss etkisi: Tam tasarım + SC v3 (ızgara) − kontrol | PSNR / LPIPS | -0.018 dB / +0.0116 | | | | | |
| Tam tasarım + SC v3 (ızgara) − Deney C baseline | SAM-IoU | **+0.0238** | [+0.0170, +0.0306] | 1.1e-10 | 1.1e-08 |  | 70 |
| Tam tasarım + SC v3 (ızgara) − Deney C baseline | M2F SAM'siz zincir | +0.0030 | [-0.0050, +0.0108] | 2.4e-01 | 1.0e+00 |  | 55 |
| Tam tasarım + SC v3 (ızgara) − Deney C baseline | M2F pseudo-GT | +0.0007 | [-0.0025, +0.0038] | 4.9e-01 | 1.0e+00 |  | 52 |
| Tam tasarım + SC v3 (ızgara) − Deney C baseline | PSNR / LPIPS | +0.390 dB / +0.0117 | | | | | |
| Tam tasarım + SC v3 (ızgara) − Deney C +SC | SAM-IoU | **-0.0247** | [-0.0322, -0.0173] | 9.7e-10 | 9.7e-08 |  | 34 |
| Tam tasarım + SC v3 (ızgara) − Deney C +SC | M2F SAM'siz zincir | -0.0008 | [-0.0084, +0.0066] | 3.2e-01 | 1.0e+00 |  | 52 |
| Tam tasarım + SC v3 (ızgara) − Deney C +SC | M2F pseudo-GT | +0.0003 | [-0.0025, +0.0032] | 2.3e-01 | 1.0e+00 |  | 52 |
| Tam tasarım + SC v3 (ızgara) − Deney C +SC | PSNR / LPIPS | +0.582 dB / -0.0098 | | | | | |
| loss etkisi: Tam tasarım + SC v3 (bölge) − kontrol | SAM-IoU † | **+0.0358** | [+0.0287, +0.0429] | 1.8e-18 | 2.0e-16 | 3.4e-17 | 73 |
| loss etkisi: Tam tasarım + SC v3 (bölge) − kontrol | M2F SAM'siz zincir † | **+0.0122** | [+0.0035, +0.0214] | 1.7e-03 | 1.5e-01 | 1.2e-02 | 61 |
| loss etkisi: Tam tasarım + SC v3 (bölge) − kontrol | M2F pseudo-GT | +0.0007 | [-0.0031, +0.0046] | 1.4e-01 | 1.0e+00 |  | 54 |
| loss etkisi: Tam tasarım + SC v3 (bölge) − kontrol | PSNR / LPIPS | -0.170 dB / +0.0176 | | | | | |
| Tam tasarım + SC v3 (bölge) − Deney C baseline | SAM-IoU | **+0.0354** | [+0.0283, +0.0428] | 1.1e-19 | 1.2e-17 |  | 73 |
| Tam tasarım + SC v3 (bölge) − Deney C baseline | M2F SAM'siz zincir | +0.0051 | [-0.0033, +0.0133] | 1.6e-01 | 1.0e+00 |  | 54 |
| Tam tasarım + SC v3 (bölge) − Deney C baseline | M2F pseudo-GT | +0.0011 | [-0.0026, +0.0049] | 8.9e-01 | 1.0e+00 |  | 52 |
| Tam tasarım + SC v3 (bölge) − Deney C baseline | PSNR / LPIPS | +0.238 dB / +0.0178 | | | | | |
| Tam tasarım + SC v3 (bölge) − Deney C +SC | SAM-IoU | **-0.0132** | [-0.0188, -0.0072] | 3.8e-05 | 3.5e-03 |  | 40 |
| Tam tasarım + SC v3 (bölge) − Deney C +SC | M2F SAM'siz zincir | +0.0013 | [-0.0052, +0.0080] | 4.1e-01 | 1.0e+00 |  | 51 |
| Tam tasarım + SC v3 (bölge) − Deney C +SC | M2F pseudo-GT | +0.0008 | [-0.0017, +0.0033] | 1.0e-01 | 1.0e+00 |  | 54 |
| Tam tasarım + SC v3 (bölge) − Deney C +SC | PSNR / LPIPS | +0.430 dB / -0.0038 | | | | | |
| loss etkisi (maskesiz): Maskesiz + SC v2 (hedef GT) − kontrol | SAM-IoU † | **+0.0250** | [+0.0196, +0.0307] | 1.5e-17 | 1.7e-15 | 2.8e-16 | 72 |
| loss etkisi (maskesiz): Maskesiz + SC v2 (hedef GT) − kontrol | M2F SAM'siz zincir † | **+0.0140** | [+0.0055, +0.0231] | 1.1e-03 | 9.8e-02 | 1.0e-02 | 60 |
| loss etkisi (maskesiz): Maskesiz + SC v2 (hedef GT) − kontrol | M2F pseudo-GT | +0.0002 | [-0.0033, +0.0039] | 4.2e-01 | 1.0e+00 |  | 53 |
| loss etkisi (maskesiz): Maskesiz + SC v2 (hedef GT) − kontrol | FastSAM SAM'siz zincir † | +0.0040 | [-0.0095, +0.0181] | 5.0e-01 | 1.0e+00 | 9.7e-01 | 54 |
| loss etkisi (maskesiz): Maskesiz + SC v2 (hedef GT) − kontrol | FastSAM nokta pGT | -0.0073 | [-0.0169, +0.0023] | 7.1e-01 | 1.0e+00 |  | 52 |
| loss etkisi (maskesiz): Maskesiz + SC v2 (hedef GT) − kontrol | FastSAM en-iyi | **-0.0107** | [-0.0217, -0.0004] | 4.3e-01 | 1.0e+00 |  | 52 |
| loss etkisi (maskesiz): Maskesiz + SC v2 (hedef GT) − kontrol | PSNR / LPIPS | -0.121 dB / +0.0252 | | | | | |
| maske girişi etkisi (SC altında): Tam tasarım + SC v2 (hedef GT) − Maskesiz + SC v2 (hedef GT) | SAM-IoU | -0.0021 | [-0.0054, +0.0015] | 1.6e-01 | 1.0e+00 |  | 47 |
| maske girişi etkisi (SC altında): Tam tasarım + SC v2 (hedef GT) − Maskesiz + SC v2 (hedef GT) | M2F SAM'siz zincir | -0.0007 | [-0.0059, +0.0048] | 3.3e-01 | 1.0e+00 |  | 53 |
| maske girişi etkisi (SC altında): Tam tasarım + SC v2 (hedef GT) − Maskesiz + SC v2 (hedef GT) | M2F pseudo-GT | +0.0018 | [-0.0002, +0.0040] | 1.3e-01 | 1.0e+00 |  | 55 |
| maske girişi etkisi (SC altında): Tam tasarım + SC v2 (hedef GT) − Maskesiz + SC v2 (hedef GT) | FastSAM SAM'siz zincir | +0.0003 | [-0.0090, +0.0101] | 7.3e-01 | 1.0e+00 |  | 46 |
| maske girişi etkisi (SC altında): Tam tasarım + SC v2 (hedef GT) − Maskesiz + SC v2 (hedef GT) | FastSAM nokta pGT | -0.0019 | [-0.0087, +0.0057] | 1.2e-01 | 1.0e+00 |  | 44 |
| maske girişi etkisi (SC altında): Tam tasarım + SC v2 (hedef GT) − Maskesiz + SC v2 (hedef GT) | FastSAM en-iyi | -0.0024 | [-0.0093, +0.0046] | 1.5e-01 | 1.0e+00 |  | 45 |
| maske girişi etkisi (SC altında): Tam tasarım + SC v2 (hedef GT) − Maskesiz + SC v2 (hedef GT) | PSNR / LPIPS | -0.081 dB / -0.0031 | | | | | |
| maske girişi etkisi (yalnız MSE): Tam tasarım, yalnız MSE − Maskesiz, yalnız MSE | SAM-IoU | +0.0010 | [-0.0049, +0.0072] | 8.5e-01 | 1.0e+00 |  | 48 |
| maske girişi etkisi (yalnız MSE): Tam tasarım, yalnız MSE − Maskesiz, yalnız MSE | M2F SAM'siz zincir | -0.0055 | [-0.0148, +0.0035] | 3.0e-01 | 1.0e+00 |  | 48 |
| maske girişi etkisi (yalnız MSE): Tam tasarım, yalnız MSE − Maskesiz, yalnız MSE | M2F pseudo-GT | -0.0006 | [-0.0044, +0.0033] | 9.3e-01 | 1.0e+00 |  | 52 |
| maske girişi etkisi (yalnız MSE): Tam tasarım, yalnız MSE − Maskesiz, yalnız MSE | FastSAM SAM'siz zincir | -0.0022 | [-0.0152, +0.0107] | 5.4e-01 | 1.0e+00 |  | 49 |
| maske girişi etkisi (yalnız MSE): Tam tasarım, yalnız MSE − Maskesiz, yalnız MSE | FastSAM nokta pGT | +0.0012 | [-0.0083, +0.0102] | 9.1e-01 | 1.0e+00 |  | 50 |
| maske girişi etkisi (yalnız MSE): Tam tasarım, yalnız MSE − Maskesiz, yalnız MSE | FastSAM en-iyi | -0.0043 | [-0.0155, +0.0062] | 4.2e-01 | 1.0e+00 |  | 45 |
| maske girişi etkisi (yalnız MSE): Tam tasarım, yalnız MSE − Maskesiz, yalnız MSE | PSNR / LPIPS | +0.064 dB / +0.0016 | | | | | |
