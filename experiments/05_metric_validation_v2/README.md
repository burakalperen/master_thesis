# Meeting 4 — genişletilmiş metrik doğrulaması (2AFC v2)

Hedef: semantic consistency skorunun (SAM mIoU) taşmaya özgüllüğünü, daha fazla
taşma üreteci ve daha fazla taşmasız kontrolle, çapraz doz-eşlemeli 2AFC'de
PSNR/LPIPS/CDR'a karşı sınamak. Halka (synth_bleed) üreteci bu turda iptal.

## Adım 0 — bozulma kataloğu (gözle eleme)  ✅
`bozulma_katalogu_uret.py` → `bozulma_katalogu.png` + `bozulma_katalogu_sonuc.json`

5 görüntü × 8 panel (val #22 mont, #27 sokak, #17 uçak, #15 balon, #19 koyun); her görüntüde referans doz = chroma altörnekleme ×16'nın MSE'si,
diğer 6 varyant ikili aramayla aynı PSNR'a eşlenmiş (hiçbiri tavana takılmadı).

| kol | yöntem | not |
|---|---|---|
| taşma | color diffusion (Cb/Cr Gaussian, KADID-10k #4 ailesi) | σ≈9–20; ×16 ile gözle neredeyse aynı |
| taşma | chroma altörnekleme ×16 (referans) | gerçek model mekanizması |
| taşma | chromatic aberration (Cb +d / Cr −d px, TID2013 #18 ailesi) | d=4–8 px; eş-PSNR'da hafif |
| kontrol | iç-bölge kayması (erode 25+15 px, feather 15) | sınıra dokunmaz; şu an hep magenta yönlü → rastgele yön yapılacak |
| kontrol | global chroma kayması (KADID color shift) | δ≈0.01–0.03, gözle hafif |
| kontrol | ton döndürme (ab düzleminde izometri) | 12–32°; en doğal görünen kontrol |
| kontrol | doygunluk artırma | ×1.2–1.6; zayıf kontrol (LPIPS en düşük) |

Gözle eleme: **bekleniyor** (kullanıcı). Sonraki adım: seçilen üreteçlerle
genişletilmiş 2AFC ölçüm script'i (N=300 pilot → 1000), eşleme ölçekleri
PSNR (tüm hücreler) + LPIPS/CDR (çapraz sağlama, tek hücre) + mIoU (100'lük alt küme).

Üreteç/yardımcı kodlar `../experiments/04_metric_case_study/` modüllerinden yüklenir
(`sentetik_bleeding_gorseli_uret.py`, `cdr_ve_coklu_kontrol_degerlendirme.py`).
