# Consistency loss differentiable mı? — Evet, 4 kanıt

Soru: gradyan `loss → SAM → x̂_rgb → U-Net` zincirinden gerçekten akıyor mu?
Risk: threshold'lu maske kullanılsaydı gradyan ölür, consistency terimi süs olurdu.
Bizim kurulumda loss soft-logit BCE+Dice; zincirde threshold yok, hedef maske
(gri daldan mask₁) `no_grad` ile sabit. Dört bağımsız kanıt:

**1. Birim test** (`gradyan_birim_testi.py` → `_sonuc.json`): tek backward sonrası
U-Net'in 64/64 parametre tensöründe grad ≠ 0; SAM'in tüm parametrelerinde grad = 0
(donuk kaldığının kanıtı); float64 mikro-gradcheck geçti.

**2. Gradyan haritası** (`gradyan_haritasi.png`): loss'tan x̂_rgb'ye dönen gradyanın
görüntü üzerindeki dağılımı. Gradyan bölge sınırlarında yoğunlaşıyor — loss modele
"nerede düzelt" sinyalini anlamlı yerden veriyor, gürültü değil.

**3. Pürüzsüzlük kesiti** (`puruzsuzluk_kesiti.png`): tek piksel değeri taranırken
loss'un seyri — soft versiyonda pürüzsüz eğri, threshold'lu versiyonda basamaklar
(gradyansız düzlükler). Soft-logit seçiminin görsel gerekçesi.

**4. Negatif kontrollü eğitim — en kesin kanıt** (`negatif_kontrol_egitimi.py` →
`negatif_kontrol_egriler.png`, `_sonuc.json`): aynı eğitim üç kez — baseline,
consistency `detach()` edilmiş (gradyan kasten koparılmış) ve gerçek consistency.
Kopuk koşunun ağırlıkları baseline ile **bit-bit özdeş** (max|Δw| = 0.0); gerçek
loss ile fark 0.0415. Ağırlıkları oynatan şey gerçekten consistency gradyanı.

**Sonuç:** gradyan akıyor; SAM donuk, yalnızca U-Net öğreniyor — tasarım
amaçlandığı gibi çalışıyor. Devamı soru 2b: "akıyorsa işe yarıyor mu" (+3.1 puan).
