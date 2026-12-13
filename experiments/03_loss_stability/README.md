# Soru 2b — "Consistency loss stabil mi?"

**Amaç:** Cezanın eğitimi raydan çıkarmadığını (NaN/patlama/ıraksama yok,
renk öğrenimi bozulmuyor) göstermek.

## Eldeki kanıtlar
- **Loss eğrileri (`loss_egrileri.png`, 04.11.2026):** `ogrenme_egrisi_sonuc.json`'daki
  adım-bazı kayıtlardan çizildi (`loss_egrileri_ciz.py`, SAM'siz). Sol: consistency
  loss 500 adımda 0.40 → 0.28, NaN/patlama yok. Sağ: chroma MSE baseline vs
  +consistency aynı bantta iniyor (ceza renk öğrenimini boğmuyor; küçük sabit
  fark λ·cons'un beklenen kirası).
- **Eğitim eğrileri (Deney C, 5 epoch):** consistency loss
  0.52 → ~0.39 düzgün iniş; chroma MSE ~%10 bandında sabit; üç varyant
  (baseline / pseudo-GT / kapalı döngü) 5'er epoch kazasız. Görsel Colab
  çıktısından eklenecek: `asama1_egitim_egrileri.png`  ← **(eklenecek)**
- **Sonuç tablosu:** PSNR fiilen değişmedi (−0.11 / −0.03 dB) → ceza renk
  doğruluğunu bozmuyor (docs/meetings/meeting2_2026-10-16.md §2 ve toplantı-1 notu §4).
- **Çapraz referans:** `../02_loss_gradient/negatif_kontrol_egitimi.py`
  çıktısındaki consistency eğrileri (400 adım, düzgün iniş) stabiliteye de kanıttır.

## Ana deney: öğrenme eğrisi — "eğitim işe yarıyor mu?"
`ogrenme_egrisi_uret.py` **(koşuldu, 19.10.2026 — sonuç olumlu):**
baseline ve kapalı-döngü varyantı aynı seed'le 500 adım eğitilir; her 100 adımda
val mIoU ölçülür (100 görüntü, sabit prompt'lar, orijinal SAM). **Sonuç:** iki eğri aynı noktadan (0.5635) başladı; consistency'li eğri
istikrarlı yükselip 0.6691'e çıktı, baseline 0.6381'de platolaştı —
500 adımda fark **+3.1 puan** ve açılıyor. Çıktılar: `ogrenme_egrisi.png` +
`ogrenme_egrisi_sonuc.json` (grafik JSON'dan yeniden üretilebilir).

## Olası ekler (henüz yapılmadı, gerekirse)
- Gradyan norm istatistiği: ‖∇consistency‖ / ‖∇MSE‖ oranı (λ ölçeğinin gerekçesi)
- λ duyarlılığı: λ=0.02 koşusu (LPIPS ucuyla birlikte, ayrı karar noktası)
