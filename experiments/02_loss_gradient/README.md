# Soru 2a — "Consistency loss differentiable mı?"

**Amaç:** Kapalı-döngü consistency loss'un gradyan zincirinin
(loss → SAM → x_rgb_pred → U-Net) sağlam olduğunu, yapısal argümanın ötesinde
deneysel olarak göstermek. Dört kanıt, dört ayrı soruya cevap verir — tamamı
nihai formülasyon (kapalı döngü: gri dala LoRA ep7'li donuk SAM, çıktı dalına
orijinal donuk SAM) üzerinde koşar.

| # | Dosya | Sorusu | Yöntem | Süre |
|---|---|---|---|---|
| 1 | `gradyan_birim_testi.py` | Sinyal akıyor mu? | Yalnız consistency'den backward → U-Net 64/64 parametre gradyan almalı, iki SAM'de 0 olmalı; bonus: BCE+Dice kafasına float64 mikro-gradcheck | ~3 dk |
| 2 | `gradyan_haritasi_uret.py` | Sinyal doğru yere mi bakıyor? | \|∂L/∂x̂\| ısı haritası + pseudo-GT bölge sınırları üst üste — beklenen: gradyan enerjisi sınırlarda yoğunlaşır | ~8–10 dk |
| 3 | `puruzsuzluk_kesiti_uret.py` | Sinyal her şiddette kesintisiz mi? | x(t)=(1−t)·x̂+t·bleed(x̂), 25 adımda loss(t) eğrisi; karşılaştırma için threshold'lu sürüm de çizilir (soft=rampa, hard=basamak beklenir) | ~3–4 dk |
| 4 | `negatif_kontrol_egitimi.py` | Sinyali kesersen öğrenme durur mu? (en kesin) | Aynı seed'le 3×400 adımlık mini eğitim: baseline / gerçek / detach'le KOPARILMIŞ loss. Beklenen: kopuk ≡ baseline (max\|Δw\|≈0), gerçek ayrışır + cons loss düşer | ~40–50 dk |

Durum: **dördü de koşuldu (19.10.2026), dördü de olumlu.** Özet:
64/64 gradyan + SAM'lerde 0 + gradcheck True · gradyan sınırlarda yoğun ·
soft loss pürüzsüz (threshold'lu sürüm sıçramalı) · kopuk zincir ≡ baseline
(max|Δw| = 0.0, bit-bit) vs gerçek zincir ayrışıyor (0.0415) ve öğreniyor
(cons 0.40→0.28; kopukta 0.40→0.38 plato).
Çıktılar (JSON/PNG) bu klasöre yazılır. Daha önceki ad-hoc birim test (07.09,
pseudo-GT varyantı, 64/64 ✓) docs/meetings/meeting1_2026-09-10.md §3'te — buradaki #1 onun kapalı-döngülü,
tekrarlanabilir hali.
