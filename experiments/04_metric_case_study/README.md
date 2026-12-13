# Soru 3 — Vaka incelemesi: "metrik, elle seçilmiş bleeding örneklerini PSNR/LPIPS'ten iyi ayırt ediyor mu?"

**Amaç:** Deney B'nin küme-düzeyi kanıtını (13× seçicilik) vaka düzeyine indirmek —
GERÇEK bleeding örneklerinde (modellerimizin kendi çıktıları) PSNR/LPIPS fark
görmezken semantik metriğin farkı sayı + görüntüyle göstermesi.

| Dosya | Ne yapar |
|---|---|
| `vaka_incelemesi_uret.py` | **(koşuldu, 19.10.2026 — sonuç olumlu)** 100 val görüntüsünde 3 U-Net çıktısı SAM'den geçirilir; baseline'ın kaybedip +consistency'nin kurtardığı en belirgin 6 bölge seçilir (kriterle — cherry-pick değil). Her vaka 5 panel: GT tam kare (+zoom çerçevesi) · GT yakın plan · baseline/+cons/kapalı-döngü çıktıları **ilgili bölgeye yakınlaştırılmış**, SAM maskesi karartılmış zemin+dolgu+konturla. Başlıklarda IoU · PSNR · LPIPS |
| `vaka_incelemesi.png` | 6 vakalık şerit — IoU 0.02-0.20 → 0.86-0.97, PSNR/LPIPS ≈ sabit (hatta #88'de bleeding lehine) |
| `vaka_incelemesi_sonuc.json` | vaka başına üç modelin IoU/PSNR/LPIPS değerleri |

**Beklenen desen:** PSNR/LPIPS üç çıktıda ≈eşit; IoU baseline'da düşük (kırmızı
dağılmış maske), consistency'lerde yüksek (mavi toplu maske) → piksel/algısal
metriklerin görmediği farkı semantik metrik hem sayıyla hem gözle gösterir.
Metrik tarafsızlığı: maskeler orijinal SAM ile (LoRA değerlendirmede kullanılmaz).
