# Soru 1b — Görseller: modalite kaybı ve LoRA kurtarışının resimleri

**Amaç:** 1a'daki sayıların görsel kanıtı — SAM'in maskelerinin gri girişte nasıl
bozulduğunu, LoRA'nın nasıl topladığını göstermek. İki şerit birbirini tamamlar:

| Dosya | Ne gösterir |
|---|---|
| `kritik_vakalar_seridi_uret.py` | **Kritik vakalar (seçilmiş):** 150 görüntü taranır, gri kaybı + LoRA kazancı en büyük 8 bölge seçilir; her satırda aynı prompt için SAM@RGB / SAM@gri / SAM+LoRA(ep7)@gri maskeleri, IoU'lar başlıkta |
| `kritik_vakalar_seridi(_2.._4).png` | 4 sayfa × 8 vaka = en kötü 32 örnek (LoRA kazancına göre sıralı; sayfa 1 en dramatikler) |
| `8_region_seridi_uret.py` | **Tipik durum (seçimsiz):** ilk 20 val görüntüsünde K=8 bölgenin tamamı renk kodlu (karartılmış zemin + kontur + beyaz prompt yıldızları); başlıkta görüntü başına ortalama IoU |
| `8_region_seridi_1..8.png` | seçimsiz ilk 40 görüntü, 5'erli 8 sayfa — ortalama kaybın küçük, hasarın kuyrukta olduğunun dürüst görseli |

**Okuma notu:** seçimsiz 20'lik şerit ortalama davranışı (RGB 0.82 · gri 0.80 ·
LoRA 0.86), seçilmiş 8'lik şerit kuyruktaki çöküşleri gösterir — ikisi birlikte
"ortalama fark küçük ama hasar yoğunlaşmış, LoRA tam oraya etki ediyor" anlatısı.
