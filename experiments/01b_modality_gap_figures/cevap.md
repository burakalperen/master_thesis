# Grayscale görüntülerde SAM ne kadar bozuluyor? — Görseller

Gri giriş mIoU'yu 0.819 → 0.766'ya düşürüyor (hata payı %18 → %23, göreli %29 artış).
Kayıp her bölgeye yayılmıyor — renk ipucu olmadan ayrışmayan bölgelerde yoğunlaşıyor;
LoRA (ep7) açığın **%70'ini** kapatıyor. Aşağıdaki üç görsel seti bu cümlenin kanıtı.

**Kritik vakalar şeridi** (`kritik_vakalar_seridi_1..4.png` — 4 sayfa × 8 = 32 vaka,
150 görüntüden kriterle seçildi, sayfa 1 en dramatikler): grinin verebileceği hasarın büyüteci — maske ya komşuya dağılıyor ya nesne hiç bulunamıyor; LoRA bu uç vakaların çoğunu kurtarıyor.

**8-region şeridi** (`8_region_seridi_1..8.png` — seçimsiz ilk 40 görüntü, görüntü
başına ölçüm protokolündeki 8 bölgenin tamamı renk kodlu, başlıkta ortalama IoU):
tipik görüntüde RGB ≈ gri (0.82 / 0.80), LoRA 0.86. **Yorum:** dürüstlük görseli —
ortalama fark küçük; kritik şeritteki çöküşler istisna, yani **hasar kuyrukta** ve
ortalama kazanç birkaç büyük kurtarıştan geliyor.

**Neden K=8 bölge, hepsi değil?** Protokol SAM makalesindeki nokta-prompt'lu ölçüm:
aynı nokta üç modele verilip cevaplar bire bir karşılaştırılıyor (maske
eşleştirme/eşik gürültüsü katar). 1000 görüntü × 8 = 7.861 bölge — val'deki 27.613
bölgenin %28'i; istatistiksel olarak yeterli.

**Planlanan sağlamlık kontrolü:** aynı ölçüm tüm bölgelerle tekrarlanacak (maliyeti
düşük); beklenti sıralamanın ve kapanma oranının korunması. K=8 ana metrik kalır,
tam ölçüm ek olur.

**IoU-düşüş haritası** (`iou_dusus_haritasi(_2).png` — 2 sayfa, hasarı en yüksek 12
görüntü, TÜM bölgeleriyle): her bölge gri girişteki IoU kaybına göre renklenir
(kırmızı = çöküş, şeffaf = hasarsız, mavi = LoRA ile RGB'den bile iyi); yanında
LoRA-sonrası kalan hasar paneli. **Yorum:** hasar azınlık bölgede ve beklenen tipte
(gri koyun, çit — renk ipucu olmadan ayrışmayanlar); LoRA çoğunu kurtarıyor,
dirençli kalan bölgeler kalan %30'luk açığın adresi.

## LoRA eğitimi — planlanan / devam eden denemeler (Colab T4, `notebooks/04_sam_lora_variants.ipynb`)

Mevcut resmî checkpoint (ep7, r=4, sabit LR) açığın %70'ini kapatıyor; kalan %30 için
sıralı deneme planı — her adım tek değişiklik grubu, karar cetveli epoch-sonu val mIoU,
her deneme kendi `RUN_TAG` serisi + `history.json` kaydıyla:

| # | RUN_TAG | Değişiklik | Durum |
|---|---|---|---|
| 1 | `gray_lr` | LR 1e-4 sabit → **2e-4 + warmup + cosine** | 🔄 Colab'da koşuyor |
| 2 | `gray_sinyal` | + K_REGIONS 8→12, ACCUM 2→4 | sırada |
| 3 | `gray_r8` | + LoRA rank 4→8 | sırada |
| 4 | `gray_aug` | + yatay çevirme + gri gamma/kontrast jitter | sırada |
| 5 | ops. | k-LoRA / rank 16 | 3-4 kazandırırsa |

Altyapı iyileştirmeleri hepsinde açık: veri /content'e kopyalı (Drive IO), epoch sonu
60-görüntülük mini val-mIoU (en iyi epoch'u eğri seçer), her epoch Drive'a checkpoint +
history. Kazanan denemenin en iyi epoch'u, tam protokolle (1000 görüntü, 4 metrik —
`experiments/01_modality_gap/`) doğrulanıp ep7 ile karşılaştırılacak; geçerse resmî checkpoint
güncellenir.
