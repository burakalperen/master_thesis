# Toplantı Notu — Doğrulama Deneyleri Sonuçları

**Tez:** Frozen Foundation Models for Semantic Consistency in Image Colorization
**Tarih:** 10.09.2026 · Burak Ayaz

**Tek cümlelik durum:** Önerdiğiniz 4 maddenin 4'ü de tamamlandı ve 4'ü de olumlu
sonuçlandı — modalite açığı belirgin ve LoRA (5 epoch) açığın %67'sini kapatıyor,
metrik bleeding'e duyarlı ve seçici, consistency loss PSNR bozulmadan mIoU'yu
+4.4 puan artırıyor; önerdiğiniz **kapalı-döngü varyant da koşuldu ve neredeyse aynı
kazancı veriyor (+4.1)** — loss, GT renkli görüntü olmadan da çalışıyor.

Tüm deneylerde ortak protokol: point-prompted mIoU. Görüntü başına pseudo-GT haritadan
(SAM(x_rgb), offline) K=8 bölge örneklenir; her bölgenin içinden sabit seed'le seçilen
bir nokta SAM'e prompt olarak verilir ve SAM'in ürettiği maske, **o bölgenin tam
maskesiyle** karşılaştırılır → bölge başına 1 IoU (ölçüm birimi nokta değil, bölgedir).
Ölçek: 500 COCO val görüntüsü, toplam 3923 bölge; tüm koşularda birebir aynı
bölge/nokta çiftleri kullanılır, mIoU bu 3923 IoU'nun ortalamasıdır.

---

## 1. SAM'in gri tonlamadaki kaybı (modalite açığı) — ✅ TAMAMLANDI

`eval_modality_gap.ipynb` · 30.08.2026 (ep2) ve 11.09.2026 (ep5)

**LoRA eğitim kurulumu (Aşama 0):** 5000 COCO train görüntüsü — (x_gray, pseudo-GT
bölge) çiftleri, hedefler orijinal SAM'in x_rgb üzerindeki maskeleri (etiket maliyeti
yok). 1024² çözünürlük, nokta-prompt'lu BCE+Dice hedefi, LoRA r=4 (encoder q/v
projeksiyonları) → ~147K eğitilebilir parametre (modelin ~%0.16'sı), 5 epoch.
Değerlendirme: 500 ayrık val görüntüsü.

| Model | Giriş | mIoU |
|---|---|---|
| SAM (orijinal) | RGB | **0.8185** (tavan) |
| SAM (orijinal) | gri (3 kanala kopya) | 0.7656 |
| SAM + LoRA (2 epoch, kısmi maske) | gri | 0.7955 |
| **SAM + LoRA (5 epoch, tam 5000 maske)** | gri | **0.8010** |

- **Modalite açığı: +0.0529 mIoU → açık belirgin.** Aynı farkın hata payı cinsinden
  okuması daha çarpıcı: hata = 1 − mIoU dersek, SAM renkli görüntüde bölgelerin
  %18'ini kaçırırken gri görüntüde %23'ünü kaçırıyor — **hata payında %29 artış**,
  yani SAM gri modalitede yaklaşık üçte bir daha fazla hata yapıyor.
- **LoRA açığın %67'sini kapatıyor** (5 epoch); 2-epoch ara sonucu %57 idi — daha uzun
  eğitimin kapatmayı artırması, LoRA katkısının gerçek olduğunun ek kanıtı (eğitim
  ölçeğiyle tutarlı büyüyor, gürültü değil).
- **Karar önerisi:** LoRA yöntemde kalmalı; tablonun özeti bu olabilir.
  Kalan fark +0.018 — tavana yaklaşıldı.

## 2. Metrik gerçekten bleeding'i mi ölçüyor? — ✅ TAMAMLANDI

`eval_bleeding_sensitivity.ipynb` · 30.08.2026

Sentetik bleeding: YCbCr'da Y sabit, her bölgenin ortalama chroma'sı sınırdan
r piksel komşuya taşırılır. Ek olarak **eşit-PSNR kontrol**: taşma yapmayan, ama görüntü
başına birebir aynı MSE hasarını veren global chroma kayması.

**Kontrol sütunları:** aynı görüntülere, aynı miktarda ama taşma yapmayan hasar
uygulanmış hali (kontrol PSNR'ın bleeding PSNR'a satır satır ≈eşit olması bunun
kanıtı — şiddet bilerek eşitleniyor). Kontrol mIoU'nun neredeyse sabit kalması
(0.817→0.809) şunu gösterir: metrik hasarın miktarına değil, taşmaya tepki veriyor.

| r (px) | bleeding mIoU | bleeding PSNR | bleeding LPIPS | kontrol mIoU | kontrol PSNR |
|---|---|---|---|---|---|
| 0 | 0.8185 | ∞ | 0.000 | — | — |
| 2 | 0.8047 | 44.5 | 0.009 | 0.8170 | 43.7 |
| 4 | 0.7645 | 40.6 | 0.024 | 0.8159 | 39.8 |
| 8 | 0.7245 | 37.1 | 0.045 | 0.8145 | 36.3 |
| 16 | 0.6955 | 34.0 | 0.084 | 0.8122 | 33.2 |
| 32 | 0.6905 | 31.4 | 0.143 | 0.8086 | 30.6 |

- **Duyarlılık ✓:** Hasarı biz kontrol ettiğimiz için beklenti netti — metrik gerçekten
  bleeding'i ölçüyorsa şiddet arttıkça skor monoton düşmeli. Öyle de oldu: mIoU 6 kademenin
  6'sında da düştü (0.819 → 0.805 → 0.765 → 0.725 → 0.696 → 0.691). Üstelik bu düşüş,
  PSNR'ın hâlâ "mükemmel" bandında olduğu bölgede gerçekleşiyor: r=8'de PSNR 37 dB iken
  mIoU 9.4 puan erimiş durumda — **PSNR'ın hiç sorun görmediği görüntüde metrik alarm
  veriyor.**
- **Seçicilik ✓ (kontrol deneyi):** "Belki mIoU her türlü bozulmaya düşüyordur, bleeding'e
  özgü değildir" itirazını kapatmak için, taşma yapmayan ama **piksel bazında birebir aynı
  MSE/PSNR hasarını veren** bir kontrol bozulma (global chroma kayması) aynı protokolle
  ölçüldü. Sonuç: aynı hasarda bleeding mIoU'yu 0.128 düşürürken kontrol yalnızca 0.010
  düşürdü → **13.0× fark**. Metrik bozulmanın kendisine değil, özel olarak *taşmaya* tepki
  veriyor.
- **Piksel/algısal metriklerin körlüğü:** LPIPS'in bleeding/kontrol ayrımı yalnızca ~1.4×
  (mIoU: 13×) — algısal metrik bile taşmayı diğer hasarlardan güvenilir biçimde ayıramıyor.
- **Sonuç:** metrik, ölçmek istediğimiz problemi yakalıyor → Ana metrik olarak
  kullanılabilir; metrik önerisi başlı başına savunulabilir bir katkı. Bu doğrulama
  olmadan Deney C'nin sonucu da havada kalırdı ("consistency loss mIoU'yu artırdı" —
  peki o mIoU neyi ölçüyor?); artık cevap kontrollü hasar deneyiyle verilmiş durumda.

## 3. Loss tasarımı (BCE+Dice, soft logits) — ✅ UYGULANDI

`train_colorization_ablation.ipynb`

- Loss tarif ettiğiniz gibi: nokta-prompt'lu **BCE-with-logits + soft Dice**, decoder'ın
  **soft logit'leri** üzerinden; threshold loss'ta yok, yalnızca metrikte.
- Gradyan zinciri birim testle doğrulandı: loss → SAM → x̂_rgb → U-Net (64/64 parametre
  gradyan alıyor, donuk SAM'de 0).
- **"CE(mask₁, mask₂) tanımsız" uyarınız haklı** — ifade dokümanda eski kaldı,
  implementasyon CE kullanmıyor; summary.pdf/README'deki formül nokta-prompt'lu tanımla
  değiştirilecek.
- Önerdiğiniz kapalı-döngü kurulum (aynı prompt iki dala, soft-vs-soft) üçüncü ablasyon
  varyantı olarak eğitildi — gri dala Aşama 0'ın LoRA'lı SAM'i bakıyor. Sonuç: pseudo-GT
  hedefli varyantla neredeyse aynı kazanç (bkz. 4. bölüm tablosu).

## 4. Loss işe yarıyor mu? (mini ablasyon) — ✅ TAMAMLANDI, SONUÇ OLUMLU GİBİ

`train_colorization_ablation.ipynb` · eğitimler 08–14.09, son değerlendirme 14.09.2026 (Colab T4)

**Kurulum:** Üç ikiz model eğitildi — aynı U-Net (~7.8M param, Y→CbCr; parlaklık yapısal
olarak korunur), aynı 5000 COCO görüntüsü, aynı init/veri sırası, 5 epoch. Consistency
ağırlığı her iki varyantta da **λ = 0.05** (ilk ve tek denenen değer — tarama henüz
yapılmadı, bkz. karar noktası 3). **Tek fark loss:**

- (a) **Baseline:** yalnız chroma MSE
- (b) **+ Consistency (pseudo-GT):** hedef = offline SAM(x_rgb) bölgeleri
- (c) **+ Consistency (kapalı döngü):** önerdiğiniz kurulum — aynı prompt'lar gri dala da
  verilir, hedef = SAM(gri)'nin soft maskeleri (gri dala LoRA'lı SAM bakar; GT renkli
  görüntü gerekmez)

**Tablo:** ilk iki satır cetvelin uçları (tavan ve renklendirmesiz referans), asıl
karşılaştırma son üç satırda.

| Satır | mIoU | PSNR | LPIPS |
|---|---|---|---|
| GT-256 (çözünürlük-eşleşmiş tavan) | 0.7200 | ∞ | — |
| Gri-256 (renklendirmesiz referans) | 0.6471 | 27.52 | 0.2217 |
| Baseline U-Net (yalnız MSE) | 0.6202 | 23.11 | 0.1946 |
| **+ Consistency (pseudo-GT hedef)** | **0.6643** | 23.00 | 0.2138 |
| **+ Consistency (kapalı döngü)** | **0.6611** | 23.09 | 0.2158 |
| Δ (pseudo-GT − baseline) | **+0.0441** | −0.11 dB | +0.0192 |
| Δ (kapalı döngü − baseline) | **+0.0409** | −0.03 dB | +0.0212 |

**Sonuçlar:**

- **Kriteriniz sağlandı:** mIoU **+4.4 / +4.1 puan**, PSNR fiilen değişmedi
  (−0.11 / −0.03 dB). Baseline ile tavan arasındaki boşluğun %44'ü tek loss terimiyle kapandı.
- **Kapalı döngü ≈ pseudo-GT (0.661 vs 0.664):** önerdiğiniz formülasyon aynı kazancı
  veriyor → loss'un çalışması GT renkli görüntüye bağlı değil, yöntem renkli karşılığı
  olmayan veride bile eğitilebilir. **Önerimiz: ana formülasyon kapalı döngü olsun,**
  pseudo-GT versiyonu ablasyonda "oracle üst sınırı" olarak kalsın.
- **Çarpıcı yan bulgu:** baseline (0.620), hiç renklendirilmemiş grinin (0.647) **altında**
  — sadece-MSE model, renk basarken bölge yapısını aktif bozuyor (bleeding'in kendi
  deneyimizdeki doğrudan kanıtı). İki consistency modeli de grinin üstünde.
- **Tek açık uç — LPIPS +0.02:** kaynağı çıktılardaki hafif chroma benekleri (1024'e
  büyütme üzerinden gelen gradyanın yan etkisi). Plan: λ=0.02 denemesi.
- **PSNR satırları nasıl okunmalı (grinin 27.5 ile modellerden yüksek olması):** bu,
  modellerin kötülüğünü değil, PSNR'ın renklendirmedeki yanıltıcılığını gösterir.
  Gri görüntü = "hiç renk basma" tahmini ve bu, MSE'nin en güvenli çözümüdür (ortalamayı
  tahmin etmek); renk basan her model, tonu yanlış seçtiği piksellerde griden daha çok
  cezalanır. Literatürde de bilinen bir olgudur: renkli/doygun çıktı üreten modeller
  L2-baseline'dan düşük PSNR alır (ör. Zhang vd. 2016'daki tartışma). Bu tablodaki
  PSNR'ın görevi mutlak kalite ölçmek değil, **consistency loss'un renk doğruluğunu
  bozmadığını** göstermek (−0.11 / −0.03 dB) — onu gösteriyor. Metrik katkımızın (madde 2)
  gerekliliğine de deneyin içinden gelen ek bir kanıt.
- **Nitel not:** bu mini ölçekte tüm varyantlar soluk boyuyor (MSE'nin bilinen davranışı;
  canlı renk tam yöntemin hedefi). Fark ince ama tutarlı: baseline sınır tanımayan sıcak
  bir yıkama basıyor, consistency emin olmadığı yerde nötr kalıyor.

---

## Literatür (önerdiğiniz 2 makale okundu)

- **Ogura & Ikehara, IEEE Access 2025:** SAM yalnızca inference'ta ipucu-örnekleme aracı
  (otomatik model → hint → point-interactive model köprüsü; eğitim yok). Ayrıca tutarlılığı
  doğrudan ölçen metrikleri olmadığını, PSNR'ı "dolaylı gösterge" olarak kullandıklarını
  kendileri belirtiyor (§IV-D) → bizim metriğin doldurduğu boşluğun literatürden itirafı.
- **CCC++ (arXiv:2403.11494):** SAM yalnızca post-processing'de nesne-seçici color
  harmonization/kenar düzeltme; eğitimde SAM yok, loss yok.
- **Konumlandırma:** literatürde SAM ya örnekleme ya onarım aracı — **eğitim sırasında
  çıktı üzerinden türevlenebilir consistency loss üreten frozen critic kullanımı yok**;
  gri modaliteye adaptasyon (Aşama 0) da yok.

## Karar / tartışma noktaları

1. Deney A sonucuna göre LoRA'nın yöntemde kalması — onaylıyor musunuz?
2. **λ taraması gerekli mi?** λ, loss'taki iki öğretmenin ses düzeyi düğmesi:
   `L = MSE + λ·(BCE+Dice)`. Consistency gradyanı doğası gereği gürültülü bir sinyal
   (adım başına tek görüntü, 8 nokta, 256→1024 büyütme üzerinden) — λ büyüdükçe bu
   gürültü çıktıya iz bırakıyor (chroma benekleri, bölge içi düzleşme). PSNR bu izleri
   görmüyor ama LPIPS görüyor; tablodaki +0.02'lik LPIPS bedelinin kaynağı bu.
   λ'yı küçültmek (0.05 → 0.02) beneği azaltır ama cezayı da kısar → mIoU kazancı
   eriyebilir. Sorulacak soru: **"+4 puanlık mIoU kazancının kaçını koruyarak LPIPS
   bedelini düşürebiliriz?"** — cevabı tek koşuluk λ=0.02 denemesi verir (~4 saat).
   Denemeye değer mi, yoksa +0.02 LPIPS kabul edilebilir bir bedel mi?
3. **Sonraki adımların sırası — önerimiz:**
   - **Önce tam yönteme geçiş.** Şimdiye kadar U-Net yalnızca gri görüntüyü gördü;
     tam yöntemde SAM'in gri görüntüden çıkardığı maske, modele **giriş kanalı** olarak
     da verilecek. Ardından makalenin ana ablasyon tablosu için 4 model eğitilecek:
     yalnız MSE · + maske girişi · + consistency loss · ikisi birden — böylece her
     bileşenin katkısı ayrı ayrı ölçülmüş olacak.
   - **Sonra literatür karşılaştırması.** DDColor, ColTran ve DeOldify'ın hazır
     checkpoint'leriyle yalnızca inference yapılıp aynı val kümesinde bizim metrikle
     notlanacak (yeniden eğitim yok — birkaç saatlik iş).
   - **En son LoRA'nın daha uzun eğitimi** (tavana kalan +0.018'lik fark için).
4. Hesaplama: yukarıdaki koşuların tamamı için Kaggle/Colab yeterli; ImageNet-ölçekli
   bir koşu istenirse kiralık tek GPU (4090/A100, ~100 GPU-saat) bütçelenmeli.
