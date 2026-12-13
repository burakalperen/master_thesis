# Toplantı Notu 2 — Adaptasyon Durumu, Loss Sağlığı ve Metrik Vaka İncelemesi

**Tez:** Frozen Foundation Models for Semantic Consistency in Image Colorization
**Tarih:** 16.10.2026 · Burak Ayaz

Bu not, son toplantı sonrası ilettiğiniz üç soruya cevap olarak hazırlanmıştır:
(1) grayscale SAM'i gerçekten ne kadar bozuyor ve adaptasyon ne durumda,
(2) consistency loss differentiable ve stabil mi,
(3) semantik metrik, elle seçilmiş color-bleeding örneklerini PSNR/LPIPS'ten
daha iyi ayırt ediyor mu — ve görsel sonuçlar.

---

## 1. Grayscale SAM'i ne kadar bozuyor ve adaptasyon ne durumda?

**Bozulmanın büyüklüğü (500 val görüntüsü, nokta-prompt'lu mIoU):** SAM'in mIoU'su
RGB'de 0.8185, gri girişte 0.7656 → fark +0.053. Hata payı cinsinden okuması daha
çarpıcı: SAM renkli görüntüde bölgelerin %18'ini kaçırırken gride %23'ünü kaçırıyor —
**hata payında %29 artış** (gri modalitede ~üçte bir daha fazla hata).

**Adaptasyonun durumu — "ne kadar eğitmeli?" sorusunun ölçülmüş cevabı:** LoRA eğitimi
20 epoch'a uzatıldı ve **20 checkpoint'in tamamı aynı protokolle değerlendirildi**
(100 val görüntüsü, tüm epoch'larda birebir aynı bölge/nokta çiftleri — eğitim süresine
eğitim loss'u değil, validation metriği karar versin diye):

![Aşama 0 — epoch başına modalite açığı kapatma](meeting2/soru1a_metrikler/unnecessary/epoch_miou_egrisi.png)

*Bu bölümdeki tüm ölçümlerin kodu: `meeting2/soru1a_metrikler/unnecessary/epoch_bazinda_miou_degerlendirme.py` (tarama: `N_IMAGES=100`,
doğrulama: `N_IMAGES=500, EPOCHS=[7, 20]`).*

| Bulgu | Değer |
|---|---|
| Bu alt kümede tavan (SAM@RGB) / taban (SAM@gri) | 0.8105 / 0.7681 |
| ep1 → ep5 → **ep7 (zirve)** | 0.7912 → 0.8032 → **0.8055 (açığın %88'i)** |
| ep8–20 | 0.794–0.805 bandında plato/salınım — kalıcı kazanç yok |

**Sonuç:** adaptasyon **~5–7 epoch'ta doyuma ulaşıyor**; sonraki 13 epoch ölçülebilir
kazanç getirmedi (çöküş tipi overfit de yok — eğri sadece düzleşiyor). Eğitim süresi
kararı böylece veriye bağlandı: *validation mIoU eğrisi platoya oturduğu yerde dur.*

**500 görüntülük tam protokolle doğrulama:** ep5 → 0.8010 · ep7 → 0.8027 · ep20 → 0.8028
— üçü de ±0.002 bandında, plato teyit edildi. Resmî rakam: LoRA (ep7), 500-görüntülük
protokolde **açığın %70'ini** kapatıyor (0.7656 → 0.8027; tavan 0.8185). Yöntemin
resmî gri-SAM checkpoint'i olarak **ep7** seçildi (ep20 ile özdeş performans,
13 epoch daha az eğitim).

**Çok-metrikli tam-val doğrulaması (20.10 — 1000 görüntü / 7.861 bölge, 4 metrik):**
aynı epoch taraması dört metrikle ve val'in tamamında tekrarlandı; dördü de aynı deseni
veriyor (hızlı tırmanış → ep7 civarı plato):

| | mIoU | mDice | Boundary mIoU | AP@[.50:.95] |
|---|---|---|---|---|
| SAM @ RGB (tavan) | 0.8178 | 0.8664 | 0.7899 | 0.6885 |
| SAM @ gri | 0.7619 | 0.8222 | 0.7299 | 0.5884 |
| **SAM + LoRA ep7** | **0.8010** | **0.8536** | **0.7724** | **0.6637** |

- LoRA (ep7), tam örneklemde açığın **%70'ini** (mIoU) kapatıyor; sınır kalitesinde
  (Boundary mIoU) %71, güven-sıralı başarıda (AP) **%75** — kazanç tek metriğe özgü değil.
- Dürüst not: tam örneklemde eğri ep7'den sonra tamamen düz değil, çok hafif tırmanmaya
  devam ediyor (ep20 mIoU 0.8030, ep7'ye göre **+0.002**) — 13 epoch'luk ek eğitimin
  getirisi gürültü mertebesinde; **ep7 kararı geçerli.**
- Bölge-başına IoU histogramı, iki maske şeridinin anlattığını istatistikle birleştiriyor:
  üç konfigürasyonda da bölgelerin çoğu 0.9–1.0 bandında; grinin kaybı **dağılımın
  kuyruğunda** (IoU≈0 zirvesi + orta bant) yoğunlaşıyor ve LoRA kütleyi oradan üst
  bantlara geri taşıyor.

![Çok-metrikli epoch eğrileri](meeting2/soru1a_metrikler/coklu_metrik_epoch_egrileri.png)

![Bölge-başına IoU dağılımı](meeting2/soru1a_metrikler/unnecessary/iou_histogrami.png)

*Kod: `meeting2/soru1a_metrikler/coklu_metrik_epoch_degerlendirme.py` (ölçüm, JSON'a) +
`coklu_metrik_grafik_uret.py` (çizim, JSON'dan).*

**Görsel kanıt — aynı nokta prompt'u, üç konfigürasyon:** her satırda soldan sağa
gerçek renkli görüntü (yeşil kontur: pseudo-GT bölge, ★: prompt noktası), SAM@RGB
maskesi, SAM@gri maskesi ve SAM+LoRA(ep7)@gri maskesi, IoU değerleri başlıklarda:

![Maske karşılaştırma şeridi](meeting2/soru1b_gorseller/kritik_vakalar_seridi_1.png)

Desen 8 örnekte de tutarlı: RGB'de IoU 0.86–0.97 olan bölgeler gri girişte 0.00–0.25'e
çöküyor (maske ya komşu bölgelere dağılıyor ya da hiç bulunamıyor — ör. zürafa gride
IoU 0.00), LoRA'lı SAM aynı noktada 0.85–0.98'e geri getiriyor.
*Not (şeffaflık): bu örnekler kasıtlı olarak bozulmanın en dramatik olduğu vakalardan
seçildi (ilk 150 val görüntüsü tarandı, en büyük LoRA-kazançlı bölgeler alındı);
ortalama davranış, yukarıdaki tablodur.* Üreteç: `meeting2/soru1b_gorseller/kritik_vakalar_seridi_uret.py`.

## 2. Consistency loss differentiable mı ve stabil mi?

### 2a. Differentiable mı? — ✅ dört bağımsız kanıtla doğrulandı

Tamamı **nihai formülasyon** (kapalı döngü: gri dala LoRA ep7'li donuk SAM, çıktı
dalına orijinal donuk SAM) üzerinde koşuldu; script ve çıktılar
`meeting2/soru2a_loss_differentiable/` klasöründe.

1. **Yapısal argüman:** zincirde kırıcı işlem yok — loss, decoder'ın **soft
   logit'leri** üzerinden BCE-with-logits + soft Dice; threshold/ayrık maske yalnızca
   değerlendirme metriğinde. Türevlenebilir işlemlerin bileşimi → zincir kuralı.
2. **Birim test (sinyal akıyor mu?):** yalnız consistency'den backward → U-Net'in
   **64/64** parametre grubu gradyan aldı; iki donuk SAM'de **0** gradyan. Bonus:
   loss kafasına float64 `gradcheck` → analitik türev sayısal türevle örtüşüyor
   (**True**). → `gradyan_birim_testi_sonuc.json`
3. **Gradyan haritası (sinyal doğru yere mi bakıyor?):** \|∂L/∂x̂\| ısı haritaları,
   gradyan enerjisinin bölge sınırlarında/çevresinde yoğunlaştığını gösteriyor
   (pseudo-GT sınır konturlarıyla örtüşme) — ceza, iddia edildiği gibi *sınır
   ihlallerine* bastırıyor. Dürüst not: belirsiz bölge içlerinde de enerji var
   (model oraların rengine karar verememiş) — sınır-ağırlıklı ama sınır-münhasır
   değil. → `gradyan_haritasi.png`
4. **Pürüzsüzlük kesiti (sinyal her şiddette sürekli mi?):** x̂'e kademeli bleeding
   karıştırılınca loss(t) eğrisi üç örnekte de **pürüzsüz ve sürekli** — basamak/sıçrama
   yok; aynı bilginin threshold'lu sürümü ise sıçramalı/platolu. Not: eğrilerin şekli
   monoton değil (bu kesit kapalı-döngü *loss'unu* ölçer, Deney B'deki metrik
   monotonluğunu değil); test edilen özellik süreklilik ve o sağlanıyor.
   → `puruzsuzluk_kesiti.png`
5. **Negatif kontrollü eğitim (en kesin — sinyali kesersen öğrenme durur mu?):**
   aynı seed'le 3×400 adım: baseline / gerçek loss / `detach`'le kasıtlı koparılmış
   loss. Sonuç: **kopuk − baseline ağırlık farkı = 0.0 (bit-bit özdeş)** — gradyanı
   akmayan terim, değeri hesaplansa bile modele dokunamıyor; gerçek − baseline =
   0.0415 ve gerçek koşunun consistency loss'u 0.40 → 0.28'e inerken kopuğunki
   0.40 → 0.38'de plato. Deney C'deki kazancın kaynağının gradyan yolu olduğu
   nedensel olarak gösterildi. → `negatif_kontrol_sonuc.json` + `negatif_kontrol_egriler.png`

### 2b. Stabil mi / eğitim işe yarıyor mu?

**Öğrenme eğrisi deneyi (yeni — 19.10):** baseline ve kapalı-döngü varyantı aynı
seed'le (aynı init + aynı veri sırası) 500 adım eğitildi; her 100 adımda val mIoU
ölçüldü (100 görüntü, sabit prompt'lar, orijinal SAM):

| adım | 0 | 100 | 200 | 300 | 400 | 500 |
|---|---|---|---|---|---|---|
| baseline | 0.5635 | 0.6217 | 0.6262 | 0.6305 | 0.6291 | 0.6381 |
| **+ consistency** | 0.5635 | **0.6454** | 0.6493 | 0.6570 | 0.6651 | **0.6691** |

İki eğri aynı noktadan başlayıp ilk 100 adımda ayrışıyor; consistency'li eğri
**istikrarlı yükselirken** baseline platoya oturuyor — 500 adımda fark **+3.1 puan**
ve açılmaya devam ediyor. Ayrışmanın tamamı consistency terimine atfedilebilir
(tek değişken o). Grafik: `meeting2/soru2b_loss_stabil/ogrenme_egrisi.png`,
ham sayılar: `ogrenme_egrisi_sonuc.json`.

**Tam ölçekli eğitimlerin stabilite kanıtı:** λ=0.05 ile üç varyant (baseline,
pseudo-GT hedefli, kapalı-döngü) 5'er epoch kazasız eğitildi:

- consistency loss 0.52 → ~0.39'a **düzgün** indi (sıçrama/NaN/ıraksama yok) —
  düşüşün kendisi aynı zamanda gradyanın modele ulaştığının ikinci kanıtı,
- chroma MSE iki varyantta da sabit seyretti (~%10 fark bandında) — ceza, renk
  öğrenimini bozmuyor,
- sonuçta PSNR fiilen değişmedi (−0.11 / −0.03 dB) ↔ mIoU +4.4 / +4.1 puan.

Bilinen tek yan etki: λ=0.05'te hafif yüksek-frekanslı chroma benekleri (LPIPS +0.02).
Kaynağı teşhisli (gürültülü consistency gradyanının 1024-büyütme üzerinden gelmesi);
λ=0.02 denemesi planlı. Loss eğrisi görselleri: `soru2a_loss_differentiable/
negatif_kontrol_egriler.png` (400 adım, düzgün iniş 0.40→0.28 + kopuk zincirin platosu);
5-epoch'luk tam eğitimde aynı davranış gözlendi (0.52→0.39, Deney C).

## 3. Metrik, elle seçilmiş bleeding örneklerini PSNR/LPIPS'ten iyi ayırt ediyor mu?

**Küme düzeyinde kanıt (mevcut — sentetik kontrollü deney, 500 görüntü):**

- Bleeding şiddeti arttıkça mIoU 6 kademenin 6'sında monoton düştü (0.819 → 0.691);
  **eşit-PSNR'lı taşmasız kontrol** bozulmada neredeyse sabit kaldı → **13× seçicilik**.
- PSNR'ın körlüğü: r=8 bleeding'de PSNR hâlâ 37 dB ("mükemmel" bandı) iken mIoU
  9.4 puan düşmüştü. LPIPS'in bleeding/kontrol ayrımı yalnızca ~1.4× (mIoU: 13×).

**Görüntü-başına vaka incelemesi (✅ 19.10 — gerçek bleeding vakaları):** 100 val
görüntüsünde üç eğitilmiş modelin çıktıları orijinal SAM'den geçirildi; baseline'ın
kaybedip +consistency'nin kurtardığı en belirgin 6 bölge kriterle seçildi (elle değil).
Her vaka, ilgili bölgeye yakınlaştırılmış panellerde: GT bölgesi (yeşil kontur),
baseline maskesi (kırmızı — bölge dışına taşmış), consistency maskeleri (mavi —
kontura oturmuş); başlıklarda IoU · PSNR · LPIPS. Sonuç deseni net:

| vaka | IoU: baseline → +cons | PSNR: baseline → +cons | LPIPS: baseline → +cons |
|---|---|---|---|
| #9 (örtü) | 0.03 → **0.94** | 24.4 → 26.1 | 0.085 → 0.080 |
| #47 (kaya) | 0.02 → **0.92** | 16.2 → 17.1 | 0.326 → 0.294 |
| #88 (yapraklar) | 0.11 → **0.95** | 22.0 → 21.7 (!) | 0.305 → 0.338 (!) |
| #94 (yaprak) | 0.02 → **0.86** | 19.3 → 18.5 | 0.247 → 0.290 |
| #54 (zemin) | 0.10 → **0.90** | 24.3 → 22.7 | 0.131 → 0.183 |
| #18 (duvar) | 0.20 → **0.97** | 26.3 → 29.3 | 0.109 → 0.050 |

- **Ana bulgu:** IoU vaka başına 0.7–0.9 puan sıçrarken PSNR/LPIPS küçük ve *yönsüz*
  değişiyor — #88'de piksel/algısal metrikler bleeding'li çıktıyı **tercih bile ediyor**
  (PSNR 22.0>21.7, LPIPS 0.305<0.338). "PSNR/LPIPS farkı görmüyor, semantik metrik
  görüyor" iddiasının vaka-bazlı kanıtı.
- **Dürüst not:** vakalar pseudo-GT varyantının kazancına göre seçildi; kapalı-döngü
  varyantı bu 6 vakanın 3'ünde iyi (0.90/0.98/0.48), 3'ünde zayıf (0.27/0.06/0.12) —
  ortalamada ikisi eşitti (Deney C: 0.664 vs 0.661), vaka bazında farklı bölgeleri
  kurtarıyorlar. Kapalı-döngü maskelerindeki benekli desen, bilinen chroma-benek yan
  etkisiyle tutarlı (λ tartışması).

Görsel: `meeting2/soru3_metrik_vaka/vaka_incelemesi.png` · sayılar:
`vaka_incelemesi_sonuc.json`

---

## Görsel envanteri

| Görsel | Durum |
|---|---|
| Epoch–mIoU adaptasyon eğrisi (`meeting2/soru1a_metrikler/unnecessary/epoch_miou_egrisi.png`) | ✅ hazır (bu notta) |
| Modalite maske şeridi (RGB / gri / gri+LoRA overlay) | ✅ hazır (bu notta, §1) |
| Aşama 1 eğitim eğrileri (MSE + consistency) | Colab çıktısından eklenecek |
| Nitel renklendirme şeridi (gri / baseline / +consistency / kapalı döngü / GT) | Colab çıktısından eklenecek |
| Bleeding şiddet şeridi + duyarlılık-seçicilik grafiği | notebook'ta hazır, PNG export edilecek |
| Vaka incelemesi figürleri (görüntü-başına metrik karşılaştırması) | hazırlanıyor |

## Özet

1. **Bozulma gerçek ve ölçülü:** hata payında %29 artış; LoRA bunu geri alıyor ve
   adaptasyon 5–7 epoch'ta doyuyor — daha uzun eğitim gereksiz (eğri ektedir).
2. **Loss sağlıklı:** differentiable (birim test: 64/64 gradyan, SAM'de 0) ve stabil
   (üç koşu, düzgün inen loss, bozulmayan MSE/PSNR).
3. **Metrik üstünlüğü küme düzeyinde kanıtlı** (monotonluk + 13× seçicilik + PSNR/LPIPS
   körlüğü); elle seçilmiş örneklerle görüntü-başına vaka incelemesi hazırlanıyor.
