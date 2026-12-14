# PROGRESS.md

Projenin ilerleme takip dosyası. Bir madde tamamlandığında `- [ ]` → `- [x]` yapılır ve
gerekirse yanına kısa bir not / tarih eklenir.

## Yapılanlar

- [x] Literatür taraması ve araştırma raporu (`docs/background/Deep Learning Image Colorization_detailed.pdf`)
- [x] Yöntemin tasarımı: SAM tabanlı semantik tutarlılık loss'u + LoRA fine-tuning fikri
- [x] Sunum hazırlanması (`docs/background/Deep Learning Image Colorization_sunum.pdf`)
- [x] COCO 2017 veri setinin indirilmesi (`raw_dataset/train2017/`, `raw_dataset/val2017/`)
- [x] Dosya yapısının düzenlenmesi (`raw_dataset/`, `dataset/`, `docs/background/` klasörleri)
- [x] SAM ViT-B checkpoint'inin indirilmesi (`sam_vit_b_01ec64.pth`)
- [x] Veri hazırlama notebook'unun oluşturulması (`notebooks/01_prepare_dataset.ipynb`)
- [x] Pseudo-GT maske çıkarım notebook'unun oluşturulması (`notebooks/02_sam_pseudo_gt_masks.ipynb`)
- [x] Eğitim notebook'unun oluşturulması (`notebooks/03_sam_lora_finetune.ipynb`)
- [x] Proje dokümantasyonu (`README.md`, `CLAUDE.md`, `PROGRESS.md`)

## Yapılacaklar

### Aşama 0 — SAM LoRA Fine-Tuning
- [x] COCO'dan (x_rgb, x_gray) çiftlerinin üretilmesi (5000 train / 1000 val — `notebooks/01_prepare_dataset.ipynb`)
- [x] x_rgb üzerinden pseudo-GT SAM maskelerinin çıkarılması (val: 1000/1000, train: 5000/5000 — 2026-09-07 doğrulandı)
- [x] SAM image encoder'ına LoRA enjeksiyonu (q_proj, v_proj; r=4–8) — `notebooks/03_sam_lora_finetune.ipynb` bölüm 3 (2026-08-04)
- [x] Hizalama kaybıyla (BCE + Dice) fine-tuning — `notebooks/03_sam_lora_finetune.ipynb` ile 20 epoch koşuldu (17.08–28.09.2026); **resmî checkpoint ep7** (`checkpoints/sam_lora_gray_epoch7.pth`, mIoU 0.8010 @1000 val)
- [x] Değerlendirme: SAM(x_gray) vs SAM(x_rgb) — 1000 val / 4 metrik (`experiments/01_modality_gap/coklu_metrik_epoch_degerlendirme.py`), ayrıntı Notlar
- [ ] LoRA iyileştirme serisi (`notebooks/04_sam_lora_variants.ipynb`, kayıt: `docs/lora_training_log.txt`): gray_lr / gray_sinyal / gray_r8 / gray_aug 10'ar epoch koşuldu, **resmî protokol ölçümleri YAPILMADI**; mini val'de hiçbiri ep7'yi belirgin geçmiyor (≈0.803 vs 0.8055). Ölçüm yapılıp geçen yoksa ep7 kalır.

### Doğrulama Deneyleri (hoca geri bildirimi, 2026-08-29 — Aşama 1'den önce)
- [x] **Deney A — Modalite açığı ölçümü:** `notebooks/05_eval_modality_gap.ipynb` ile koşuldu
  (2026-08-30). Sonuç: açık belirgin (+0.053 mIoU), 2-epoch LoRA açığın %57'sini
  kapatıyor → **LoRA yöntemde kalıyor** (ayrıntı: Notlar).
- [x] **Deney B — Metrik validasyonu:** `notebooks/06_eval_bleeding_sensitivity.ipynb` tam koşusu
  tamamlandı (500 görüntü × 6 bleeding + 5 kontrol kademesi). Sonuç: mIoU her kademede
  monoton düşüyor (0.8185 → 0.6905), eşit-PSNR'lı taşmasız kontrolde ise neredeyse sabit
  (0.8170 → 0.8086) — r=32'de duyarlılık farkı **13.0x**. Metrik bleeding'e hem duyarlı
  hem seçici; hocanın istediği doğrulama sağlandı (ayrıntılı tablo: Notlar).
- [x] **Deney C — Loss validasyonu (mini ablasyon):** `notebooks/08_colorization_ablation.ipynb`
  ile koşuldu (eğitim 08–09.09, değerlendirme 10.09.2026, Colab T4). **Sonuç olumlu:**
  ΔmIoU **+0.041** (0.622 → 0.663), ΔPSNR −0.20 dB (ihmal edilebilir), ΔLPIPS +0.023
  (tek dikkat noktası). Baseline'ın mIoU'su gri referansın ALTINDA (0.622 < 0.647) —
  sadece-MSE modelin bölge yapısını aktif bozduğunun kanıtı. Ayrıntı: Notlar.
  Açık işler: nitel şerit incelemesi + λ taraması (0.02/0.05/0.1, LPIPS bedeli için).
- [ ] Literatüre CCC++ ve Ogura–Ikehara eklenmesi; novelty konumlandırması
- [ ] **Novelty yeniden konumlandırma (19.11.2026 literatür taraması):** README / summary.pdf /
  CLAUDE.md'deki "literatürde frozen critic yok" ve "bleeding metriği" ifadeleri düzeltilecek;
  üç emsal (sketch colorization 2023, FSCM 2026, PLOS ONE 2021) related work'e eklenecek.
  Ayrıntı ve savunulacak dört katkı: Notlar → "Novelty konumlandırması".
- [ ] **LoRA'sız kapalı döngü ablasyonu (Katkı 1'in gerekliliği):** kapalı döngü eğitimini gri
  dala LoRA'lı SAM (ep7) yerine ORİJİNAL SAM koyarak tekrarla; λ, seed, veri, çıktı dalı
  (orijinal SAM) aynı. LoRA'lı dal daha yüksek mIoU kazancı verirse Aşama 0 yöntemde
  savunulur; aynı kazancı verirse Aşama 0 yöntemden çıkar, yalnızca analiz olarak kalır
  (hocanın 29.08 uyarısı). Segmentasyonsuz koşu zaten var (Deney C yalnız-MSE baseline).
  Tek eğitim koşusu, ~4 saat T4.
- [ ] Döngüsellik itirazı için metriği bağımsız segmentörle de raporla (SAM2 / HQ-SAM / Mask2Former)
  + FID / HI-FID / colorfulness'ta gerileme olmadığını göster.
- [ ] İnsan 2AFC / MOS çalışması (≈30 kişi × 40–60 çift; baseline / +consistency / DDColor / Zhang
  çıktıları) → metriklerin insanla SRCC'si. Metrik iddiasını ve "loss bleeding'i azaltıyor" iddiasını
  aynı deneyle kapatır.
- [ ] Consistency loss'u DDColor'a plug-in olarak ekleyip fine-tune (toy-setting itirazına cevap).
  (post-hoc düzeltme/sampling aracı değil, eğitim içi differentiable frozen critic)
  — Ogura–Ikehara tam metni okundu (2026-09-07): "Consistent Fully Automatic Image
  Colorization...", IEEE Access 2025, DOI 10.1109/ACCESS.2025.3646876. Eğitimsiz köprü:
  otomatik model (DDColor vb.) hint üreteci + point-interactive model (iReWindColor) hint
  yayıcı; SAM yalnızca inference'ta segment-tabanlı hint örnekleme aracı. Bizden farkı:
  SAM'de eğitim/loss/gradyan yok. İşimize yarayan iki nokta: (1) SOTA otomatik modellerin
  bleeding/tutarsızlık zafiyetini belgeliyor (T3 desteği); (2) tutarlılığı doğrudan ölçen
  metrikleri yok, PSNR'ı "dolaylı gösterge" olarak kullanmak zorunda kalıyorlar (§IV-D) —
  bizim mIoU metriğinin doldurduğu boşluğun literatürden itirafı. CCC++ satırı hâlâ eksik.
- [ ] Sonuçlarla hocayla online toplantı (1–2 hafta hedefi)
- [ ] **Hoca geri bildirimi (10.09.2026):** `CE(mask₁, mask₂)` SAM maskeleri için
  tanımsız — dokümandaki loss formülü, implementasyondaki nokta-prompt'lu BCE+Dice
  tanımıyla değiştirilecek (summary.pdf + README + CLAUDE.md). İmplementasyon zaten
  uyumlu (Deney C); tek sapma referans dalın canlı SAM(x_gray) yerine offline pseudo-GT
  olması — kapalı-döngü soft-vs-soft varyant tam yöntemde ablasyon adayı.

### Toplantı 2 (16.10.2026) — hocanın 3 sorusu (`docs/meetings/meeting2_2026-10-16.md`, `experiments/`)
- [x] Soru 1a/1b — gri SAM'i ne kadar bozuyor: 20 epoch taraması, 1000 val × 4 metrik, kritik vaka / 8-region / IoU-düşüş şeritleri → ep7 resmî, hasar kuyrukta (`experiments/01_modality_gap/`, `experiments/01b_modality_gap_figures/`)
- [x] Soru 2a — loss differentiable mı: 4 kanıt (birim test 64/64 + gradcheck, gradyan ısı haritası, pürüzsüzlük kesiti, detach'li negatif kontrol bit-bit ≡ baseline) — 19.10.2026 (`experiments/02_loss_gradient/`)
- [x] Soru 2b — loss stabil mi: 500 adımlık öğrenme eğrisi, +3.1 puan ve açılıyor; loss eğrileri düzgün (`experiments/03_loss_stability/`)
- [x] Soru 3 — vaka incelemesi: 100 görüntüde 3 U-Net çıktısı, kriterle seçilmiş 6 bölge; IoU 0.02–0.20 → 0.86–0.97, PSNR/LPIPS yönsüz (`experiments/04_metric_case_study/vaka_incelemesi*`)
- [ ] Görsel envanteri eksikleri: Aşama 1 eğitim eğrileri PNG + nitel renklendirme şeridi (Colab çıktısından)

### Metrik doğrulaması v2 — 2AFC, CDR kıyası, gerçek taşma (`experiments/04_metric_case_study/`, `experiments/05_metric_validation_v2/`)
- [x] CDR (Kim et al. 2021, arXiv:2107.01619) rakip metrik olarak implemente edildi (`cdr_ve_coklu_kontrol_degerlendirme.py`)
- [x] Chroma alt-örnekleme üreteci (×4/×8/×16) + eşit-LPIPS kontrolü eklendi
- [x] 2AFC ölçümü, 100 görüntü × 6 varyant × 4 metrik (`metrik_2afc_olcum.py` → `metrik_2afc_istatistik.py`) — sonuç Notlar'da; **halka (synth_bleed) üreteci iptal**, alt-örneklemede CDR/LPIPS mIoU'dan iyi → v2 gerekti
- [x] Bozulma kataloğu v1/v2 (3 taşma + 4 kontrol, eşit-PSNR; `experiments/05_metric_validation_v2/bozulma_katalogu*_uret.py`)
- [ ] Katalogdaki üreteç/kontrollerin gözle elenmesi (kullanıcı) — chromatic aberration'ın chroma hizasızlığıyla değiştirilmesi, kenar-duyarlı sızıntı ve bölge-birleştirme üreteçlerinin eklenmesi değerlendirilecek (19.11.2026 önerisi)
- [ ] Sentetik v2 kataloğu (300 görüntü, sınır-bandı ×16 + rastgele yönlü iç-kayma; `sentetik_v2_katalog_uret.py`) — 2 sayfa üretildi, eleme bekliyor
- [ ] Bölge-bazlı 2AFC: `experiments/05_metric_validation_v2/bolge_secim/` içinde 89 onaylı bölge PNG'si duruyor; `bolge_secim_olcum.py` **henüz koşulmadı**
- [x] Zhang ECCV16 hasadı: 200 val görüntüsü renklendirildi (`experiments/05_metric_validation_v2/zhang_cikti/`), Kim kriteriyle 100 taşmalı / 80 taşmasız-yanlış-renk aday, onay şeritleri üretildi
- [x] Zhang gerçek taşma üzerinde 4 metrik ölçümü (`zhang_metrik_olcum.py`, 50+50 bölge) — **SONUÇ OLUMSUZ**, bkz. Notlar
- [ ] Gerçek taşma doğrulaması için yeni yol: insan etiketli (MOS / 2AFC) küçük set veya Zhang adaylarının elle onaylanması; otomatik Kim kriteri etiketi gürültülü

### Aşama 1 — Colorization Eğitimi
- [ ] Colorization model mimarisinin belirlenmesi (U-Net + mask1 girişi)
- [ ] Üç terimli loss'un implementasyonu (MSE + λ·CE + γ·MSE)
- [ ] λ ve γ hiperparametrelerinin ayarlanması
- [ ] Eğitim döngüsü: her iterasyonda 2 SAM forward pass (mask1, mask2)
- [ ] Baseline'larla karşılaştırma (DDColor, Coltran, DeOldify)

### İyileştirmeler (opsiyonel)
- [ ] Eski/degrade fotoğraflar için degradasyon augmentasyonu (noise, blur, JPEG, scratch)
- [ ] VGG tabanlı perceptual loss eklenmesi
- [ ] CE yerine/yanında soft Dice veya KL(M1‖M2)
- [ ] Lab histogramları üzerinde KL divergence (global renk tonu hizalama, düşük ağırlıklı)
- [ ] SAM embedding'lerinin maske yerine/yanında kullanılması
- [ ] Text-prompt destekli kullanıcı kontrollü renklendirme

- [x] Meeting 5: bölge-bazlı eşlenmiş-doz ayırt etme ölçümü, 458 bölge, 34 dB (`experiments/07_dose_ladder/bolge_olcum.py` → `bolge_istatistik.py`) — sonuç zayıf (d≈0), bkz. Notlar
- [x] Meeting 5: doz-tepki monotonluk koşusu (50 bölge, 42–26 dB) + yumuşak skorlarla 2AFC'nin tekrarı (sonuç olumsuz, bkz. Notlar 22.11)
- [x] **Bağımsız segmentör testi (döngüsellik, Mask2Former + FastSAM):** `experiments/06_independent_segmentors/` — Mask2Former ile Deney C çıktılarının yeniden skorlanması; koşu 23.11.2026, 100 görüntü / 786 bölge, 13 dk — M2F **kısmi** (Δ +0.006/+0.009, anlamsız), FastSAM **kalır** (Δ −0.019/−0.010) → +SC kazancı SAM'e özgü; baseline'ın bozulması iki segmentörde de doğrulandı (bkz. Notlar)
- [x] (25.11: tam tasarım koşusu yapıldı, kriter karşılanmadı — bkz. Notlar) **Deney C v2 — yeni loss varyantları (`notebooks/09_colorization_v2.ipynb`, hazır 24.11.2026, Colab'da koşulacak):**
  (d) maske-güdümlü bölge loss'u (critic'siz: bölge ortalaması + bölge içi varyans + sınır kontrastı, λ=1),
  (e) hibrit critic (SAM + Mask2Former-tiny, λ 0.05/0.05); aynı veri/seed/5 epoch; kontroller Deney C
  checkpoint'leri. Lokal kuru test geçti (bölge loss GT'de 0, gradyan akıyor, iki varyant 2'şer adım).
  Değerlendirme lokalde `experiments/06_independent_segmentors/` script'leriyle (unet_region/unet_hybrid otomatik
  eklenir); hakem FastSAM (eğitimde yok), M2F-B ikincil. Kriter: FastSAM SAM'siz zincirde Δ GA > 0.
- [ ] Meeting 5: `elenenler.txt` (gözle eleme, gerekçeli) ve elenmiş alt küme raporu

## Notlar

- (buraya oturumlar arasında hatırlanması gereken kararlar / deney sonuçları eklenir)
- **2AFC sonucu (`metrik_2afc_olcum_sonuc.json`, 100 val görüntüsü, tüm bölgeler, orijinal SAM;
  istatistik 19.11.2026'da yeniden üretildi):** 2AFC doğruluğu /100 (mIoU · PSNR · LPIPS · CDR):
  halka r=32 vs eşit-PSNR kontrol 86.5 · 47.5 · 86.5 · 90.0; halka r=32 vs eşit-LPIPS kontrol
  85.0 · 11.0 · 50.0 · 88.0; alt-örnekleme ×16 vs eşit-PSNR kontrol 86.5 · 48.0 · 96.5 · 93.5.
  Yorum: mIoU her çiftte güçlü ve eşleme ölçeğinden bağımsız (PSNR/LPIPS kendi eşlendikleri
  çiftte yazı-tura), ama alt-örneklemede CDR ve LPIPS mIoU'yu geçiyor → tek başına üstünlük
  iddiası halka üretecine dayanıyordu; halka iptal edildi, v2 (daha çok üreteç + kontrol,
  bölge-bazlı 2AFC) başlatıldı.
- **Zhang ECCV16 gerçek-taşma ölçümü (`experiments/05_metric_validation_v2/zhang_metrik_olcum_sonuc.json`, 50 taşmalı
  A vs 50 taşmasız-yanlış-renk B bölge, AUC = P(metrik A'yı daha kötü puanlar)):**
  SC(mIoU) 0.48 · SC-düşüş 0.48 · PSNR 0.20 · LPIPS 0.55 · CDR 0.52. **Hiçbir metrik
  (CDR dahil) gerçek Zhang taşmasını yanlış renkten ayıramıyor.** Olası nedenler:
  (1) Kim kriteri etiketi gürültülü — "GT renk kenarı kayboldu" Zhang'in yerel
  desatürasyonuyla da tetikleniyor; (2) B grubundaki yanlış-renk bölgeler de SAM'i
  bozuyor olabilir; (3) ölçüm bölge-yerel, SAM maskesi ise bağlam kullanıyor. Açık problem;
  çözüm adayı insan etiketli set. Bu sonuç makalede "gerçek çıktı doğrulaması" olarak
  kullanılamaz, önce etiket kalitesi düzeltilmeli.
- **LoRA iyileştirme serisi (`docs/lora_training_log.txt`, 01–08.11.2026, Colab T4):**
  gray_lr (LR 2e-4 + warmup + cosine), gray_sinyal (+K=12, accum 4), gray_r8 (+rank 8),
  gray_aug (+hflip + gri gamma/kontrast jitter). Mini val (60 görüntü) hepsi ≈0.800–0.805,
  resmî ep7 ile fark gürültü bandında; r8'de train loss düşüp val yükselmedi (hafif ezber).
  Resmî 1000-görüntü ölçümü yapılmadan karar verilmemeli. augment() hatası (padding'i de
  çeviriyordu) 05.11'de düzeltildi, önceki denemeler etkilenmedi.
- **Deney A sonucu (2026-08-30 ep2, 2026-09-11 ep5 — `notebooks/05_eval_modality_gap.ipynb`,
  point-prompted mIoU, K=8, seed=0):** SAM@RGB 0.8185 (tavan) · SAM@gri 0.7656 ·
  SAM+LoRA(ep2)@gri 0.7955 (%57) · **SAM+LoRA(ep5, tam 5000 maske)@gri 0.8010 (%67)**.
  Modalite açığı +0.0529. "Uzun eğitim kapatmayı artırır" öngörüsü doğrulandı
  (%57→%67). Karar: **Aşama 0 (LoRA) yöntemde kalıyor**, T1 tablosu hazır; kalan fark
  +0.018. Not: eval notebook'undaki "ep2" etiketi sabit metin — 11.09 koşusu
  `sam_lora_gray_epoch5.pth` ile yapıldı.
- **Aşama 0 çok-metrik doğrulaması (20.10.2026):** 1000 val görüntüsü / 7.861 bölge,
  22 konfigürasyon, 4 metrik (mIoU/mDice/Boundary-IoU/AP@[.50:.95]). ep7: açığın
  %70-75'i dört metrikte de kapalı; ep20 − ep7 = +0.002 (gürültü) → **ep7 kararı
  geçerli**. Ham veri: `experiments/01_modality_gap/coklu_metrik_n1000.json`.
  Not: gece koşusu Mac uyutulunca dondu; ara-kayıt + resume sayesinde 14/22 dilim
  korundu, kalan 8 dilim yeniden başlatmayla tamamlandı.
- **Aşama 0 epoch taraması (16.10.2026):** LoRA 20 epoch'a uzatıldı; 20 checkpoint'in
  tamamı aynı protokolle ölçüldü (100 val görüntüsü, aynı prompt'lar; referanslar bu
  alt kümede RGB 0.8105 / gri 0.7681). Eğri: ep1 0.7912 → ep5 0.8032 → **zirve ep7
  0.8055 (açığın %88'i)** → sonrası 0.794–0.805 bandında plato/salınım, kalıcı kazanç yok.
  Karar: **daha fazla eğitim gereksiz; adaptasyon ~5–7 epoch'ta doyuyor.** Grafik:
  `experiments/01_modality_gap/core/epoch_miou_egrisi.png`. 500-görüntülük doğrulama: ep5 0.8010 · ep7 0.8027 ·
  ep20 0.8028 (±0.002, plato teyit). **Resmî gri-SAM checkpoint'i: ep7** — tam protokolde
  açığın %70'ini kapatıyor. Tam yöntemde (mask₁ + kapalı-döngü gri dal) ep7 kullanılacak.
  Hocanın tarifi (aynı prompt iki dala, soft-vs-soft, gri dal = LoRA'lı SAM) üçüncü
  varyant olarak sıfırdan 5 epoch eğitildi. Tablo: baseline 0.6202 · pseudo-GT hedef
  0.6643 (Δ+0.0441, PSNR −0.11) · **kapalı döngü 0.6611 (Δ+0.0409, PSNR −0.03)**.
  Yorum: kapalı döngü ≈ pseudo-GT — loss GT renkli görüntü olmadan da çalışıyor;
  **ana formülasyon önerisi: kapalı döngü**, pseudo-GT "oracle üst sınırı" ablasyonu.
  LPIPS bedeli iki varyantta da +0.02 civarı (λ=0.02 denemesi hâlâ açık uç).
- **Deney C sonucu (10.09.2026, `notebooks/08_colorization_ablation.ipynb`, Colab T4):**
  5000 COCO train, 256², U-Net ~7.8M (Y→CbCr), 5 epoch, aynı seed/init/veri sırası,
  λ=0.05. Tablo (val, orijinal SAM, Deney A/B protokolü):
  GT-256 tavanı 0.7200 · Gri-256 0.6471 (PSNR 27.52 / LPIPS 0.2217) ·
  Baseline 0.6217 (23.11 / 0.1938) · +Consistency 0.6630 (22.91 / 0.2164).
  Δ(cons−base): mIoU **+0.0414**, PSNR −0.20 dB, LPIPS +0.0226.
  Yorum: (1) hocanın kriteri sağlandı — PSNR bozulmadan belirgin mIoU artışı; tavan
  boşluğunun %42'si kapandı. (2) Baseline gri referansın altında → MSE-only modelin
  bleeding yaptığının doğrudan kanıtı. (3) LPIPS bedeli (+0.023) muhtemelen bölge içi
  düzleşmeden — nitel kontrol yapıldı (10.09): +consistency çıktısında hafif
  yüksek-frekanslı chroma benekleri var (1024-upsample üzerinden gelen gradyanın yan
  etkisi) → LPIPS artışının muhtemel kaynağı; λ taraması (0.02/0.05/0.1) planlandı.
  Nitel fark ince: baseline tekdüze sıcak yıkama (global hafif bleeding) basıyor,
  +consistency emin olmadığı yerde nötr kalıyor. (4) Gri'nin
  PSNR'ının modellerden yüksek olması PSNR'ın bilinen renklendirme tuzağı (desatüre
  tahmin MSE-güvenli) — metrik argümanına ek kanıt. Eğitim eğrileri: consistency loss
  0.52→~0.39, chroma MSE farkı ~%10 sabit.
- **Deney B sonucu (`notebooks/06_eval_bleeding_sensitivity.ipynb`, 500 val görüntüsü / 3923 bölge,
  K=8, seed=0, orijinal SAM):** Bleeding yarıçapı arttıkça mIoU monoton düşüyor:
  r=0→0.8185, r=2→0.8047, r=4→0.7645, r=8→0.7245, r=16→0.6955, r=32→0.6905.
  Eşit-PSNR'lı taşmasız kontrol (global chroma shift) neredeyse sabit:
  0.8170 / 0.8159 / 0.8145 / 0.8122 / 0.8086. r=32'de mIoU düşüşü: bleeding 0.1279 vs
  kontrol 0.0098 (**13.0x seçicilik**). PSNR bleeding'de 44.5→31.4 dB bandında kaldı
  (r=8'de 37 dB "mükemmel" görünürken mIoU 6 puan düşmüştü); LPIPS bleeding/kontrol
  ayrımında zayıf (r=32'de 0.143 vs 0.100, ~1.4x). Yorum: metrik bleeding'e duyarlı VE
  seçici; piksel/algısal metrikler bu hataya büyük ölçüde kör → metrik katkısı savunulabilir.
  Not: r=16→32 arası düşüş yavaşlıyor (doygunluk) — beklenen davranış.
- **Hoca geri bildirimi (2026-08-29):** Tez başlığı: *"Frozen Foundation Models for
  Semantic Consistency in Image Colorization"*. Consistency loss'u CE yerine
  **BCE + Dice** tabanlı kur, SAM decoder'ın **soft logit'leri** üzerinden;
  threshold/ayrık maske işlemleri loss hesabının DIŞINDA kalsın. Aşama 1'e geçmeden
  üç ucuz doğrulama deneyi istendi (bkz. "Doğrulama Deneyleri" bölümü). Deney A'nın
  sonucuna göre LoRA'nın yöntemden çıkarılması gündeme gelebilir. Literatüre CCC++
  ve Ogura–Ikehara eklenecek.
- **Colab bellek/kesinti önlemleri (2026-08-17):** T4'te (15 GB) 1024px ViT-B backward
  OOM verdiği için `notebooks/03_sam_lora_finetune.ipynb` eğitim hücresi güncellendi: `BATCH_SIZE=1` +
  `ACCUM_STEPS=2` (efektif batch 2, öncekiyle eşdeğer), CUDA'da fp16 AMP
  (`GradScaler`), `GRAD_CHECKPOINT=True` (encoder blokları `torch.utils.checkpoint`,
  `use_reentrant=False`; `encode_image` helper'ı), konfigürasyon hücresinde
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (torch import'undan önce).
  Ayrıca her 500 optimizer adımında `checkpoints/sam_lora_gray_last.pth` üzerine
  yazan rolling checkpoint eklendi (LoRA + optimizer + scaler state; `RESUME=True`
  ile devam edilir). Epoch sonu LoRA-only checkpoint'ler aynen duruyor. Colab'da
  koşarken `BASE_DIR` Drive'a işaret etmeli, yoksa checkpoint'ler oturumla silinir.
  Yol API'si pathlib'den düz string + `os` fonksiyonlarına çevrildi (kullanıcı tercihi).
- **MPS float64 workaround (2026-07-26):** SAM'in `ResizeLongestSide.apply_coords`'u
  koordinatları float64'e çeviriyor ve MPS float64 desteklemediği için
  `SamAutomaticMaskGenerator` hata veriyordu. `notebooks/02_sam_pseudo_gt_masks.ipynb`'nin
  konfigürasyon hücresine float32'ye zorlayan bir monkey-patch eklendi. SAM'i MPS'te
  kullanan gelecekteki notebook'larda da (ör. LoRA eğitimi) aynı patch gerekebilir.
  (Not: `notebooks/03_sam_lora_finetune.ipynb` bu patch'e ihtiyaç duymuyor — `SamAutomaticMaskGenerator` yerine
  prompt'lar doğrudan float32 tensor olarak veriliyor.)
- **Aşama 0 eğitim tasarımı (2026-08-04):** `notebooks/03_sam_lora_finetune.ipynb` bölüm 2–5 tamamlandı.
  Hizalama loss'u, değişken bölge-id'li region map üzerinde doğrudan CE yerine
  **point-prompted BCE + Dice** olarak kuruldu: her görüntüden K=8 bölge örneklenir,
  bölge içinden rastgele bir nokta prompt'uyla donmuş decoder'dan maske alınır ve
  bölgenin binary maskesiyle karşılaştırılır (bölge id permütasyonlarından bağımsız).
  LoRA: q ve v dilimlerine r=4, alpha=4, `lora_B=0` init (eğitim orijinal SAM'den
  başlar). Sadece LoRA parametreleri eğitilebilir (~%0.1). Dataset, maskesi henüz
  çıkarılmamış görüntüleri otomatik eler; maske resize'ı görüntüyle aynı
  longest-side + pad şemasına (NEAREST) düzeltildi. Checkpoint'ler `checkpoints/`
  altına LoRA-only kaydedilir; eğitim bitince `merge_lora_and_save` ile düz SAM
  checkpoint'i (`sam_vit_b_gray_merged.pth`) üretilir. Kod, notebook dışı birim
  testlerle doğrulandı (LoRA init/merge eşdeğerliği, prompt örnekleme, maske
  hizalama, decoder API); eğitim henüz koşulmadı.
- **Aşama 0 iyileştirme denemeleri — `gray_lr` (01.11.2026, `notebooks/04_sam_lora_variants.ipynb`, Colab T4):**
  LR 2e-4 + 100 adım warmup + cosine, r=4, K=8, ACCUM=2 (eski `gray` serisinden tek fark
  LR düzeni). Plan 8 epoch idi; ep6 ortasında Colab koptu, ep5'ten resume edilip seri
  **10 epoch'a uzatıldı** → hibrit schedule: ep1–5 8-epoch cosine, ep6–10 10-epoch
  cosine (ep6 başında LR 6.2e-5 → ~1.0e-4 sıçrar). Mini val mIoU (60 görüntü, sadece
  yön): ep1 0.7924 · ep2 0.7995 · ep3 0.7982 · ep4 0.7994 · ep5 0.8026.
  Karar: sonraki denemeler (`gray_sinyal` → `gray_r8` → `gray_aug`) `EPOCHS_DEFAULT=10`
  ile koşulacak; kıyas `gray_lr` ep10 ile. Resmî kıyas: checkpoint'ler indirilip
  `coklu_metrik_epoch_degerlendirme.py` protokolüyle (1000 görüntü, K=8, seed=0) ölçülecek.
  Notebook düzeltmesi: resume'da LR schedule artık kalınan adımdan sürüyor (warmup tekrarlanmıyor).
- **Aşama 0 denemeleri devam (05.11.2026):** `gray_sinyal` (K=12, ACCUM=4) ve `gray_r8`
  (r=8) 10'ar epoch tamamlandı; `gray_aug` (r8 + hflip + gri jitter) başladı. Ayrıntı ve
  mini-val sayıları: `docs/lora_training_log.txt`. `notebooks/04_sam_lora_variants.ipynb`'de `augment()`
  düzeltildi (çevirme/jitter yalnızca geçerli bölgede; eski hali dikey görüntülerde
  padding'i sola taşıyıp loss kırpımını bozuyordu). Resmî protokol ölçümü (gray_lr /
  gray_sinyal / gray_r8 / gray_aug) checkpoint'ler indirilince yapılacak.
- **Resmî LoRA karşılaştırma notebook'u (18.11.2026):** `notebooks/07_eval_lora_comparison.ipynb` (Colab).
  5 seri × tüm epoch'lar (gray 20 @ checkpoints_v1, diğerleri 10'ar @ checkpoints) + RGB/gri
  referans = 62 konfigürasyon; coklu_metrik protokolüyle birebir (100 görüntüde eski
  taramayla fark ~1e-7). Konfigürasyon başına JSON → kaldığı yerden devam; analiz: özet
  tablo, epoch eğrileri, görüntü-küme eşleşmiş bootstrap. Çıktılar: Drive
  `master/eval_lora_karsilastirma/`. Koşu bekliyor.
- **Novelty konumlandırması (19.11.2026, web literatür taraması):**
  *Hüküm:* rigor olarak geride değiliz; Q1 için üç eksende eksik (novelty çerçevesi,
  döngüsellik, ölçek/baseline), Q2 (IEEE Access, SPIC, Visual Computer, Neurocomputing)
  bağımsız segmentör + küçük insan çalışması + DDColor plug-in ile 2–3 ayda ulaşılabilir.
  *Emsaller (parça parça var, bileşim yok):*
  - Donuk segmentör loss'u: Improving Sketch Colorization using Adversarial Segmentation
    Consistency (arXiv 2301.08590, 2023; donuk panoptik ağ + adversarial); FSCM kızılötesi
    hiperspektral colorization (arXiv 2605.15880, 2026; pretrained DeepLabv3 online loss);
    PLOS ONE 2021 (PMC8631650; segmentasyon CE terimi). Hepsi sınıf-eğitimli segmentör,
    hiçbiri gri modaliteye uyarlamıyor, hiçbiri GT renkli görüntüsüz kapalı döngü kurmuyor.
  - Segmentör skoru proxy metrik: Pixelated Semantic Colorization (arXiv 1901.10889; gri /
    renklendirilmiş / orijinalde VOC mIoU farkı), termal IR çalışmaları (arXiv 2208.02960).
    SAM maske IoU'su düzenleme makalelerinde ad hoc (arXiv 2502.19930, 2404.07178).
  - Bleeding hedefli metrik: CDR (ICCV 2021) ve LogoRef Boundary Integrity (Sensors 2026,
    kenar-bandı gradyanı, logo/anime eskiz). İkisi de fotoğrafik otomatik colorization'da
    insan yargısıyla doğrulanmamış; CDR bizim Zhang testinde de başarısız.
  - HI-FID (arXiv 2503.14974, 2025): hue-invariant FID, "color overflow"a odaklandığını
    iddia ediyor, 31 kişi × 40 görüntü nitel kullanıcı çalışması, korelasyon katsayısı yok.
  *Savunulacak dört katkı:*
  1. Gri modaliteye LoRA ile uyarlanmış donuk SAM critic (taramada emsalsiz tek parça).
  2. Etiketsiz kapalı döngü: hedef maske gri daldan, renkli GT ve sınıf etiketi gerekmez.
  3. Sınıftan bağımsız, promptable, bölge-yerel **semantik tutarlılık skoru** + eşit-doz
     kontrollü 2AFC doğrulama protokolü. İddia: "bleeding'e duyarlı ve seçici olduğu
     kontrollü deneyle gösterilmiş" — **"bleeding metriği" DEĞİL**; Zhang negatifi
     limitasyon olarak yazılır.
  4. Ampirik: loss küçük U-Net'te ve SOTA plug-in'de tutarlılığı artırır, FID/CF bozulmaz.
  *Yazım düzeltmesi:* "literatürde frozen critic yok" → "emsaller sınıf-eğitimli
  segmentörle sınırlı, gri modaliteye uyarlanmamış ve GT'ye bağımlı". Tez başlığı
  ("Frozen Foundation Models for Semantic Consistency in Image Colorization") bu
  konumlandırmayla uyumlu, değişmez. Bağımsız segmentör / insan 2AFC / DDColor plug-in
  adımları novelty değil **güvenilirlik** sağlar (döngüsellik ve toy-setting itirazları).

- **Sentetik üreteç/kontrol seti kararı (20.11.2026):** meeting4 2AFC ve meeting5 doz-monotonluk
  testleri **aynı seti** kullanacak. Taşma (3): color diffusion (KADID #4), global chroma
  alt-örnekleme (codec 4:2:0), A′ yumuşak komşu-renk sızıntısı (Levin 2004 / Kim 2021; halkanın
  `exp(-d/s)` sönümlü hali). Kontrol (3+1): global kayma (KADID #5), ton döndürme, iç-bölge
  kayması, bant kaydırma (A′ ikizi). Elenenler: halka, sınır-bandı alt-örnekleme (literatürde yok,
  2×2'de fazlalık, 35 dB tavan), kromatik aberasyon, doygunluk. Guided-filter A probe'da 35–44 dB
  tavanına takıldığı için A′'ye çevrildi. Doz: hedef PSNR `{42,38,34,30,26}` dB ikili aramayla.
  Gerekçelerin tamamı: `experiments/07_dose_ladder/README.md` → "Üreteç ve kontrol seti
  kararı". Script'ler henüz eski tasarımda; tam koşu başlatılmadı.

- **Eşleşmiş-doz testi tez/makale değerlendirmesi (20.11.2026):** meeting5 bölge-bazlı tasarım (3 taşma +
  4 kontrol, yerel PSNR eşleme, skor görmeden bölge seçimi, 5 kademe, önceden yazılı kriter, 300 bölge)
  **tez seviyesinde yeterli**; üç şartla: (1) adı "2AFC" değil **eşlenmiş-doz ayırt etme testi** (insan
  yok), (2) otomatik tam küme ana sonuç + gözle elenmiş alt küme ek materyal, (3) limitasyon paragrafı
  (sentetik taşma, yüksek kontrastlı bölge seçimi, Zhang gerçek taşma negatifi). meeting4 eski koşu
  (100 görüntü, görüntü-bazlı) ana metne girmez, "ön deney" olarak ekte.
  **Makale (Q2+) için eksik olan testin kendisi değil, etrafı:**
  - *Döngüsellik:* skor SAM ailesinden, critic de SAM. Bağımsız segmentörle (SAM2 / HQ-SAM /
    Mask2Former) aynı tabloyu tekrar etmek gerekir.
  - *İnsan bağlantısı:* küçük bir gerçek 2AFC veya MOS olmadan "bleeding'e duyarlı" iddiası sentetikte kalır.

- **Eşlenmiş-doz testinin literatür gerekçesi (20.11.2026, tezde "doğrulama" alt başlığı için):** bir
  metriği "ne ölçtüğünü iddia ediyorsa onu ölçüyor mu" diye kontrollü bozulmalarla sınamak standart
  yöntemdir. Boundary IoU (Cheng et al., CVPR 2021) kendi metriğini tam böyle doğruladı: sentetik sınır
  hataları, rakip metriklerle kıyas. IQA literatürü (TID2013, KADID-10k) metrikleri bozulma aileleri
  üzerinden sınar. Bizim testimiz aynı mantığın **bölge-yerel, eşlenmiş-kontrollü** hali: her görüntüden
  tek bölge, taşma ve kontrol bölge+halka içinde eşit PSNR'a eşlenir, skor o bölgede okunur. Saçma
  olmaması için dört şart (hepsi karşılanıyor): "2AFC" değil eşlenmiş-doz ayırt etme adı; tek değil
  4 kontrol ("hasarı başka yere koydunuz" itirazı); doz eşleme; kriterin sonuçtan önce yazılması.
  Tezde yeri: iki test yan yana — eşlenmiş-doz ayırt etme (tek doz, 3×4 hücre tablosu) ve doz-tepki
  monotonluğu (5 kademe, eğri figürü). Jürinin tek açık sorusu "gerçek taşmada çalışıyor mu" →
  Zhang negatifi limitasyon, insan çalışması gelecek iş.

- **Meeting 5 — eşlenmiş-doz ayırt etme sonucu, 34 dB, 458 bölge (20.11.2026):** bölge-bazlı yeni set
  (3 taşma + 4 kontrol), 74 dk MPS (~10 s/bölge), çıktı `experiments/07_dose_ladder/
  eslenmis_doz_ozet.md`. **Sonuç zayıf:** SC (ikili IoU) taşmalı kopyayı kontrolden %62–68 oranında
  daha bozuk sayıyor (GA 50'nin üstünde) ama eşleşmiş Cohen d ≈ 0; orijinale göre ΔSC ±0.008 — 34 dB
  SAM için hasar değil. LPIPS global taşmaları %82–100 ayırıyor (değişim miktarı, taşma değil) ama
  sınır-yerel A′'de tersine %12–44. CDR zayıf (%52–67, GA 50'ye değiyor). **Bant kaydırma SC'yi
  yükseltiyor** (ΔSC +0.018, ΔbIoU +0.040): sınırda chroma kontrastı SAM'e yardım ediyor; A′ vs bant
  hücresine not düşülecek. Hasar-koşullu tablo (%95–100) bağımlı değişkene koşullandığı için ana kanıt
  değil. A′ 34 bölgede tavana takıldı (bölge rengi çevresiyle zaten yakın). Eleme listesi yazılmadı;
  istatistik görüldükten sonra yapılırsa yalnızca uyaran-geçerliliği gerekçesiyle ve nedeni yazılarak.
  **Çıkarım:** tek doz sonuçsuz, cevap doz merdiveninde (30/26 dB). Ölçüm script'ine **yumuşak skorlar**
  eklendi (`soft_iou`, `ce_gt`, `ce_orj` = eğitimdeki CE(mask1,mask2) karşılığı, `soft_iou_orj`);
  1 bölgede yumuşak IoU aynı bozulmada ikili IoU'dan ~10× daha çok kıpırdadı. Plan: monotonluk koşusu
  (`bolge_olcum.py 42,38,34,30,26 100 50 6`, ≈1.2 saat, **henüz başlatılmadı**) → 26 dB'de de düşüş
  yoksa 22/18 dB kademesi ya da yumuşak skor ana metrik; en kötü durumda SC "kaba semantik hata
  eleştirmeni" olarak yeniden çerçevelenir (Deney C sonucu değişmez).
- **Meeting 5 — doz-tepki monotonluk sonucu, 50 bölge × 5 doz (22.11.2026):** koşu `bolge_olcum.py
  42,38,34,30,26 50 50 2` (ilk deneme 6 işçiyle 16 GB RAM'i aştı: her işçi sb modülü yüzünden LPIPS'i
  MPS'e yüklüyordu; işçide lpips import'u engellendi, işçi başına ~3,2 GB, 2 işçi + ana ≈ 10,5 GB;
  takas bitince hız 3,3 → ~1 dk/bölge). Çıktılar: `monotonluk_ozet.md`, `monotonluk_egrileri.png`,
  `eslenmis_doz_ozet_{26,30,34}dB.md` (34 dB 458-bölgelik eski tablo `_34dB_458.md`).
  **Sonuç olumsuz: SC hiçbir dozda düşmüyor.** Ortalama SC orijinalde 0.800; diffusion 26 dB'de 0.823,
  alt-örn. 0.806, A′ 0.813 — yani taşma SC'yi *yükseltiyor* ya da yerinde bırakıyor; kesin-monoton
  düşüş %20–32 (rastgele düzeyi), Spearman +0.3 (ters yön). bIoU'da alt-örn. 0.690→0.657 ve diffusion
  0.690→0.681 hafif düşüş var, A′'de yok. Yumuşak SC de aynı: diffusion 0.699→0.681, A′ 0.694→0.680;
  kontroller 0.690→0.695. CE_orj hiçbir varyantda ayırt etmiyor (0.044–0.062). Bant kaydırma bIoU'yu
  0.690→0.740 *yükseltiyor* (sınır chroma kontrastı SAM'e yardım ediyor, 34 dB bulgusu doğrulandı).
  PSNR'ın tersine LPIPS (%92–100 monoton) ve CDR (ortalama düşüyor ama kesin-monoton %0–8) doza tepki
  veriyor; seçicilik oranları paydadaki ~0 düşüş yüzünden anlamsız. 26 dB 2AFC: SC oranı %58–72 ama
  d ≈ 0, p çoğunlukla >0.01; LPIPS %80–100, CDR %59–76 (d 0.2–0.5). A′ 26 dB'de 50 bölgenin 27'sinde
  tavanda (ortalama 28,2 dB; bölge rengi çevresiyle zaten yakın).
  **Yorum:** nokta prompt'lu SAM bölge maskesi, kromadaki bu bozulmalara 26 dB'ye kadar duyarsız;
  maske luminans/yapıdan belirleniyor. SAM'in "taşma dedektörü" olduğu iddiası bu deneyle
  desteklenmiyor; "SAM ince taşmayı değil kaba semantik hatayı (bölge kaybolması, yanlış sınıf rengi
  gibi) cezalandırır" çerçevesi kalıyor. **Seçenekler (karar bekliyor):** (a) 22/18 dB kademesi ekle
  (ucuz, 50 bölge ≈ 15 dk; ama 22 dB altı artık "ince taşma" sayılmaz); (b) uyaranı değiştir: krom
  taşması yerine SAM'in gördüğü türden hata — bölge rengini komşu nesnenin rengine *tamamen* çevirme
  (bölge kaybolur) ile kaba-hata duyarlılığını göster; (c) metrik iddiasını küçült, Deney C'nin
  eğitim-içi sonucuna dayan; bağımsız segmentör ve insan testini bu karardan sonra planla.
- **Deney B ile meeting5 monotonluk sonucunun karşılaştırması (23.11.2026):** Deney B (30.08.2026,
  `notebooks/06_eval_bleeding_sensitivity.ipynb`, 500 görüntü / 3923 bölge, K=8 nokta prompt'u, görüntü mIoU'su)
  halka üreteciyle 6 kademede monoton düşüş (0.819→0.691) ve eşit-PSNR global kaymaya karşı 13×
  seçicilik vermişti; meeting5 (50 bölge, bölge-yerel, 3 yumuşak üreteç) hiçbir dozda düşüş vermedi.
  **Fark uyaranda:** halka = bölgenin ortalama chroma'sı sınırın dışına r px **sert dolgu** olarak
  kopyalanır, tüm bölgelerde aynı anda → sınırın hemen dışında tam şiddette düz bir renk bandı
  oluşur ve SAM'in maske sınırı o banda kayar. Meeting5 üreteçleri (Gaussian yayılma, alt-örnekleme,
  exp(-d/s) sızıntı) kromayı bulanıklaştırır, sınırda yeni bir düz alan oluşturmaz; SAM maskeyi
  luminans/yapıdan okumaya devam eder. Halka, meeting4'te "sert sınır gerçekçi değil" diye iptal
  edilmişti. İki bulgu birlikte tutarlı: **SAM, komşuya bölge rengiyle düz alan ekleyen kaba taşmaya
  güçlü ve seçici tepki verir; yumuşak/gerçekçi krom taşmasına 26 dB'ye kadar tepki vermez.** Tezde
  Deney B atılmaz; iki sonuç yan yana konularak metriğin çalışma bölgesi tanımlanır (dünkü (b)
  seçeneğinin kanıtı). Açık soru: halka ile A′ arasında SAM'in tepki vermeye başladığı sertlik eşiği
  (ör. A′'de s küçük + genlik tam) — tek koşuyla haritalanabilir, henüz planlanmadı.
- **Bağımsız segmentör testi, 1. tur: Mask2Former (23.11.2026):** `experiments/06_independent_segmentors/`,
  Deney C protokolü (ilk 100 val, K=8, SEED=0 → aynı bölge/prompt), 5 varyant, Swin-B COCO panoptic,
  13 dk MPS. Tablo (`bagimsiz_segmentor_ozet.md`):
  | model | SAM-IoU | M2F-IoU (hedef M2F@GT, SAM'siz zincir) |
  |---|---|---|
  | gri giriş | 0.768 | 0.850 |
  | baseline | 0.634 | 0.776 |
  | +SC pseudo-GT | 0.675 | 0.782 |
  | +SC kapalı döngü | 0.672 | 0.785 |
  **Üç bulgu:** (1) SAM'de Deney C tekrarlandı: Δ +0.038 / +0.037, GA [+0.023, +0.054], p<1e-5.
  (2) **"Yalnız-MSE baseline gri girişin altında" bulgusu Mask2Former'da da var** (0.776 < 0.850,
  gri–baseline farkı SAM'dekinden bile büyük) → yalnız-MSE renklendirmenin bölge yapısını bozması
  SAM'e özgü değil, bağımsız olarak doğrulandı. (3) +SC kazancı Mask2Former'da küçük ve anlamsız:
  Δ +0.006 [−0.008, +0.019] / +0.009 [−0.005, +0.022]; görüntülerin %55–56'sında pozitif; bölge
  başına ΔSAM–ΔM2F Spearman ≈ 0 (−0.05…+0.02), işaret uyumu %46–51. README kriterine göre
  **"kısmi"**: yön tutarlı, güç yetersiz; ama etki SAM'dekinin 1/4'ü, yani kazancın büyük kısmı
  SAM'e özgü görünüyor. **Önemli uyarı:** pseudo-GT bölgelerinin %88'i Mask2Former segmentleriyle
  <0.5 örtüşüyor (panoptik model bütün nesne verir, SAM pseudo-GT parça verir); "hedef: pseudo-GT"
  sütunu bu yüzden bilgisiz (0.15 civarı). SAM'siz zincir bütün-nesne düzeyinde ölçüyor; +SC'nin
  kazancı parça düzeyindeyse Mask2Former onu göremez — "farklı şey ölçüyorlar" ile "kazanç SAM'e
  özgü" bu koşuyla ayrılamıyor. **Sonraki adım (karar bekliyor):** (a) FastSAM (ultralytics, nokta
  prompt'lu, sınıfsız CNN) ile aynı bölge/prompt protokolünde 2. tur — protokol birebir eşleşir,
  "farklı şey ölçüyorlar" karışıklığı kalkar; (b) 500 görüntüye çıkarıp Mask2Former GA'sını daraltmak
  (~1 saat) — etki +0.009 ise anlamlı çıkar ama küçük kalır. Makale için şimdilik söylenebilen:
  "bağımsız segmentör baseline'ın bozulmasını doğruluyor; +SC kazancının bağımsız segmentöre
  aktarımı küçük" — döngüsellik itirazı kapanmadı, dürüstçe limitasyon.
- **Bağımsız segmentör testi, 2. tur: FastSAM-x (23.11.2026):** `bagimsiz_segmentor_olcum_fastsam.py`,
  aynı protokol, nokta prompt'u bizde (noktayı içeren en güvenli maske), 17 dk. Tablo
  (`bagimsiz_segmentor_fastsam_ozet.md`, SAM'siz zincir = FastSAM nokta, hedef FastSAM@GT):
  gri 0.821 · baseline 0.658 · +SC pseudo-GT 0.639 · +SC kapalı döngü 0.646.
  Δ(+SC−baseline): −0.019 [−0.040, +0.004] / −0.010 [−0.033, +0.013]; pseudo-GT hedefli ve
  en-iyi-örtüşen sütunlarda da ≈0 (−0.016…+0.006, hepsi GA içinde sıfır); bölge-bazlı ΔSAM–ΔFastSAM
  Spearman ≈ 0. FastSAM@GT referansı pseudo-GT ile medyan 0.40 örtüşüyor (%53 <0.5) — parça düzeyi
  M2F'den iyi ama birebir değil. README kriteri: **"kalır"**. **Birleşik sonuç (M2F + FastSAM):**
  (1) yalnız-MSE baseline'ın gri girişin altına düşmesi her iki bağımsız segmentörde de var
  (M2F 0.776<0.850, FastSAM 0.658<0.821) → "MSE renklendirme bölge yapısını bozar" sağlam.
  (2) +SC'nin SAM'de ölçülen +0.038 kazancı bağımsız segmentörlere **aktarılmıyor** (M2F +0.006–0.009
  anlamsız, FastSAM ≈0/negatif). Yani kazanç, SAM'in kendi ağırlıklarına özgü. **Çıkarım:** mevcut
  haliyle "semantik tutarlılığı artırır" iddiası yalnızca "SAM-ölçülü tutarlılık" olarak savunulabilir;
  makale için bu yetmez. Olası nedenler ve sıradaki adımlar: (a) λ=0.05, 5 epoch, 5000 görüntü —
  model SAM'in gradyanına uyum sağlıyor ama genel sınır tutarlılığı öğrenmiyor; chroma benekleri
  (LPIPS +0.023) bunun izi olabilir → sınır-kontrast / benek analizi; (b) critic'i bağımsız segmentörle
  **eğitmek** (ör. kapalı döngüde SAM yerine FastSAM ya da iki critic birden) ve SAM'le ölçmek —
  "critic'e özgü uyum" hipotezinin doğrudan testi; (c) COCO insan anotasyonu hedefli 3. okuma (nesne
  düzeyi) — yön değişmeyecek gibi, düşük öncelik. Metrik tarafı (meeting5) ve bu sonuç tutarlı: SAM
  skoru ince, SAM'e özgü değişimlere tepki veriyor; bağımsız gözlemciler bunu görmüyor.
- **Chroma bulanıklık testi (23.11.2026, `experiments/06_independent_segmentors/chroma_bulanik_sam_testi.py`):**
  "+SC kazancı yüksek frekanslı chroma deseni mi" sorusu. Cb/Cr Gaussian σ∈{0,2,6} px (1024), Y aynen,
  orijinal SAM. Δ(+SC−baseline): σ=0 +0.038/+0.037 → σ=2 +0.031/+0.028 → σ=6 +0.023/+0.025, hepsi GA
  sıfır dışı. **Desen hipotezi büyük ölçüde reddedildi:** ince doku silinince kazancın ~%60'ı kalıyor;
  yüksek frekanslı pay ~0.012. Kazanç düşük frekanslı yapısal bir renk düzenlemesi; SAM görüyor,
  FastSAM/M2F görmüyor. Sıradaki aday: sınırda chroma kontrastı (meeting5 bant-kaydırma bulgusuyla
  tutarlı) → Deney C çıktılarında sınır iç/dış chroma farkı ölçümü (eğitim yok). Tablo
  `chroma_bulanik_sam_ozet.md`, EXPERIMENT_LOG.md.
- **Sınır-kontrast + desatürasyon testleri (23.11.2026, `sinir_kontrast_testi.py`, `desaturasyon_testi.py`):**
  (1) +SC sınır chroma kontrastını baseline'ın 1/3'üne indiriyor (0.71 vs 2.23; GT 10.4), Δkontrast–ΔSAM
  ρ≈0 → "sınır vurgusu" hipotezi ters yönde reddedildi; +SC sınır çevresinde renksizleşiyor, %15 daha
  az doygun. (2) Desatürasyon testi: baseline×0.85 +0.004, baseline×0 (tam gri) +0.030, +SC +0.038,
  +SC×β (doygunluk baseline'a eşitlenmiş) +0.038 → kazanç doygunluktan bağımsız. Elenenler: desen,
  sınır kontrastı, desatürasyon, LoRA. **Çözünürlük karışıklığı bulundu:** bağımsız segmentör
  tablolarındaki "gri giriş" 1024 tam çözünürlük, U-Net çıktıları 256→1024; SAM'de gri-256 = 0.665
  (gri-1024 = 0.768). **Gri-256 yeniden ölçüldü (`gri256_referans.py`):** baseline − gri-256 =
  SAM −0.030, M2F −0.021, FastSAM pseudo-GT −0.026, FastSAM en-iyi −0.028, FastSAM SAM'siz zincir
  −0.003 → "baseline gri altında" küçülerek kalıyor (eski 0.08–0.16 farklar çözünürlük yapaylığı);
  SAM'de +SC gri-256'nın üstüne çıkıyor, bağımsız segmentörlerde çıkamıyor. Ayrıntı: EXPERIMENT_LOG.md.
- **Zhang ECCV16 çıktılarında problem kanıtı (23.11.2026, `experiments/06_independent_segmentors/zhang_segmentor_testi.py`):**
  aynı 100 val / 786 bölge; Zhang − gri-1024: SAM −0.038 [−0.051, −0.026], M2F SAM'siz zincir −0.032
  [−0.052, −0.013], FastSAM SAM'siz zincir −0.063 [−0.089, −0.037], FastSAM en-iyi −0.046. Güçlü
  renklendirici gri girişin altına düşüyor, üç segmentörde anlamlı → "otomatik renklendirme nesne
  yapısını bozar" bulgusu gerçek modelle ve SAM'den bağımsız kanıtlı; makalenin problem analizi
  bölümü bunun üstüne kurulur. Tablo: `zhang_segmentor_ozet.md`, EXPERIMENT_LOG.md.

- **25.11.2026 — Tam tasarım (maske girişi + ızgara loss) Colab koşusu, üç segmentör:** `notebooks/10_full_design_v1.ipynb`
  (T4, 5 epoch, λ=0.05) → `checkpoints/full_design/unet_full_{mse,sc}.pth`. Loss etkisi (full_sc − full_mse,
  100 val / 786 bölge): SAM +0.025 [+0.015, +0.034] anlamlı; M2F SAM'siz +0.006 [−0.006, +0.018] p=0.11;
  FastSAM SAM'siz +0.008 [−0.015, +0.036] ns → **kriter karşılanmadı, kazanç yine SAM'e özgü.** Maske girişi
  tek başına (full_mse − baseline): FastSAM −0.024 anlamlı negatif, doygunluk 0.23→0.18. PSNR full_sc 23.88 >
  full_mse 23.72 > baseline 23.39. Taban testi (`loss_tabani_testi.py`): loss GT-RGB'de 0.456, gri 0.441,
  full_sc 0.519, baseline 0.569 → loss'un ~%80'i indirilemez (LoRA gri dal ≠ orijinal SAM); eğitimde loss
  0.51→0.50 kalmasının nedeni bu. Sıradaki: iki uçta aynı SAM + λ=0.2 (TODO C6). Tablolar: EXPERIMENT_LOG.md.
- **25.11.2026 — Loss'un yapısal kusuru + v2 notebook:** taban seçenekleri testi (`loss_tabani_secenekler.py`):
  hedef gri görüntüden geldiğinde loss gri girişte GT'den düşük (iki uçta LoRA: 0.20 vs 0.29; v1: 0.45 vs 0.46)
  → README'deki CE(mask1, mask2) "renklendirme" değil "SAM'e gri görün" ödüllendiriyor; soluklaşma ve SAM'e
  özgü kazançla tutarlı. Düzeltme: eğitim hedefi orijinal SAM @ GT-RGB (gri 0.53 > GT taban). `notebooks/11_full_design_v2.ipynb`
  (`full_pgt`, λ=0.05, giriş aynı, kontrol v1 full_mse) hazır, kuru test geçti; Colab'da koşulacak (TODO C6).
- **26.11.2026 — Tam tasarım v2 (hedef GT'den SAM maskesi) sonucu:** `unet_full_pgt.pth`; loss etkisi (v2 − kontrol, 100 val):
  SAM +0.017 [+0.007, +0.027]; M2F SAM'siz +0.012 [−0.004, +0.029] p=0.11 (%66 görüntüde >0);
  **FastSAM SAM'siz +0.025 [+0.003, +0.052]** p=0.07 — ilk kez SAM dışı zincirde GA > 0; FastSAM nokta/en-iyi ns negatif.
  Doygunluk 0.18→0.23 (kısayol kapandı). PSNR −0.16 dB. Sınırda olumlu; 3 seed (C4) + 300 görüntü (C7) gerekli.
- **04.12.2026 — Tam tasarım v2, 3 seed (42/1/2) ölçümü:** her seed kendi kontrolüyle; havuz n=300. SAM +0.014 [+0.008,+0.020];
  **M2F SAM'siz +0.009 [+0.001,+0.019]** (üç seed'de pozitif, SAM dışı ilk seed'e dayanıklı kazanç); FastSAM SAM'siz +0.008±0.024
  (seed 1: −0.020; tek seed bulgusu tutmadı, metrik 100 görüntüde gürültülü); FastSAM nokta/en-iyi −0.014/−0.011 (havuz GA < 0).
  PSNR ≈ 0, LPIPS +0.016, doygunluk her seed'de arttı. Script `tam_tasarim_seed_ozet.py`; `tam_tasarim_istatistik.py` artık
  seed'li modeli kendi seed kontrolüyle eşliyor. Sonraki: C7 (300 val görüntüsü).
- **05.12.2026 — C7: 3 seed × 300 val görüntüsü (havuz n=900):** SAM +0.018 [+0.014,+0.022]; **M2F SAM'siz +0.015 [+0.010,+0.021]**
  (100'de alt sınır +0.001 idi; kriter artık net); FastSAM SAM'siz +0.001 [−0.007,+0.008], seed 1 yine −0.019 → gürültü değil
  seed'e bağlı, "nötr"; FastSAM nokta/en-iyi −0.013 (GA<0); ΔPSNR −0.18 dB, ΔLPIPS +0.018. Hazırlık: val sınır haritası
  önbelleği 300'e tamamlandı (piksel farkı 0); ölçüm scriptleri yalnız eksik modelleri hesaplar; ultralytics FastSAM
  son-işlem kusuru yamalandı. Bkz. EXPERIMENT_LOG 05.12, `tam_tasarim_seed_ozet.md`.
- **06.12.2026 — Luminans katmanlama (metrik doğrulaması kontrolü):** "bölge seçimi yanlı, eş-luminanslı sınırlarda metrik taşmayı görür"
  hipotezi mevcut merdiven verisiyle sınandı (458 bölge 34 dB çeyrekler; 50 bölge 5 doz medyan). SC hiçbir katmanda düşmüyor,
  Spearman |ρ| ≤ 0.15; bant kaydırma şişmesi düşük luminans çeyreğinde 5× (bIoU +0.099). Tek zayıf sinyal bIoU+alt-örn.+26 dB+düşük
  luminans (−0.091, n=25, monoton değil). Çerçeve değişmedi. `experiments/07_dose_ladder/luminans_katman_ozet.md`, EXPERIMENT_LOG 06.12.
- **07.12.2026 — G3 Boundary-IoU (300 val, 3 seed):** v2 − kontrol bIoU +0.018 [+0.014,+0.022] = bölge IoU kazancıyla aynı;
  bölge düzeyi Spearman +0.95. SAM nokta-maske hatası bütün-bölge hatası, sınır kayması değil → kazanç "nesne maskesini koruma",
  "keskin sınır" değil. bIoU ana tabloya eklenmez. `biou_olcum.py`, `biou_ozet.md`, EXPERIMENT_LOG 07.12.
- **07.12.2026 — Maskesiz ablasyon (nomask, 300 val, seed 42):** giriş yalnız Y + SC v2 loss, kazanç maskeli v2 ile aynı
  (SAM +0.025, M2F SAM'siz +0.014, GA>0); maske girişinin etkisi her metrikte sıfırı kapsıyor (MSE ve SC altında). Kazanç tamamen
  loss'tan; LoRA-gri-SAM giriş kılavuzu gereksiz → yöntem sadeleşti (giriş Y, critic orijinal SAM, hedef GT). LoRA Aşama 0 analiz
  bölümünde kalır. `tam_tasarim_ozet.md` (maskesiz satırları), `loss_tabani_ozet.md`, EXPERIMENT_LOG 07.12 nomask.
- **08.12.2026 — İlerleme raporu düzeltmeleri ve doğrulama ekleri (`report/corrections/`):** ana rapor değiştirilmedi;
  düzeltmeler `report/corrections/corrections.tex/.pdf`, script'ler `report/corrections/analysis/`, çıktılar `report/corrections/output/` (yazıcı dosya varsa hata verir).
  Özet: (1) Seed havuzu GA'sı bağımsız sayılmıştı; görüntü-küme GA ile 300 görüntüde M2F +0.015 [+0.008,+0.023], Holm p=1.8e-5
  (ayakta); 100 görüntüde M2F GA [−0.002,+0.021] → 04.12 kararı düzgün GA ile karşılanmıyordu. (2) v1 (gri hedef) 300 görüntüde
  M2F'de de anlamlı (+0.014); v2 − v1 anlamsız → "kusur düzeltmesi" anlatısı TERSİNE; SAM dışı kazancı büyük olasılıkla ızgara
  prompt'u/eğitim kodu belirliyor. (3) Gri hedefli modeller soluklaşmadı; soluklaşma maske girişinden (−0.039, n=40).
  (4) Gri-256 referansı 300 görüntüde: yalnız-MSE modelleri beş okumanın beşinde grinin altında (FastSAM SAM'siz −0.017,
  100'deki sıfır güç eksikliğiymiş); **v2 3 seed her zincirde hâlâ grinin altında** (SAM −0.012, M2F −0.009, FastSAM −0.016)
  → SC kaybın SAM/M2F'de ≈%60'ını geri kazandırıyor, FastSAM'de hiç. (5) Deney B PSNR sütunu 17 no-op görüntü yüzünden ≈4 dB
  şişik (eşleme ve seçicilik doğru). (6) Doz merdiveni: kesin monoton rastgele düzeyi %0.83 (%20–32 değil), Spearman +0.3
  beklenen yön. (7) Halka doz merdiveni protokolünde de SC'yi düşürüyor (Deney B op. 26 dB −0.105 [−0.17,−0.04]; yumuşak taşma
  düşürmüyor) → çelişki uyarandan. (8) Kriter (4) interpolasyon (458 bölge): α=1'de −0.031 anlamlı, α≤0.75 düz → eşik
  davranışı, kısmen sağlanıyor. (9) LoRA train∩val=0. (10) Elle seçimsiz nitel panel: modeller arası fark gözle seçilemiyor.
  Not: ilk C1 denemesi (tam yeniden ölçüm) gece ~10× yavaş koştu, restart'ta 280/300'de kesildi; gri-256 SAM/M2F değerleri
  zaten ölçüm kaydında ("Gri giriş 256→1024") olduğundan yalnız eksik 92 görüntüde FastSAM koşuldu (c1b, ~2 dk).
  Açık: test seti (I1), H2 prompt koşusu, v1 ve maskesiz seed 1/2 (Colab), doygunluk 300 görüntü (lokal).
- **08.12.2026 — I4/I6/I7 sağlamlık kontrolleri (gece zinciri):** (I4) `tam_tasarim_ozet.md` artık p_Holm (tüm testler) ve p_Holm†
  (3 birincil) sütunlu. (I6) gri-256 / GT-256 referansları 300 val'de 3 segmentörde: çözünürlük GT'ye SAM'de 0.089 kaybettiriyor,
  256 modellerinin tavanı 0.736, v2 0.653 gri-256 (0.661) altında. (I7) COCO insan maskesi hedefli SAM-IoU (289 görüntü, 1086 instance):
  gri/pGT hedefli SC (Deney C, v1) insan maskesinde ZARAR (−0.03…−0.06, anlamlı); v2 3 seed havuzu çözülebilir instance'larda
  +0.010 [+0.003,+0.017], tümünde 0; baseline − gri-256 COCO'da +0.020 (pGT'de −0.029) → 'gri altına düşme' problem analizi
  pGT protokolüne bağlı. İki protokol görüntü düzeyinde ilişkisiz (ρ≈0). Birincil metrik insan anotasyonu hedefli olmalı.
  `coco_bolge_olcum.py`, `coco_bolge_ozet.md`, EXPERIMENT_LOG 08.12 I6+I7. Zhang'ı COCO ile yeniden ölçmek I9.
- **08.12.2026 — I7d CDR (SAM'siz taşma metriği, 300 val, 1024):** v2 − kontrol 3 seed havuzu +0.0023 [+0.0017,+0.0029], her seed GA>0,
  maskesiz çiftte +0.0017 (doygunluk artefaktı değil); Deney C / v1 ≈ 0. GT − baseline açığı 0.024 → v2 ~%10'unu kapatıyor. Üçüncü bağımsız
  hakem (M2F, COCO, CDR) aynı yönde: v2 küçük kazanç, eski reçeteler değil. `cdr_model_olcum.py`, `cdr_model_ozet.md`, EXPERIMENT_LOG 08.12 I7d.
- **09.12.2026 — Seri J, kapalı döngüsüz lokal tarama (gece, M4, 00:53–05:50):** 6 eğitim (bölge loss λ=0.3/1/3, VGG, RegionUNet
  MSE, RegionUNet+bölge) + CDR/COCO/SAM+M2F ölçümü, kontrol = aynı mimari yalnız MSE. Bölge loss'u COCO'da ≈0 (yalnız pGT/CDR'de
  küçük +); VGG PSNR↑ ama SAM-IoU −0.015 (hakem kontrolü işe yaradı); **RegionUNet (pGT bölge-ortalaması enjeksiyonu) COCO
  +0.0066 / çözülebilir +0.0100 GA>0, PSNR maliyetsiz**; +bölge loss ile maskesiz MSE'ye göre çözülebilir +0.019 [+0.008,+0.030]
  (ek katkı GA'da 0 içerir). Bölge haritası oracle (pGT); gri-SAM haritasıyla tekrar şart. `experiments/08_local_series/summary.md`, EXPERIMENT_LOG 09.12 Seri J.
- **10.12.2026 — J5, RegionUNet oracle'sız haritayla (gri-SAM LoRA ep7 AMG; 00:44–11:04):** kazanç kaldı — COCO +0.0075
  [+0.0020,+0.0137], çözülebilir +0.0089, CDR +0.0010 GA>0, PSNR −0.11 dB; oracle (+0.0066) ile aynı düzey, harita darboğaz değil.
  +bölge loss gri haritada ek pay yok (COCO +0.0006; yalnız pGT SAM-IoU +0.0127). Haritalar `dataset/*/masks_gray_lora/` kalıcı,
  Zhang (K1) için kullanılacak. `experiments/08_local_series/summary.md`, EXPERIMENT_LOG 10.12 J5.
- **14.12.2026 — Oracle renk testi (eğitimsiz):** Zhang kontrol çıktısında bölge renkleri GT ortalamasına kaydırıldı: PSNR +3 dB, SAM-metrikleri +0.09,
  COCO çözülebilir +0.026 ✓ ama M2F yalnız +0.009/+0.014 (açık 0.10). Bağımsız segmentörü bozan şey bölge ortalaması değil, bölge-altı ölçekte renk;
  SAM-bölgesi paradigması bu ölçeği adresleyemiyor. EXPERIMENT_LOG "Oracle renk testi".
- **14.12.2026 — K1b rehber tekrar (inj lr 1e-3, modül öğrendi |W| 6.8):** kontrole göre COCO +0.007 / çözülebilir +0.011 ✓ ama M2F −0.007, CDR −0.001 ✓;
  medyanın (+0.036) üçte biri. Ön-kayıtlı kriter sağlanmadı. Rehber de hakem ve medyan gibi yalnız SAM-ölçümlü metrikleri yükseltiyor. Yöntem iddiası
  düştü → analiz makalesi çerçevesi. EXPERIMENT_LOG K1b.
- **13–14.12.2026 — K1 Zhang dört satır (RunPod 4090, ~3 sa, ~3 $):** hakem (SC loss) Zhang'da da SAM'e özgü (pGT ↑, insan maskesi/M2F 0, λ=5'te
  insan maskesinde −0.008 ✓); medyan baseline SAM-ölçümlü metrikleri yükseltiyor (çözülebilir +0.036) ama M2F 0, CDR −0.008; rehber satırı geçersiz:
  sıfır-init enjeksiyon lr 1e-5 ile hiç hareket etmedi (ağırlık ~0, çıktı kontrolle özdeş) → K1b param-grup lr ile tekrar. EXPERIMENT_LOG K1.
- **13.12.2026 — Depo yeniden düzenlendi (GitHub `burakalperen/master_thesis`):** toplantı-numaralı klasörler `experiments/01..08_*`,
  notebook'lar `notebooks/01..13_*`, Zhang portu `src/colorizers`, bulut `cloud/`, rapor `report/` (hocaya gönderilen kopya `report/sent/2026-12-13_v1/`
  birebir), belgeler `docs/`; `to-do.md`→`TODO.md`, `general_plan.md`→`EXPERIMENT_LOG.md`, `seri/`→`experiments/08_local_series/` (egit→train_unet,
  model→region_unet, gri_harita→gray_sam_region_maps, ozet→summarize, zhang_*→train_zhang/zhang_region/summarize_zhang, kos_*→run_*). Tüm kod/doküman
  atıfları güncellendi; smoke testler (summarize, train_unet, train_zhang, 3 ölçüm script'i, istatistik, rapor ve corrections derlemesi) geçti.
- **13.12.2026 — K0/K1 hazırlık:** RunPod (EU-RO-1, volume `tez` 30 GB, S3 anahtarı `.runpod_env`) seçildi; Zhang tabanı kodu yazıldı ve
  lokalde smoke edildi: `experiments/09_zhang_k1/zhang_region.py` (Lab torch, 313-kutu loss + yeniden dengeleme, bölge enjeksiyonu model8 256-kanal, medyan,
  renklilik), `experiments/09_zhang_k1/train_zhang.py` (kontrol/rehber/hakem; hakem = v2 SC loss, SAM checkpointing), ölçüm script'inde `zhang/` ve
  `post/zhang_median` dalı + pq[2] renklilik, `experiments/09_zhang_k1/summarize_zhang.py`, `cloud/setup.sh`, `experiments/09_zhang_k1/run_k1.sh` (SMOKE=1 modu), `cloud/upload.sh`,
  `cloud/download.sh`; yollar `TEZ_BASE` ortam değişkeninde. Loss ölçeği: Zhang ≈4,5, SC ≈0,66 → hakem λ=1 ve 5. Hakem adımı MPS'te 7 dk
  (lokalde koşulmaz). Renklilik: GT 40–60, maskesiz MSE 15–17, Zhang 26–35 (sepya teşhisi sayıyla). Ön-kayıtlı kriter TODO K1'de.
- **10–13.12.2026 — J6 3 seed + K5 test-zamanı baseline:** enjeksiyon (gri-SAM harita) 3 seed havuzunda COCO +0.0056 [+0.0022,+0.0095],
  çözülebilir +0.0092 ✓; CDR/M2F sıfır. Eğitimsiz bölge medyanı (aynı harita) çözülebilir +0.025, M2F +0.009 → eğitilmiş enjeksiyonu geçiyor.
  Sepya MSE tabanında tavan; held-out ve K4 lokalde iptal, lokal seri kapatıldı. Rapor §6 Seri J güncellendi, başa "Kısa özet" bölümü ve
  §1 tek-SAM başlangıç tasarımı eklendi (13.12). Sıradaki: K0 GCP + K1 Zhang (4 satırlı tablo). EXPERIMENT_LOG 10.12 J6/K5.
- **09.12.2026 — v3 ölçümü (SC tam batch, ızgara/bölge prompt; Colab checkpoint'leri, lokal ölçüm 18:42–19:22):** SAM-IoU +0.024/+0.036
  ama M2F +0.010/+0.012 (v2 +0.019'dan küçük), CDR +0.0025 (v2 ile aynı), COCO insan maskesi −0.016/−0.030 (GA 0 dışlıyor, v2'den kötü).
  Sinyali büyütmek kazancı SAM'e özgü yapıyor; loss yolu kapandı (H1/H2 [x], H3/H8 iptal). EXPERIMENT_LOG 09.12 v3.
