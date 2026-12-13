# To-do — kolaydan zora (güncel: 10.12.2026)

Takip burada; denemelerin sonuçları `EXPERIMENT_LOG.md`'de, ayrıntı `PROGRESS.md` Notlar'da.

Teşhis özeti: +SC'nin SAM kazancı gerçek ama SAM'e özgü; loss "SAM'in çıktıdaki cevabı SAM'in gri/GT'deki
cevabına eşit olsun" dediği için "SAM için griye benze" kestirmesi yetiyor (SAM'de +SC > gri-256, bağımsız
segmentörlerde +SC < gri-256). Çözüm adayları bu döngüyü kıran varyantlar. Makale Q2 hedefi: bağımsız bir
segmentörün (FastSAM, eğitimde yok) "evet" dediği bir kazanç + 3 seed + gerçek modelde (Zhang) tekrar.

Tamamlananlar (23.11): bağımsız segmentör testleri (M2F, FastSAM), sınır-kontrast, chroma bulanıklık,
desatürasyon, gri-256 düzeltmesi, Zhang problem kanıtı → sonuçlar `EXPERIMENT_LOG.md`.

**A. Eğitimsiz, lokal, ≤1 saat**
- [~] A1. (ertelendi; tam tasarım önce) Prompt-tipi teşhisi: mevcut +SC checkpoint'i kutu / çoklu-nokta prompt'uyla SAM'de ölç; kazanç
      yalnızca tek noktada mı? (30 dk) → model prompt davranışını mı ezberliyor
- [ ] A2. COCO insan-anotasyon hedefli ölçüm: mevcut çıktılar, SAM, hedef = COCO instance maskesi;
      SAM kazancı insan nesnelerinde var mı? (1 saat, val maskeleri dahil)
- [ ] A3. Bozulma dağılımı: Zhang ve baseline'da "ciddi kayıp (ΔIoU<−0.2) olan bölge yüzdesi"; problem
      anlatımı için çarpıcı sayı (20 dk)

**B. Hazırlık, lokal (24.11 — yapıldı)**
- [x] B1. `notebooks/10_full_design_v1.ipynb`: README şemasının ilk gerçek eğitimi — gri dal LoRA ep7 @ 8×8 ızgara → mask1,
      giriş [Y, sınır haritası], mask2 aynı ızgara, L = MSE + λ·(BCE+Dice)(mask2, mask1) low-res 256'da.
      Kontrol: aynı giriş, yalnız MSE. (Deney C mini ablasyondu: giriş yalnız Y, maske girişi hiç denenmemişti.)
- [x] B2. Ölçüm script'leri tam-tasarım modellerini (2 kanal + sınır haritası önbelleği) otomatik alıyor.
- [x] B3. Lokal kuru test geçti (4 train + 100 val önbellek 6 dk; iki varyant 2'şer adım; ölçüm yolu 2 kanal + harita ile çalışıyor)
- [ ] B4. Hocaya kısa not: Deney C ≠ tam tasarım; tam tasarım ilk kez eğitiliyor; LoRA ep7 gri dal yöntemde

**C. Colab eğitimi, T4, tek koşu (~5 saat), aynı veri/seed/5 epoch**
- [x] C1. Önbellek hücresi (train 5000 sınır haritası ≈ 25 dk, val 200 ≈ 1 dk)
- [x] C2. `full_mse` (kontrol, ~1 saat) ve `full_sc` (tam tasarım, ~3–4 saat) — koşu 24–25.11, Colab T4
- [x] C3. Checkpoint'ler `checkpoints/full_design/` + `dataset/val/sam_gray_edges/` lokale
- [x] C6. (26.11: sınırda olumlu — FastSAM SAM'siz +0.025 [+0.003, +0.052], M2F +0.012 p=0.11, doygunluk düzeldi; bkz. EXPERIMENT_LOG) **v2 koşusu** `notebooks/11_full_design_v2.ipynb` → `full_pgt` (hedef = orijinal SAM @ GT-RGB; taban testi
      gri-hedefli loss'un optimumunun gri görüntü olduğunu gösterdi, bkz. EXPERIMENT_LOG 25.11). Colab T4 ~4–5 saat;
      kontrol v1 full_mse. Sonra D1 (`tam_tasarim_istatistik.py`). Kriter: SAM dışı zincirde Δ GA > 0
- [x] C4. 3 seed tekrarı (seed 42 / 1 / 2; `SEED` config, dosya eki `_s1`,`_s2`; kontrol her seed'de yeniden) — koşu 26.11–4.12,
      ölçüm 4.12: SAM +0.014±0.009 (havuz anlamlı), M2F SAM'siz +0.009±0.007 (havuz GA [+0.001,+0.019]),
      FastSAM SAM'siz +0.008±0.024 (seed 1 negatif, ns), FastSAM nokta/en-iyi −0.014/−0.011 (havuz GA < 0). Bkz. EXPERIMENT_LOG 04.12
- [x] C7. Ölçümü 300 val görüntüsüne çıkar (3 seed × 300; FastSAM SAM'siz zincirinin seed gürültüsü ±0.024, bunu düşürmek için) — 5.12: havuz n=900; SAM +0.018 [+0.014,+0.022], M2F SAM'siz +0.015 [+0.010,+0.021] (kriter net),
      FastSAM SAM'siz +0.001 [−0.007,+0.008] (seed 1 yine −0.019: seed'e bağlı, nötr), ΔPSNR −0.18 dB, ΔLPIPS +0.018. Bkz. EXPERIMENT_LOG 05.12
- [x] C8. Maskesiz ablasyon (`notebooks/12_full_design_v2_nomask.ipynb`, giriş yalnız Y + v2 loss; LoRA giriş kılavuzu gerekli mi?) — 7.12, 300 val:
      loss etkisi SAM +0.025, M2F +0.014 (GA>0) = maskeli v2; maske etkisi her metrikte ≈0. Kılavuz gereksiz, yöntem sadeleşti. Bkz. EXPERIMENT_LOG 07.12

**D. Lokal ölçüm, Colab çıktısı başına 30 dk**
- [x] D1. (tam tasarım için yapıldı 25.11 — kriter karşılanmadı: SAM +0.025 anlamlı, M2F +0.006 p=0.11, FastSAM +0.008 ns) Üç segmentörle skorlama (`bagimsiz_segmentor_olcum*.py`, checkpoint'ler otomatik alınır);
      hakem FastSAM SAM'siz zincir; kriter: Δ(varyant − baseline) GA > 0

**E. Büyük işler, sonra**
- [ ] E1. Zhang ECCV16 fine-tune, geçen reçeteyle (PyTorch portu, T4'e sığar; 3–5 saat + hazırlık)
- [ ] E2. λ taraması (0.02/0.05/0.1), geçen varyantta
- [ ] E3. (e) hibrit critic (SAM + M2F-tiny) — notebook'ta hazır, zaman kalırsa
- [ ] E4. DDColor plug-in (Colab Pro gerekir); insan çalışması — gelecek iş

**G. Metrik tartışması sonrası öneriler (06.12.2026) — ucuzdan pahalıya**
Metrik doğrulamasının olası açıkları (5 madde) ve yeni fikirler (6 madde). Test 1 yapıldı (red, EXPERIMENT_LOG 06.12).
- [x] G1. Bölge seçimi yanlılığı: luminans/chroma kontrastı katmanlaması — red; SC hiçbir katmanda düşmüyor,
      bant kaydırma şişmesi düşük luminans çeyreğinde 5× (`luminans_katman_ozet.md`)
- [x] G2. (06.12 yapıldı, rapor §4.4/§4.x/§7) Zhang "başarısız" → "sınanamadı": otomatik etiketleme çöktü, metrik gerçek taşmada test edilmedi;
      rapor §4 ve limitasyonlarda ifadeyi düzelt (10 dk, test değil)
- [x] G3. (07.12: bIoU kazancı = bölge IoU kazancı, ρ=0.95; ayrışmıyor, EXPERIMENT_LOG 07.12) Model kıyasını Boundary-IoU ile de oku: 300 val bağımsız segmentör ölçümüne SAM maskelerinden bIoU ekle
      (~1 saat); v2 kazancı sınırda mı, bölge içinde mi → "sınır yapısını koruyor" iddiasına doğrudan kanıt
- [ ] G4. Kendi modelimizin gerçek taşmasını etiketle: baseline U-Net erken epoch çıktılarından 30–50 bölge,
      elle "taşma var / yanlış renk ama sınır sağlam"; metrikleri (SC, bIoU, CDR, LPIPS) karşılaştır (yarım gün + yarım gün)
- [ ] G5. Doz merdivenini Mask2Former'a koş: "yumuşak taşmayı görmüyor" SAM'e mi segmentör ailesine mi ait
      (50 bölge × 7 × 5 ≈ 1750 geçiş, ~1–1.5 saat, altyapı hazır)
- [ ] G6. Test 2: doz eksenini PSNR yerine sınır chroma kontrast kaybı yap (parametreden yeniden üretim, ~2–3 saat);
      G1 sonrası önceliği düşük
- [ ] G7. Chroma-only sonda: Y düzleştirilmiş görüntüyü SAM'e ver, skor yalnız renk yapısından; taşmaya tanım gereği
      duyarlı olur. Risk: dağılım dışı; önce 20 görüntüde bak (1 gün)
- [ ] G8. SAM logit güveni/entropisi skor olarak (maske çevrilmeden güven düşüyor mu); SAM yeniden koşar (~1 saat); en düşük olasılık
- [ ] G9. Mask2Former'ı critic yap (Colab ~5 saat; nomask notebook iskeleti): critic ailesinden bağımsızlık + FastSAM
      neden görmüyor ipucu; maskesiz ablasyondan sonra
- [ ] G10. İnsan çalışması sorusu "taşma var mı" değil "nesne sınırları hangisinde daha korunmuş" (2AFC); metrikle
      korelasyonu artırır; E4 ile birlikte
Sıra önerisi: G2 → G3 → G4 → G9 (ablasyon sonrası) → G5 → G7; G6/G8 merak edilirse.

**H. Yöntemi güçlendirme — "analiz makalesi" olmasın (06.12.2026)**
Teşhis: v2'de SC loss her batch'te 8 görüntüden yalnız birine uygulanıyordu (`i = step % B`, T4 belleği); critic
sinyali verinin 1/8'ini gördü. Küçük etkinin en olası nedeni bu; Pro+ (A100/L4) ile kısıt kalktı. Sıra: H1+H2 → H3 → H5 → H4/H6.
- [x] H1. (09.12: SAM +0.024, M2F +0.010, COCO −0.016 → kazanç SAM'e özgü, EXPERIMENT_LOG 09.12 v3) **v3a:** SC tam batch'e (`SC_PER_BATCH=8`), ızgara prompt, λ=0.05 — tek değişiklik, sinyal 8×.
      Notebook `notebooks/13_full_design_v3.ipynb` (RUN_VARIANTS grid+region ardışık; A100 ~3.5 sa/varyant, L4 ~7 sa)
- [x] H2. (09.12: SAM +0.036, M2F +0.012, COCO −0.030 → en kötü; EXPERIMENT_LOG 09.12 v3) **v3b:** tam batch + prompt'lar pseudo-GT bölgelerinden (K=8, eval örneklemesiyle aynı); v3a'ya göre tek fark prompt.
      Beklenti: nesne düzeyi kazanç büyür, FastSAM nokta negatifi kaybolur
- [ ] ~~H3~~ (iptal 09.12: v3 bağımsız hakemlerde kazanç vermedi) λ taraması (0.02 / 0.1) iyi olan v3 varyantında (`LAMBDA_CONS`, `VARIANT_TAG="_l02"`); tam batch LPIPS bedelini büyütebilir
- [ ] H4. SAM encoder özellik kaybı (x̂ ve GT embedding uzaklığı; LPIPS'in SAM'li hali): yoğun, prompt'suz, nesne düzeyi
      sinyal; maske kaybıyla birlikte → "özellik + maske uzayında tutarlılık"; "SAM'e özgü uyum" eleştirisinden uzaklaştırır
- [ ] H5. Zhang ECCV16 fine-tune — **ancak H1–H3'ten çıkan güçlü reçeteyle** (zayıf reçeteyle Zhang'da da küçük etki çıkar)
- [ ] H6. Daha büyük model / 512 çözünürlük: pretrained encoder'lı U-Net (ResNet34) L4'te rahat; 256→1024 büyütme SAM'e
      bulanık chroma gösteriyor, 512 yarıya indirir
- [ ] H7. Mask2Former critic (= G9): critic ailesinden bağımsızlık; FastSAM/M2F farkını açıklar
- [ ] ~~H8~~ (iptal 09.12, aynı gerekçe) v3 3 seed tekrarı, kazanç büyüdüyse (SEED=1,2; kontroller `full_mse_s1/s2` mevcut)

**I. Sağlamlık kontrolleri — hızlı ilerlemede atlanmış olabilecekler (07.12.2026), bu sırayla**
Gerekçe: metrik tanımı, K=8, bölge örnekleme, λ, hedef ve "anlamlı/nötr" kararları hep aynı val görüntülerinde
verildi; alternatif loss kontrolü ve λ taraması yok. I1–I3 kapanmadan hiçbir sayı "son" değil.
- [ ] I1. **Ayrı test seti:** val 300–999 arası (700 görüntü) dokunulmamış test seti ilan edilir; makaledeki son tablo
      yalnız oradan üretilir (ilk 300 = geliştirme seti). Gerek: 700 sınır haritası önbelleği (Colab ~3 dk) + ölçüm
      zinciri 700 görüntü (SAM+M2F ~1 sa/model çifti, FastSAM ~1.5 sa). Tek satırlık karar, ölçüm maliyeti var.
- [ ] I2. **Alternatif loss kontrolü:** aynı reçeteyle (giriş Y, seed 42, λ eşlenmiş) VGG algısal loss ve ucuz segmentör
      (DeepLab/M2F-tiny) CE; "SAM gerekli mi, herhangi bir algısal loss aynı işi yapar mı?" Hakemin ilk sorusu.
      Colab ~5 sa/varyant; nomask notebook iskeleti.
- [ ] I3. **λ taraması** (= H3): 0.02 / 0.1 / 0.2 iyi varyantta; "etki küçük" yargısı yalnız λ=0.05'e dayanıyor.
- [ ] I4. **Çoklu karşılaştırma:** (08.12: `tam_tasarim_istatistik.py` p_Holm + p_Holm† sütunları; ayrıca corrections §gA) son tabloda Holm/BH düzeltmesi ya da yalnız önceden ilan edilmiş 3 ana karşılaştırma
      (SAM, M2F SAM'siz, FastSAM SAM'siz); I1 ile birlikte büyük ölçüde çözülür. İstatistik scriptine bir satır.
- [x] I5. **Baseline yeterince eğitildi mi:** yalnız-MSE kontrolü 15 epoch; "MSE modeli gri girişin altına düşüyor" bulgusu
      az eğitimin artefaktı mı? Colab ~3 sa. Düşme sürüyorsa problem analizi sağlamlaşır.
- [ ] I6. **Çözünürlük kontrolü:** (08.12: gri-256/GT-256 satırları 300 val 3 segmentörde; GT 0.825→0.736, tavan; EXPERIMENT_LOG 08.12) 256→1024 büyütmenin metriğe etkisi; aynı GT görüntüleri 512 ve orijinal çözünürlükte SAM'e
      ver, gri/GT skorları ve Δ'lar değişiyor mu (lokal ~1 sa, eğitim yok).
- [x] I7. **Dairesellik (= A2):** (08.12: COCO maskesinde gri/pGT hedefli SC ZARAR, v2 havuz +0.010 çözülebilir katmanda, baseline ≥ gri-256; EXPERIMENT_LOG 08.12) ölçüm bölgelerini SAM pseudo-GT yerine COCO insan maskelerinden al, aynı Δ'ları tekrar
      ölç (lokal ~1 sa); SAM-IoU'nun kendi kendini puanlama şüphesini kapatır.
- [x] I8. **LoRA sızıntı kontrolü:** `notebooks/03_sam_lora_finetune.ipynb` / `notebooks/04_sam_lora_variants.ipynb` LoRA eğitim kümesinde val görüntüsü var mı
      (1 dk). Varsa Deney A/modalite açığı sayıları yeniden. → 08.12: train ∩ val = 0, sızıntı yok
      (`report/corrections/corrections.pdf` §sızıntı). I4 için Holm (3 ana zincir, 300 görüntü) aynı belgede hesaplandı.

- [ ] I9. **Problem analizini insan maskesiyle yeniden ölç:** Zhang ECCV16 çıktıları + baseline'lar COCO instance hedefiyle
      (`coco_bolge_olcum.py` Zhang çıktılarını alacak şekilde; lokal ~30 dk). "Gri altına düşme" pGT'ye özgüyse §4 problem
      analizi yeniden yazılır. I7'nin doğrudan sonucu.
- [ ] I7b. **COCO ölçümünde parça/bütün belirsizliği:** instance kutusu prompt'u ya da 3-maske en-iyi; çözülebilir oran %41'den
      yükselir, güç artar (lokal ~1.5 sa). Birincil metrik tanımı buna göre ilan edilir (I1 ile birlikte).

- [ ] I7c. **Deney B'yi COCO hedefiyle tekrar:** taşma üretimi pGT bölge haritasıyla (r=8/16/32 + eşit-PSNR kontrol), ölçüm
      COCO instance maskesine karşı (K=8, `coco_bolge_olcum.py` örneklemesi); pGT hedefli IoU da yan yana. Dairesellik
      itirazını Deney B için kapatır; Q2'de "pozitif kontrol" olarak kullanılabilir. Script yazılacak (~15 dk), koşu ~40 dk.
      Rapor turu bitince toplu başlatılacak (08.12 kararı).

- [x] I7d. **Model çıktılarında CDR** (08.12): v2 havuz +0.0023 [+0.0017,+0.0029], her seed GA>0, maskesiz +0.0017; Deney C/v1 ≈ 0;
      GT açığının ~%10'u. SAM'siz rakip metrik v2 lehine; ana tabloya sütun adayı. `cdr_model_ozet.md`, EXPERIMENT_LOG 08.12.

**J. Kapalı döngüsüz seri — kontrol mantığıyla, ön-kayıtlı ölçüt (09.12.2026)**

Ölçüt (ön-kayıt): COCO insan-maskesi SAM-IoU Δ ≥ +0.02, GA sıfırı dışlasın; CDR ve M2F aynı yönde; PSNR ≤0.3 dB / LPIPS ≤0.02 maliyet.
Kontrol = aynı mimari/veri/seed/init/epoch, yalnız MSE. Geçen varyant → 3 seed → held-out val 300–999. Sonuçlar EXPERIMENT_LOG 09.12.

- [x] J1. Bölge-içi chroma varyans loss'u λ=0.3/1/3 (SAM yok, pGT bölgeleri) — COCO ≈ 0, ölçütü geçmedi.
- [x] J2. VGG algısal loss (hakem kontrolü) — PSNR↑, SAM-IoU ↓0.015; "her iyi loss tutarlılık vermez" örneği.
- [x] J3. RegionUNet (bölge-ortalaması enjeksiyonu, pGT oracle) yalnız MSE — COCO +0.0066 / çözülebilir +0.0100 GA>0, maliyetsiz.
- [x] J4. RegionUNet + bölge loss λ=1 — maskesiz MSE'ye göre çözülebilir +0.019 [+0.008,+0.030]; loss'un ek payı GA'da 0 içerir.
- [x] J5. RegionUNet, oracle olmayan haritayla (gri-SAM LoRA ep7 AMG, `dataset/*/masks_gray_lora/`; `experiments/08_local_series/run_j5.sh`, 10.12 00:44–11:04):
      **kazanç kaldı** — region_mse_gri vs maskesiz MSE COCO +0.0075 [+0.0020,+0.0137], çözülebilir +0.0089 [−0.0009,+0.0191], CDR +0.0010 GA>0,
      PSNR −0.11 dB. Oracle (+0.0066) ile aynı düzey → harita kalitesi darboğaz değil. +bölge loss gri haritada ek pay yok (COCO +0.0006).
      Haritalar kalıcı, Zhang (K1) için de kullanılacak.
- [x] J6. 3 seed (10.12): havuz COCO +0.0056 [+0.0022,+0.0095], çözülebilir +0.0092 ✓; CDR/M2F sıfır. Held-out val 300–999 ölçümü
      lokalde iptal (COCO 528/700'de durduruldu, kısmi `*_heldout.json` duruyor; devam istenirse `nohup bash experiments/08_local_series/run_j6.sh > experiments/08_local_series/log_run_j6.txt 2>&1 &`).
- [ ] J7. → K1 ile birleşti.

**K. Zemin değişimi — renk basan tabanda mimari (10.12.2026 planı, GCP L4 kurulunca)**
Gerekçe: rapor §7 "Neyi yanlış yapıyor olabiliriz": sepya tabanda taşma yok, kazanç alanı dar. Hepsi aynı kontrol mantığıyla.
- [~] K0. (13.12: RunPod seçildi — Secure Cloud EU-RO-1, network volume `tez` 30 GB, S3 anahtarı `.runpod_env`; pod: RTX 4090 ya da RTX PRO 4000,
      PyTorch şablonu. Kurulum `cloud/setup.sh`; yükleme `cloud/upload.sh` (onayla); indirme `cloud/download.sh`. Pod yalnız GPU işleri için.)
- [x] K1. (14.12: koşuldu; hakem SAM'e özgü, medyan SAM-metriklerini şişiriyor/M2F 0/CDR ↓, rehber geçersiz — enjeksiyon lr 1e-5'te hareket etmedi.
      EXPERIMENT_LOG K1.) **Zhang ECCV16 fine-tune, dört satır** (`experiments/09_zhang_k1/train_zhang.py`, `experiments/09_zhang_k1/zhang_region.py`, zincir `experiments/09_zhang_k1/run_k1.sh`, özet `experiments/09_zhang_k1/summarize_zhang.py`):
      kontrol / rehber (bölge enjeksiyonu `model8` 256-kanal özelliğe, sıfır-init 1×1, harita `masks_gray_lora`) / hakem (v2 SC loss, λ=1 ve λ=5,
      n_sc=4) / eğitimsiz medyan (kontrol çıktısında, ölçümde `post/zhang_median`). Reçete: 5000 train, 5 epoch, batch 8, seed 42, lr 1e-5, BN donuk,
      Zhang 313-kutu loss + yeniden dengeleme (prior train setinden). Ölçüm 300 val: COCO insan maskesi (tümü/çözülebilir), M2F, CDR, PSNR/LPIPS,
      renklilik (Hasler-Süsstrunk, yeni). Lokal smoke: kontrol/rehber 16 görüntü OK (13.12); ölçüm zinciri 2 görüntü OK.
      **Ön-kayıtlı kriter (13.12, koşudan önce):** rehber − kontrol COCO çözülebilir ≥ +0.02 ve GA sıfırı dışlasın; M2F aynı yönde (GA ≥ 0);
      rehber − medyan COCO çözülebilir GA sıfırı dışlasın (eğitilmiş mekanizma eğitimsiz düzleştirmeyi geçmeli); renklilik kontrolün ≥ %90'ı;
      PSNR ≥ −0,3 dB. Üçü de sağlanırsa yöntem makalesi yolu açık; sağlanmazsa analiz makalesi çerçevesi.
- [x] K1b. (14.12: modül öğrendi; çözülebilir +0.011 ✓ ama M2F −0.007, CDR ↓, medyanın altında; kriter ✗. EXPERIMENT_LOG K1b.) **Rehber tekrar, param grubu:** enjeksiyon lr 1e-3 (`--inj_lr`), omurga 1e-5; aynı kriter; ~12 dk + ölçüm. Enjeksiyon ağırlık normu
      eğitim sonunda raporlanacak (hareket etti mi). `experiments/09_zhang_k1/run_k1b.sh`.
- [ ] K2. Zhang + maske-attention (aynı yere bölge-içi self-attention bloğu): enjeksiyon yetiyor mu, attention gerekli mi.
- [ ] K3. K1 olumluysa 3 seed + held-out val 300–999 (700 görüntü harita ~10 dk L4).
- [ ] K4. (lokal sepya tabanında iptal, 13.12; Zhang tabanında yapılacak) Harita ablasyonu: pGT (oracle) / gri-SAM LoRA / gri-SAM LoRA'sız → "LoRA gerekli mi" (Aşama 0'ın makaledeki yeri).
- [x] K5. (sepya tabanında 11.12: medyan çözülebilir +0.025, M2F +0.009 → eğitilmiş enjeksiyonu geçti; Zhang'da K1 tablosunun 4. satırı olacak) Test-zamanı baseline (eğitim yok): Zhang çıktısında bölge-içi chroma medyanı + sınırda kılavuzlu filtre; eğitilmiş mekanizma bunu geçmeli.
- [ ] K6. Hicsonmez tarzı adversarial segmentasyon tutarlılığı, aynı Zhang tabanında (loss yolunun en iyi hali, baseline).
- [ ] K7. Sigorta: büyük veri + MSE U-Net (50k görüntü, 20 epoch): MSE'de bile yeterli veriyle renk var mı, enjeksiyon orada ne yapıyor.
- [ ] K8. Zhang çıktılarında COCO insan maskesi ölçümü (= I9); küçük insan anketi (2AFC, 20–30 kişi, 50 çift), K1 olumluysa.
Sıra: J5 → K0 → K1 → K2 → (olumluysa) K3, K4, K5 → K6 → K8. K7 bir gece, araya.

**F. Yazım, paralel**
- [x] F1. Metrik bölümü karakterizasyon olarak (Deney B sert / meeting5 yumuşak); problem analizi Zhang ile;
      bağımsız segmentör tablolarında gri-256 satırı; related work emsal tablosu (critic türü / modalite
      uyarlaması / GT gereksinimi / sınıf bağımlılığı)
- [ ] F2. Hocayla toplantı — B2'den sonra, C1'den önce (loss tasarımı değişiyor; LoRA'nın yöntemdeki yeri)

Sıra: B3 → B4 → C1–C3 (Colab) → D1 → karar (2×2 tablo: giriş × loss) → C4–C5 → E1 → F1. A1–A3 araya sığdıkça.

Not (LoRA): bugüne kadarki ablasyonlarda U-Net girişi yalnızca Y; mask1 giriş olarak verilmedi, LoRA'lı
gri-SAM yalnızca kapalı-döngü hedefinde kullanıldı. (g)'de gri dal yok; (d) gri-dal haritasıyla LoRA'yı
yöntemde tutar. İkisinde de kullanılmazsa Aşama 0 tezde analiz bölümüne iner.

