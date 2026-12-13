# Meeting 5 — Duyarlılık + Seçicilik v2 (kenar-duyarlı sızıntı ve chroma alt-örnekleme)

Semantik tutarlılık skorunun (SAM nokta-prompt'lu bölge IoU'su) color bleeding'e
**duyarlı** (doz arttıkça monoton düşer) ve **seçici** (eşit-PSNR'lı taşmasız hasarda
düşmez) olduğunu, Deney B'nin iptal edilen halka üreteci yerine iki yeni üreteçle
yeniden göstermek. Hazırlık: 19.11.2026.

## Neden yapıldı

- Deney B (30.08.2026) duyarlılık ayağını **halka** üreteciyle (bölge ortalama
  chroma'sının sınırdan r px sert dolgu olarak taşırılması) kanıtlamıştı. Meeting 4'te
  halka iptal edildi: sert sınır gerçekçi değil ve eşleşmiş-doz testinde alt-örnekleme
  üretecinde CDR/LPIPS metriğimizi geçti. İptalin yerine yeni bir duyarlılık merdiveni
  koşulmamıştı; duyarlılık iddiası iptal edilmiş bir üretece dayanıyordu.
- Zhang ECCV16 gerçek-taşma ölçümü (meeting4) olumsuz çıktı: Kim 2021 kriteriyle
  otomatik etiketlenen bölgelerde hiçbir metrik (CDR dahil) taşmayı yanlış renkten
  ayıramadı. Sentetik kanıtın daha sağlam kurulması bu yüzden daha da önemli.
- Literatür emsali: Boundary IoU (Cheng et al., CVPR 2021) kendi metriğini sentetik
  sınır bozulmalarıyla doğruluyor; IQA geleneği (TID2013 / KADID-10k) metrikleri bozulma
  aileleri üzerinden kıyaslıyor. Bu deney o kalıba oturuyor.

## Üreteç ve kontrol seti kararı (20.11.2026) — meeting4 2AFC ile ortak set

> Bu bölüm nihai karardır. Aşağıdaki "Neden böyle yapıldı" bölümü ve mevcut script'ler
> henüz eski tasarımı (A guided / B / C1A-C1B / C2 / C3 / D, s-merdiveni) yansıtır;
> set onaylandı, script'ler bu bölüme göre yeniden yazılacak.

Meeting 4'teki eşleşmiş-doz ayırt edicilik testi ("2AFC") ile buradaki doz-monotonluk
testi **aynı üreteç ve kontrol setini** kullanır; tek fark doz sayısıdır (2AFC tek doz,
burada 5 kademeli PSNR merdiveni `{42, 38, 34, 30, 26}` dB). Her varyant hedef PSNR'a
ikili aramayla eşlenir; ulaşamayan görüntü `tavan=true` ile işaretlenir.

### Taşma üreteçleri (3)

Seçim ilkesi: her üretecin literatürde **gerçek bir taşma mekanizmasına** karşılığı olsun
ve üçü birlikte iki ekseni (operatör × destek) kapatsın.

| Üreteç | Operatör | Destek | Literatür dayanağı |
|---|---|---|---|
| Color diffusion | chroma'ya Gauss yayılımı (ortalama alıcı) | global | KADID-10k #4 "color diffusion" (IQA standart bozulması) |
| Chroma alt-örnekleme | chroma 1/s çözünürlükte üretilip bilinear büyütme | global | codec 4:2:0 / JPEG chroma alt-örneklemesi; CNN decoder'ın düşük-çözünürlük chroma mekanizması |
| A′ komşu-renk sızıntısı | komşu bölgenin ortalama chroma'sı sınırın öbür yanına `exp(-d/s)` ağırlığıyla **karıştırılır** (yumuşak aktarım, sert dolgu değil) | yalnız pseudo-GT bölge sınırı bandı | Levin 2004 / Kim 2021'in taşma tanımı: "renk komşudan sızar, mesafeyle söner" |

2×2 okuması: {ortalama alıcı, renk aktarıcı} × {global, sınır-yerel}. Boş kalan hücre
"sınır-yerel ortalama alıcı" = sınır-bandı alt-örnekleme; **bilerek çıkarıldı**, aşağıda.

**A neden guided filter değil A′ oldu:** 3 görüntülük probe'da guided-filter (bantta
bulanıklaştırma) s=32, eps=1.0'da bile 35–44 dB'de tavana takıldı; bant içi
bulanıklaştırma chroma'yı yerel ortalamaya çeker, yerel ortalama orijinale yakındır, MSE
küçük kalır. Halka (komşu rengini **taşıyan** sert dolgu) aynı görüntülerde 22–27 dB'ye
iner. A′ halkanın yumuşatılmış halidir: taşıma operatörü (doz 26 dB'ye iner) +
`exp(-d/s)` sönüm (sert sınır yok). Kenar geçirgenliği (`exp(-|∇Y|²/τ)`) dozu
düşürdüğü için ana tabloda yok; istenirse ek materyalde.

**Elenenler ve nedeni:**
- *Halka (Deney B):* sert dolgu gerçekçi değil, meeting4'te iptal; A′ onun yerini alır.
- *Sınır-bandı alt-örnekleme (meeting4):* literatürde karşılığı yok (bizim ara formumuz);
  operatörü global alt-örneklemeyle, desteği A′ ile aynı → 2×2'de fazlalık; büyük
  faktörde bant içi ortalamaya dönüşüp aynı 35 dB tavanına takılıyor. Meeting4 sonuçları
  "ön deney" olarak ekte kalır, ana metne girmez.
- *Kromatik aberasyon (Cb +d / Cr −d):* taşma değil, kanal kayması; TID2013'te var ama
  bizim hata modumuzla ilgisi zayıf.

### Kontroller (3 + 1)

Seçim ilkesi: kontrolün meşruiyeti literatürden değil **deney mantığından** gelir;
hipotezin karşıt önermesini ("metrik eşit PSNR'da sınır-yerel olmayan bozulmaya tepki
vermez") izole eden, taşma yapmayan eşit-PSNR hasar. Her kontrol bir taşma üretecinin
desteğini taşmasız kaplar.

| Kontrol | Nerede | Neyi kapatır | Literatür |
|---|---|---|---|
| Global chroma kayması | tüm görüntü, sabit Cb/Cr ofseti | global taşmaların (diffusion, alt-örnekleme) taşmasız ikizi; Deney B ile süreklilik | KADID-10k #5 "color shift" — **birebir var** |
| Ton döndürme | tüm görüntü, Cb/Cr düzleminde açı | chroma'ya dokunan ama yapıyı korumayan KADID-tipi renk bozulması | KADID #7/#8 ve TID2013 #23 doygunluk ailesinin ton ekseni — **yakın akraba**, birebir değil |
| İç-bölge kayması | bölge çekirdeği (erode 25+15 px, feather 15), sınıra dokunmaz | colorization'ın ikinci hata modu "yanlış renk, doğru sınır" (Zhang 2016, Kim 2021, DDColor taşmadan ayrı sayar) | sentetik bozulma olarak **yok**; hata taksonomisine atıfla savunulur |
| Bant kaydırma (C1, A′ ikizi) | A′ ile **aynı piksel kümesi, aynı ağırlık haritası** | "hasarı başka yere koydunuz" itirazı: tek fark komşunun rengi yerine sabit ofset; sınırın iki yanı aynı yöne kayar, chroma farkı ve sınır korunur | **yok**, bizim tasarım; deneyin en güçlü kontrolü, literatürde olmaması katkıdır |

Ton döndürme yerine KADID #7 doygunluk ölçekleme ("iki kontrol KADID'den birebir") de
mümkündü; doygunluk düşürme düşük chroma'lı görüntülerde eşit PSNR'a ulaşamayıp tavana
takıldığı için ton döndürme tercih edildi. Kontroller de merdivene konur: seçicilik
eğrisi (taşmada düşen, kontrolde düz skor) oradan çıkar.

### Makalede anlatım
Taşma üçlüsünün her birinin bir kaynağı var (KADID / codec / Levin-Kim); kontroller
"eşlenmiş-doz kontrol" (psikofizik + IQA duyarlılık analizi geleneği) olarak sunulur.
Hakeme verilecek cevap: taşma üreteçleri gerçek hatayı taklit eder (kaynak şart),
kontroller hipotezin karşıt önermesidir (standart bozulma olmak zorunda değil).

### Maliyet
7 varyant × 5 doz + orijinal = 36 SAM forward / görüntü.

| | 300 görüntü | 500 görüntü |
|---|---|---|
| MPS (≈1.3 s/forward) | ≈3.9 saat | ≈6.5 saat |
| T4 (≈0.5 s/forward) | ≈1.5 saat | ≈2.5 saat |

CDR alt kümesi (50 görüntü) ek ≈20 dk CPU. Görüntü sayısı henüz kararlaştırılmadı.

### Bölge seçimi ve gözle eleme akışı (20.11.2026)
Her iki test bölge-bazlıdır: görüntü başına 1 bölge (d_gt en yüksek aday; alan/sınır/çekirdek
eşikleri `experiments/05_metric_validation_v2/bolge_secim_uret.py`), bozulmalar bölge+halka içinde yerel PSNR'a eşlenir,
skor yalnız o bölgede (tek seed'li prompt, IoU + Boundary-IoU). Adaylar
`uretec_kontrol_karsilastirma.py` ile 34 dB referans dozda 2×4 panel olarak üretilir
(üst: 3 taşma, alt: 4 kontrol), kullanıcı **skor görmeden** uyaran geçerliliğine göre
(bölge geçerli mi, taşma görünür mü) beğenmediklerini siler; manifest silinenleri tekrar
üretmez, eksik kalırsa aynı komut kaldığı indeksten devam eder. Hedef 300 bölge (~450 aday).
Ana sonuç için otomatik ölçütle seçilen tam küme de raporlanır; gözle elenen alt küme ek
materyalde aynı yönde gösterilir (seçim yanlılığı itirazına karşı). Eleme oranı ve nedenleri
not edilir. 34 dB kademesi aynı zamanda 2AFC verisidir; ayrı 2AFC koşusu gerekmez.

```bash
python3 experiments/07_dose_ladder/uretec_kontrol_karsilastirma.py 450 34   # aday üret (~1–1.5 saat CPU)
# PNG'leri gözle ele; kalan < 300 ise eksik kadar tekrar:  ... 60 34
```

## Neden böyle yapıldı

### İki taşma üreteci, tek üreteç değil
İkisi de birer hipotez; literatürde "bleeding budur" diye doğrulanmış üreteç yok.

| Üreteç | Taklit ettiği mekanizma | Hasarın yeri |
|---|---|---|
| **A. Kenar-duyarlı sızıntı** (`edge_bleed`) | Levin 2004 / Kim 2021 tarifi: renk zayıf luminance kenarından sızar, güçlü kenarda durur | yalnızca pseudo-GT bölge sınırı bandı, `exp(-d/s)` ile sönümlü; bölge içi dokunulmaz |
| **B. Chroma alt-örnekleme** (`chroma_subsample`) | CNN decoder mekanizması: chroma 1/s çözünürlükte üretilip bilinear büyütülür | tüm görüntü; bölge içi ince renk dokusu da silinir |

A'nın operatörü: chroma'yı Y rehberliğinde guided filter (yarıçap `s`, eps 2e-3) ile
yaymak, sonra farkı sınır bandındaki yumuşak ağırlıkla karıştırmak. Y her iki üreteçte de
değişmez (|ΔY|max her görüntüde kaydedilir).

B'de hasarın yarısı bölge içinde olduğu için sınır metriğimizin LPIPS/CDR'a karşı geride
kalması beklenir; bu bir kusur değil, metriğin tanımıdır ("sınırdan geçen renge duyarlı,
bölge içi düzleşmeye değil"). Reviewer'ın bulacağı zayıflık tablonun içine bilerek konur.

### Doz merdiveni
`s ∈ {2, 4, 8, 16, 32}` + `s=0` (orijinal). Deney B ile aynı merdiven, aynı 500 val
görüntüsü, aynı seed → **birebir aynı 3923 bölge/nokta çifti** (K=8, seed 0, sıralı rng).
Üç kademe yerine beş: eğrinin şekli, doyum noktası ve gerçek doz bandına (≈22–26 dB)
inen kademe görülsün diye.

### Kontroller: taşma yapmayan, eşit-PSNR hasar
Her kademede kontrol, **o kademenin** taşmalı görüntüsünün MSE'sine ikili aramayla eşlenir
(PSNR kademe içinde eşit, kademeler arasında düşer; monotonluk taşmalı sütunda,
seçicilik satır içinde okunur).

| Kontrol | Nerede | Neyi kapatır | N |
|---|---|---|---|
| **C1. Bant kaydırma** (ana) | A ile **aynı sınır bandı, aynı ağırlık** | "hasarı başka yere koydunuz" — sınırın iki yanı aynı miktar kayar, chroma farkı korunur, sınır silinmez | 500 |
| C2. İç-bölge kayması | bölge çekirdeği (erode 25+15 px, feather 15) | "renk yanlış ama sınır doğru" | 200 |
| C3. Global kayma | tüm görüntü | Deney B ile süreklilik | 200 |

C1, A'nın ve B'nin MSE'sine ayrı ayrı eşlenir (iki üreteç için iki kontrol ikizi);
C2/C3 yalnızca A'ya eşlenir. Kayma yönü görüntü başına seed'li rastgele (Cb-Cr açısı).
Tavana takılan (hedef MSE'ye ulaşamayan) kontroller `tavan=true` ile işaretlenir ve
istatistikte ayrı raporlanır.

### Üçüncü eksen: gerçek hata yönünde interpolasyon
`chroma(α) = (1−α)·chroma_GT + α·chroma_baseline`, α ∈ {0.25, 0.5, 0.75, 1}, Y = GT.
Baseline = Deney C'nin yalnız-MSE U-Net'i (`checkpoints/unet_baseline.pth`, 256 px çıktı
1024'e büyütülür). Sentetik değil: gerçek model hatasının yönünde monotonluk. Kontrol
ikizi yok; işi Zhang negatifinin açığını kısmen kapatmak.

### Metrikler
mIoU ve **Boundary-IoU** (bölge başına, orijinal SAM, LoRA kapalı — metrik tarafsızlığı),
PSNR ve LPIPS (geçerli kırpım), **CDR** (Kim 2021; SLIC CPU'da pahalı → ilk `N_CDR=50`
görüntü). Rakip metrikler aynı merdivende raporlanır; LPIPS/CDR'ın da düşmesi sorun
değil, ayrım seçicilik satırında yapılır.

### Baştan yazılan geçer/kalır kriteri
1. Taşmalı mIoU 5 kademenin 5'inde monoton düşer (A ve B ayrı ayrı).
2. Her kademede A'nın mIoU düşüşü, C1 düşüşünün en az **3 katı** (bootstrap %95 GA alt
   sınırı > 1).
3. Boundary-IoU, mIoU'dan daha dik düşer (sınır hasarı iddiası).
4. İnterpolasyon ekseninde mIoU α ile monoton düşer.
Kriteri sonuçtan sonra koymak reviewer'ın yakaladığı klasik hata; bu yüzden burada.

## Dosyalar (yeni, bölge-bazlı tasarım)

| Dosya | Ne yapar |
|---|---|
| `uretec_kontrol_karsilastirma.py` | Aday bölge paneli üretimi (3 taşma + 4 kontrol, 34 dB), manifest, kaldığı yerden devam. |
| `uretec_kontrol_karsilastirma/` + `_manifest.json` | 458 aday panel ve parametreleri. |
| `elenenler.txt` | Gözle eleme listesi (silmeden; her satır `valXXXX_rYY`). İstatistik tam küme + elenmiş alt küme raporlar. |
| `bolge_olcum.py` | Ölçüm: `[DOZLAR] [N_BOLGE] [N_CDR] [N_WORKERS]`. 2AFC: `34 0 50 6`; monotonluk: `42,38,34,30,26 100 50 6`. Aynı JSON'a yazar, eksik hücreleri tamamlar. |
| `bolge_olcum_sonuc.json` | Ham ölçüm (bölge × varyant × doz). |
| `bolge_istatistik.py` *(yazılacak)* | `eslenmis_doz_ozet.md`, `monotonluk_ozet.md`, `monotonluk_egrileri.png`. |
| `duyarlilik_secicilik_*_eski.py` | Eski (görüntü-bazlı, A-guided/B/D) tasarım; kullanılmıyor. |

## Dosyalar (eski tasarım)

| Dosya | Ne yapar |
|---|---|
| `duyarlilik_secicilik_olcum.py` | Ölçüm. Görüntü başına tüm varyantları üretir, SAM'den geçirir, JSON'a yazar (ara kayıtlı, kesilirse aynı komutla devam). `N_IMAGES` / `N_CTRL_EXTRA` / `N_CDR` argümanla. |
| `duyarlilik_secicilik_istatistik.py` | SAM'siz, saniyelik: kademe tabloları, seçicilik oranları (bootstrap GA), monotonluk, Wilcoxon, 2×2 figür. |
| `duyarlilik_secicilik_sonuc.json` | Ham ölçüm (görüntü × varyant × bölge IoU/bIoU, PSNR, LPIPS, CDR, parametreler). |
| `duyarlilik_secicilik_ozet.md` + `duyarlilik_secicilik_egrileri.png` | İstatistik çıktısı. |

Üreteç/yardımcı kodlar `experiments/04_metric_case_study/` ve `experiments/02_loss_gradient/`
modüllerinden yüklenir (`sentetik_bleeding_gorseli_uret`, `cdr_ve_coklu_kontrol_degerlendirme`,
`gradyan_birim_testi` → U-Net).

## Kullanım

```bash
# sanity check (3 görüntü, hızlı)
python3 experiments/07_dose_ladder/duyarlilik_secicilik_olcum.py 3 3 3
# tam koşu (500 görüntü; C2/C3 ilk 200; CDR ilk 50)
python3 experiments/07_dose_ladder/duyarlilik_secicilik_olcum.py 500 200 50
python3 experiments/07_dose_ladder/duyarlilik_secicilik_istatistik.py
```

Tahmini süre (tam koşu): görüntü başına 1 + 5×4 + 4 = 25 SAM forward, ilk 200 görüntüde
+10 (C2/C3) → ≈ 14.5k forward; MPS ≈ 5–5.5 saat, T4 ≈ 2 saat; CDR 50 görüntüde ≈ 1 saat CPU
(ölçüm sırasında seri). Sanity check ile ölçülen gerçek hız README'nin altına yazılır.
Sonuç: Notlar → PROGRESS.md.

## Luminans katmanlama (06.12.2026) — `luminans_katman.py` → `luminans_katman_ozet.md`
Bölge seçimi yanlılığı kontrolü: sınır luminans/chroma kontrastına göre katmanlanmış yeniden okuma (SAM yok).
SC hiçbir katmanda yumuşak taşmaya düşmüyor; bant kaydırma şişmesi düşük luminans çeyreğinde 5× büyük (bIoU +0.099);
tek zayıf sinyal bIoU + alt-örnekleme + 26 dB + düşük luminans yarısı (−0.091, n=25). Ayrıntı EXPERIMENT_LOG 06.12.
