# Bağımsız segmentör testi (döngüsellik kontrolü) — hazırlık 23.11.2026

## Neden
Deney C'de +SC loss, SAM-mIoU'yu 0.622 → 0.663 çıkardı; ama eğitimde optimize edilen de,
ölçen de SAM. Model SAM'e özgü bir uyum öğrenmiş olabilir (meeting5: sınır chroma kontrastı
SAM skorunu yükseltiyor). Aynı çıktılar SAM ailesinden olmayan bir segmentörle skorlanınca
kazanç kalıyor mu?

## Segmentör
Mask2Former Swin-B, COCO panoptic (`facebook/mask2former-swin-base-coco-panoptic`, transformers).
SAM'den en uzak seçim: farklı mimari ailesi, prompt'suz, kapalı sınıf sözlüğü, farklı eğitim.
FastSAM (nokta prompt'lu CNN) ikinci segmentör olarak sonra eklenebilir.

## Protokol (Deney C ile aynı)
- İlk 100 val görüntüsü, görüntü başına K=8 bölge, tek rng (SEED=0) val sırasında →
  Deney C / vaka incelemesiyle **aynı bölge ve prompt noktaları**.
- Varyantlar: gri giriş, GT-RGB (tavan), baseline, +SC pseudo-GT, +SC kapalı döngü.
- Bölge skoru:
  - `sam`: orijinal SAM, nokta prompt'u, bölge IoU (Deney C metriği, kontrol).
  - `m2f_pgt`: Mask2Former panoptik haritasında pseudo-GT bölgesiyle en çok örtüşen segmentin IoU'su.
  - `m2f_ref`: **SAM'siz zincir** — referans = GT-RGB'nin M2F haritasında pseudo-GT ile en çok
    örtüşen segment; skor = varyant haritasında referansla en çok örtüşen segmentin referansa IoU'su.
- Görüntü PSNR/LPIPS (256) Deney C ile aynı.
- İstatistik: Δ(+SC − baseline) görüntü-düzeyinde bootstrap %95 GA (bölgeler görüntü içinde
  bağımlı), Wilcoxon; bölge başına ΔSAM–ΔM2F Spearman ve işaret uyumu.

## Başarı kriteri (koşudan ÖNCE yazıldı)
- **Geçer:** `m2f_ref` için Δ(+SC − baseline) GA'sı sıfırın üstünde, en az bir +SC varyantında;
  işaret SAM ile aynı. `m2f_pgt` için de aynı yönde.
- **Kısmi:** Δ pozitif ama GA sıfırı kesiyor → "yön tutarlı, güç yetersiz"; 500 görüntüye çıkar.
- **Kalır:** Δ ≤ 0 ya da SAM ile ters yön → kazanç SAM'e özgü; makalede "SAM-ölçülü tutarlılık"
  olarak daraltılır, LoRA'sız/bağımsız-critic ablasyonu gündeme gelir.
- ΔSAM–ΔM2F Spearman > 0.3 beklenir; sıfıra yakınsa iki segmentör farklı hataları görüyor demektir
  (kazanç gerçek olsa bile "aynı şeyi ölçüyorlar" denemez).

## Dosyalar
| dosya | iş |
|---|---|
| `bagimsiz_segmentor_olcum.py [N_IMG=100]` | ölçüm; `bagimsiz_segmentor_sonuc.json` (görüntü başına kayıt, devam edebilir) |
| `bagimsiz_segmentor_istatistik.py` | tablolar → `bagimsiz_segmentor_ozet.md` |

## Maliyet
İlk koşuda M2F ağırlığı iner (~430 MB). Görüntü başına 5 SAM + 5 M2F geçişi; MPS'te
~15 s/görüntü → 100 görüntü ≈ 25–30 dk. Tek süreç, RAM sorunu yok.

## Sonuç (23.11.2026, 100 görüntü / 786 bölge) — kriter: **kısmi**
- SAM: Deney C tekrarlandı, Δ(+SC−baseline) +0.038 [+0.023, +0.054].
- Mask2Former SAM'siz zincir: baseline 0.776 < gri 0.850 (baseline'ın bozulması bağımsız doğrulandı);
  +SC Δ +0.006 / +0.009, GA sıfırı kesiyor; bölge-bazlı ΔSAM–ΔM2F korelasyonu ≈ 0.
- Uyarı: pseudo-GT bölgelerinin %88'i M2F segmentleriyle <0.5 örtüşüyor → M2F bütün-nesne
  düzeyinde ölçüyor; "hedef: pseudo-GT" sütunu bilgisiz. Parça düzeyi kazanç için prompt'lu
  bağımsız segmentör (FastSAM) 2. tur önerildi. Ayrıntı: `bagimsiz_segmentor_ozet.md`, PROGRESS Notlar.

## Sonuç 2. tur FastSAM-x (23.11.2026) — kriter: **kalır**
- SAM'siz zincir (FastSAM nokta, hedef FastSAM@GT): gri 0.821 · baseline 0.658 · +SC 0.639 / 0.646;
  Δ −0.019 [−0.040, +0.004] / −0.010 [−0.033, +0.013]. Diğer sütunlar da ≈0. Korelasyon ≈0.
- Birleşik: baseline'ın gri altına düşmesi iki bağımsız segmentörde de var; +SC kazancı ikisine de
  aktarılmıyor → kazanç SAM'e özgü. Ayrıntı: `bagimsiz_segmentor_fastsam_ozet.md`, PROGRESS Notlar.

## 300 val görüntüsü (C7, 05.12.2026)
- `bagimsiz_segmentor_olcum.py 300` / `bagimsiz_segmentor_olcum_fastsam.py 300`: ilk 100 kayıt değişmedi, 100–299 eklendi.
  Gereksinim: `dataset/val/sam_gray_edges/` ilk 300 için dolu olmalı (tam tasarım modellerinin girişi).
- Scriptler kayıtlı görüntüde yalnız **eksik modelleri** hesaplar (GT-RGB referans için yeniden üretilir, kaydedilmez);
  yeni checkpoint (ör. `nomask_*`) gelince tam geçiş gerekmez. Doğrulama: silinen bir model yeniden ölçüldü, birebir aynı.
- ultralytics 8.1.0 FastSAM son-işlem kusuru (tüm-görüntü kutusuna IoU>0.9 olan 2+ kutu → skaler atama hatası, val #119):
  `bbox_iou` yalnız ilk indeksi döndürecek şekilde sarıldı; tek-kutu yolu aynı.
- Sonuç: `tam_tasarim_seed_ozet.md` (n=900); 100'lük eski özetler `*_100val.md`. SAM +0.018, M2F SAM'siz +0.015 (GA>0),
  FastSAM SAM'siz +0.001 (seed 1 −0.019, seed'e bağlı), ΔPSNR −0.18 dB, ΔLPIPS +0.018.

## G3 — Boundary-IoU (07.12.2026): `biou_olcum.py` → kayda `scores[model]["biou"]`, `biou_istatistik.py` → `biou_ozet.md`
Gri, GT ve 6 tam tasarım seed modeli için (BIOU_ALL=1 ile hepsi). v2 − kontrol bIoU +0.018 = bölge IoU; ρ=+0.95.

## Maskesiz ablasyon (nomask, 07.12.2026)
`checkpoints/full_design/unet_nomask_{mse,pgt}.pth` (giriş yalnız Y, 1 kanal; `NOMASK` sözlüğü, `UNet` ile yüklenir) kısmi modda
ölçüldü (~1 sa: SAM+M2F 25 dk, FastSAM 35 dk). `tam_tasarim_istatistik.py` "loss etkisi (maskesiz)" ve "maske girişi etkisi
(MSE / SC altında)" satırlarını ekler. Sonuç: loss etkisi maskeli v2 ile aynı (SAM +0.025, M2F +0.014), maske etkisi ≈0 →
giriş kılavuzu gereksiz. `tam_tasarim_ozet.md`, `loss_tabani_ozet.md`, EXPERIMENT_LOG 07.12.

## I6 — 256→1024 referansları (08.12.2026)
`bo.MODELS`'e "Gri giriş 256→1024" / "GT-RGB 256→1024" (`gray256` / `gt256`, `bo.REF`) eklendi; üç ölçüm scripti ve bIoU/loss
tabanı scriptleri tanır. 300 val'de ölçüldü (kısmi mod). GT 0.825 → 0.736 (SAM); 256 modellerinin tavanı.

## I7 — COCO insan-maskesi hedefli SAM-IoU (08.12.2026): `coco_bolge_olcum.py` → `coco_bolge_sonuc.json`, `coco_bolge_istatistik.py` → `coco_bolge_ozet.md`
Anotasyon: `raw_dataset/annotations_dl/annotations/instances_val2017.json` (polygon, PIL ile doldurma; pycocotools yok).
K≤8 instance (alan ≥ 32², iscrowd=0), prompt instance içinden rastgele piksel (rng ev.SEED), hedef COCO maskesi; bo.MODELS'teki
tüm girdiler, orijinal SAM. ~20 s/görüntü (16 girdi). Özet iki katman: tüm instance'lar ve GT-RGB IoU ≥ 0.5 (SAM'in çözebildiği).
Sonuç: gri/pGT hedefli SC zarar, v2 havuz +0.010 (çözülebilir), baseline ≥ gri-256; protokoller ilişkisiz. EXPERIMENT_LOG 08.12.

## I7d — CDR (08.12.2026): `cdr_model_olcum.py [N]` → `cdr_model_sonuc.json`, `cdr_model_istatistik.py` → `cdr_model_ozet.md`
Kim vd. 2021 CDR (experiments/soru3 `cdr_ve_coklu_kontrol_degerlendirme.cdr`), 1024 çözünürlük (`CDR_RES` env), bo.MODELS'teki tüm
girdiler, SAM yok (~12 s/görüntü, 300 → 41 dk). Gri girişin CDR'ı anlamsız (chroma yok). Sonuç: v2 3 seed GA>0, eski reçeteler ≈ 0.
