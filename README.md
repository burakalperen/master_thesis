# SAM-Guided Semantically Consistent Image Colorization

SAM'i (Segment Anything Model) pasif bir segmentasyon aracı olarak değil, eğitim sırasında
**dondurulmuş bir semantik gözlemci (frozen semantic observer)** olarak kullanan, yapı-farkındalıklı
ve semantik olarak tutarlı bir görüntü renklendirme (image colorization) yaklaşımı.

## Depo haritası

Depo bir araştırma günlüğüdür; sonuçlar için önce `report/progress_report.pdf` (ilerleme raporu, başında bölüm bölüm kısa özet),
sonra `PROGRESS.md` (tarihli kayıt) ve `EXPERIMENT_LOG.md` (deney okumaları) okunmalı. Yapı:

| Klasör | İçerik |
|---|---|
| `notebooks/` | Colab eğitim/değerlendirme notebook'ları, kronolojik numaralı (01 veri hazırlama … 13 tam tasarım v3) |
| `experiments/01_modality_gap/` … `07_dose_ladder/` | Toplantı sorularının ve metrik doğrulamasının script, JSON ve özet (md) çıktıları; her klasörde README |
| `experiments/06_independent_segmentors/` | Bağımsız segmentör (Mask2Former, FastSAM), COCO insan maskesi ve CDR ölçümleri; bütün modellerin ortak sonuç dosyaları |
| `experiments/08_local_series/` | Lokal eğitim serisi (Seri J, bölge enjeksiyonu) ve Zhang tabanlı K1 deneyi |
| `src/colorizers/` | Zhang ECCV16 PyTorch portu |
| `cloud/` | RunPod kurulum, koşu ve S3 aktarım script'leri |
| `report/` | İlerleme raporu (tex/pdf), figürler, düzeltme analizleri, hocaya gönderilen kopyalar (`sent/`) |
| `docs/` | Toplantı notları, arka plan belgeleri, literatür, yayın planı |
| `dataset/`, `raw_dataset/`, `checkpoints/` | Git dışı: veri, COCO ham verisi, model ağırlıkları |

Kök dosyalar: `PROGRESS.md` (yapılanlar), `TODO.md` (iş listesi), `EXPERIMENT_LOG.md` (deney kayıtları), `CLAUDE.md` (çalışma kuralları).

## Yaklaşımın Özeti

### Girdiler
- `x_gray`  : Gri tonlamalı görüntü (model girdisi)
- `x_rgb`   : Ground-truth renkli görüntü (süpervizyon)

### Aşama 0 — SAM LoRA Fine-Tuning (tek seferlik ön eğitim)
SAM, RGB görüntülerle eğitildiği için gri tonlamalı görüntülerde performansı düşüktür
(modalite farkı). Bu yüzden colorization eğitiminden **önce**, tek seferlik bir aşamada:

1. RGB görüntülerden gri tonlamalı kopyalar üretilir (luminance dönüşümü).
2. `x_rgb` üzerinden SAM ile pseudo-ground-truth maskeler çıkarılır
   (bkz. `notebooks/02_sam_pseudo_gt_masks.ipynb`).
3. SAM'in image encoder'ına LoRA adaptörleri eklenir; geri kalan tüm ağırlıklar donuk kalır.
4. `SAM(x_gray) ≈ SAM(x_rgb)` olacak şekilde hizalama kaybı (CE / Dice / KL) ile eğitilir.
5. Fine-tune edilmiş SAM **dondurulur** ve sonraki aşamada sabit olarak kullanılır.

### Aşama 1 — Colorization Model Eğitimi
1. `x_gray` → **SAM (frozen)** → `mask1`
2. `[x_gray, mask1]` → **Colorization modeli (eğitilebilir)** → `x_rgb_estimated`
3. `x_rgb_estimated` → **SAM (frozen)** → `mask2`
   > ⚠️ Not: `mask2` ground-truth `x_rgb`'den DEĞİL, modelin ürettiği `x_rgb_estimated`'dan
   > çıkarılır. Aksi halde `CE(mask1, mask2)` terimi model parametrelerine bağlı olmaz ve
   > bu loss teriminden colorization modeline gradyan akmaz. (Sunumdaki diyagram:
   > "MASK2 FROM COLORIZED IMAGE")
4. Loss hesaplanır ve **yalnızca colorization modeli** güncellenir (SAM freeze).

### Loss Fonksiyonu

```
L = MSE(x_rgb, x_rgb_estimated)                     # 1. Piksel seviyesinde renk doğruluğu
  + lambda * CE(mask1, mask2)                       # 2. Semantik tutarlılık (SAM süpervizyonu)
  + gamma  * MSE(gray(x_rgb_estimated), x_gray)     # 3. Parlaklık (luminance) korunumu
```

| Terim | Seviye | Amaç |
|---|---|---|
| `MSE(x_rgb, x_rgb_estimated)` | Piksel | Tahmin edilen rengin ground-truth'a yakınlığı |
| `CE(mask1, mask2)` | Bölge / semantik | Renklendirme sonrası segmentasyonun bozulmaması |
| `MSE(gray(x_rgb_estimated), x_gray)` | Piksel | Yapı ve parlaklığın korunması |

### Aşama 2 — Inference
```
x_gray → SAM(frozen) → mask1
[x_gray, mask1] → Colorization modeli → x_rgb
```

## Eğitim Stratejisi
- **SAM ağırlıkları:** freeze (LoRA fine-tuning sonrası dahil; sadece M1/M2 üretmek için
  deterministik fonksiyon gibi kullanılır, üzerinden backprop yapılmaz).
- **Colorization modeli:** eğitilebilir (U-Net / encoder-decoder tabanlı, mask1 kanal
  olarak concatenate edilir).
- **Veri:** COCO 2017 (`raw_dataset/train2017/`, `raw_dataset/val2017/`); RGB → gri
  dönüşümüyle çiftler üretilip `dataset/{train,val}/{rgb,gray}/` altına yazılır
  (bkz. `notebooks/01_prepare_dataset.ipynb`).

## Depo İçeriği
| Yol | Açıklama |
|---|---|
| `notebooks/01_prepare_dataset.ipynb` | Veri hazırlama (RGB → gri çiftleri, `raw_dataset/` → `dataset/`) |
| `notebooks/02_sam_pseudo_gt_masks.ipynb` | SAM ile pseudo-GT maske çıkarımı (`dataset/{train,val}/masks/` üretir) |
| `notebooks/03_sam_lora_finetune.ipynb` | Aşama 0 — SAM LoRA fine-tuning eğitimi |
| `sam_vit_b_01ec64.pth` | SAM ViT-B checkpoint |
| `raw_dataset/` | Ham COCO 2017 verisi (`train2017/`, `val2017/`, zip arşivleri) |
| `dataset/` | Hazırlanan veri: `{train,val}/{rgb,gray}/` (+ maske çıkarımı sonrası `masks/`) |
| `docs/background/` | Araştırma raporu ve sunum PDF'leri |

## Yapılacaklar ve İlerleme

Şu ana kadar yapılanlar ve yapılacaklar listesi `PROGRESS.md` dosyasında tutulmaktadır.
Güncel durum için oraya bakın; tamamlanan işler orada işaretlenir.
