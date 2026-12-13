# SAM-Guided Semantically Consistent Image Colorization

SAM'i (Segment Anything Model) pasif bir segmentasyon aracı olarak değil, eğitim sırasında
**dondurulmuş bir semantik gözlemci (frozen semantic observer)** olarak kullanan, yapı-farkındalıklı
ve semantik olarak tutarlı bir görüntü renklendirme (image colorization) yaklaşımı.

## Yaklaşımın Özeti

### Girdiler
- `x_gray`  : Gri tonlamalı görüntü (model girdisi)
- `x_rgb`   : Ground-truth renkli görüntü (süpervizyon)

### Aşama 0 — SAM LoRA Fine-Tuning (tek seferlik ön eğitim)
SAM, RGB görüntülerle eğitildiği için gri tonlamalı görüntülerde performansı düşüktür
(modalite farkı). Bu yüzden colorization eğitiminden **önce**, tek seferlik bir aşamada:

1. RGB görüntülerden gri tonlamalı kopyalar üretilir (luminance dönüşümü).
2. `x_rgb` üzerinden SAM ile pseudo-ground-truth maskeler çıkarılır
   (bkz. `sam_pseudo_gt_mask_extraction.ipynb`).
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
  (bkz. `data.ipynb`).

## Depo İçeriği
| Yol | Açıklama |
|---|---|
| `utils/data.ipynb` | Veri hazırlama (RGB → gri çiftleri, `raw_dataset/` → `dataset/`) |
| `utils/sam_pseudo_gt_mask_extraction.ipynb` | SAM ile pseudo-GT maske çıkarımı (`dataset/{train,val}/masks/` üretir) |
| `train.ipynb` | Aşama 0 — SAM LoRA fine-tuning eğitimi |
| `sam_vit_b_01ec64.pth` | SAM ViT-B checkpoint |
| `raw_dataset/` | Ham COCO 2017 verisi (`train2017/`, `val2017/`, zip arşivleri) |
| `dataset/` | Hazırlanan veri: `{train,val}/{rgb,gray}/` (+ maske çıkarımı sonrası `masks/`) |
| `documents/` | Araştırma raporu ve sunum PDF'leri |

## Yapılacaklar ve İlerleme

Şu ana kadar yapılanlar ve yapılacaklar listesi `PROGRESS.md` dosyasında tutulmaktadır.
Güncel durum için oraya bakın; tamamlanan işler orada işaretlenir.
