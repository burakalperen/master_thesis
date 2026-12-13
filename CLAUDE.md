# CLAUDE.md

Bu dosya, Claude Code'un her oturumda projeyi hızla anlaması için proje bağlamını içerir.
Detaylı yöntem açıklaması için önce `README.md` dosyasını oku. Ardından **mutlaka
`PROGRESS.md` dosyasını oku** — nelerin yapıldığını ve nelerin yapılacağını oradan öğren;
bir iş tamamlandığında da ilgili maddeyi orada işaretle.

## Proje

SAM (Segment Anything Model) destekli, semantik olarak tutarlı **görüntü renklendirme
(image colorization)** araştırma projesi. Yüksek lisans / araştırma çalışması; hedef
yayınlanabilir yeni bir yöntem geliştirmek.

Ana fikir: SAM'i pasif bir segmentasyon aracı olarak değil, eğitim sırasında **dondurulmuş
bir semantik gözlemci** olarak kullanmak. Colorization modelinin çıktısı, SAM'den geçirilip
girişin SAM maskesiyle karşılaştırılarak semantik tutarlılık loss'u üretilir.

## Pipeline (kritik ayrıntılar)

1. **Aşama 0 (tek seferlik):** SAM, LoRA ile gri tonlamalı görüntülerde fine-tune edilir;
   hedef `SAM(x_gray) ≈ SAM(x_rgb)`. Sonra dondurulur.
2. **Aşama 1 (colorization eğitimi):**
   - `x_gray → SAM(frozen) → mask1`
   - `[x_gray, mask1] → colorization modeli → x_rgb_estimated`
   - `x_rgb_estimated → SAM(frozen) → mask2`
   - Loss: `MSE(x_rgb, x_rgb_estimated) + lambda*CE(mask1, mask2) + gamma*MSE(gray(x_rgb_estimated), x_gray)`
3. **Inference:** `x_gray → SAM → mask1`, sonra `[x_gray, mask1] → model → x_rgb`

⚠️ **Sık yapılan hata — asla değiştirme:** `mask2`, ground-truth `x_rgb`'den DEĞİL,
modelin ürettiği `x_rgb_estimated`'dan çıkarılır. Aksi halde CE teriminden colorization
modeline gradyan akmaz. SAM üzerinden backprop yapılmaz (deterministik fonksiyon gibi
kullanılır); yalnızca colorization modeli eğitilebilir.

## Depo Yapısı

| Yol | Açıklama |
|---|---|
| `README.md` | Yöntemin tam açıklaması |
| `PROGRESS.md` | Yapılanlar ve yapılacaklar listesi (güncel tutulur) |
| `to-do.md` | Güncel iş listesi, kolaydan zora (A–F blokları); takip burada |
| `general_plan.md` | Deney kayıtları: her denemenin kısa sonucu ve eski sorulara cevaplar (liste tutmaz) |
| `utils/data.ipynb` | Veri hazırlama: `raw_dataset/` → `dataset/{train,val}/{rgb,gray}/` |
| `utils/sam_pseudo_gt_mask_extraction.ipynb` | x_rgb'den pseudo-GT SAM maskesi çıkarımı → `dataset/{train,val}/masks/` |
| `train.ipynb` | Aşama 0 eğitim notebook'u (SAM LoRA fine-tuning) |
| `fine_tune_SAM.ipynb` | Aşama 0 LoRA iyileştirme serisi (gray_lr/sinyal/r8/aug); kayıt `training_experiments.txt` |
| `eval_modality_gap.ipynb`, `eval_bleeding_sensitivity.ipynb`, `train_colorization_ablation.ipynb` | Deney A / B / C notebook'ları |
| `meeting.md`, `meeting2.md` | Hocaya sunulan toplantı notları (10.09 ve 16.10.2026) — sonuç tabloları burada |
| `meeting2/soru*/` | Toplantı 2 sorularının script + JSON + PNG çıktıları (her klasörde README) |
| `meeting4/` | Metrik doğrulaması v2: 2AFC, CDR, bozulma kataloğu, Zhang gerçek-taşma hasadı (README var) |
| `training_experiments.txt` | LoRA deneme günlüğü (ayarlar, epoch sonuçları) |
| `sam_vit_b_01ec64.pth` | SAM ViT-B checkpoint (~375 MB) |
| `raw_dataset/` | Ham COCO 2017 verisi: `train2017/`, `val2017/`, zip arşivleri |
| `dataset/` | Hazırlanan çiftler: `{train,val}/{rgb,gray}/` (+ `masks/`) |
| `documents/` | Araştırma raporu ve sunum PDF'leri (yöntemin arka planı) |

## Çalışma Ortamı ve Kurallar

- Kod **Jupyter notebook'larda** (PyTorch). Yeni kod eklerken mevcut notebook yapısına uy.
- `raw_dataset/train2017/` ~118k görüntü içerir — bu dizinde toplu listeleme/tarama
  yapma, örnek gerekirse birkaç dosya ile yetin.
- Büyük dosyaları (`.pth`, `.zip`, COCO dizinleri) asla silme veya taşıma.
- Bu dizin bir git deposudur (13.12.2026'dan beri): uzak depo `github-burak:burakalperen/master_thesis` (kişisel hesap, SSH alias
  `github-burak`; şirket anahtarını kullanma). Veri, ağırlık, önbellek ve `.runpod_env` `.gitignore` ile dışarıda; yalnız kod, notebook,
  kısa belgeler, rapor ve küçük sonuç dosyaları gider. `rapor/hocaya_gönderilen/` hocaya gönderilen kopyadır, dokunma; tex'i `rapor/fig/`
  ile derlenir, yolu değiştirme. Commit/push yalnız kullanıcı isteyince.
- Kullanıcıyla iletişim dili: **Türkçe**.
- Bir görev tamamlandığında `PROGRESS.md`'deki checklist'i güncelle (`- [ ]` → `- [x]`);
  önemli kararları ve deney sonuçlarını aynı dosyanın "Notlar" bölümüne ekle.

## Terminoloji

- `x_gray`: gri tonlamalı giriş, `x_rgb`: ground-truth renkli görüntü,
  `x_rgb_estimated`: model çıktısı
- `mask1 = SAM(x_gray)`, `mask2 = SAM(x_rgb_estimated)`
- LoRA: SAM image encoder'ının attention katmanlarına (q_proj, v_proj) eklenen
  düşük ranklı adaptörler (r=4–8)
