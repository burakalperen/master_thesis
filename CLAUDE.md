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

## Depo Yapısı (13.12.2026 düzeni)

| Yol | Açıklama |
|---|---|
| `README.md` | Yöntemin açıklaması + depo haritası |
| `PROGRESS.md` | Yapılanlar / notlar (tarihli kayıt; tamamlanan işi burada işaretle) |
| `TODO.md` | Güncel iş listesi (bloklar A–K); takip burada |
| `EXPERIMENT_LOG.md` | Deney kayıtları: her denemenin sonucu ve okuması (liste tutmaz) |
| `notebooks/01..13_*.ipynb` | Colab notebook'ları, kronolojik: veri hazırlama (01), pseudo-GT maske (02), SAM LoRA (03–04), Deney A/B (05–06), LoRA kıyas (07), Deney C (08), v2 (09), tam tasarım v1/v2/nomask/v3 (10–13) |
| `src/colorizers/` | Zhang ECCV16 PyTorch portu (richzhang/colorization) |
| `experiments/01_modality_gap/` | Toplantı 2 soru 1: epoch taraması, 1000 görüntü çok-metrik; `core/sam_lora_core.py` = ortak çekirdek (veri yükleyici, SAM+LoRA, prompt protokolü; `ev` modülü) |
| `experiments/01b_modality_gap_figures/` | Soru 1 görselleri (png'ler git dışı) |
| `experiments/02_loss_gradient/` | Soru 2a: loss differentiable mı (birim test, gradyan haritası, negatif kontrol); `gradyan_birim_testi.py` = U-Net sınıfı + `gt` modülü |
| `experiments/03_loss_stability/` | Soru 2b: öğrenme eğrileri |
| `experiments/04_metric_case_study/` | Soru 3: vaka incelemesi, CDR (`cdr_ve_coklu_kontrol_degerlendirme.py` = `cd` modülü), sentetik bleeding üreteçleri |
| `experiments/05_metric_validation_v2/` | Metrik doğrulaması v2: 2AFC, bozulma kataloğu, Zhang gerçek-taşma hasadı (README var) |
| `experiments/06_independent_segmentors/` | Bağımsız segmentör testi ve TÜM model ölçümleri: `bagimsiz_segmentor_olcum.py` (`bo`: model kaydı, SAM/M2F), `coco_bolge_olcum.py`, `cdr_model_olcum.py`, `*_istatistik.py`; sonuç JSON/md'ler burada |
| `experiments/07_dose_ladder/` | Doz merdiveni (yumuşak sentetik taşma, eşit-PSNR kontroller) |
| `experiments/08_local_series/` | Lokal eğitim serisi (Seri J): `train_unet.py`, `region_unet.py`, `gray_sam_region_maps.py` (J5 haritaları), `summarize.py`→`summary.md`; zincirler `run_*.sh`; `log/`, `backup/` git dışı |
| `experiments/09_zhang_k1/` | Zhang K1/K1b: deney kartı README, `train_zhang.py`, `zhang_region.py`, `summarize_zhang.py`→`summary_zhang.md`, `run_k1.sh`/`run_k1b.sh`, cfg/log/sonuç JSON/panel |
| `cloud/` | RunPod: `setup.sh` (pod kurulum), `upload.sh` / `download.sh` (S3 sync; anahtar `.runpod_env`, git dışı); deney zincirleri ilgili deney klasöründe (`experiments/09_zhang_k1/run_k1*.sh`) |
| `report/` | `progress_report.tex/pdf` (ilerleme raporu), `fig/`, `make_output_panels.py`, `corrections/` (düzeltme analizleri), `sent/<tarih>/` (hocaya gönderilen kopyalar, dokunma) |
| `docs/` | `meetings/` (toplantı notları), `background/` (ön rapor/sunum PDF), `writeups/`, `literature/`, `publication_plan.md`, `lora_training_log.txt` |
| `checkpoints/` (git dışı) | `sam_lora_gray_epoch*.pth`, `full_design/`, `seri/`, `zhang/` |
| `dataset/` (git dışı) | `{train,val}/{rgb,gray,masks,masks_gray_lora,sam_gray_edges}/` |
| `raw_dataset/` (git dışı) | Ham COCO 2017: `train2017/`, `val2017/`, `annotations_dl/` |
| `sam_vit_b_01ec64.pth` (git dışı) | SAM ViT-B checkpoint (~375 MB) |

Yol kuralı: script'ler kökü `TEZ_BASE` ortam değişkeninden (yoksa lokal sabit yol) alır; bulutta `TEZ_BASE=/workspace/master`.
Script'ler birbirini `importlib` ile göreli yoldan yükler; klasör taşırken derinliği koru.

## Çalışma Ortamı ve Kurallar

- Eğitim notebook'ları Colab'da (`notebooks/`), ölçüm/analiz script'leri lokalde (`experiments/`), GPU işleri RunPod'da (`cloud/`). Yeni kod eklerken ilgili deney klasörüne koy; os.path kullan (pathlib yok).
- `raw_dataset/train2017/` ~118k görüntü içerir — bu dizinde toplu listeleme/tarama
  yapma, örnek gerekirse birkaç dosya ile yetin.
- Büyük dosyaları (`.pth`, `.zip`, COCO dizinleri) asla silme veya taşıma.
- Bu dizin bir git deposudur (13.12.2026'dan beri): uzak depo `github-burak:burakalperen/master_thesis` (kişisel hesap, SSH alias
  `github-burak`; şirket anahtarını kullanma). Veri, ağırlık, önbellek ve `.runpod_env` `.gitignore` ile dışarıda; yalnız kod, notebook,
  kısa belgeler, rapor ve küçük sonuç dosyaları gider. `report/sent/<tarih>_vN/` hocaya gönderilen kopyalardır (v1: ilk e-posta, teslim edilemedi; v2: 13.12 akşam gönderilen, tex+pdf+fig
  kendi içinde derlenir), dokunma. Commit/push yalnız kullanıcı isteyince.
- Kullanıcıyla iletişim dili: **Türkçe**.
- Bir görev tamamlandığında `PROGRESS.md`'deki checklist'i güncelle (`- [ ]` → `- [x]`);
  önemli kararları ve deney sonuçlarını aynı dosyanın "Notlar" bölümüne ekle.

## Terminoloji

- `x_gray`: gri tonlamalı giriş, `x_rgb`: ground-truth renkli görüntü,
  `x_rgb_estimated`: model çıktısı
- `mask1 = SAM(x_gray)`, `mask2 = SAM(x_rgb_estimated)`
- LoRA: SAM image encoder'ının attention katmanlarına (q_proj, v_proj) eklenen
  düşük ranklı adaptörler (r=4–8)
