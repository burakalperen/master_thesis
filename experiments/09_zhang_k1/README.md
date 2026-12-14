# K1 / K1b — Zhang ECCV16 tabanında dört satır (13–14.12.2026)

Deney kartı. Ayrıntılı okuma: `EXPERIMENT_LOG.md` (K1, K1b), rapor §6.8. Kod (bu klasörde): `train_zhang.py` (eğitim, üç mod), `zhang_region.py` (model sarmalayıcı, Lab, loss, enjeksiyon), `summarize_zhang.py` (özet tablo), `run_k1.sh` / `run_k1b.sh` (pod zincirleri). Ortak altyapı: `../08_local_series/` (veri yükleyici, region_mean), `../06_independent_segmentors/` (ölçüm). Eski:
`zhang_region.py`, `summarize_zhang.py`; zincirler `experiments/09_zhang_k1/run_k1.sh`, `experiments/09_zhang_k1/run_k1b.sh`; ortam `cloud/setup.sh` (RunPod RTX 4090).

## Satırlar
| tag | mod | not |
|---|---|---|
| `kontrol` | Zhang fine-tune, SAM yok | lr 1e-5, 5 epoch, 5000 train, seed 42, BN donuk |
| `rehber_gri` | bölge enjeksiyonu, lr 1e-5 (K1) | **geçersiz**: modül hareket etmedi (|W|=0.18) |
| `rehber_gri_injlr` | bölge enjeksiyonu, inj lr 1e-3 (K1b) | geçerli rehber satırı (|W|=6.8) |
| `hakem_l1`, `hakem_l5` | v2 SC loss, λ=1 / 5, n_sc=4 | SAM döngüde |
| medyan | eğitimsiz, kontrol çıktısında bölge medyanı | ölçümde `post/zhang_median_1.0` / `_0.5` |
| `Zhang orijinal` | fine-tune yok | referans |

## Ek: oracle renk testi (14.12, eğitimsiz, `run_oracle_renk.sh`)
Kontrol çıktısında bölge rengi GT ortalamasına kaydırılır (`post/zhang_oraclemean_1.0` yapı korunur, `post/zhang_oracleflat_1.0` düz). Sonuç: PSNR +3 dB, SAM-metrikleri +0.09, M2F yalnız +0.01 → bağımsız segmentörün gördüğü hata bölge-altı ölçekte. Satırlar `summary_zhang.md` içinde.

## Bu klasördeki dosyalar
- `summary_zhang.md` — kontrol farkları tablosu (bootstrap %95 GA) ve düzeyler.
- `results_zhang_k1.json` — görüntü düzeyi sonuçlar (300 val): PSNR/LPIPS/renklilik, SAM-IoU pGT, M2F, COCO (tümü/çözülebilir), CDR; yalnız Zhang satırları + referanslar.
- `cfg/` — her eğitimin cfg ve eğitim geçmişi (loss eğrileri, enjeksiyon ağırlık normu).
- `logs/` — eğitim ve ölçüm logları, zincir logları.
- `panel_zhangK1.jpg` — sabit 5 val görüntüsünde çıktılar.

## Checkpoint'ler (git dışı, `checkpoints/zhang/`; RunPod volume `tez` altında da kopya)
| dosya | boyut | md5 (ilk 12) |
|---|---|---|
| `zhang_hakem_l1.pth` | 129.0 MB | 00abfada0f4a |
| `zhang_hakem_l5.pth` | 129.0 MB | c559396fd8a5 |
| `zhang_kontrol.pth` | 129.0 MB | 00f2074a11e7 |
| `zhang_rehber_gri.pth` | 129.3 MB | af2c930bceb8 |
| `zhang_rehber_gri_injlr.pth` | 129.3 MB | 9041b04d433f |

## Yeniden üretme (lokal, GPU gerekmez)
```
# çıktı üretmek
python3 report/make_output_panels.py 300 zhangK1
# tabloyu yeniden kurmak (ölçüm JSON'ları experiments/06_independent_segmentors/ altında)
python3 experiments/09_zhang_k1/summarize_zhang.py
# tek görüntü için model çıktısı (örnek)
python3 -c "import importlib.util,torch,torch.nn.functional as F; sp=importlib.util.spec_from_file_location('bo','experiments/06_independent_segmentors/bagimsiz_segmentor_olcum.py'); bo=importlib.util.module_from_spec(sp); sp.loader.exec_module(bo); ds=bo.ev.PairedCocoDataset(bo.ev.VAL_DIR, bo.ev.IMG_SIZE, mask_dir=bo.ev.VAL_MASK_DIR); s=ds[0]; g=F.interpolate(s['gray'][None],(256,256),mode='bilinear').to(bo.DEVICE); m=bo.load_unet('zhang/zhang_rehber_gri_injlr.pth'); out=bo.unet_forward(s['name'],'zhang/zhang_rehber_gri_injlr.pth',m,g); print(out.shape)"
```
Yeniden eğitmek (GPU): `experiments/09_zhang_k1/run_k1.sh` ve `experiments/09_zhang_k1/run_k1b.sh` (idempotent; `SMOKE=1` ile 5 dakikalık doğrulama).
