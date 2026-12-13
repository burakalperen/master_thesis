# Soru 1a — Metrikler: "SAM gride ne kadar bozuluyor, ne kadar eğitmeli?"

**Amaç:** modalite kaybını ve LoRA adaptasyonunun epoch bazındaki ilerlemesini
sayıyla ölçmek. Protokol: point-prompted mIoU (Deney A), K=8 bölge/görüntü,
sabit seed → tüm konfigürasyonlarda birebir aynı prompt'lar.

| Dosya | Ne yapar |
|---|---|
| `epoch_bazinda_miou_degerlendirme.py` | Her LoRA checkpoint'ini (ep1–20) + RGB/gri referanslarını aynı val alt kümesinde notlar. Tarama: `N_IMAGES=100`; doğrulama: `N_IMAGES=500, EPOCHS=[7,20]` |
| `epoch_taramasi_n100.json` | Taramanın ham sonucu |
| `epoch_miou_egrisi.png` | Epoch–mIoU eğrisi → "5–7 epoch'ta doyum" kararı |
| `coklu_metrik_epoch_degerlendirme.py` | **(koşuldu, 20.10.2026 — uyku kesintisinden resume ile toparlandı)** Sadece ÖLÇÜM: 1000 val görüntüsünde 4 metrik (mIoU · mDice · Boundary mIoU · AP@[.50:.95]) × 22 konfigürasyon (2 referans + 20 epoch) → `coklu_metrik_n1000.json` (ara kayıtlı, kesintide devam eder). ~7-8 saat MPS / ~3 saat T4 |
| `modalite_acigi_grafigi_ciz.py` + `.png` | "Ne kadar bozuyor?" vurgu grafiği: 4 metrikte RGB/gri/LoRA barları, kayıp (%5→%15, metrik sertleştikçe büyür) ve geri kazanım (%70-75) etiketli — JSON'dan çizilir |
| `coklu_metrik_grafik_uret.py` | Sadece ÇİZİM: JSON'dan 2×2 epoch eğrileri + bölge-başına IoU histogramı — ölçümü tekrarlamadan yeniden üretilebilir |

**Çok-metrik sonucu (20.10, 1000 görüntü/7.861 bölge):** ep7 @ {mIoU 0.8010 ·
mDice 0.8536 · bIoU 0.7724 · AP 0.6637} — açığın %70-75'i dört metrikte de kapalı;
ep20 sadece +0.002 önde (gürültü) → ep7 kararı geçerli. Grafikler:
`coklu_metrik_epoch_egrileri.png` + `iou_histogrami.png`.

**Sonuç özeti (16.10.2026):** açık +0.053 mIoU (hata payında %29 artış); eğri
ep5–7'de platoya oturuyor; @500 doğrulama ep5 0.8010 · ep7 0.8027 · ep20 0.8028
→ **resmî gri-SAM checkpoint'i ep7** (açığın %70'i), daha uzun eğitim gereksiz.
