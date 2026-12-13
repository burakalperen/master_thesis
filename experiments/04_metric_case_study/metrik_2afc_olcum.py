"""Soru 3 — 2AFC olcumu (100 goruntu): hangi metrik, tasmali goruntuyu
es-dozlu tasmasiz ikizinden kac goruntude ayirt ediyor?

Her goruntuden 6 varyant olculur (mIoU · PSNR · LPIPS · CDR):

  1. orijinal
  2. bleeding r=32              (sert uretec, en agir doz)
  3. kontrol (eşit-PSNR @r32)   (ayni MSE, tasma yok)
  4. kontrol (eşit-LPIPS @r32)  (ayni LPIPS, tasma yok)
  5. altörnekleme ×16           (gercekci uretec, hafif doz)
  6. kontrol (eşit-PSNR @×16)   (onun dozunda tasmasiz ikiz)

Eslesmis 2AFC ciftleri (istatistik script'i sayar):
  2↔3 (PSNR'i saf disi birakan cift) · 2↔4 (LPIPS'i saf disi birakan cift)
  · 5↔6 (hafif doz, gercekci uretec)

Protokol: 1-click, goruntu basina TUM bolgeler (<=48), goruntu-bazli sabit
seed -> tum varyantlarda ayni prompt'lar. Ilk 40 goruntunun orijinal mIoU'su
sentetik_bleeding_tarama.json'dan geri kullanilir.

ARA KAYITLI: her goruntuden sonra JSON'a yazar; kesilirse ayni komutla
kaldigi goruntuden devam eder. ~70-90 sn/goruntu -> 100 goruntu ~1.5-2 saat.

Kullanim:  python3 experiments/04_metric_case_study/metrik_2afc_olcum.py
Cikti:     metrik_2afc_olcum_sonuc.json
Istatistik: metrik_2afc_istatistik.py (koşu bitince, saniyelik)
"""

import importlib.util
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

_here = os.path.dirname(os.path.abspath(__file__))


def _load(name):
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(_here, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sb = _load("sentetik_bleeding_gorseli_uret")     # uretecler, psnr, lpips, prompts
cd = _load("cdr_ve_coklu_kontrol_degerlendirme") # cdr, chroma_subsample, esit-LPIPS
ev = sb.ev

DEVICE = ev.DEVICE
N_IMAGES = 100
OUT_JSON = os.path.join(_here, "metrik_2afc_olcum_sonuc.json")
SCAN_JSON = os.path.join(_here, "sentetik_bleeding_tarama.json")


def main():
    print(f"device: {DEVICE}")
    dataset = ev.PairedCocoDataset(ev.VAL_DIR, ev.IMG_SIZE, mask_dir=ev.VAL_MASK_DIR)
    sam = ev.build_sam_with_lora()
    ev.set_lora_enabled(sam, False)              # orijinal SAM, LoRA kapali

    scan = json.load(open(SCAN_JSON)) if os.path.exists(SCAN_JSON) else {}
    results = {}
    if os.path.exists(OUT_JSON):
        results = json.load(open(OUT_JSON))
        print(f"ara kayit: {len(results)} goruntu hazir, devam ediliyor", flush=True)

    rng = np.random.RandomState(ev.SEED)
    for idx in range(N_IMAGES):
        key = str(idx)
        if key in results:
            continue
        s = dataset[idx]
        h, w = s["size"]
        rgb = s["rgb"]
        coords, targets, _ = sb.all_region_prompts(s["mask"], idx)
        if coords is None:
            results[key] = None              # bolgesiz goruntu: atla ama isaretle
            json.dump(results, open(OUT_JSON, "w"), indent=1)
            continue

        bled32 = sb.synth_bleed(rgb, s["mask"], 32)
        mse32 = F.mse_loss(bled32[:, :h, :w], rgb[:, :h, :w]).item()
        lp32 = sb.lpips_dist(bled32[:, :h, :w], rgb[:, :h, :w])
        alt16 = cd.chroma_subsample(rgb, 16)
        mse16 = F.mse_loss(alt16[:, :h, :w], rgb[:, :h, :w]).item()

        variants = [
            ("orijinal", rgb),
            ("bleeding r=32", bled32),
            ("kontrol (eşit-PSNR @r32)",
             sb.chroma_shift(rgb, sb.match_mse_shift(rgb, mse32, h, w))),
            ("kontrol (eşit-LPIPS @r32)",
             sb.chroma_shift(rgb, cd.match_lpips_shift(rgb, lp32, h, w))),
            ("altörnekleme ×16", alt16),
            ("kontrol (eşit-PSNR @×16)",
             sb.chroma_shift(rgb, sb.match_mse_shift(rgb, mse16, h, w))),
        ]

        cached_orig = scan.get(key, {}).get("miou_orig")
        res = {}
        for name, img in variants:
            if name == "orijinal" and cached_orig is not None:
                m = cached_orig
            else:
                m = float(np.mean(sb.image_ious(sam, img, coords, targets, h, w)))
            p = sb.psnr(img[:, :h, :w], rgb[:, :h, :w])
            l = sb.lpips_dist(img[:, :h, :w], rgb[:, :h, :w])
            c = cd.cdr(rgb, img, h, w, rng)
            res[name] = {"miou": round(m, 4),
                         "psnr": None if p == float("inf") else round(p, 2),
                         "lpips": round(l, 4), "cdr": round(c, 4)}
        results[key] = res
        json.dump(results, open(OUT_JSON, "w"), indent=1)    # ara kayit
        done = sum(1 for v in results.values() if v is not None)
        print(f"  {done}. goruntu bitti (val #{idx}) | "
              f"r32 mIoU={res['bleeding r=32']['miou']:.3f} "
              f"kontrol@r32={res['kontrol (eşit-PSNR @r32)']['miou']:.3f}",
              flush=True)

    print("DONE —", OUT_JSON, flush=True)
    print("istatistik icin: python3 experiments/04_metric_case_study/metrik_2afc_istatistik.py")


if __name__ == "__main__":
    main()
