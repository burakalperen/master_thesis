"""Zhang ECCV16 hasadi — GERCEK model ciktilarindan tasma adaylarini otomatik bulma.

Adim 1: Zhang ECCV16 (Colorful Image Colorization) COCO val gri girislerini
        renklendirir -> zhang_cikti/val_XXXX.png (PNG; JPEG chroma altornekleme
        yapip sahte tasma ekleyecegi icin kullanilmaz).
Adim 2: Kim 2021 (ICCV, CDR paper'i) kriteri: GT'de var olan renk kenari (Lab a/b
        kanallarinda Canny) ciktida kaybolmussa -> tasma. Her pseudo-GT bolgesi icin:
          cov        = bolge sinirinin GT renk kenariyla ortusen orani
          kayip_oran = GT renk kenarli sinirin ciktida kaybolan orani   (Kim kriteri)
          renk_hata  = bolge icinde ort. |ab_out - ab_gt| (Lab)         (yanlis renk)
          sizinti    = bolge disi halkada (8 px) ciktinin bolge GT rengine yaklastigi
                       piksel orani                                     (GT-orakl, ek)
          d_gt       = |ort.ab_gt(bolge) - ort.ab_gt(halka)|  : GT'de iki yan farkli mi
          d_out      = |ort.ab_out(bolge) - ort.ab_out(halka)|: ciktida iki yan ayni mi
          chroma_out = ort. |ab_out| (bolge+halka)              : cikti renkli mi (gri degil)
        TASMA (sikilastirilmis): d_gt>=15, d_out<=6, chroma_out>=10 (+ kayip_oran destek)
        -> Zhang'in global desaturasyonu (renk yok, kenar "kaybolmus") elenir.
        Etiketleme (zhang_hasat_istatistik / onay seridi):
          TASMALI aday          : cov>=COV_MIN, kayip_oran>=0.5
          TASMASIZ-YANLIS-RENK  : cov>=COV_MIN, kayip_oran<=0.15, renk_hata>=8
SAM yok; devam ettirilebilir (JSON'daki goruntuler atlanir).

Kullanim: python3 experiments/05_metric_validation_v2/zhang_hasat.py [N=200]
Cikti:    experiments/05_metric_validation_v2/zhang_cikti/*.png, experiments/05_metric_validation_v2/zhang_hasat_sonuc.json
"""

import importlib.util
import json
import os
import sys

import numpy as np
import torch
from PIL import Image
from skimage import color
from skimage.feature import canny
from skimage.morphology import binary_dilation, disk

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_here, "..", "..", "src"))
import colorizers  # noqa: E402  (ext/colorizers — richzhang/colorization)

spec = importlib.util.spec_from_file_location(
    "ev", os.path.join(_here, "..", "01_modality_gap", "core",
                       "sam_lora_core.py"))
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

N = int(sys.argv[1]) if len(sys.argv) > 1 else 200
OUT_DIR = os.path.join(_here, "zhang_cikti")
OUT_JSON = os.path.join(_here, "zhang_hasat_sonuc.json")
CANNY_SIGMA = 2.0
EDGE_TOL = 3          # ciktidaki kenar, GT kenarina bu kadar px yakinsa "korunmus"
RING = 8              # sizinti halkasi genisligi
MIN_BOUNDARY = 150    # px; cok kucuk bolgeler atlanir
MIN_AREA = 32 * 32


def zhang_colorize(model, rgb_u8):
    tens_l_orig, tens_l_rs = colorizers.preprocess_img(rgb_u8, HW=(256, 256))
    with torch.no_grad():
        out_ab = model(tens_l_rs)
    return colorizers.postprocess_tens(tens_l_orig, out_ab)   # float (h,w,3) [0,1]


def color_edges(lab):
    a, b = lab[:, :, 1], lab[:, :, 2]
    return canny(a, sigma=CANNY_SIGMA) | canny(b, sigma=CANNY_SIGMA)


def region_stats(region_map, lab_gt, lab_out, e_gt, lost, h, w):
    e_gt_d = binary_dilation(e_gt, disk(2))
    lost_d = binary_dilation(lost, disk(2))
    ab_gt, ab_out = lab_gt[:, :, 1:], lab_out[:, :, 1:]
    rm = region_map[:h, :w]
    out = {}
    for rid in np.unique(rm):
        if rid <= 0:
            continue
        region = rm == rid
        area = int(region.sum())
        if area < MIN_AREA:
            continue
        inner = region & ~binary_dilation(~region, disk(1))
        boundary = region & ~inner
        nb = int(boundary.sum())
        if nb < MIN_BOUNDARY:
            continue
        on_edge = boundary & e_gt_d
        ne = int(on_edge.sum())
        cov = ne / nb
        kayip = float((on_edge & lost_d).sum() / ne) if ne > 0 else 0.0
        renk_hata = float(np.linalg.norm(ab_out[region] - ab_gt[region], axis=1).mean())
        ring = binary_dilation(region, disk(RING)) & ~region
        d_gt = d_out = chroma_out = 0.0
        if ring.sum() > 0:
            mean_gt = ab_gt[region].mean(0)
            d_region = np.linalg.norm(ab_out[ring] - mean_gt, axis=1)
            d_own = np.linalg.norm(ab_out[ring] - ab_gt[ring], axis=1)
            sizinti = float((d_region < d_own).mean())
            d_gt = float(np.linalg.norm(mean_gt - ab_gt[ring].mean(0)))
            d_out = float(np.linalg.norm(ab_out[region].mean(0) - ab_out[ring].mean(0)))
            both = region | ring
            chroma_out = float(np.linalg.norm(ab_out[both], axis=1).mean())
        else:
            sizinti = 0.0
        ys, xs = np.nonzero(region)
        out[int(rid)] = {"area": area, "boundary": nb, "cov": round(cov, 3),
                         "kayip_oran": round(kayip, 3), "renk_hata": round(renk_hata, 2),
                         "sizinti": round(sizinti, 3), "d_gt": round(d_gt, 2),
                         "d_out": round(d_out, 2), "chroma_out": round(chroma_out, 2),
                         "bbox": [int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())]}
    return out


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    results = json.load(open(OUT_JSON)) if os.path.exists(OUT_JSON) else {}
    dataset = ev.PairedCocoDataset(ev.VAL_DIR, ev.IMG_SIZE, mask_dir=ev.VAL_MASK_DIR)
    model = colorizers.eccv16(pretrained=True).eval()
    print(f"Zhang ECCV16 yuklendi; {N} goruntu, {len(results)} tanesi hazir", flush=True)

    for idx in range(N):
        if str(idx) in results:
            continue
        s = dataset[idx]
        h, w = s["size"]
        rgb_u8 = (s["rgb"][:, :h, :w].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
        png = os.path.join(OUT_DIR, f"val_{idx:04d}.png")
        if os.path.exists(png):
            out = np.asarray(Image.open(png)).astype(np.float64) / 255
        else:
            out = zhang_colorize(model, rgb_u8)
            Image.fromarray((np.clip(out, 0, 1) * 255).round().astype(np.uint8)).save(png)

        lab_gt = color.rgb2lab(rgb_u8)
        lab_out = color.rgb2lab(np.clip(out, 0, 1))
        e_gt, e_out = color_edges(lab_gt), color_edges(lab_out)
        lost = e_gt & ~binary_dilation(e_out, disk(EDGE_TOL))
        regs = region_stats(s["mask"].numpy(), lab_gt, lab_out, e_gt, lost, h, w)
        n_tas = sum(1 for r in regs.values()
                    if r["d_gt"] >= 15 and r["d_out"] <= 6 and r["chroma_out"] >= 10)
        results[str(idx)] = {"h": h, "w": w,
                             "gt_kenar_px": int(e_gt.sum()), "kayip_kenar_px": int(lost.sum()),
                             "regions": regs}
        json.dump(results, open(OUT_JSON, "w"), indent=1)
        print(f"  val #{idx:4d}: bolge {len(regs):3d} | tasma adayi {n_tas:2d} | "
              f"kayip kenar {lost.sum() / max(1, e_gt.sum()):.2f}", flush=True)
    print("DONE —", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()
