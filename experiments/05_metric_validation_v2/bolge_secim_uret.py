"""Bolge-bazli secim katalogu — bolge basina TEK PNG; kullanici istemedigini SILER,
kalanlar olcume girer (bolge_secim_olcum.py klasordeki dosya adlarindan okur).

Her aday bolge (idx, rid) icin bolgeye yakin kirpma (tam cozunurluk), 5 panel:
  GT (beyaz kontur) | GT (temiz) | TASMA-A: sinir-bandi x16 yalnizca bu bolge (+-BAND_R px)
  | TASMA-B: Y-rehberli (guided filter, eps=GF_EPS, yaricap BAND_R) chroma yayilmasi, sinirdan
  uzaklikla kosinus sonumlu (+-BAND_R px) — zayif parlaklik kenarindan cok, guclu kenardan az sizar
  | KONTROL: ic-kayma yalnizca bu bolge (cekirdek, rastgele yon) | KONTROL: ic-ton dondurme
  yalnizca bu bolge (cekirdek). Kontroller bolge+halka (RING px) icinde tasmayla esit-MSE.

Aday kurali: alan>=MIN_AREA, sinir>=MIN_BOUNDARY, GT'de bolge-halka chroma farki d_gt>=DGT_MIN,
cekirdek alani>=MIN_CORE; goruntu basina en fazla PER_IMG bolge (d_gt'ye gore).
Manifest: bolge_secim_manifest.json (uretilen tum adaylar + parametreler).

Kullanim: python3 experiments/05_metric_validation_v2/bolge_secim_uret.py [N_IMG=100] [FACTOR=16] [BAND_R=12] [TOP_K=0]
  TOP_K>0: once tum goruntulerde adaylar toplanir, d_gt'ye gore en iyi K bolge uretilir (ornek icin).
Cikti:    experiments/05_metric_validation_v2/bolge_secim/valXXXX_rYY.png, experiments/05_metric_validation_v2/bolge_secim_manifest.json
"""

import importlib.util
import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt

_here = os.path.dirname(os.path.abspath(__file__))
_soru3 = os.path.join(_here, "..", "04_metric_case_study")


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_soru3, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sb = _load("sentetik_bleeding_gorseli_uret")
cd = _load("cdr_ve_coklu_kontrol_degerlendirme")
ev = sb.ev

N_IMG = int(sys.argv[1]) if len(sys.argv) > 1 else 100
FACTOR = int(sys.argv[2]) if len(sys.argv) > 2 else 16      # altornekleme carpani (doz)
BAND_R = int(sys.argv[3]) if len(sys.argv) > 3 else 12      # sinir bandi yari genisligi (px)
TOP_K = int(sys.argv[4]) if len(sys.argv) > 4 else 0        # >0: tum goruntulerden d_gt'ye gore en iyi K bolge
RING = 12
GF_EPS = 2e-3          # guided filter: Y kontrasti^2 ~ eps olan kenarlar yari gecirgen (0.045 kontrast)
MARGIN, FEATHER = 20, 12
MIN_AREA, MIN_BOUNDARY, MIN_CORE, DGT_MIN = 48 * 48, 200, 400, 10.0
PER_IMG = 3
CROP_MIN, CROP_MARGIN = 320, 0.4
OUT_DIR = os.path.join(_here, "bolge_secim")
MANIFEST = os.path.join(_here, "bolge_secim_manifest.json")


def region_masks(region_map, rid, h, w):
    region = (region_map == rid).float()
    inner = 1.0 - (sb.dilate(1.0 - region, 1) > 0).float()
    edge = region - inner
    band = sb.dilate(edge, BAND_R) > 0
    ring = (sb.dilate(region, RING) > 0) & (region == 0)
    eroded = 1.0 - (sb.dilate(1.0 - region, MARGIN + FEATHER) > 0).float()
    core = F.avg_pool2d(eroded[None, None], 2 * FEATHER + 1, stride=1, padding=FEATHER)[0, 0]
    for m in (band, ring):
        m[h:, :] = False
        m[:, w:] = False
    core[h:, :] = 0
    core[:, w:] = 0
    return region.bool(), edge.bool(), band, ring, core


def band_subsample(rgb, alt, band):
    return torch.where(band[None], alt, rgb)


def _box(x, r):
    return F.avg_pool2d(F.pad(x[None, None], (r, r, r, r), mode="reflect"), 2 * r + 1, stride=1)[0, 0]


def guided_filter(guide, src, r, eps):
    mI, mp = _box(guide, r), _box(src, r)
    cI, cIp = _box(guide * guide, r), _box(guide * src, r)
    a = (cIp - mI * mp) / (cI - mI * mI + eps)
    b = mp - a * mI
    return _box(a, r) * guide + _box(b, r)


def guided_bleed(rgb, edge, h, w):
    """Chroma'yi parlakligin rehberliginde yayar (Levin tipi propagasyon taklidi); etki sinirdan
    uzaklikla kosinus sonumlu, yalnizca +-BAND_R bandinda."""
    y, cb, cr = sb.rgb_to_ycbcr(rgb)
    cb2, cr2 = guided_filter(y, cb, BAND_R, GF_EPS), guided_filter(y, cr, BAND_R, GF_EPS)
    e = edge.numpy().copy()
    e[h:, :] = False
    e[:, w:] = False
    d = torch.from_numpy(distance_transform_edt(~e)).float()
    wgt = torch.where(d <= BAND_R, 0.5 * (1 + torch.cos(math.pi * d / BAND_R)), torch.zeros_like(d))
    return sb.ycbcr_to_rgb(y, cb + (cb2 - cb) * wgt, cr + (cr2 - cr) * wgt)


def core_shift(rgb, core, delta, angle):
    y, cb, cr = sb.rgb_to_ycbcr(rgb)
    return sb.ycbcr_to_rgb(y, cb + delta * math.cos(angle) * core, cr + delta * math.sin(angle) * core)


def core_hue(rgb, core, theta):
    y, cb, cr = sb.rgb_to_ycbcr(rgb)
    a, b = cb - 0.5, cr - 0.5
    c, s = math.cos(theta), math.sin(theta)
    a2, b2 = a * c - b * s, a * s + b * c
    return sb.ycbcr_to_rgb(y, a + (a2 - a) * core + 0.5, b + (b2 - b) * core + 0.5)


def local_mse(a, b, mask):
    m = mask[None].float()
    return float((((a - b) ** 2) * m).sum() / (m.sum() * 3))


def match_param(fn, rgb, target, mask, lo, hi, iters=16):
    if local_mse(fn(hi), rgb, mask) < target:
        return hi, True
    for _ in range(iters):
        mid = (lo + hi) / 2
        if local_mse(fn(mid), rgb, mask) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2, False


def crop_box(region, h, w):
    ys, xs = torch.where(region[:h, :w])
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
    size = int(max(max(y1 - y0, x1 - x0) * (1 + 2 * CROP_MARGIN), CROP_MIN))
    size = min(size, max(h, w))
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    a0 = max(0, min(cy - size // 2, h - size))
    b0 = max(0, min(cx - size // 2, w - size))
    return a0, b0, min(size, h - a0), min(size, w - b0)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    manifest = json.load(open(MANIFEST)) if os.path.exists(MANIFEST) else {}
    dataset = ev.PairedCocoDataset(ev.VAL_DIR, ev.IMG_SIZE, mask_dir=ev.VAL_MASK_DIR)
    n_files = 0
    all_cands = []   # (d_gt, idx, rid)
    for idx in range(N_IMG):
        s = dataset[idx]
        h, w = s["size"]
        rgb, rm = s["rgb"], s["mask"]
        _, cb, cr = sb.rgb_to_ycbcr(rgb)
        ab = torch.stack([cb, cr])
        cands = []
        for rid in torch.unique(rm):
            rid = int(rid)
            if rid <= 0:
                continue
            region, edge, band, ring, core = region_masks(rm, rid, h, w)
            area, nb = int(region[:h, :w].sum()), int(edge[:h, :w].sum())
            if area < MIN_AREA or nb < MIN_BOUNDARY or ring.sum() == 0 or (core > 0.5).sum() < MIN_CORE:
                continue
            d_gt = float((ab[:, region].mean(1) - ab[:, ring].mean(1)).norm() * 255)
            if d_gt < DGT_MIN:
                continue
            cands.append((d_gt, rid))
        cands.sort(reverse=True)
        all_cands.extend((d, idx, rid) for d, rid in cands[:PER_IMG])
        print(f"  val #{idx:3d}: aday {len(cands)}", flush=True)
    if TOP_K > 0:
        all_cands.sort(reverse=True)
        all_cands = all_cands[:TOP_K]
    print(f"uretilecek bolge: {len(all_cands)}", flush=True)
    for d_gt, idx, rid in all_cands:
        key = f"val{idx:04d}_r{rid:02d}"
        if key in manifest:
            continue
        s = dataset[idx]
        h, w = s["size"]
        rgb, rm = s["rgb"], s["mask"]
        alt = cd.chroma_subsample(rgb, FACTOR)
        if True:
            region, edge, band, ring, core = region_masks(rm, rid, h, w)
            zone = region | ring
            tasma = band_subsample(rgb, alt, band)
            target = local_mse(tasma, rgb, zone)
            tasma_b = guided_bleed(rgb, edge, h, w)
            mse_b = local_mse(tasma_b, rgb, zone)
            angle = float(np.random.RandomState(ev.SEED + 1000 * idx + rid).uniform(0, 2 * math.pi))
            din, t1 = match_param(lambda p: core_shift(rgb, core, p, angle), rgb, target, zone, 0.0, 0.6)
            th, t2 = match_param(lambda p: core_hue(rgb, core, p), rgb, target, zone, 0.0, math.pi)
            ctrl1, ctrl2 = core_shift(rgb, core, din, angle), core_hue(rgb, core, th)
            a0, b0, ch, cw = crop_box(region, h, w)
            panels = [("GT (beyaz: bölge sınırı)", rgb, True),
                      ("GT", rgb, False),
                      (f"TAŞMA-A: sınır-bandı ×{FACTOR} ±{BAND_R}px", tasma, False),
                      (f"TAŞMA-B: Y-rehberli sönümlü ±{BAND_R}px (PSNR {10 * math.log10(1 / max(mse_b, 1e-12)):.1f})", tasma_b, False),
                      (f"KONTROL: iç-kayma δ={din:.2f}{' (tavan)' if t1 else ''}", ctrl1, False),
                      (f"KONTROL: iç-ton {math.degrees(th):.0f}°{' (tavan)' if t2 else ''}", ctrl2, False)]
            fig, axes = plt.subplots(1, 6, figsize=(4.2 * 6, 4.6))
            for ax, (name, img, contour) in zip(axes, panels):
                crop = img[:, a0:a0 + ch, b0:b0 + cw].permute(1, 2, 0).numpy()
                ax.imshow(np.clip(crop, 0, 1))
                if contour:
                    ax.contour(region[a0:a0 + ch, b0:b0 + cw].numpy(), levels=[0.5],
                               colors="white", linewidths=1.0)
                ax.set_title(name, fontsize=9)
                ax.axis("off")
            psnr_t = 10 * math.log10(1 / max(target, 1e-12))
            fig.suptitle(f"{key} — alan {int(region[:h, :w].sum())} px · GT bölge–çevre renk farkı {d_gt:.0f} · "
                         f"taşma PSNR (bölge+halka) {psnr_t:.1f} dB", fontsize=10)
            plt.tight_layout()
            plt.savefig(os.path.join(OUT_DIR, key + ".png"), dpi=100, bbox_inches="tight")
            plt.close(fig)
            manifest[key] = {"val_idx": idx, "rid": rid, "d_gt": round(d_gt, 2), "target_mse": target,
                             "factor": FACTOR, "band_r": BAND_R, "gf_eps": GF_EPS, "mse_b": mse_b,
                             "ic_delta": din, "ic_angle": angle, "ic_tavan": t1, "hue": th, "hue_tavan": t2,
                             "crop": [a0, b0, ch, cw]}
            n_files += 1
            json.dump(manifest, open(MANIFEST, "w"), indent=1)
            print(f"  {key} uretildi (d_gt {d_gt:.0f})", flush=True)
    print(f"DONE — {n_files} yeni dosya, toplam {len(manifest)} — {OUT_DIR}")


if __name__ == "__main__":
    main()
