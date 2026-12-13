"""Meeting 5 — duyarlilik + secicilik v2 OLCUMU (bkz. README.md).
Her val goruntusu icin (Deney B ile ayni 500 goruntu, ayni K=8 prompt'lar):
  s=0        : orijinal
  s in DOSES : A  kenar-duyarli sizinti (guided filter, sinir bandi, exp(-d/s))
               B  chroma altornekleme x s
               C1A / C1B  bant kaydirma, A'nin / B'nin MSE'sine eslenmis
               C2 / C3    ic-bolge / global kaydirma, A'nin MSE'sine eslenmis (ilk N_CTRL_EXTRA)
  alpha      : D  gercek-hata interpolasyonu (GT chroma -> baseline U-Net chroma), Y = GT
Her varyantta: bolge basina IoU + Boundary-IoU (orijinal SAM, LoRA kapali), PSNR, LPIPS,
CDR (ilk N_CDR goruntu), |dY|max, eslenen parametre + tavan bayragi.
ARA KAYITLI: her goruntuden sonra JSON'a yazar; kesilirse ayni komutla devam eder.
Kullanim: python3 meeting5/duyarlilik_secicilik_v2/duyarlilik_secicilik_olcum.py [N_IMAGES=500] [N_CTRL_EXTRA=200] [N_CDR=50]
Cikti:    duyarlilik_secicilik_sonuc.json
"""
import importlib.util
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt

_here = os.path.dirname(os.path.abspath(__file__))
_m2 = os.path.join(_here, "..", "..", "meeting2")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sb = _load("sb", os.path.join(_m2, "soru3_metrik_vaka", "sentetik_bleeding_gorseli_uret.py"))
cd = _load("cd", os.path.join(_m2, "soru3_metrik_vaka", "cdr_ve_coklu_kontrol_degerlendirme.py"))
gt = _load("gt", os.path.join(_m2, "soru2a_loss_differentiable", "gradyan_birim_testi.py"))
ev = sb.ev
DEVICE = ev.DEVICE

N_IMAGES = int(sys.argv[1]) if len(sys.argv) > 1 else 500
N_CTRL_EXTRA = int(sys.argv[2]) if len(sys.argv) > 2 else 200
N_CDR = int(sys.argv[3]) if len(sys.argv) > 3 else 50
DOSES = [2, 4, 8, 16, 32]
ALPHAS = [0.25, 0.5, 0.75, 1.0]
GF_EPS = 2e-3            # guided filter: Y kontrasti^2 ~ eps olan kenarlar yari gecirgen
MARGIN, FEATHER = 25, 15  # ic-bolge cekirdegi (meeting4 ile ayni)
BOUNDARY_FRAC = 0.02      # Boundary-IoU bandi = koseger * 0.02 (coklu_metrik ile ayni)
UNET_SIZE = 256
UNET_CKPT = os.path.join(ev.CKPT_DIR, "unet_baseline.pth")
OUT_JSON = os.path.join(_here, "duyarlilik_secicilik_sonuc.json")


# ---------------- uretecler (chroma-only, Y sabit) ----------------
def _box(x, r):
    return F.avg_pool2d(F.pad(x[None, None], (r, r, r, r), mode="reflect"),
                        2 * r + 1, stride=1)[0, 0]


def guided_filter(guide, src, r, eps):
    mI, mp = _box(guide, r), _box(src, r)
    cI, cIp = _box(guide * guide, r), _box(guide * src, r)
    a = (cIp - mI * mp) / (cI - mI * mI + eps)
    b = mp - a * mI
    return _box(a, r) * guide + _box(b, r)


def region_edges(region_map, h, w):
    """Farkli pseudo-GT bolgeleri ayiran piksel ciftleri (padding haric)."""
    rm = region_map
    e = torch.zeros_like(rm, dtype=torch.bool)
    e[:, 1:] |= (rm[:, 1:] != rm[:, :-1]) & (rm[:, 1:] > 0) & (rm[:, :-1] > 0)
    e[1:, :] |= (rm[1:, :] != rm[:-1, :]) & (rm[1:, :] > 0) & (rm[:-1, :] > 0)
    e[h:, :] = False
    e[:, w:] = False
    return e


def band_weight(edge, s, h, w):
    """Sinirdan uzakliga gore exp(-d/s), d <= 2s'de kesilir; padding 0."""
    d = torch.from_numpy(distance_transform_edt(~edge.numpy())).float()
    wgt = torch.exp(-d / s) * (d <= 2 * s)
    wgt[h:, :] = 0
    wgt[:, w:] = 0
    return wgt


def edge_bleed(rgb, wgt, s):
    """A: chroma Y rehberliginde yayilir (guided filter), fark sinir bandinda karistirilir."""
    y, cb, cr = sb.rgb_to_ycbcr(rgb)
    cb2, cr2 = guided_filter(y, cb, s, GF_EPS), guided_filter(y, cr, s, GF_EPS)
    return sb.ycbcr_to_rgb(y, cb + (cb2 - cb) * wgt, cr + (cr2 - cr) * wgt)


def weighted_shift(rgb, wgt, delta, angle):
    """C1/C2/C3: agirlik haritasi altinda sabit chroma ofseti (sinir farki korunur)."""
    y, cb, cr = sb.rgb_to_ycbcr(rgb)
    return sb.ycbcr_to_rgb(y, cb + delta * math.cos(angle) * wgt,
                           cr + delta * math.sin(angle) * wgt)


def interior_weight(region_map, h, w):
    wmap = torch.zeros_like(region_map, dtype=torch.float32)
    ids = torch.unique(region_map)
    for rid in ids[ids > 0]:
        region = (region_map == rid).float()
        eroded = 1.0 - (sb.dilate(1.0 - region, MARGIN + FEATHER) > 0).float()
        if eroded.sum() < 50:
            continue
        soft = F.avg_pool2d(eroded[None, None], 2 * FEATHER + 1, stride=1,
                            padding=FEATHER)[0, 0]
        wmap = torch.maximum(wmap, soft)
    wmap[h:, :] = 0
    wmap[:, w:] = 0
    return wmap


def _mse(a, b, h, w):
    return F.mse_loss(a[:, :h, :w], b[:, :h, :w]).item()


def match_param(fn, rgb, target, h, w, lo=0.0, hi=0.6, iters=18):
    """fn(p) -> goruntu; p'yi ikili aramayla MSE(fn(p), rgb) ~= target'a getirir.
    Donus: (p, tavan) — tavan=True: hi'de bile hedefe ulasilamadi."""
    if _mse(fn(hi), rgb, h, w) < target:
        return hi, True
    for _ in range(iters):
        mid = (lo + hi) / 2
        if _mse(fn(mid), rgb, h, w) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2, False


def interp_chroma(rgb, base_rgb, alpha):
    """D: Y = GT, chroma = (1-a)*GT + a*baseline."""
    y, cb, cr = sb.rgb_to_ycbcr(rgb)
    _, cb_b, cr_b = sb.rgb_to_ycbcr(base_rgb)
    return sb.ycbcr_to_rgb(y, (1 - alpha) * cb + alpha * cb_b, (1 - alpha) * cr + alpha * cr_b)


# ---------------- metrikler ----------------
def erode(mask, radius):
    if radius == 0:
        return mask
    inv = 1.0 - mask[None, None]
    inv = F.max_pool2d(inv, (2 * radius + 1, 1), stride=1, padding=(radius, 0))
    inv = F.max_pool2d(inv, (1, 2 * radius + 1), stride=1, padding=(0, radius))
    return (1.0 - inv[0, 0]).clamp(0, 1)


def boundary_iou(p, t, d):
    bp, bt = (p - erode(p, d)).clamp(0, 1), (t - erode(t, d)).clamp(0, 1)
    binter = (bp * bt).sum()
    bunion = ((bp + bt) > 0).float().sum().clamp(min=1)
    return float(binter / bunion)


@torch.no_grad()
def region_scores(sam, img, coords, targets, h, w):
    """Bolge basina (iou, biou) listeleri."""
    emb = sam.image_encoder(ev.preprocess_for_sam(img.unsqueeze(0).to(DEVICE), sam))
    logits = ev.predict_region_masks(sam, emb, coords.to(DEVICE))
    pred = (logits[:, :h, :w] > 0).float()
    t = targets.to(DEVICE)[:, :h, :w]
    inter = (pred * t).sum(dim=(-2, -1))
    union = ((pred + t) > 0).float().sum(dim=(-2, -1)).clamp(min=1)
    ious = (inter / union).tolist()
    d = max(1, round(BOUNDARY_FRAC * float(np.hypot(h, w))))
    bious = [boundary_iou(pred[k], t[k], d) for k in range(pred.shape[0])]
    return ious, bious


def measure(sam, img, rgb, coords, targets, h, w, do_cdr, rng_cdr, extra=None):
    ious, bious = region_scores(sam, img, coords, targets, h, w)
    y0, _, _ = sb.rgb_to_ycbcr(rgb)
    y1, _, _ = sb.rgb_to_ycbcr(img)
    rec = {"iou": ious, "biou": bious,
           "psnr": sb.psnr(img[:, :h, :w], rgb[:, :h, :w]),
           "lpips": sb.lpips_dist(img[:, :h, :w], rgb[:, :h, :w]),
           "dY_max": float((y1 - y0).abs()[:h, :w].max()),
           "cdr": cd.cdr(rgb, img, h, w, rng_cdr) if do_cdr else None}
    if extra:
        rec.update(extra)
    return rec


# ---------------- ana dongu ----------------
def main():
    print(f"device: {DEVICE} | N_IMAGES={N_IMAGES} N_CTRL_EXTRA={N_CTRL_EXTRA} N_CDR={N_CDR}")
    dataset = ev.PairedCocoDataset(ev.VAL_DIR, ev.IMG_SIZE, mask_dir=ev.VAL_MASK_DIR)
    sam = ev.build_sam_with_lora()
    ev.set_lora_enabled(sam, False)          # metrik tarafsizligi: orijinal SAM
    sam.eval()
    unet = gt.UNet().to(DEVICE)
    unet.load_state_dict(torch.load(UNET_CKPT, map_location=DEVICE))
    unet.eval()

    results = {}
    if os.path.exists(OUT_JSON):
        with open(OUT_JSON) as f:
            results = json.load(f)
        print(f"devam: {len(results)} goruntu zaten olculmus")

    rng = np.random.RandomState(ev.SEED)     # Deney B ile ayni sirali prompt rng'si
    t0 = time.time()
    n_done = 0
    for idx in range(min(N_IMAGES, len(dataset))):
        s = dataset[idx]
        coords, targets = ev.sample_region_prompts(s["mask"], ev.K_REGIONS, rng)
        if coords is None:
            continue
        key = str(idx)
        if key in results:
            continue
        rgb, region = s["rgb"], s["mask"]
        h, w = s["size"]
        do_cdr = idx < N_CDR
        rng_cdr = np.random.RandomState(ev.SEED + idx)
        angle = float(np.random.RandomState(ev.SEED + 7919 * (idx + 1)).uniform(0, 2 * math.pi))
        edge = region_edges(region, h, w)
        wint = interior_weight(region, h, w) if idx < N_CTRL_EXTRA else None
        full = torch.zeros_like(wint) if wint is not None else None
        if full is not None:
            full[:h, :w] = 1.0

        rec = {"name": s["name"], "size": [h, w], "n_regions": int(coords.shape[0]),
               "angle": angle, "variants": {}}
        V = rec["variants"]
        V["orijinal"] = measure(sam, rgb, rgb, coords, targets, h, w, do_cdr, rng_cdr)

        for sd in DOSES:
            wgt = band_weight(edge, sd, h, w)
            a_img = edge_bleed(rgb, wgt, sd)
            b_img = cd.chroma_subsample(rgb, sd)
            mse_a, mse_b = _mse(a_img, rgb, h, w), _mse(b_img, rgb, h, w)
            V[f"A s={sd}"] = measure(sam, a_img, rgb, coords, targets, h, w, do_cdr, rng_cdr,
                                     {"band_frac": float(wgt[:h, :w].mean())})
            V[f"B s={sd}"] = measure(sam, b_img, rgb, coords, targets, h, w, do_cdr, rng_cdr)
            for tag, target in (("A", mse_a), ("B", mse_b)):
                p, tavan = match_param(lambda q: weighted_shift(rgb, wgt, q, angle), rgb, target, h, w, hi=1.0)
                V[f"C1{tag} s={sd}"] = measure(sam, weighted_shift(rgb, wgt, p, angle), rgb, coords,
                                               targets, h, w, do_cdr, rng_cdr,
                                               {"delta": p, "tavan": tavan, "target_mse": target})
            if wint is not None:
                p, tavan = match_param(lambda q: weighted_shift(rgb, wint, q, angle), rgb, mse_a, h, w, hi=1.0)
                V[f"C2 s={sd}"] = measure(sam, weighted_shift(rgb, wint, p, angle), rgb, coords,
                                          targets, h, w, do_cdr, rng_cdr,
                                          {"delta": p, "tavan": tavan, "target_mse": mse_a})
                p, tavan = match_param(lambda q: weighted_shift(rgb, full, q, angle), rgb, mse_a, h, w, hi=1.0)
                V[f"C3 s={sd}"] = measure(sam, weighted_shift(rgb, full, p, angle), rgb, coords,
                                          targets, h, w, do_cdr, rng_cdr,
                                          {"delta": p, "tavan": tavan, "target_mse": mse_a})

        # D: baseline U-Net chroma'sina dogru interpolasyon
        with torch.no_grad():
            gray256 = F.interpolate(s["gray"].unsqueeze(0), (UNET_SIZE, UNET_SIZE),
                                    mode="bilinear", align_corners=False).to(DEVICE)
            out = gt.ycbcr_to_rgb(gray256[:, :1], unet(gray256[:, :1]))
            base1024 = F.interpolate(out, (ev.IMG_SIZE, ev.IMG_SIZE),
                                     mode="bilinear", align_corners=False)[0].cpu()
        for a in ALPHAS:
            V[f"D a={a}"] = measure(sam, interp_chroma(rgb, base1024, a), rgb, coords, targets,
                                    h, w, do_cdr, rng_cdr)

        results[key] = rec
        n_done += 1
        with open(OUT_JSON + ".tmp", "w") as f:
            json.dump(results, f)
        os.replace(OUT_JSON + ".tmp", OUT_JSON)
        el = time.time() - t0
        print(f"[{len(results)}/{N_IMAGES}] {s['name']} n={coords.shape[0]} "
              f"A32={np.mean(V['A s=32']['iou']):.3f} C1A32={np.mean(V['C1A s=32']['iou']):.3f} "
              f"B32={np.mean(V['B s=32']['iou']):.3f} D1={np.mean(V['D a=1.0']['iou']):.3f} "
              f"| {el / n_done:.0f} s/img", flush=True)
    print(f"bitti: {len(results)} goruntu -> {OUT_JSON}")


if __name__ == "__main__":
    main()
