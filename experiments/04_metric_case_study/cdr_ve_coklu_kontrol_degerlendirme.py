"""Soru 3 — CDR kiyasi + coklu uretec/kontrol: metrik karsilastirmasini
literatur rakibi ve yeni varyantlarla genisletir.

Ayni 15 goruntude (sentetik_bleeding_tarama.json'daki hasar siralamasi,
sentetik_bleeding_gorseli ile ayni set) su varyantlar olculur:

  uretecler (tasma VAR):
    - bleeding r=8/16/32        (duz-dolgu halka; mevcut uretec)
    - altornekleme x4/x8/x16    (Cb/Cr 1/k'ya kucultulup bilinear buyutulur —
      gercek bleeding'in olusma mekanizmasi: yumusak, secici sizinti)
  kontroller (tasma YOK, global chroma kaymasi):
    - esit-PSNR  (delta, bleeding r=32'nin MSE'sine eslenir)
    - esit-LPIPS (delta, bleeding r=32'nin LPIPS'ine eslenir — LPIPS'e de
      PSNR'a yaptigimiz testi uygular: skoru esitlenince ayirt edemez)

  metrikler: mIoU (SAM, 1-click, tum bolgeler) · PSNR · LPIPS · CDR

CDR (Cluster Discrepancy Ratio, Kim et al. 2021, arXiv:2107.01619 §4.1):
GT'nin CIE-Lab a*b* kanallarinda SLIC (250 kume, compactness 10, sigma 1);
E = GT kume sinir pikselleri; Omega(i) = 7x7 penceredeki, GT'de i'den farkli
kumeye dusen komsular. Cikti uzerinde ayni SLIC kosulur; skor =
mean_i [ 1 - (1/|Omega(i)|) sum_k 1{C_out(i) == C_out(i+k)} ]  — yuksek iyi
(ciktida ayni kumeye yapisan GT-farkli komsu cifti = bleeding belirtisi).
Uygulama notlari: SLIC a*b* uzerinde birlikte kosulur (makale kanal-basina
oran ortalamasindan soz eder; birlesik ab yakin bir uyarlamadir), bos
Omega(i) pikselleri atlanir, hiz icin E'den en fazla 20k piksel orneklenir.

mIoU/PSNR/LPIPS degerleri mevcut 5 varyant icin
sentetik_bleeding_gorseli_sonuc.json'dan okunur (ayni prompt'lar); yalnizca
yeni 4 varyant SAM'den gecer (~60 encoder gecisi).

Kullanim: python3 experiments/04_metric_case_study/cdr_ve_coklu_kontrol_degerlendirme.py
Cikti:   cdr_ve_coklu_kontrol_sonuc.json (+ konsol tablosu)
"""

import importlib.util
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from skimage.color import rgb2lab
from skimage.segmentation import slic

_here = os.path.dirname(os.path.abspath(__file__))

spec = importlib.util.spec_from_file_location(
    "sb", os.path.join(_here, "sentetik_bleeding_gorseli_uret.py"))
sb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sb)          # synth_bleed, chroma_shift, psnr, lpips_dist,
ev = sb.ev                           # match_mse_shift, all_region_prompts, image_ious

DEVICE = ev.DEVICE
N_SHOW = 15                          # tarama siralamasindan ilk 15 (5 sayfayla ayni)
SUB_FACTORS = [4, 8, 16]             # chroma altornekleme dozlari
CDR_SEGMENTS, CDR_K = 250, 7         # SLIC kume sayisi, komsuluk penceresi
CDR_MAX_EDGE = 20000                 # hiz: E'den orneklenen piksel ust siniri
OUT_JSON = os.path.join(_here, "cdr_ve_coklu_kontrol_sonuc.json")
GORSEL_JSON = os.path.join(_here, "sentetik_bleeding_gorseli_sonuc.json")
SCAN_JSON = os.path.join(_here, "sentetik_bleeding_tarama.json")


def chroma_subsample(rgb, factor):
    """Gercekci bleeding ureteci: Y sabit, Cb/Cr 1/factor cozunurlukte
    tahmin edilmis gibi kucultulup bilinear geri buyutulur."""
    y, cb, cr = sb.rgb_to_ycbcr(rgb)
    c = torch.stack([cb, cr])[None]
    small = F.interpolate(c, scale_factor=1.0 / factor, mode="bilinear",
                          align_corners=False, recompute_scale_factor=False)
    c_up = F.interpolate(small, size=c.shape[-2:], mode="bilinear",
                         align_corners=False)[0]
    return sb.ycbcr_to_rgb(y, c_up[0], c_up[1])


def match_lpips_shift(rgb, target, h, w, hi=0.5, iters=12):
    """Esit-LPIPS kontrol: global kaymanin delta'si, LPIPS'i hedefe esler."""
    lo = 0.0
    for _ in range(iters):
        mid = (lo + hi) / 2
        shifted = sb.chroma_shift(rgb, mid)
        if sb.lpips_dist(shifted[:, :h, :w], rgb[:, :h, :w]) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _slic_ab(img_hw3):
    lab = rgb2lab(img_hw3)
    return slic(lab[:, :, 1:], n_segments=CDR_SEGMENTS, compactness=10,
                sigma=1, channel_axis=-1)


def cdr(gt, out, h, w, rng):
    """Cluster Discrepancy Ratio (yuksek iyi). gt/out: (3,S,S) [0,1]."""
    g = gt[:, :h, :w].permute(1, 2, 0).numpy()
    o = out[:, :h, :w].permute(1, 2, 0).numpy()
    lg, lo = _slic_ab(g), _slic_ab(o)

    offsets = [(dy, dx) for dy in range(-(CDR_K // 2), CDR_K // 2 + 1)
               for dx in range(-(CDR_K // 2), CDR_K // 2 + 1)
               if (dy, dx) != (0, 0)]
    m = CDR_K // 2
    cg = lg[m:h - m, m:w - m]            # merkez kirpigi (kenar tasmasi yok)
    co = lo[m:h - m, m:w - m]

    diff_cnt = np.zeros_like(cg, dtype=np.int32)    # |Omega(i)|
    same_out = np.zeros_like(cg, dtype=np.int32)    # ciktida yapisan komsu
    for dy, dx in offsets:
        ng = lg[m + dy:h - m + dy, m + dx:w - m + dx]
        no = lo[m + dy:h - m + dy, m + dx:w - m + dx]
        d = ng != cg
        diff_cnt += d
        same_out += d & (no == co)

    ys, xs = np.nonzero(diff_cnt)        # E: GT kume siniri pikselleri
    if len(ys) == 0:
        return float("nan")
    if len(ys) > CDR_MAX_EDGE:
        j = rng.choice(len(ys), size=CDR_MAX_EDGE, replace=False)
        ys, xs = ys[j], xs[j]
    ratio = same_out[ys, xs] / diff_cnt[ys, xs]
    return float(np.mean(1.0 - ratio))


def main():
    print(f"device: {DEVICE}")
    dataset = ev.PairedCocoDataset(ev.VAL_DIR, ev.IMG_SIZE, mask_dir=ev.VAL_MASK_DIR)
    sam = ev.build_sam_with_lora()
    ev.set_lora_enabled(sam, False)

    scan = json.load(open(SCAN_JSON))
    cached = json.load(open(GORSEL_JSON)) if os.path.exists(GORSEL_JSON) else {}
    order = sorted(scan.items(), key=lambda kv: -kv[1]["drop"])[:N_SHOW]

    results = {}
    if os.path.exists(OUT_JSON):         # kesinti devam destegi
        results = json.load(open(OUT_JSON))
        print(f"ara kayit bulundu: {len(results)} goruntu atlanacak", flush=True)

    rng = np.random.RandomState(ev.SEED)
    for key, info in order:
        if key in results:
            continue
        idx = int(key)
        s = dataset[idx]
        h, w = s["size"]
        rgb = s["rgb"]
        coords, targets, _ = sb.all_region_prompts(s["mask"], idx)

        bled32 = sb.synth_bleed(rgb, s["mask"], 32)
        mse32 = F.mse_loss(bled32[:, :h, :w], rgb[:, :h, :w]).item()
        lp32 = sb.lpips_dist(bled32[:, :h, :w], rgb[:, :h, :w])

        variants = [("orijinal", rgb)]
        variants += [(f"bleeding r={r}", sb.synth_bleed(rgb, s["mask"], r))
                     for r in (8, 16)] + [("bleeding r=32", bled32)]
        variants += [(f"altornekleme x{f}", chroma_subsample(rgb, f))
                     for f in SUB_FACTORS]
        variants.append(("kontrol (eşit-PSNR, r=32)",
                         sb.chroma_shift(rgb, sb.match_mse_shift(rgb, mse32, h, w))))
        variants.append(("kontrol (eşit-LPIPS, r=32)",
                         sb.chroma_shift(rgb, match_lpips_shift(rgb, lp32, h, w))))

        res = {}
        for name, img in variants:
            old = cached.get(key, {}).get(name)
            if old is not None:          # mIoU'yu gorsel kosusundan geri kullan
                m = old["miou"]
            else:
                m = float(np.mean(sb.image_ious(sam, img, coords, targets, h, w)))
            p = sb.psnr(img[:, :h, :w], rgb[:, :h, :w])
            l = sb.lpips_dist(img[:, :h, :w], rgb[:, :h, :w])
            c = cdr(rgb, img, h, w, rng)
            res[name] = {"miou": round(m, 4),
                         "psnr": None if p == float("inf") else round(p, 2),
                         "lpips": round(l, 4), "cdr": round(c, 4)}
            print(f"  val #{idx} | {name:26s} mIoU={m:.3f} "
                  f"PSNR={'inf' if p == float('inf') else f'{p:.1f}'} "
                  f"LPIPS={l:.3f} CDR={c:.3f}", flush=True)
        results[key] = res
        json.dump(results, open(OUT_JSON, "w"), indent=1)   # ara kayit

    # --- konsol ozeti: varyant basina 15-goruntu ortalamasi ---
    names = list(next(iter(results.values())).keys())
    print("\n=== 15-goruntu ortalamalari ===")
    print(f"{'varyant':28s} {'mIoU':>6s} {'PSNR':>6s} {'LPIPS':>6s} {'CDR':>6s}")
    for name in names:
        vals = [r[name] for r in results.values() if name in r]
        mi = np.mean([v["miou"] for v in vals])
        ps = np.mean([v["psnr"] for v in vals if v["psnr"] is not None]) \
            if any(v["psnr"] is not None for v in vals) else float("inf")
        lp = np.mean([v["lpips"] for v in vals])
        cd = np.mean([v["cdr"] for v in vals])
        print(f"{name:28s} {mi:6.3f} {ps:6.1f} {lp:6.3f} {cd:6.3f}")
    print("DONE —", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()
