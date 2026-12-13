"""Bozulma katalogu — genisletilmis 2AFC icin aday ureteclerin GOZLE secimi.

5 goruntu x 9 panel (v2: + sinir-bandi altornekleme, beyaz kontur = pseudo-GT sinirlari), tek PNG (SAM yok, saniyeler):
  orijinal | 3 tasma: color diffusion / chroma altornekleme x16 / chromatic aberration
           | 4 tasmasiz kontrol: ic-bolge kaymasi / global kayma / ton dondurme / doygunluk artirma

Doz: her goruntude referans = chroma altornekleme x16'nin MSE'si; diger 6 varyantin
parametresi ikili aramayla ayni MSE'ye (esit-PSNR) eslenir. Tavana takilan
(hedefe ulasamayan) varyantlar baslikta "(tavan)" ile isaretlenir.

Tum uretecler chroma-only (Y sabit). Kontroller sinira dokunmaz:
  ic-bolge kaymasi: bolge maskesi (MARGIN+FEATHER) px erode edilip FEATHER ile
  yumusatilir; kayma yalnizca cekirdekte -> sinir bandi birebir korunur.
  global kayma / ton dondurme / doygunluk: tum piksellere ayni donusum; komsu
  bolgeler arasi chroma farki korunur (ton dondurme izometri), sinir silinmez.

Zoom: orijinal ile x16 arasindaki chroma farkinin en yuksek oldugu pencere
(altornekleme_nedir ile ayni yontem), her panelde sari kutu + alt-sag inset.

Kullanim: python3 experiments/05_metric_validation_v2/bozulma_katalogu_uret.py [sayfa=1|2|3]
Cikti:    experiments/05_metric_validation_v2/bozulma_katalogu_<sayfa>.png (+ bozulma_katalogu_sonuc_<sayfa>.json)
Sayfa 2-3 goruntuleri altornekleme_gorunurluk_tarama.json'dan (x16 izinin LPIPS'i ve
yerel chroma farki en yuksek olanlar) secildi — bozulmalar gozle daha net.
Uretecler/yardimcilar experiments/04_metric_case_study modullerinden yuklenir.
"""

import importlib.util
import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

_here = os.path.dirname(os.path.abspath(__file__))
_soru3 = os.path.join(_here, "..", "04_metric_case_study")


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_soru3, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sb = _load("sentetik_bleeding_gorseli_uret")      # rgb<->ycbcr, chroma_shift, psnr, lpips, dilate
cd = _load("cdr_ve_coklu_kontrol_degerlendirme")  # chroma_subsample
ev = sb.ev

PAGES = {
    1: [22, 27, 17, 15, 19],        # mont / sokak / ucak / balon / koyun (elle)
    2: [222, 171, 143, 263, 123],   # tarama: yerel chroma izi yuksek + bolge sayisi <=20 (buyuk duz nesneler)
    3: [174, 196, 212, 58, 33],     # tarama: LPIPS yuksek (ilk secim; dokulu olanlar elendi)
}
PAGE = int(sys.argv[1]) if len(sys.argv) > 1 else 1
IMAGES = PAGES[PAGE]
REF_FACTOR = 16
MARGIN, FEATHER = 25, 15      # ic-bolge kaymasi: sinirdan uzaklik / yumusak gecis (px)
WIN = 200                     # zoom penceresi
OUT_PNG = os.path.join(_here, f"bozulma_katalogu_v2_{PAGE}.png")
OUT_JSON = os.path.join(_here, f"bozulma_katalogu_v2_sonuc_{PAGE}.json")
BAND_R = 12                   # sinir-bandi x16: pseudo-GT sinirinin +-r px cevresi


# ---------------- tasma uretecleri ----------------

def _gauss_blur_2ch(c, sigma):
    """c: (1,2,H,W); ayrilabilir Gaussian, replicate pad."""
    k = int(max(1, round(3 * sigma))) * 2 + 1
    x = torch.arange(k, dtype=torch.float32) - (k - 1) / 2
    g = torch.exp(-0.5 * (x / sigma) ** 2)
    g = (g / g.sum()).to(c.dtype)
    pad = k // 2
    c = F.pad(c, (pad, pad, 0, 0), mode="replicate")
    c = F.conv2d(c, g.view(1, 1, 1, k).repeat(2, 1, 1, 1), groups=2)
    c = F.pad(c, (0, 0, pad, pad), mode="replicate")
    c = F.conv2d(c, g.view(1, 1, k, 1).repeat(2, 1, 1, 1), groups=2)
    return c


def color_diffusion(rgb, sigma):
    """KADID-10k 'color diffusion' ailesi: Cb/Cr'ye Gaussian bulaniklik, Y sabit."""
    y, cb, cr = sb.rgb_to_ycbcr(rgb)
    c = _gauss_blur_2ch(torch.stack([cb, cr])[None], sigma)[0]
    return sb.ycbcr_to_rgb(y, c[0], c[1])


def _shift_x(ch, d):
    """ch: (H,W); d px saga (d<0 sola) kaydir, kenari replicate."""
    if d == 0:
        return ch
    p = abs(d)
    padded = F.pad(ch[None, None], (p, p, 0, 0), mode="replicate")[0, 0]
    W = ch.shape[1]
    return padded[:, p - d: p - d + W]


def chromatic_aberration(rgb, d):
    """TID2013 'chromatic aberration' ailesi: Cb +d px, Cr -d px yatay kayma, Y sabit.
    Her keskin kenarda renkli sacak olusur."""
    y, cb, cr = sb.rgb_to_ycbcr(rgb)
    return sb.ycbcr_to_rgb(y, _shift_x(cb, d), _shift_x(cr, -d))


def boundary_band(region_map, r, h, w):
    """Pseudo-GT bolge sinirlarinin +-r px bandi (bool, HxW)."""
    rm = region_map
    edge = torch.zeros_like(rm, dtype=torch.bool)
    edge[:, 1:] |= rm[:, 1:] != rm[:, :-1]
    edge[1:, :] |= rm[1:, :] != rm[:-1, :]
    band = sb.dilate(edge.float(), r) > 0
    band[h:, :] = False
    band[:, w:] = False
    return band


def band_subsample(rgb, band, factor):
    """Sinir-bandi altornekleme: x`factor` yalnizca bandda, band disi orijinal."""
    alt = cd.chroma_subsample(rgb, factor)
    return torch.where(band[None], alt, rgb)


# ---------------- tasmasiz kontroller ----------------

def interior_weight(region_map, h, w):
    """Bolge cekirdeklerinin yumusak agirlik haritasi (0..1); sinir bandi 0.
    Erode(MARGIN+FEATHER) sonra FEATHER ile ortalama -> destek sinirdan >= MARGIN px icerde."""
    wmap = torch.zeros_like(region_map, dtype=torch.float32)
    ids = torch.unique(region_map)
    ids = ids[ids > 0]
    for rid in ids:
        region = (region_map == rid).float()
        comp = 1.0 - region
        eroded = 1.0 - (sb.dilate(comp, MARGIN + FEATHER) > 0).float()
        if eroded.sum() < 50:
            continue
        k = 2 * FEATHER + 1
        soft = F.avg_pool2d(eroded[None, None], k, stride=1, padding=FEATHER)[0, 0]
        wmap = torch.maximum(wmap, soft)
    wmap[h:, :] = 0
    wmap[:, w:] = 0
    return wmap


def interior_shift(rgb, wmap, delta):
    y, cb, cr = sb.rgb_to_ycbcr(rgb)
    return sb.ycbcr_to_rgb(y, cb + delta * wmap, cr + delta * wmap)


def hue_rotation(rgb, theta):
    y, cb, cr = sb.rgb_to_ycbcr(rgb)
    a, b = cb - 0.5, cr - 0.5
    c, s = math.cos(theta), math.sin(theta)
    return sb.ycbcr_to_rgb(y, a * c - b * s + 0.5, a * s + b * c + 0.5)


def saturation_scale(rgb, s):
    y, cb, cr = sb.rgb_to_ycbcr(rgb)
    return sb.ycbcr_to_rgb(y, (cb - 0.5) * s + 0.5, (cr - 0.5) * s + 0.5)


# ---------------- doz esleme ----------------

def _mse(a, b, h, w):
    return F.mse_loss(a[:, :h, :w], b[:, :h, :w]).item()


def match_param(fn, rgb, target, h, w, lo, hi, iters=18):
    """fn(p) tekduze artan MSE verir varsayimiyla ikili arama. Donus: (p, tavan_mi)."""
    if _mse(fn(hi), rgb, h, w) < target:
        return hi, True
    for _ in range(iters):
        mid = (lo + hi) / 2
        if _mse(fn(mid), rgb, h, w) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2, False


def match_int(fn, rgb, target, h, w, lo, hi):
    best, best_err = lo, float("inf")
    for p in range(lo, hi + 1):
        err = abs(_mse(fn(p), rgb, h, w) - target)
        if err < best_err:
            best, best_err = p, err
    tavan = _mse(fn(hi), rgb, h, w) < target
    return best, tavan


def zoom_window(rgb, alt, h, w):
    def to_ab(x):
        return torch.stack([x[0] - x[1], 0.5 * (x[0] + x[1]) - x[2]])
    diff = (to_ab(rgb[:, :h, :w]) - to_ab(alt[:, :h, :w])).abs().mean(0, keepdim=True)
    stride = WIN // 4
    pooled = F.avg_pool2d(diff.unsqueeze(0), WIN, stride=stride)[0, 0]
    j = int(pooled.argmax())
    py, px = divmod(j, pooled.shape[1])
    return max(0, min(py * stride, h - WIN)), max(0, min(px * stride, w - WIN))


def main():
    dataset = ev.PairedCocoDataset(ev.VAL_DIR, ev.IMG_SIZE, mask_dir=ev.VAL_MASK_DIR)
    results = {}
    n_panel = 9
    fig, axes = plt.subplots(len(IMAGES), n_panel,
                             figsize=(3.1 * n_panel, 3.35 * len(IMAGES) + 0.6))
    for r, idx in enumerate(IMAGES):
        s = dataset[idx]
        h, w = s["size"]
        rgb = s["rgb"]
        alt = cd.chroma_subsample(rgb, REF_FACTOR)
        target = _mse(alt, rgb, h, w)
        wmap = interior_weight(s["mask"], h, w)

        sig, t1 = match_param(lambda p: color_diffusion(rgb, p), rgb, target, h, w, 0.3, 60.0)
        dab, t2 = match_int(lambda p: chromatic_aberration(rgb, p), rgb, target, h, w, 1, 40)
        din, t3 = match_param(lambda p: interior_shift(rgb, wmap, p), rgb, target, h, w, 0.0, 0.5)
        dgl, t4 = match_param(lambda p: sb.chroma_shift(rgb, p), rgb, target, h, w, 0.0, 0.5)
        th, t5 = match_param(lambda p: hue_rotation(rgb, p), rgb, target, h, w, 0.0, math.pi)
        sat, t6 = match_param(lambda p: saturation_scale(rgb, p), rgb, target, h, w, 1.0, 6.0)

        band = boundary_band(s["mask"], BAND_R, h, w)
        bandalt = band_subsample(rgb, band, REF_FACTOR)
        variants = [
            ("orijinal", rgb, "", False),
            (f"TAŞMA: sınır-bandı altörnekleme ×{REF_FACTOR}, ±{BAND_R}px", bandalt, "", False),
            (f"TAŞMA: color diffusion σ={sig:.1f}", color_diffusion(rgb, sig), "sigma", t1),
            (f"TAŞMA: chroma altörnekleme ×{REF_FACTOR} (ref.)", alt, "", False),
            (f"TAŞMA: chromatic aberration d={dab}px", chromatic_aberration(rgb, dab), "d", t2),
            (f"KONTROL: iç-bölge kayması δ={din:.3f}", interior_shift(rgb, wmap, din), "delta", t3),
            (f"KONTROL: global kayma δ={dgl:.3f}", sb.chroma_shift(rgb, dgl), "delta", t4),
            (f"KONTROL: ton döndürme θ={math.degrees(th):.0f}°", hue_rotation(rgb, th), "theta", t5),
            (f"KONTROL: doygunluk ×{sat:.2f}", saturation_scale(rgb, sat), "s", t6),
        ]
        zy, zx = zoom_window(rgb, alt, h, w)
        res = {}
        for k, (name, img, _, tavan) in enumerate(variants):
            p = sb.psnr(img[:, :h, :w], rgb[:, :h, :w])
            l = sb.lpips_dist(img[:, :h, :w], rgb[:, :h, :w])
            res[name] = {"psnr": None if p == float("inf") else round(p, 2),
                         "lpips": round(l, 4), "tavan": bool(tavan)}
            ax = axes[r, k]
            im = img[:, :h, :w].permute(1, 2, 0).numpy()
            ax.imshow(np.clip(im, 0, 1))
            ps = "∞" if p == float("inf") else f"{p:.1f}"
            ax.set_title(f"{name}{' (tavan)' if tavan else ''}\n"
                         f"val #{idx} · PSNR {ps} · LPIPS {l:.3f}", fontsize=7)
            ax.add_patch(mpatches.Rectangle((zx, zy), WIN, WIN, fill=False,
                                            edgecolor="yellow", linewidth=1.0))
            if k in (0, 1, 5):   # orijinal + sinir-bandi + ic-bolge kaymasi: pseudo-GT bolge konturlari
                rm = s["mask"][:h, :w].numpy()
                ids = np.unique(rm)
                if len(ids) > 1:
                    ax.contour(rm, levels=ids[:-1] + 0.5, colors="white",
                               linewidths=0.35, alpha=0.9)
            ax.axis("off")
            axin = ax.inset_axes([0.58, 0.0, 0.42, 0.42])
            axin.imshow(np.clip(im[zy:zy + WIN, zx:zx + WIN], 0, 1))
            axin.set_xticks([])
            axin.set_yticks([])
            for sp in axin.spines.values():
                sp.set_edgecolor("yellow")
                sp.set_linewidth(1.2)
        results[str(idx)] = res
        print(f"  val #{idx}: hedef PSNR {sb.psnr(alt[:, :h, :w], rgb[:, :h, :w]):.1f} | "
              f"σ={sig:.1f}{'*' if t1 else ''} d={dab}{'*' if t2 else ''} "
              f"iç δ={din:.3f}{'*' if t3 else ''} gl δ={dgl:.3f}{'*' if t4 else ''} "
              f"θ={math.degrees(th):.0f}°{'*' if t5 else ''} s={sat:.2f}{'*' if t6 else ''}",
              flush=True)

    fig.suptitle("Bozulma kataloğu v2 — sınır-bandı ×16 (yeni, kendi dozu) + 3 taşma + 4 kontrol (global ×16 ile eşit-PSNR) "
                 "ile eşit-PSNR (sarı kutu: en çok etkilenen pencere; * / 'tavan' = hedefe ulaşamadı)",
                 fontsize=11, y=1.0)
    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=110, bbox_inches="tight")
    json.dump(results, open(OUT_JSON, "w"), indent=1, ensure_ascii=False)
    print("DONE —", OUT_PNG)


if __name__ == "__main__":
    main()
