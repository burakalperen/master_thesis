"""Sentetik 2AFC v2 — 300 goruntuluk ELEME katalogu (SAM yok).

Her goruntu icin 6 panel: orijinal | TASMA: chroma altornekleme x16 (global) | TASMA: sinir-bandi
x16 (yalnizca pseudo-GT bolge sinirlarinin +-BAND_R px bandinda; ici orijinal) | KONTROL: ic-bolge
kaymasi | KONTROL: doygunluk artirma | KONTROL: ton dondurme. Uc kontrol de o goruntude
x16'nin MSE'sine (esit-PSNR) ikili aramayla eslenir; tavana takilan "(tavan)" ile isaretlenir.
Ic-bolge kaymasi: pseudo-GT bolgeleri (MARGIN+FEATHER px erode, FEATHER yumusatma), yon
goruntu basina seed'li rastgele (Cb-Cr duzleminde aci). Orijinal ve ic-kayma panellerinde
ince beyaz kontur = pseudo-GT bolge sinirlari.

Sayfa: ROWS goruntu, kucuk paneller (eleme icin). Parametreler + bayraklar JSON'a yazilir;
olcum script'i ayni parametrelerle varyantlari yeniden uretir.

Kullanim: python3 experiments/05_metric_validation_v2/sentetik_v2_katalog_uret.py [N=300] [ROWS=10]
Cikti:    experiments/05_metric_validation_v2/sentetik_v2_katalog/sayfa_XX.png, experiments/05_metric_validation_v2/sentetik_v2_katalog_param.json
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

N = int(sys.argv[1]) if len(sys.argv) > 1 else 300
ROWS = int(sys.argv[2]) if len(sys.argv) > 2 else 10
FACTOR = 16
MARGIN, FEATHER = 25, 15
BAND_R = 12                       # sinir-bandi x16: bolge sinirinin +-r px cevresi
PANEL = 512                       # katalog paneli (px); olcum tam cozunurlukte
CHROMA_MIN, PSNR_MAX = 5.0, 36.0  # otomatik eleme: gri resim / x16 iz birakmiyor
WIN = 200                         # buyutec penceresi (1024 olceginde)
OUT_DIR = os.path.join(_here, "sentetik_v2_katalog")
OUT_JSON = os.path.join(_here, "sentetik_v2_katalog_param.json")


# ---------- uretecler (chroma-only, Y sabit) ----------

def interior_weight(region_map, h, w):
    wmap = torch.zeros_like(region_map, dtype=torch.float32)
    ids = torch.unique(region_map)
    for rid in ids[ids > 0]:
        region = (region_map == rid).float()
        eroded = 1.0 - (sb.dilate(1.0 - region, MARGIN + FEATHER) > 0).float()
        if eroded.sum() < 50:
            continue
        soft = F.avg_pool2d(eroded[None, None], 2 * FEATHER + 1, stride=1, padding=FEATHER)[0, 0]
        wmap = torch.maximum(wmap, soft)
    wmap[h:, :] = 0
    wmap[:, w:] = 0
    return wmap


def boundary_band(region_map, r, h, w):
    rm = region_map
    edge = torch.zeros_like(rm, dtype=torch.bool)
    edge[:, 1:] |= rm[:, 1:] != rm[:, :-1]
    edge[1:, :] |= rm[1:, :] != rm[:-1, :]
    band = sb.dilate(edge.float(), r) > 0
    band[h:, :] = False
    band[:, w:] = False
    return band


def interior_shift(rgb, wmap, delta, angle):
    y, cb, cr = sb.rgb_to_ycbcr(rgb)
    return sb.ycbcr_to_rgb(y, cb + delta * math.cos(angle) * wmap, cr + delta * math.sin(angle) * wmap)


def hue_rotation(rgb, theta):
    y, cb, cr = sb.rgb_to_ycbcr(rgb)
    a, b = cb - 0.5, cr - 0.5
    c, s = math.cos(theta), math.sin(theta)
    return sb.ycbcr_to_rgb(y, a * c - b * s + 0.5, a * s + b * c + 0.5)


def saturation_scale(rgb, s):
    y, cb, cr = sb.rgb_to_ycbcr(rgb)
    return sb.ycbcr_to_rgb(y, (cb - 0.5) * s + 0.5, (cr - 0.5) * s + 0.5)


def _mse(a, b, h, w):
    return F.mse_loss(a[:, :h, :w], b[:, :h, :w]).item()


def match_param(fn, rgb, target, h, w, lo, hi, iters=18):
    if _mse(fn(hi), rgb, h, w) < target:
        return hi, True
    for _ in range(iters):
        mid = (lo + hi) / 2
        if _mse(fn(mid), rgb, h, w) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2, False


def make_variants(rgb, region_map, h, w, idx):
    """Donus: [(ad, img, param, tavan)], params dict."""
    alt = cd.chroma_subsample(rgb, FACTOR)
    target = _mse(alt, rgb, h, w)
    wmap = interior_weight(region_map, h, w)
    angle = float(np.random.RandomState(ev.SEED + idx).uniform(0, 2 * math.pi))
    din, t1 = match_param(lambda p: interior_shift(rgb, wmap, p, angle), rgb, target, h, w, 0.0, 0.6)
    sat, t2 = match_param(lambda p: saturation_scale(rgb, p), rgb, target, h, w, 1.0, 6.0)
    th, t3 = match_param(lambda p: hue_rotation(rgb, p), rgb, target, h, w, 0.0, math.pi)
    band = boundary_band(region_map, BAND_R, h, w)
    bandalt = torch.where(band[None], alt, rgb)
    variants = [("orijinal", rgb, None, False),
                (f"TAŞMA altörnekleme ×{FACTOR} (global)", alt, FACTOR, False),
                (f"TAŞMA sınır-bandı ×{FACTOR} ±{BAND_R}px", bandalt, BAND_R, False),
                (f"KONTROL iç-bölge δ={din:.2f}", interior_shift(rgb, wmap, din, angle), din, t1),
                (f"KONTROL doygunluk ×{sat:.2f}", saturation_scale(rgb, sat), sat, t2),
                (f"KONTROL ton {math.degrees(th):.0f}°", hue_rotation(rgb, th), th, t3)]
    params = {"target_mse": target, "ic_delta": din, "ic_angle": angle, "ic_tavan": t1,
              "sat": sat, "sat_tavan": t2, "hue": th, "hue_tavan": t3,
              "ic_alan": float((wmap > 0.5).float().sum()), "band_mse": _mse(bandalt, rgb, h, w), "n_bolge": int((torch.unique(region_map) > 0).sum()),
              "gt_chroma": float((torch.stack(sb.rgb_to_ycbcr(rgb)[1:]) - 0.5).abs().mean() * 255)}
    return variants, params


def zoom_window(rgb, alt, h, w):
    y1, cb1, cr1 = sb.rgb_to_ycbcr(rgb)
    y2, cb2, cr2 = sb.rgb_to_ycbcr(alt)
    diff = ((cb1 - cb2).abs() + (cr1 - cr2).abs())[:h, :w][None, None]
    stride = WIN // 4
    pooled = F.avg_pool2d(diff, WIN, stride=stride)[0, 0]
    j = int(pooled.argmax())
    py, px = divmod(j, pooled.shape[1])
    return max(0, min(py * stride, h - WIN)), max(0, min(px * stride, w - WIN))


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    dataset = ev.PairedCocoDataset(ev.VAL_DIR, ev.IMG_SIZE, mask_dir=ev.VAL_MASK_DIR)
    allp = json.load(open(OUT_JSON)) if os.path.exists(OUT_JSON) else {}
    # 1) tum goruntulerin parametreleri + otomatik eleme
    kept = []
    for idx in range(N):
        s = dataset[idx]
        h, w = s["size"]
        variants, params = make_variants(s["rgb"], s["mask"], h, w, idx)
        psnr16 = 10 * math.log10(1 / max(params["target_mse"], 1e-12))
        params["psnr16"] = psnr16
        params["elendi"] = bool(params["gt_chroma"] < CHROMA_MIN or psnr16 > PSNR_MAX)
        allp[str(idx)] = params
        if not params["elendi"]:
            kept.append(idx)
    json.dump(allp, open(OUT_JSON, "w"), indent=1)
    print(f"{N} goruntu: {len(kept)} kaldi, {N - len(kept)} otomatik elendi "
          f"(chroma<{CHROMA_MIN} veya x16 PSNR>{PSNR_MAX})", flush=True)

    n_pages = math.ceil(len(kept) / ROWS)
    for page in range(1, n_pages + 1):
        out_png = os.path.join(OUT_DIR, f"sayfa_{page:02d}.png")
        idxs = kept[(page - 1) * ROWS: page * ROWS]
        fig, axes = plt.subplots(len(idxs), 6, figsize=(3.6 * 6, 3.8 * len(idxs) + 0.4))
        axes = np.atleast_2d(axes)
        for r, idx in enumerate(idxs):
            s = dataset[idx]
            h, w = s["size"]
            variants, _ = make_variants(s["rgb"], s["mask"], h, w, idx)
            params = allp[str(idx)]
            scale = PANEL / max(h, w)
            rm = s["mask"][:h, :w].numpy()
            zy, zx = zoom_window(s["rgb"], variants[1][1], h, w)
            for k, (name, img, _, tavan) in enumerate(variants):
                ax = axes[r, k]
                small = F.interpolate(img[None, :, :h, :w], scale_factor=scale, mode="area")[0]
                ax.imshow(np.clip(small.permute(1, 2, 0).numpy(), 0, 1))
                ax.add_patch(plt.Rectangle((zx * scale, zy * scale), WIN * scale, WIN * scale,
                                           fill=False, edgecolor="yellow", linewidth=0.8))
                axin = ax.inset_axes([0.58, 0.0, 0.42, 0.42])
                axin.imshow(np.clip(img[:, zy:zy + WIN, zx:zx + WIN].permute(1, 2, 0).numpy(), 0, 1))
                axin.set_xticks([]); axin.set_yticks([])
                for sp_ in axin.spines.values():
                    sp_.set_edgecolor("yellow"); sp_.set_linewidth(1.0)
                if k == 0:   # kontur yalnizca orijinalde; bozulma panelleri temiz
                    rs = F.interpolate(torch.from_numpy(rm)[None, None].float(), scale_factor=scale,
                                       mode="nearest")[0, 0].numpy()
                    ids = np.unique(rs)
                    if len(ids) > 1:
                        ax.contour(rs, levels=ids[:-1] + 0.5, colors="white", linewidths=0.25, alpha=0.9)
                flag = " (tavan)" if tavan else ""
                lab = f"val #{idx} · {name}{flag}" if k == 0 or True else name
                if k == 0:
                    lab = f"#{idx} orijinal · {params['n_bolge']} bölge · chroma {params['gt_chroma']:.0f} · ×16 PSNR {params['psnr16']:.0f}"
                ax.set_title(lab, fontsize=6.5)
                ax.axis("off")
        fig.suptitle(f"Sentetik v2 eleme kataloğu — sayfa {page}/{n_pages} (kontroller global ×16 ile eşit-PSNR; sınır-bandı kendi dozu; "
                     "beyaz kontur: pseudo-GT bölgeler)", fontsize=9, y=1.0)
        plt.tight_layout()
        plt.savefig(out_png, dpi=90, bbox_inches="tight")
        plt.close(fig)
        n_tavan = sum(1 for i in idxs if allp[str(i)]["ic_tavan"])
        print(f"sayfa {page:2d}/{n_pages}: val {idxs[0]}-{idxs[-1]} | iç-kayma tavan {n_tavan}/{len(idxs)}", flush=True)
    print("DONE —", OUT_DIR)


if __name__ == "__main__":
    main()
