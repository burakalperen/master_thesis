"""Soru 3 — coklu varyant gorseli: tur ayrimi tek satirda — satir basina
1 goruntu, 5 panel, 4 metrikle (mIoU/PSNR/LPIPS/CDR):

  orijinal | bleeding r=32 | altornekleme x16 | kontrol esit-PSNR | kontrol esit-LPIPS

Doz merdiveni (r=8/16, x4/x8) bilerek yok: monotonluk kaniti Deney B (500
goruntu, 6 kademe) ve cdr_ve_coklu_kontrol_sonuc.json'da; bu gorselin isi
en sert dozun iki kontrolle kiyasi (tur ayrimi). Iki kontrol de bleeding
r=32'ye eslenir (biri PSNR'da, biri LPIPS'te).

Goruntuler, sentetik_bleeding_tarama.json hasar siralamasindan
START_RANK'ten itibaren alinir (ilk 15 sayfali seritte, 16. tek-satirlik
coklu_varyant_gorseli_1.png'de kullanildi; varsayilan 17+ -> FARKLI
goruntuler). Zoom kutusu en cok dusen bolgenin sinirinda. Olcum protokolu
cdr_ve_coklu_kontrol_degerlendirme.py ile ayni.

Sayfa duzeni (PAGE_NO>=2): ROWS x BLOCKS goruntu tek PNG'de — her goruntu
7 panellik bir blok, satirda 2 blok yan yana (5 satir x 2 = 10 goruntu).

Kullanim: python3 experiments/04_metric_case_study/coklu_varyant_gorseli_uret.py
Cikti:   coklu_varyant_gorseli_<PAGE_NO>.png · coklu_varyant_gorseli_sonuc.json
"""

import importlib.util
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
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


sb = _load("sentetik_bleeding_gorseli_uret")     # uretecler, psnr, lpips, zoom
cd = _load("cdr_ve_coklu_kontrol_degerlendirme") # cdr, chroma_subsample, esit-LPIPS
ev = sb.ev

DEVICE = ev.DEVICE
START_RANK = 17                      # tarama siralamasinda baslangic (1-bazli)
ROWS, BLOCKS = 5, 2                  # 5 satir x 2 blok = 10 goruntu / PNG
N_SHOW = ROWS * BLOCKS
PAGE_NO = 2                          # cikti: coklu_varyant_gorseli_2.png
OUT_JSON = os.path.join(_here, "coklu_varyant_gorseli_sonuc.json")
SCAN_JSON = os.path.join(_here, "sentetik_bleeding_tarama.json")


def main():
    print(f"device: {DEVICE}")
    dataset = ev.PairedCocoDataset(ev.VAL_DIR, ev.IMG_SIZE, mask_dir=ev.VAL_MASK_DIR)
    sam = ev.build_sam_with_lora()
    ev.set_lora_enabled(sam, False)

    scan = json.load(open(SCAN_JSON))
    order = sorted(scan.items(), key=lambda kv: -kv[1]["drop"])
    group = order[START_RANK - 1:START_RANK - 1 + N_SHOW]

    results = {}
    if os.path.exists(OUT_JSON):
        results = json.load(open(OUT_JSON))

    rng = np.random.RandomState(ev.SEED)
    n_panel = 7
    fig, axes = plt.subplots(ROWS, n_panel * BLOCKS,
                             figsize=(3.0 * n_panel * BLOCKS, 3.6 * ROWS + 0.5))
    for ax in axes.ravel():
        ax.axis("off")
    for pos, (key, info) in enumerate(group):
        idx = int(key)
        s = dataset[idx]
        h, w = s["size"]
        rgb = s["rgb"]
        coords, targets, _ = sb.all_region_prompts(s["mask"], idx)
        zy, zx, zh, zw = sb.zoom_box(s["mask"], info["rid"], h, w)

        bled32 = sb.synth_bleed(rgb, s["mask"], 32)
        mse32 = F.mse_loss(bled32[:, :h, :w], rgb[:, :h, :w]).item()
        lp32 = sb.lpips_dist(bled32[:, :h, :w], rgb[:, :h, :w])

        alt16 = cd.chroma_subsample(rgb, 16)
        mse16 = F.mse_loss(alt16[:, :h, :w], rgb[:, :h, :w]).item()
        lp16 = sb.lpips_dist(alt16[:, :h, :w], rgb[:, :h, :w])
        variants = [("orijinal", rgb),
                    ("bleeding r=32", bled32),
                    ("kontrol (eşit-PSNR @r32)",
                     sb.chroma_shift(rgb, sb.match_mse_shift(rgb, mse32, h, w))),
                    ("kontrol (eşit-LPIPS @r32)",
                     sb.chroma_shift(rgb, cd.match_lpips_shift(rgb, lp32, h, w))),
                    ("altörnekleme ×16", alt16),
                    ("kontrol (eşit-PSNR @×16)",
                     sb.chroma_shift(rgb, sb.match_mse_shift(rgb, mse16, h, w))),
                    ("kontrol (eşit-LPIPS @×16)",
                     sb.chroma_shift(rgb, cd.match_lpips_shift(rgb, lp16, h, w)))]

        cached = {"orijinal": info["miou_orig"]}
        row, res = [], {}
        for name, img in variants:
            if name in cached:
                m = cached[name]
            else:
                m = float(np.mean(sb.image_ious(sam, img, coords, targets, h, w)))
            p = sb.psnr(img[:, :h, :w], rgb[:, :h, :w])
            l = sb.lpips_dist(img[:, :h, :w], rgb[:, :h, :w])
            c = cd.cdr(rgb, img, h, w, rng)
            row.append((name, img[:, :h, :w], m, p, l, c))
            res[name] = {"miou": round(m, 4),
                         "psnr": None if p == float("inf") else round(p, 2),
                         "lpips": round(l, 4), "cdr": round(c, 4)}
            print(f"  val #{idx} | {name:22s} mIoU={m:.3f} "
                  f"PSNR={'inf' if p == float('inf') else f'{p:.1f}'} "
                  f"LPIPS={l:.3f} CDR={c:.3f}", flush=True)
        results[key] = res
        json.dump(results, open(OUT_JSON, "w"), indent=1)

        r0, c0 = pos % ROWS, (pos // ROWS) * n_panel
        for k, (name, img, m, p, l, c) in enumerate(row):
            ax = axes[r0, c0 + k]
            im = img.permute(1, 2, 0).numpy()
            ax.imshow(im)
            ps = "∞" if p == float("inf") else f"{p:.1f}"
            ax.set_title(f"{name} (val #{idx})\nmIoU {m:.3f} · PSNR {ps} · "
                         f"LPIPS {l:.3f} · CDR {c:.3f}", fontsize=7.5)
            ax.add_patch(mpatches.Rectangle((zx, zy), zw, zh, fill=False,
                                            edgecolor="white", linewidth=1.1))
            ax.axis("off")
            axin = ax.inset_axes([0.60, 0.0, 0.40, 0.40])
            axin.imshow(im[zy:zy + zh, zx:zx + zw])
            axin.set_xticks([])
            axin.set_yticks([])
            for sp in axin.spines.values():
                sp.set_edgecolor("white")
                sp.set_linewidth(1.4)
        print(f"  goruntu {pos + 1}/{N_SHOW} cizildi (val #{idx})", flush=True)

    fig.suptitle("En sert doz ↔ kontroller, 4 metrik — "
                 f"tarama sıralaması {START_RANK}–{START_RANK + N_SHOW - 1}",
                 fontsize=13, y=1.0)
    plt.tight_layout()
    out = os.path.join(_here, f"coklu_varyant_gorseli_{PAGE_NO}.png")
    plt.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"sayfa {PAGE_NO} kaydedildi — {out}", flush=True)
    print("DONE —", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()
