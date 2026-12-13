"""Soru 3 — vaka incelemesi: semantik metrik, GERCEK bleeding vakalarini
PSNR/LPIPS'ten daha iyi ayirt ediyor mu? (gorsel + sayisal, vaka bazinda)

Vakalar elle degil kriterle secilir (cherry-pick'e kapali): 100 val goruntusunde
uc egitilmis U-Net'in ciktilari orijinal SAM'den gecirilir; baseline ciktisinda
SAM'in KAYBETTIGI ama +consistency ciktisinda KURTARDIGI bolgeler
(iou_cons - iou_base > 0.15) bulunur, en belirgin N_SHOW vaka alinir
(goruntu basina 1).

Her vaka = bir satir, 5 panel — okunabilirlik icin ILGILI BOLGEYE YAKINLASTIRILMIS:
  1. GT renkli (tam kare) + bolge konturu + zoom cercevesi   <- baglam
  2. GT yakin plan + bolge konturu + prompt yildizi          <- dogru cevap
  3. baseline ciktisi yakin plan + SAM maskesi (kirmizi)     <- taşma: maske dagilir
  4. +consistency ciktisi yakin plan + SAM maskesi (mavi)    <- maske toplanir
  5. kapali dongu ciktisi yakin plan + SAM maskesi (mavi)
Panellerde karartilmis zemin + dolgun maske + kontur (soru1b stiliyle ayni).
Basliklarda uclu sayi: bolge IoU'su · goruntu PSNR'i · goruntu LPIPS'i.
Beklenen desen: PSNR/LPIPS uc ciktida ≈esit, IoU baseline'da dusuk,
consistency'lerde yuksek -> "piksel/algisal metrikler farki gormuyor,
semantik metrik goruyor" vakalari.

Kullanim: python3 experiments/04_metric_case_study/vaka_incelemesi_uret.py
Ciktilar: vaka_incelemesi_sonuc.json · vaka_incelemesi.png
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
import torch.nn as nn
import torch.nn.functional as F

_m2 = os.path.join(os.environ.get("TEZ_BASE", "/Users/burak.ayaz/Desktop/burak_ws/master"), "experiments")
spec = importlib.util.spec_from_file_location(
    "gt", os.path.join(_m2, "02_loss_gradient", "gradyan_birim_testi.py"))
gt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gt)          # UNet, ycbcr_to_rgb + ev
ev = gt.ev

DEVICE = ev.DEVICE
UNET_SIZE = 256
N_SCAN = 100
N_SHOW = 6
MIN_GAIN = 0.15          # iou_cons - iou_base esigi (vaka sayilma siniri)
ZOOM_MARGIN = 0.35       # bolge bbox'ina eklenen pay (orani)
OUT_JSON = os.path.join(_m2, "04_metric_case_study", "vaka_incelemesi_sonuc.json")
OUT_PNG = os.path.join(_m2, "04_metric_case_study", "vaka_incelemesi.png")

MODELS = [("Baseline (yalnız MSE)", "unet_baseline.pth", (0.84, 0.15, 0.16)),
          ("+ Consistency (pseudo-GT)", "unet_consistency.pth", (0.12, 0.47, 0.92)),
          ("+ Consistency (kapalı döngü)", "unet_consistency_cl.pth", (0.12, 0.47, 0.92))]

try:
    import lpips as lpips_lib
    LPIPS_NET = lpips_lib.LPIPS(net="alex", verbose=False).to(DEVICE)
    LPIPS_NET.eval()
    for p in LPIPS_NET.parameters():
        p.requires_grad_(False)
except Exception:
    LPIPS_NET = None


def load_unet(fname):
    m = gt.UNet().to(DEVICE)
    m.load_state_dict(torch.load(os.path.join(ev.CKPT_DIR, fname), map_location=DEVICE))
    m.eval()
    return m


def psnr(a, b):
    mse = F.mse_loss(a, b).item()
    return float("inf") if mse == 0 else 10.0 * np.log10(1.0 / mse)


def lpips_val(a, b):
    if LPIPS_NET is None:
        return float("nan")
    return float(LPIPS_NET(a[None] * 2 - 1, b[None] * 2 - 1).item())


def iou(pred, target, h, w):
    p, t = pred[:h, :w].float(), target[:h, :w].float()
    inter = (p * t).sum()
    union = ((p + t) > 0).float().sum().clamp(min=1)
    return float(inter / union)


@torch.no_grad()
def sam_masks(image_1024, coords, sam):
    emb = sam.image_encoder(ev.preprocess_for_sam(image_1024, sam))
    logits = ev.predict_region_masks(sam, emb, coords.to(DEVICE))
    return (logits > 0).cpu()


def zoom_box(target, h, w):
    """Bolge bbox'i + pay (1024 uzayinda), kare yapilir, kirpilir."""
    ys, xs = torch.where(target[:h, :w] > 0)
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    size = max(y1 - y0, x1 - x0)
    pad = int(size * ZOOM_MARGIN) + 8
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    half = size // 2 + pad
    half = max(half, 48)                       # cok kucuk bolgede asgari pencere
    a0, a1 = max(0, cy - half), min(h, cy + half)
    b0, b1 = max(0, cx - half), min(w, cx + half)
    return a0, a1, b0, b1


def panel(ax, img_1024, box, mask=None, color=(0.12, 0.47, 0.92),
          contour=None, point=None, title="", title_color="black", dim=0.45):
    a0, a1, b0, b1 = box
    img = img_1024[:, a0:a1, b0:b1].permute(1, 2, 0).cpu().numpy() * dim
    ax.imshow(img)
    if mask is not None:
        mm = mask[a0:a1, b0:b1].numpy().astype(bool)
        ov = np.zeros((*mm.shape, 4))
        ov[mm] = (*color, 0.6)
        ax.imshow(ov)
        if mm.any():
            ax.contour(mm.astype(float), levels=[0.5], colors=[color], linewidths=1.8)
    if contour is not None:
        cc = contour[a0:a1, b0:b1].numpy()
        if cc.any():
            ax.contour(cc, levels=[0.5], colors=["#00ff88"], linewidths=1.6)
    if point is not None and a0 <= point[1] < a1 and b0 <= point[0] < b1:
        ax.plot(point[0] - b0, point[1] - a0, marker="*", markersize=13,
                color="white", markeredgecolor="black", markeredgewidth=0.6)
    ax.set_title(title, fontsize=9.5, color=title_color)
    ax.axis("off")


@torch.no_grad()
def main():
    print(f"device: {DEVICE}")
    dataset = ev.PairedCocoDataset(ev.VAL_DIR, ev.IMG_SIZE, mask_dir=ev.VAL_MASK_DIR)
    sam = ev.build_sam_with_lora()
    ev.set_lora_enabled(sam, False)            # metrik tarafsizligi: orijinal SAM
    unets = {n: load_unet(f) for n, f, _ in MODELS}

    rng = np.random.RandomState(ev.SEED)
    cases = []
    print(f"taraniyor: ilk {N_SCAN} val goruntusu", flush=True)
    for idx in range(N_SCAN):
        s = dataset[idx]
        h, w = s["size"]
        coords, targets = ev.sample_region_prompts(s["mask"], ev.K_REGIONS, rng)
        if coords is None:
            continue
        gray256 = F.interpolate(s["gray"].unsqueeze(0), (UNET_SIZE, UNET_SIZE),
                                mode="bilinear", align_corners=False).to(DEVICE)
        y256 = gray256[:, :1]
        rgb256 = F.interpolate(s["rgb"].unsqueeze(0), (UNET_SIZE, UNET_SIZE),
                               mode="bilinear", align_corners=False).to(DEVICE)
        h256 = round(h * UNET_SIZE / ev.IMG_SIZE)
        w256 = round(w * UNET_SIZE / ev.IMG_SIZE)

        outs, masks, pq = {}, {}, {}
        for name, _, _ in MODELS:
            out = gt.ycbcr_to_rgb(y256, unets[name](y256))
            out1024 = F.interpolate(out, (ev.IMG_SIZE, ev.IMG_SIZE),
                                    mode="bilinear", align_corners=False)
            outs[name] = out1024
            masks[name] = sam_masks(out1024, coords, sam)
            pq[name] = (psnr(out[0, :, :h256, :w256], rgb256[0, :, :h256, :w256]),
                        lpips_val(out[0, :, :h256, :w256], rgb256[0, :, :h256, :w256]))

        base, cons = MODELS[0][0], MODELS[1][0]
        for j in range(coords.shape[0]):
            i_b = iou(masks[base][j], targets[j], h, w)
            i_c = iou(masks[cons][j], targets[j], h, w)
            if (i_c - i_b) > MIN_GAIN:
                cases.append({"gain": i_c - i_b, "idx": idx, "j": j,
                              "coords": coords[j:j + 1], "target": targets[j],
                              "outs": outs, "masks": masks, "pq": pq, "hw": (h, w)})
        if (idx + 1) % 20 == 0:
            print(f"  {idx + 1}/{N_SCAN}, vaka adayi: {len(cases)}", flush=True)

    cases.sort(key=lambda c: -c["gain"])
    seen, chosen = set(), []
    for c in cases:
        if c["idx"] not in seen:
            chosen.append(c)
            seen.add(c["idx"])
        if len(chosen) == N_SHOW:
            break
    print("secilen vakalar:", [(c["idx"], round(c["gain"], 2)) for c in chosen], flush=True)

    summary = []
    fig, axes = plt.subplots(len(chosen), 5, figsize=(19, 3.9 * len(chosen)))
    if len(chosen) == 1:
        axes = axes[None, :]
    for r, c in enumerate(chosen):
        s = dataset[c["idx"]]
        h, w = c["hw"]
        tgt = c["target"]
        box = zoom_box(tgt, h, w)
        px, py = c["coords"][0, 0, 0].item(), c["coords"][0, 0, 1].item()

        # 1: tam kare baglam (karartmasiz) + zoom cercevesi
        ax = axes[r, 0]
        ax.imshow(s["rgb"][:, :h, :w].permute(1, 2, 0).numpy())
        ax.contour(tgt[:h, :w].numpy(), levels=[0.5], colors=["#00ff88"], linewidths=1.2)
        a0, a1, b0, b1 = box
        ax.add_patch(mpatches.Rectangle((b0, a0), b1 - b0, a1 - a0, fill=False,
                                        edgecolor="yellow", linewidth=1.8))
        ax.set_title(f"GT (val #{c['idx']}) — sarı kutu: yakın plan", fontsize=9.5)
        ax.axis("off")

        # 2: GT yakin plan (dogru cevap)
        panel(axes[r, 1], s["rgb"].to(DEVICE), box, contour=tgt, point=(px, py),
              title="GT yakın plan + bölge", dim=1.0)

        # 3-5: uc ciktinin yakin plani + SAM maskesi
        row = {"val_idx": c["idx"]}
        for col, (name, _, color) in enumerate(MODELS, start=2):
            i_v = iou(c["masks"][name][c["j"]], tgt, h, w)
            p_v, l_v = c["pq"][name]
            lp = f" · LPIPS {l_v:.3f}" if np.isfinite(l_v) else ""
            tcol = "#b40426" if col == 2 else "black"
            panel(axes[r, col], c["outs"][name][0], box,
                  mask=c["masks"][name][c["j"]], color=color, contour=tgt,
                  point=(px, py),
                  title=f"{name}\nIoU {i_v:.2f} · PSNR {p_v:.1f}{lp}",
                  title_color=tcol)
            row[name] = {"iou": round(i_v, 4), "psnr": round(p_v, 2),
                         "lpips": round(l_v, 4) if np.isfinite(l_v) else None}
        summary.append(row)

    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=150, bbox_inches="tight")
    json.dump(summary, open(OUT_JSON, "w"), indent=1, ensure_ascii=False)
    print("DONE —", OUT_PNG, "+", OUT_JSON)


if __name__ == "__main__":
    main()
