"""Soru 3 — GERCEK bleeding'in ham-renk vitrini: vaka_incelemesi.png'nin
maskesiz/karartmasiz esi. Ayni 6 vaka (CASE_IDS, vaka_incelemesi_sonuc.json'un
sectigi goruntuler), ama paneller CIPLAK RENKLI yakin planlar — tasmanin
kendisi (rengin bolge sinirindan akmasi) gozle gorulsun diye.

Satir = vaka, 5 panel:
  1. GT tam kare + sari zoom cercevesi                 <- baglam
  2. GT yakin plan (ince yesil bolge konturu)          <- dogru renkler
  3. Baseline (yalniz MSE) ciktisi, ham renk           <- tasma burada
  4. +Consistency (pseudo-GT) ciktisi, ham renk
  5. +Consistency (kapali dongu) ciktisi, ham renk
Basliklarda bolge IoU'su (orijinal SAM, ayni prompt) — goz ile sayi yan yana.

Bolge secimi SAM taramasiz yeniden turetilir: prompt rng'si ilk N_SCAN
goruntu uzerinde birebir tekrar oynatilir (vaka_incelemesi_uret.py ile ayni
sira), SAM yalnizca 6 vaka goruntusunde kosulur (~2 dk). Secilen bolge,
"iou(pseudo-cons) - iou(baseline) en buyuk" bolgedir (ayni kriter); sonuc
JSON'daki IoU'larla karsilastirilip tutarlilik kontrol edilir.

Kullanim: python3 experiments/04_metric_case_study/gercek_bleeding_ham_gorsel_uret.py
Cikti:    gercek_bleeding_ham_gorsel.png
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

_m2 = os.path.join(os.environ.get("TEZ_BASE", "/Users/burak.ayaz/Desktop/burak_ws/master"), "experiments")
spec = importlib.util.spec_from_file_location(
    "gt", os.path.join(_m2, "02_loss_gradient", "gradyan_birim_testi.py"))
gt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gt)          # UNet, ycbcr_to_rgb + ev
ev = gt.ev

DEVICE = ev.DEVICE
UNET_SIZE = 256
N_SCAN = 100
MIN_GAIN = 0.15
ZOOM_MARGIN = 0.35
CASE_IDS = [9, 47, 88, 94, 54, 18]   # vaka_incelemesi_sonuc.json'un secimi
REF_JSON = os.path.join(_m2, "04_metric_case_study", "vaka_incelemesi_sonuc.json")
OUT_PNG = os.path.join(_m2, "04_metric_case_study", "gercek_bleeding_ham_gorsel.png")

MODELS = [("Baseline (yalnız MSE)", "unet_baseline.pth"),
          ("+ Consistency (pseudo-GT)", "unet_consistency.pth"),
          ("+ Consistency (kapalı döngü)", "unet_consistency_cl.pth")]


def load_unet(fname):
    m = gt.UNet().to(DEVICE)
    m.load_state_dict(torch.load(os.path.join(ev.CKPT_DIR, fname), map_location=DEVICE))
    m.eval()
    return m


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
    ys, xs = torch.where(target[:h, :w] > 0)
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    size = max(y1 - y0, x1 - x0)
    pad = int(size * ZOOM_MARGIN) + 8
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    half = max(size // 2 + pad, 48)
    return (max(0, cy - half), min(h, cy + half),
            max(0, cx - half), min(w, cx + half))


def raw_panel(ax, img_1024, box, contour=None, title="", title_color="black"):
    a0, a1, b0, b1 = box
    img = img_1024[:, a0:a1, b0:b1].permute(1, 2, 0).cpu().numpy()
    ax.imshow(np.clip(img, 0, 1))
    if contour is not None:
        cc = contour[a0:a1, b0:b1].numpy()
        if cc.any():
            ax.contour(cc, levels=[0.5], colors=["#00ff88"], linewidths=1.3)
    ax.set_title(title, fontsize=10, color=title_color)
    ax.axis("off")


@torch.no_grad()
def main():
    print(f"device: {DEVICE}")
    dataset = ev.PairedCocoDataset(ev.VAL_DIR, ev.IMG_SIZE, mask_dir=ev.VAL_MASK_DIR)
    ref = {r["val_idx"]: r for r in json.load(open(REF_JSON))}

    # 1) prompt rng'sini birebir tekrar oynat (SAM'siz)
    rng = np.random.RandomState(ev.SEED)
    prompts = {}
    for idx in range(N_SCAN):
        s = dataset[idx]
        coords, targets = ev.sample_region_prompts(s["mask"], ev.K_REGIONS, rng)
        if idx in CASE_IDS and coords is not None:
            prompts[idx] = (coords, targets)

    sam = ev.build_sam_with_lora()
    ev.set_lora_enabled(sam, False)            # orijinal SAM
    unets = {n: load_unet(f) for n, f in MODELS}

    fig, axes = plt.subplots(len(CASE_IDS), 5, figsize=(19, 4.1 * len(CASE_IDS)))
    for r, idx in enumerate(CASE_IDS):
        s = dataset[idx]
        h, w = s["size"]
        coords, targets = prompts[idx]
        y256 = F.interpolate(s["gray"].unsqueeze(0), (UNET_SIZE, UNET_SIZE),
                             mode="bilinear", align_corners=False).to(DEVICE)[:, :1]
        outs, masks = {}, {}
        for name, _ in MODELS:
            out = gt.ycbcr_to_rgb(y256, unets[name](y256))
            outs[name] = F.interpolate(out, (ev.IMG_SIZE, ev.IMG_SIZE),
                                       mode="bilinear", align_corners=False)
            masks[name] = sam_masks(outs[name], coords, sam)

        base, cons = MODELS[0][0], MODELS[1][0]
        gains = [(iou(masks[cons][j], targets[j], h, w)
                  - iou(masks[base][j], targets[j], h, w), j)
                 for j in range(coords.shape[0])]
        gain, j = max(gains)
        assert gain > MIN_GAIN, f"val #{idx}: beklenen vaka bulunamadi"
        tgt = targets[j]
        box = zoom_box(tgt, h, w)
        i_ref = ref[idx]["Baseline (yalnız MSE)"]["iou"]
        i_base = iou(masks[base][j], tgt, h, w)
        if abs(i_base - i_ref) > 0.05:
            print(f"  UYARI val #{idx}: baseline IoU {i_base:.2f} != JSON {i_ref:.2f}")

        ax = axes[r, 0]
        ax.imshow(s["rgb"][:, :h, :w].permute(1, 2, 0).numpy())
        a0, a1, b0, b1 = box
        ax.add_patch(mpatches.Rectangle((b0, a0), b1 - b0, a1 - a0, fill=False,
                                        edgecolor="yellow", linewidth=1.8))
        ax.set_title(f"GT (val #{idx}) — sarı kutu: yakın plan", fontsize=10)
        ax.axis("off")

        raw_panel(axes[r, 1], s["rgb"], box, contour=tgt,
                  title="GT yakın plan (yeşil: bölge sınırı)")
        for col, (name, _) in enumerate(MODELS, start=2):
            i_v = iou(masks[name][j], tgt, h, w)
            raw_panel(axes[r, col], outs[name][0], box, contour=tgt,
                      title=f"{name}\nbölge IoU {i_v:.2f}",
                      title_color="#b40426" if col == 2 else "black")
        print(f"  val #{idx}: baseline {i_base:.2f} / pseudo "
              f"{iou(masks[cons][j], tgt, h, w):.2f} / cl "
              f"{iou(masks[MODELS[2][0]][j], tgt, h, w):.2f}", flush=True)

    fig.suptitle("Gerçek model çıktılarında taşma — ham renk, maskesiz "
                 "(çıktılar 256$^2$ U-Net'ten)", fontsize=14, y=1.0)
    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=150, bbox_inches="tight")
    print("DONE —", OUT_PNG)


if __name__ == "__main__":
    main()
