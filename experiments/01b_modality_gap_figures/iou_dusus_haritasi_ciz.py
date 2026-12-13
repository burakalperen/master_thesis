"""IoU dusus haritasini JSON'dan CIZER (olcum yapmaz — SAM yuklenmez).

iou_dusus_haritasi_uret.py'nin kaydettigi bolge-bazinda ham IoU'lardan
(rgb/gri/lora) haritayi yeniden uretir. Renk cubugu YATAY ve figurun
ustunde; aciklama duz metin olarak uzerinde.

Kullanim: python3 experiments/01b_modality_gap_figures/iou_dusus_haritasi_ciz.py
"""

import importlib.util
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import Normalize
import numpy as np

spec = importlib.util.spec_from_file_location(
    "ev", os.path.join(os.environ.get("TEZ_BASE", "/Users/burak.ayaz/Desktop/burak_ws/master"), "experiments", "01_modality_gap/core/sam_lora_core.py"))
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

_dir = os.path.dirname(os.path.abspath(__file__))
JSON_PATH = os.path.join(_dir, "iou_dusus_haritasi_sonuc.json")
N_SHOW = 6
N_PAGES = 2          # sayfa 1: en hasarli 1-6, ... sayfa 3'e kadar: 7-12
THRESH, VMAX = 0.05, 0.9

detail = json.load(open(JSON_PATH))
dataset = ev.PairedCocoDataset(ev.VAL_DIR, ev.IMG_SIZE, mask_dir=ev.VAL_MASK_DIR)

# ortalama gri-hasarina gore sec
means = {idx: float(np.mean([v[0] - v[1] for v in regs.values()]))
         for idx, regs in detail.items()}
ranked = sorted(means, key=lambda k: -means[k])


def render_drop(ax, base_img, region_map, regs, which, h, w):
    ax.imshow(base_img)
    overlay = np.zeros((h, w, 4))
    reds = cm.get_cmap("Reds")
    rm = region_map[:h, :w]
    drops = []
    for rid, (i_rgb, i_gray, i_lora) in regs.items():
        d = i_rgb - (i_gray if which == "gray" else i_lora)
        drops.append(d)
        if abs(d) < THRESH:
            continue
        mm = (rm == int(rid)).numpy()
        col = (reds(0.25 + 0.75 * min(d / VMAX, 1.0))[:3] if d > 0
               else (0.17, 0.45, 0.85))
        alpha = 0.35 + 0.5 * min(abs(d) / VMAX, 1.0)
        overlay[mm] = (*col, alpha)
        ax.contour(mm.astype(float), levels=[0.5], colors=[col], linewidths=1.2)
    ax.imshow(overlay)
    ax.axis("off")
    return float(np.mean(drops))


for page in range(N_PAGES):
    chosen = ranked[page * N_SHOW:(page + 1) * N_SHOW]
    if not chosen:
        break
    suffix = "" if page == 0 else f"_{page + 1}"
    out_png = os.path.join(_dir, f"iou_dusus_haritasi{suffix}.png")
    print(f"sayfa {page + 1}:", [(i, round(means[i], 2)) for i in chosen])
    fig, axes = plt.subplots(len(chosen), 3, figsize=(13.2, 3.7 * len(chosen)))
    if len(chosen) == 1:
        axes = axes[None, :]
    for r, idx in enumerate(chosen):
        s = dataset[int(idx)]
        h, w = s["size"]
        base = s["gray"][:, :h, :w].permute(1, 2, 0).numpy()
        regs = detail[idx]

        axes[r, 0].imshow(s["rgb"][:, :h, :w].permute(1, 2, 0).numpy())
        axes[r, 0].set_title(f"GT renkli (val #{idx})", fontsize=10)
        axes[r, 0].axis("off")
        mg = render_drop(axes[r, 1], base, s["mask"], regs, "gray", h, w)
        axes[r, 1].set_title(f"gri hasarı · ort {mg:.2f}", fontsize=10, color="#b40426")
        ml = render_drop(axes[r, 2], base, s["mask"], regs, "lora", h, w)
        axes[r, 2].set_title(f"LoRA sonrası kalan · ort {ml:.2f}", fontsize=10)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    cax = fig.add_axes([0.30, 0.972, 0.40, 0.010])
    cb = fig.colorbar(cm.ScalarMappable(norm=Normalize(0, VMAX), cmap="Reds"),
                      cax=cax, orientation="horizontal")
    cb.ax.tick_params(labelsize=9)
    cax.set_title("IoU düşüşü — kırmızı: gri hasarı (koyu = çöküş) · "
                  "mavi: LoRA ile RGB'den bile iyi · şeffaf: hasarsız", fontsize=12)
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    print("DONE —", out_png)
