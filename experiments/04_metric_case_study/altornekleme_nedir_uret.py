"""Alt-ornekleme nedir? — tek goruntude orijinal vs chroma altornekleme (x16).

Alt-ornekleme TUM goruntuye uygulanir (Cb/Cr 1/16'ya indirilip bilinear geri
buyutulur); hasar en cok keskin RENK sinirlarinda gorunur (yumusak renk
haleleri). Bu gorsel, zoom yerlerini otomatik secer: orijinal ile x16
arasindaki chroma farkinin en yuksek oldugu iki pencere.

Duzen: 2 satir x 3 panel —
  ust:  orijinal tam kare (zoom kutulari) | orijinal yakin-1 | orijinal yakin-2
  alt:  x16 tam kare                      | x16 yakin-1      | x16 yakin-2

SAM yok, saniyelik. Kullanim:
  python3 experiments/04_metric_case_study/altornekleme_nedir_uret.py [val_idx]
Cikti: altornekleme_nedir.png
"""

import importlib.util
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
spec = importlib.util.spec_from_file_location(
    "cd", os.path.join(_here, "cdr_ve_coklu_kontrol_degerlendirme.py"))
cd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cd)
ev = cd.ev

IDX = int(sys.argv[1]) if len(sys.argv) > 1 else 22   # kirmizi montlu cocuk
FACTOR = 16
WIN = 200                 # zoom penceresi (1024 uzayinda)
OUT_PNG = os.path.join(_here, "altornekleme_nedir.png" if IDX == 22
                       else f"altornekleme_nedir_val{IDX}.png")


def to_ab(x):
    """Kaba chroma: R-G ve (R+G)/2-B kanallari (fark haritasi icin yeterli)."""
    r, g, b = x[0], x[1], x[2]
    return torch.stack([r - g, 0.5 * (r + g) - b])


def main():
    dataset = ev.PairedCocoDataset(ev.VAL_DIR, ev.IMG_SIZE, mask_dir=ev.VAL_MASK_DIR)
    s = dataset[IDX]
    h, w = s["size"]
    rgb = s["rgb"]
    alt = cd.chroma_subsample(rgb, FACTOR)

    # zoom yerleri: chroma farkinin pencere-ortalamasi en yuksek iki nokta
    diff = (to_ab(rgb[:, :h, :w]) - to_ab(alt[:, :h, :w])).abs().mean(0, keepdim=True)
    pooled = F.avg_pool2d(diff.unsqueeze(0), WIN, stride=WIN // 4)[0, 0]
    boxes = []
    pool = pooled.clone()
    stride = WIN // 4
    while len(boxes) < 2:
        j = int(pool.argmax())
        py, px = divmod(j, pool.shape[1])
        y0 = min(py * stride, h - WIN)
        x0 = min(px * stride, w - WIN)
        if all(abs(y0 - b[0]) > WIN // 2 or abs(x0 - b[1]) > WIN // 2 for b in boxes):
            boxes.append((max(0, y0), max(0, x0)))
        pool[max(0, py - 4):py + 5, max(0, px - 4):px + 5] = -1

    fig, axes = plt.subplots(2, 3, figsize=(14.5, 9.2))
    for r, (img, label) in enumerate([(rgb, "orijinal"),
                                      (alt, f"chroma altörnekleme ×{FACTOR}")]):
        im = img[:, :h, :w].permute(1, 2, 0).numpy()
        ax = axes[r, 0]
        ax.imshow(np.clip(im, 0, 1))
        for bi, (y0, x0) in enumerate(boxes, 1):
            ax.add_patch(mpatches.Rectangle((x0, y0), WIN, WIN, fill=False,
                                            edgecolor="yellow", linewidth=2))
            ax.text(x0 + 8, y0 + 34, str(bi), color="yellow", fontsize=13,
                    fontweight="bold")
        ax.set_title(f"{label} (val #{IDX}, tam kare)", fontsize=11)
        ax.axis("off")
        for bi, (y0, x0) in enumerate(boxes, 1):
            ax = axes[r, bi]
            ax.imshow(np.clip(im[y0:y0 + WIN, x0:x0 + WIN], 0, 1))
            ax.set_title(f"{label} — yakın plan {bi}", fontsize=11)
            ax.axis("off")
    fig.suptitle("Alt-örnekleme tüm görüntüye uygulanır; izi keskin renk "
                 "sınırlarındaki yumuşak renk haleleridir (sarı kutular: "
                 "en çok etkilenen iki pencere)", fontsize=12)
    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=150, bbox_inches="tight")
    print("kaydedildi:", OUT_PNG)


if __name__ == "__main__":
    main()
