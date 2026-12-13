"""Soru 1 — coklu_metrik_n1000.json'dan grafik uretimi (olcum YAPMAZ).

Olcum scripti (coklu_metrik_epoch_degerlendirme.py) tum sayilari JSON'a yazar;
bu script yalnizca o JSON'u okuyup cizer. Grafik begenilmezse (renk, duzen,
eksen...) burayi degistirip yeniden kosmak yeterlidir — 7 saatlik olcum
tekrarlanmaz.

Kullanim: python3 experiments/01_modality_gap/coklu_metrik_grafik_uret.py
Ciktilar: coklu_metrik_epoch_egrileri.png
"""

import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_dir = os.path.dirname(os.path.abspath(__file__))
JSON_PATH = os.path.join(_dir, "coklu_metrik_n1000.json")
OUT_CURVES = os.path.join(_dir, "coklu_metrik_epoch_egrileri.png")
EP_HIST = 7

results = json.load(open(JSON_PATH))
eps = sorted(int(k[2:]) for k in results if re.match(r"^ep\d+$", k))
n_img = results["rgb_ref"]["n_images"]

# ---- 2x2 epoch egrileri ----
metrics = ["mIoU", "mDice", "boundary_mIoU", "AP_50_95"]
titles = ["mIoU", "mDice", "Boundary mIoU", "AP@[.50:.95]"]
fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
for ax, m, t in zip(axes.flat, metrics, titles):
    ax.plot(eps, [results[f"ep{e}"][m] for e in eps], "o-", color="#4c72b0",
            label="SAM+LoRA @ gri")
    ax.axhline(results["rgb_ref"][m], color="#55a868", ls="--",
               label=f"SAM @ RGB ({results['rgb_ref'][m]:.3f})")
    ax.axhline(results["gray_ref"][m], color="#c44e52", ls="--",
               label=f"SAM @ gri ({results['gray_ref'][m]:.3f})")
    ax.set_xlabel("LoRA epoch")
    ax.set_title(t)
    ax.legend(fontsize=8, loc="lower right")
fig.suptitle(f"Asama 0 — coklu metrik epoch degerlendirmesi (val {n_img} goruntu)")
plt.tight_layout()
plt.savefig(OUT_CURVES, dpi=150, bbox_inches="tight")
print("kaydedildi:", OUT_CURVES)
