"""Soru 1a — "gri SAM'i NE KADAR bozuyor?" vurgu grafigi (JSON'dan, olcum yok).

4 metrikte uclu bar (RGB / gri / LoRA ep7): gri barin ustunde kirmizi kayip
etiketi (puan + %), LoRA barinda geri kazanim orani. Bozulmanin kendisi tek
bakista okunur; egri grafikleri "ne zaman doyar", bu grafik "kayip ne kadar".

Kullanim: python3 experiments/01_modality_gap/modalite_acigi_grafigi_ciz.py
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_dir = os.path.dirname(os.path.abspath(__file__))
r = json.load(open(os.path.join(_dir, "coklu_metrik_n1000.json")))
OUT = os.path.join(_dir, "modalite_acigi_grafigi.png")

metrics = [("mIoU", "mIoU"), ("mDice", "mDice"),
           ("boundary_mIoU", "Boundary mIoU"), ("AP_50_95", "AP@[.50:.95]")]
rgb = [r["rgb_ref"][m] for m, _ in metrics]
gri = [r["gray_ref"][m] for m, _ in metrics]
lora = [r["ep7"][m] for m, _ in metrics]

x = np.arange(len(metrics))
wd = 0.26
fig, ax = plt.subplots(figsize=(11, 5.2))
b1 = ax.bar(x - wd, rgb, wd, color="#55a868", label="SAM @ RGB")
b2 = ax.bar(x, gri, wd, color="#c44e52", label="SAM @ gri")
b3 = ax.bar(x + wd, lora, wd, color="#4c72b0", label="SAM + LoRA (ep7) @ gri")

for j in range(len(metrics)):
    kayip = rgb[j] - gri[j]
    geri = (lora[j] - gri[j]) / kayip * 100
    ax.annotate(f"−{kayip:.3f}\n(%{kayip / rgb[j] * 100:.0f} kayıp)",
                xy=(x[j], gri[j]), xytext=(x[j], gri[j] + 0.065),
                ha="center", fontsize=10, color="#b40426", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#b40426"))
    ax.annotate(f"%{geri:.0f} geri", xy=(x[j] + wd, lora[j]),
                xytext=(x[j] + wd, lora[j] + 0.03), ha="center",
                fontsize=9, color="#2a4d8f")
for bars in (b1, b2, b3):
    ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=1)

ax.set_xticks(x, [t for _, t in metrics], fontsize=11)
ax.set_ylim(0.5, 0.95)
ax.set_ylabel("skor")
ax.set_title("Modalite açığı: gri giriş SAM'i ne kadar bozuyor? "
             "(val 1000 görüntü / 7.861 bölge)")
ax.legend(loc="lower left")
plt.tight_layout()
plt.savefig(OUT, dpi=150, bbox_inches="tight")
print("DONE —", OUT)
