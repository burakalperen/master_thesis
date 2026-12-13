"""IoU histogrami (unnecessary'ye tasindi) — coklu_metrik_n1000.json'dan cizer."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_dir = os.path.dirname(os.path.abspath(__file__))
results = json.load(open(os.path.join(_dir, "..", "coklu_metrik_n1000.json")))
OUT_HIST = os.path.join(_dir, "iou_histogrami.png")
EP_HIST = 7

fig, ax = plt.subplots(figsize=(8, 4.5))
bins = np.linspace(0, 1, 41)
for name, label, color in ((f"ep{EP_HIST}", f"LoRA ep{EP_HIST} @ gri", "#4c72b0"),
                           ("gray_ref", "gri (LoRA'siz)", "#c44e52"),
                           ("rgb_ref", "RGB", "#55a868")):
    if "per_region_iou" in results.get(name, {}):
        ax.hist(results[name]["per_region_iou"], bins=bins, histtype="step",
                lw=2, color=color, label=label)
ax.set_xlabel("bolge IoU")
ax.set_ylabel("bolge sayisi")
ax.set_title("Bolge-basina IoU dagilimi — hasar dagilimin kuyrugunda yogunlasir")
ax.legend()
plt.tight_layout()
plt.savefig(OUT_HIST, dpi=150, bbox_inches="tight")
print("kaydedildi:", OUT_HIST)
