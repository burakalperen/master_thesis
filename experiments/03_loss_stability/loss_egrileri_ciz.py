"""Soru 2b — loss egrileri: ogrenme_egrisi_sonuc.json'daki adim-bazi loss
kayitlarindan cizilir (SAM'siz, saniyelik; olcum tekrari yok).

Sol panel: consistency loss (kapali dongu varyanti, 500 adim) — duzgun inis,
NaN/patlama yok -> stabilite kaniti.
Sag panel: chroma MSE, baseline vs +consistency — ceza renk ogrenimini
bogmuyor (iki egri ayni bantta iniyor).

Ham adim degerleri soluk, 25-adimlik hareketli ortalama kalin cizilir.

Kullanim: python3 experiments/03_loss_stability/loss_egrileri_ciz.py
Cikti:    loss_egrileri.png
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
IN_JSON = os.path.join(_here, "ogrenme_egrisi_sonuc.json")
OUT_PNG = os.path.join(_here, "loss_egrileri.png")
WIN = 25


def smooth(x, win=WIN):
    x = np.asarray(x, dtype=float)
    return np.convolve(x, np.ones(win) / win, mode="valid")


d = json.load(open(IN_JSON))
steps = np.arange(len(d["cl"]["cons_hist"]))
s_steps = steps[WIN - 1:]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.4))

cons = np.array(d["cl"]["cons_hist"], dtype=float)
ax1.plot(steps, cons, color="#1f77b4", alpha=0.25, lw=0.8)
ax1.plot(s_steps, smooth(cons), color="#1f77b4", lw=2.2,
         label="consistency loss (soft BCE+Dice)")
ax1.set_title(f"Consistency loss — 500 adım, kesintisiz iniş "
              f"({cons[0]:.2f} → {smooth(cons)[-1]:.2f})", fontsize=11)
ax1.set_xlabel("eğitim adımı")
ax1.set_ylabel("loss")
ax1.legend(fontsize=9)
ax1.grid(alpha=0.3)

for key, label, color in (("baseline", "baseline (sadece MSE)", "#7f7f7f"),
                          ("cl", "+consistency (kapalı döngü)", "#d62728")):
    mse = np.array(d[key]["mse_hist"], dtype=float)
    ax2.plot(steps, mse, color=color, alpha=0.2, lw=0.8)
    ax2.plot(s_steps, smooth(mse), color=color, lw=2.2, label=label)
ax2.set_yscale("log")
ax2.set_title("Chroma MSE — ceza renk öğrenimini bozmuyor", fontsize=11)
ax2.set_xlabel("eğitim adımı")
ax2.set_ylabel("MSE (log)")
ax2.legend(fontsize=9)
ax2.grid(alpha=0.3, which="both")

fig.suptitle("Aynı seed, tek fark loss terimi — eğitim kayıtları "
             "(ogrenme_egrisi_sonuc.json)", fontsize=12)
plt.tight_layout()
plt.savefig(OUT_PNG, dpi=150, bbox_inches="tight")
print("kaydedildi:", OUT_PNG)
