"""Adim A4b: a4_deneyB_psnr.json'dan duzeltilmis Deney B PSNR tablosu.
Tasmanin hicbir sey degistirmedigi goruntuler (MSE < 1e-10, ~150 dB) ortalamayi siser; onlar disarida birakilir, medyan da verilir.
Cikti: output/a4b_deneyB_duzeltilmis.md
"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from guvenli import CIKTI, yaz, oku_json
d = oku_json(os.path.join(CIKTI, "a4_deneyB_psnr.json"))
ps = lambda m: 10 * np.log10(1 / m)
RAP = {"2": (44.5, 43.7), "4": (40.6, 39.8), "8": (37.1, 36.3), "16": (34.0, 33.2), "32": (31.4, 30.6)}
L = ["# A4b — Deney B PSNR, düzeltilmiş (taşmanın etkisiz kaldığı görüntüler hariç)", "",
     "| r | rapordaki taşma / kontrol | etkisiz görüntü (MSE<1e-10) | düzeltilmiş ort taşma / kontrol | medyan taşma / kontrol | max |taşma−kontrol| (geçerli görüntü, dB) |",
     "|---|---|---|---|---|---|"]
for r in ("2", "4", "8", "16", "32"):
    t, c = np.array(d[r]["t"]), np.array(d[r]["c"]); ok = t > 1e-10
    pt, pc = ps(t[ok]), ps(c[ok])
    L.append(f"| {r} | {RAP[r][0]} / {RAP[r][1]} | {np.sum(~ok)} / {len(t)} | {pt.mean():.2f} / {pc.mean():.2f} | "
             f"{np.median(ps(t)):.2f} / {np.median(ps(c)):.2f} | {np.max(np.abs(pt - pc)):.3f} |")
L += ["", "Sonuç: eşleme geçerli görüntülerde birebir (fark ~0); rapordaki 0.8 dB fark ve PSNR sütununun ~4 dB şişkinliği,",
      "taşmanın hiçbir piksel değiştirmediği görüntülerin (~150 dB taşma, ~129 dB kontrol) ortalamaya katılmasından."]
yaz("a4b_deneyB_duzeltilmis.md", "\n".join(L) + "\n")
