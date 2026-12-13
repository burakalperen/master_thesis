"""Adim C2 (metin maddesi 13): nitel ornek paneli. Elle secim YOK: 300 val goruntusunde seed-42 v2 − kontrol
M2F SAM'siz farkina gore siralanir; en iyi 2, medyana en yakin 2, en kotu 2 goruntu alinir (durust ornekleme).
Sutunlar: gri | GT | tam tasarim yalniz MSE | v2 | maskesiz yalniz MSE | maskesiz v2. Basliklarda goruntu Δ'lari.
Girdi (salt okuma): bagimsiz_segmentor_sonuc.json, checkpoints/full_design/*.pth, dataset/val
Cikti: output/c2_nitel_panel.png, output/c2_nitel_panel.md
"""
import importlib.util, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from guvenli import BS, CIKTI, yaz, oku_json
PNG = os.path.join(CIKTI, "c2_nitel_panel.png")
if os.path.exists(PNG): raise FileExistsError(PNG)
import torch, torch.nn.functional as F
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

spec = importlib.util.spec_from_file_location("bo", os.path.join(BS, "bagimsiz_segmentor_olcum.py"))
bo = importlib.util.module_from_spec(spec); a = sys.argv; sys.argv = [a[0], "300"]; spec.loader.exec_module(bo); sys.argv = a
ev, DEV = bo.ev, bo.DEVICE
M = oku_json(os.path.join(BS, "bagimsiz_segmentor_sonuc.json"))
V2, CT = "Tam tasarım + SC v2 (hedef GT)", "Tam tasarım, yalnız MSE"


def im(i, n, k):
    v = [r["scores"][n][k] for r in M[i]["regions"] if r["scores"].get(n, {}).get(k) is not None]
    return np.mean(v) if v else np.nan


ids = [i for i in list(M)[:300] if M[i]["regions"]]
d = {i: im(i, V2, "m2f_ref") - im(i, CT, "m2f_ref") for i in ids}
srt = sorted((i for i in ids if np.isfinite(d[i])), key=lambda i: d[i])
med = len(srt) // 2
sec = [("en iyi", srt[-1]), ("en iyi", srt[-2]), ("medyan", srt[med]), ("medyan", srt[med + 1]), ("en kötü", srt[1]), ("en kötü", srt[0])]
COLS = [("gri", None), ("GT", "gt"), ("yalnız MSE (tam t.)", "full_design/unet_full_mse.pth"), ("v2 (+SC)", "full_design/unet_full_pgt.pth"),
        ("maskesiz MSE", "full_design/unet_nomask_mse.pth"), ("maskesiz v2", "full_design/unet_nomask_pgt.pth")]
unets = {f: bo.load_unet(f) for _, f in COLS if f and f != "gt"}
ds = ev.PairedCocoDataset(ev.VAL_DIR, ev.IMG_SIZE, mask_dir=ev.VAL_MASK_DIR)
fig, ax = plt.subplots(len(sec), len(COLS), figsize=(2.3 * len(COLS), 2.3 * len(sec)))
L = ["# C2 — nitel panel: seçim ölçütü seed-42 v2 − kontrol, M2F SAM'siz görüntü farkı (elle seçim yok)", "",
     "| satır | val idx | ΔM2F SAM'siz | ΔSAM-IoU | ΔFastSAM SAM'siz |", "|---|---|---|---|---|"]
with torch.no_grad():
    for r, (lab, i) in enumerate(sec):
        s = ds[int(i)]; h, w = s["size"]; h2, w2 = round(h * 256 / ev.IMG_SIZE), round(w * 256 / ev.IMG_SIZE)
        gray = s["gray"]; gray = gray.repeat(3, 1, 1) if gray.shape[0] == 1 else gray
        g256 = F.interpolate(gray[None], (256, 256), mode="bilinear", align_corners=False).to(DEV)
        rgb256 = F.interpolate(s["rgb"][None], (256, 256), mode="bilinear", align_corners=False)
        for c, (cl, f) in enumerate(COLS):
            img = g256[0].cpu() if f is None else rgb256[0] if f == "gt" else bo.unet_forward(s["name"], f, unets[f], g256)[0].cpu()
            ax[r, c].imshow(img[:, :h2, :w2].permute(1, 2, 0).clamp(0, 1).numpy()); ax[r, c].axis("off")
            if r == 0: ax[r, c].set_title(cl, fontsize=9)
        dm, dsam, dfs = d[i], im(i, V2, "sam") - im(i, CT, "sam"), np.nan
        ax[r, 0].text(-0.08, 0.5, f"{lab}\nval {i}\nΔM2F {dm:+.2f}", transform=ax[r, 0].transAxes, ha="right", va="center", fontsize=8)
        L.append(f"| {lab} | {i} | {dm:+.3f} | {dsam:+.3f} | – |")
plt.tight_layout(); plt.savefig(PNG, dpi=130, bbox_inches="tight"); print("yazildi:", PNG)
yaz("c2_nitel_panel.md", "\n".join(L) + "\n")
