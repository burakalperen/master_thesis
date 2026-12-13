"""Zhang hasadi — GOZLE ONAY seritleri.

zhang_hasat_sonuc.json'daki bolgelerden iki grup secilir ve sayfa basina ROWS vaka
cizilir (5 panel: GT tam kare | Zhang tam kare | GT yakin plan | Zhang yakin plan | Zhang yakin plan + GT renk kenarlari (yesil korunmus / kirmizi kaybolmus);
beyaz kontur = aday bolge, YALNIZCA GT panellerinde; Zhang panelleri temiz; sari kutu = yakin plan):

  tasmali : cov>=COV_MIN ve kayip_oran>=KAYIP_MIN  (Kim 2021 kriteri)
            sira: kayip_oran*cov (goruntu basina en fazla PER_IMG bolge)
  tasmasiz: cov>=COV_MIN, kayip_oran<=KAYIP_MAX, renk_hata>=RENK_MIN
            (sinir korunmus ama renk yanlis) — sira: renk_hata

Kullanici seritlere bakip vaka numaralarini onaylar/eler; onaylananlar
zhang_onay.json'a yazilir (elle veya bu script'in --kaydet modu ile).

Kullanim: python3 experiments/05_metric_validation_v2/zhang_onay_seridi_uret.py [tasmali|tasmasiz] [sayfa_sayisi]
Cikti:    experiments/05_metric_validation_v2/zhang_onay_<grup>_<sayfa>.png, experiments/05_metric_validation_v2/zhang_onay_<grup>_adaylar.json
"""

import importlib.util
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from skimage import color
from skimage.feature import canny
from skimage.morphology import binary_dilation, disk

_here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "ev", os.path.join(_here, "..", "01_modality_gap", "core",
                       "sam_lora_core.py"))
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

GROUP = sys.argv[1] if len(sys.argv) > 1 else "tasmali"
N_PAGES = int(sys.argv[2]) if len(sys.argv) > 2 else 2
ROWS = 10
PER_IMG = 2
COV_MIN, KAYIP_MIN, KAYIP_MAX, RENK_MIN = 0.3, 0.5, 0.20, 8.0
DGT_MIN, DOUT_MAX, CHROMA_MIN = 15.0, 6.0, 20.0   # sikilastirilmis tasma kriteri
BAND = 6   # 5. panelde cizilen kenarlar: bolge sinirinin +-BAND px bandi
ZOOM_MIN, ZOOM_MAX, ZOOM_MARGIN = 160, 420, 0.35
CANNY_SIGMA, EDGE_TOL = 2.0, 3   # zhang_hasat.py ile ayni
IN_JSON = os.path.join(_here, "zhang_hasat_sonuc.json")
OUT_DIR = os.path.join(_here, "zhang_cikti")


def select(results):
    cands = []
    for idx, rec in results.items():
        rows = []
        for rid, r in rec["regions"].items():
            if r["cov"] < COV_MIN:
                continue
            if GROUP == "tasmali" and r["kayip_oran"] >= KAYIP_MIN and r["chroma_out"] >= CHROMA_MIN:
                # Kim kriteri filtre; sira = GOZLE GORUNUR tasma: rengin sinirdan disari
                # akmasi (sizinti) x ciktinin gercekten renkli olmasi (chroma)
                rows.append((r["sizinti"] * r["chroma_out"], int(idx), int(rid), r))
            elif GROUP == "tasmasiz" and r["kayip_oran"] <= KAYIP_MAX and r["renk_hata"] >= RENK_MIN \
                    and r["d_out"] >= DGT_MIN * 0.6:
                rows.append((r["renk_hata"], int(idx), int(rid), r))
        rows.sort(key=lambda t: -t[0])
        cands.extend(rows[:PER_IMG])
    cands.sort(key=lambda t: -t[0])
    return cands


def zoom_box(bbox, h, w):
    y0, y1, x0, x1 = bbox
    size = max(y1 - y0, x1 - x0)
    size = int(min(max(size * (1 + 2 * ZOOM_MARGIN), ZOOM_MIN), ZOOM_MAX))
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    a0 = max(0, min(cy - size // 2, h - size))
    b0 = max(0, min(cx - size // 2, w - size))
    return a0, b0, min(size, h), min(size, w)


def edge_maps(gt, zh):
    """GT renk kenarlari (Lab a/b Canny); korunmus (ciktida da var) / kaybolmus."""
    def edges(img):
        lab = color.rgb2lab(np.clip(img, 0, 1))
        return canny(lab[:, :, 1], sigma=CANNY_SIGMA) | canny(lab[:, :, 2], sigma=CANNY_SIGMA)
    e_gt, e_out = edges(gt), edges(zh)
    kept = e_gt & binary_dilation(e_out, disk(EDGE_TOL))
    return kept, e_gt & ~kept


def main():
    results = json.load(open(IN_JSON))
    cands = select(results)
    print(f"{GROUP}: {len(cands)} aday ({len(results)} goruntu)")
    json.dump([{"vaka": i + 1, "val_idx": c[1], "rid": c[2], **c[3]} for i, c in enumerate(cands)],
              open(os.path.join(_here, f"zhang_onay_{GROUP}_adaylar.json"), "w"), indent=1)
    dataset = ev.PairedCocoDataset(ev.VAL_DIR, ev.IMG_SIZE, mask_dir=ev.VAL_MASK_DIR)

    for page in range(1, N_PAGES + 1):
        chunk = cands[(page - 1) * ROWS: page * ROWS]
        if not chunk:
            break
        fig, axes = plt.subplots(len(chunk), 4, figsize=(18, 4.2 * len(chunk)))
        axes = np.atleast_2d(axes)
        for r, (score, idx, rid, info) in enumerate(chunk):
            s = dataset[idx]
            h, w = s["size"]
            gt = s["rgb"][:, :h, :w].permute(1, 2, 0).numpy()
            zh = np.asarray(Image.open(os.path.join(OUT_DIR, f"val_{idx:04d}.png"))).astype(np.float32) / 255
            region = (s["mask"][:h, :w] == rid).numpy()
            a0, b0, zh_, zw_ = zoom_box(info["bbox"], h, w)
            vaka = (page - 1) * ROWS + r + 1
            ax = axes[r, 0]
            ax.imshow(np.clip(gt, 0, 1))
            ax.add_patch(mpatches.Rectangle((b0, a0), zw_, zh_, fill=False,
                                            edgecolor="yellow", linewidth=1.6))
            ax.set_title(f"vaka {vaka} · val #{idx} · bölge {rid} — GT", fontsize=10)
            ax.axis("off")
            ax = axes[r, 1]
            ax.imshow(np.clip(gt[a0:a0 + zh_, b0:b0 + zw_], 0, 1))
            ax.contour(region[a0:a0 + zh_, b0:b0 + zw_], levels=[0.5], colors="white", linewidths=1.2)
            ax.set_title("GT yakın plan (beyaz: bölge sınırı)", fontsize=10)
            ax.axis("off")
            ax = axes[r, 2]
            ax.imshow(np.clip(gt[a0:a0 + zh_, b0:b0 + zw_], 0, 1))
            ax.set_title("GT yakın plan (kontursuz)", fontsize=10)
            ax.axis("off")
            ax = axes[r, 3]
            ax.imshow(np.clip(zh[a0:a0 + zh_, b0:b0 + zw_], 0, 1))
            ax.set_title(f"Zhang yakın plan\nsızıntı {info['sizinti']:.2f} · çıktı chroma {info['chroma_out']:.0f} · "
                         f"kayıp kenar {info['kayip_oran']:.2f} (Kim) · renk hata {info['renk_hata']:.1f}", fontsize=9)
            ax.axis("off")
        title = ("TAŞMALI adaylar (Kim kriteri: GT renk kenarı çıktıda kaybolmuş)" if GROUP == "tasmali"
                 else "TAŞMASIZ-YANLIŞ-RENK adaylar (sınır korunmuş, renk GT'den farklı)")
        fig.suptitle(f"{title} — sayfa {page}", fontsize=12, y=1.0)
        plt.tight_layout()
        out = os.path.join(_here, f"zhang_onay_{GROUP}_{page}.png")
        plt.savefig(out, dpi=110, bbox_inches="tight")
        plt.close(fig)
        print("kaydedildi:", out, flush=True)


if __name__ == "__main__":
    main()
