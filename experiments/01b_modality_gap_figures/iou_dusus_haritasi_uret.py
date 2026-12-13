"""Soru 1b — IoU dusus haritasi: gri girisin NEREDE zarar verdigi, LoRA'nin
NEREYI kurtardigi — bolge bolge, tek bakista.

Her goruntunun TUM pseudo-GT bolgeleri (sadece K=8 degil) uc konfigurasyonla
olculur (RGB / gri / LoRA ep7, ayni nokta prompt'lari). Iki harita cizilir:

  - "gri hasari"  : bolge rengi = IoU(RGB) - IoU(gri)   (kirmizi = buyuk dusus)
  - "LoRA sonrasi": bolge rengi = IoU(RGB) - IoU(LoRA)  (solmus = kurtarilmis)

Ornek secimi kriterli: ilk N_SCAN goruntu taranir, ortalama gri-hasari en
yuksek N_SHOW goruntu gosterilir. Encoder goruntu basina 3 kez calisir;
decoder bolge basina (hafif).

Kullanim: python3 experiments/01b_modality_gap_figures/iou_dusus_haritasi_uret.py
Ciktilar: iou_dusus_haritasi.png · iou_dusus_haritasi_sonuc.json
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
import torch

spec = importlib.util.spec_from_file_location(
    "ev", os.path.join(os.environ.get("TEZ_BASE", "/Users/burak.ayaz/Desktop/burak_ws/master"), "experiments", "01_modality_gap/core/sam_lora_core.py"))
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

DEVICE = ev.DEVICE
EP = 7
N_SCAN = 40          # taranacak val goruntusu
N_SHOW = 6           # gosterilecek ornek (ortalama hasari en yuksekler)
MAX_REGIONS = 64     # goruntu basina ust sinir (decoder maliyeti icin)
OUT_PNG = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "iou_dusus_haritasi.png")
OUT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "iou_dusus_haritasi_sonuc.json")


def all_region_prompts(region_map, rng, max_regions=MAX_REGIONS):
    """K=8 yerine goruntudeki TUM bolgeler (ust sinira kadar): bolge basina
    1 nokta. Donus: (coords (K,1,2), targets (K,S,S), ids)."""
    ids = torch.unique(region_map)
    ids = ids[ids > 0]
    if len(ids) == 0:
        return None, None, None
    if len(ids) > max_regions:
        ids = ids[rng.choice(len(ids), size=max_regions, replace=False)]
    coords, targets = [], []
    for rid in ids:
        t = region_map == rid
        ys, xs = torch.where(t)
        j = rng.randint(len(ys))
        coords.append([float(xs[j]), float(ys[j])])
        targets.append(t.float())
    return torch.tensor(coords).unsqueeze(1), torch.stack(targets), ids


@torch.no_grad()
def config_ious(sam, sample, coords, targets, input_key, lora_on):
    ev.set_lora_enabled(sam, lora_on)
    x = sample[input_key].unsqueeze(0).to(DEVICE)
    emb = sam.image_encoder(ev.preprocess_for_sam(x, sam))
    h, w = sample["size"]
    ious = []
    # decoder'i parcali cagir (cok bolgeli goruntude bellek dostu)
    for s0 in range(0, coords.shape[0], 16):
        logits = ev.predict_region_masks(sam, emb, coords[s0:s0 + 16].to(DEVICE))
        pred = (logits[:, :h, :w] > 0).float()
        t = targets[s0:s0 + 16].to(DEVICE)[:, :h, :w]
        inter = (pred * t).sum(dim=(-2, -1))
        union = ((pred + t) > 0).float().sum(dim=(-2, -1)).clamp(min=1)
        ious.extend((inter / union).tolist())
    return ious


def render_drop(ax, base_img, region_map, ids, drops, h, w,
                thresh=0.05, vmax=0.9):
    """Hasarsiz bolgeler SEFFAF (goruntu gorunur), hasar kirmizi (siddetle
    koyulasir), iyilesme (negatif) mavi; bolgeler ince konturlu."""
    ax.imshow(base_img)
    overlay = np.zeros((h, w, 4))
    reds = cm.get_cmap("Reds")
    rm = region_map[:h, :w]
    for rid, d in zip(ids, drops):
        if abs(d) < thresh:
            continue
        mm = (rm == rid).numpy()
        if d > 0:
            col = reds(0.25 + 0.75 * min(d / vmax, 1.0))[:3]
        else:
            col = (0.17, 0.45, 0.85)                 # mavi: RGB'den bile iyi
        alpha = 0.35 + 0.5 * min(abs(d) / vmax, 1.0)
        overlay[mm] = (*col, alpha)
        ax.contour(mm.astype(float), levels=[0.5], colors=[col],
                   linewidths=1.2)
    ax.imshow(overlay)
    ax.axis("off")


def main():
    print(f"device: {DEVICE}")
    dataset = ev.PairedCocoDataset(ev.VAL_DIR, ev.IMG_SIZE, mask_dir=ev.VAL_MASK_DIR)
    sam = ev.build_sam_with_lora()
    state = torch.load(os.path.join(ev.CKPT_DIR, f"sam_lora_gray_epoch{EP}.pth"),
                       map_location="cpu")
    _, unexpected = sam.load_state_dict(state, strict=False)
    assert not unexpected

    rng = np.random.RandomState(ev.SEED)
    rows, detail = [], {}
    print(f"taraniyor: ilk {N_SCAN} goruntu (tum bolgelerle)", flush=True)
    for idx in range(N_SCAN):
        s = dataset[idx]
        coords, targets, ids = all_region_prompts(s["mask"], rng)
        if coords is None:
            continue
        i_rgb = config_ious(sam, s, coords, targets, "rgb", lora_on=False)
        i_gray = config_ious(sam, s, coords, targets, "gray", lora_on=False)
        i_lora = config_ious(sam, s, coords, targets, "gray", lora_on=True)
        d_gray = [a - b for a, b in zip(i_rgb, i_gray)]
        d_lora = [a - b for a, b in zip(i_rgb, i_lora)]
        rows.append((float(np.mean(d_gray)), idx, s, ids, d_gray, d_lora))
        detail[str(idx)] = {str(int(r)): [round(a, 4), round(b, 4), round(c, 4)]
                            for r, a, b, c in zip(ids, i_rgb, i_gray, i_lora)}
        if (idx + 1) % 10 == 0:
            print(f"  {idx + 1}/{N_SCAN}", flush=True)

    json.dump(detail, open(OUT_JSON, "w"))   # bolge-bazinda ham IoU'lar (rgb/gri/lora)
    rows.sort(key=lambda r: -r[0])
    chosen = rows[:N_SHOW]
    print("secilenler:", [(r[1], round(r[0], 2)) for r in chosen], flush=True)

    fig, axes = plt.subplots(len(chosen), 3, figsize=(13.2, 3.7 * len(chosen)))
    if len(chosen) == 1:
        axes = axes[None, :]
    for r, (mg, idx, s, ids, d_gray, d_lora) in enumerate(chosen):
        h, w = s["size"]
        base = s["gray"][:, :h, :w].permute(1, 2, 0).numpy()

        axes[r, 0].imshow(s["rgb"][:, :h, :w].permute(1, 2, 0).numpy())
        axes[r, 0].set_title(f"GT renkli (val #{idx})", fontsize=10)
        axes[r, 0].axis("off")

        render_drop(axes[r, 1], base, s["mask"], ids, d_gray, h, w)
        axes[r, 1].set_title(
            f"gri hasarı · ort {np.mean(d_gray):.2f}", fontsize=10, color="#b40426")
        render_drop(axes[r, 2], base, s["mask"], ids, d_lora, h, w)
        axes[r, 2].set_title(
            f"LoRA sonrası kalan · ort {np.mean(d_lora):.2f}", fontsize=10)

    sm = cm.ScalarMappable(norm=Normalize(0, 0.9), cmap="Reds")
    cb = fig.colorbar(sm, ax=axes[:, 1:].ravel().tolist(), shrink=0.45)
    cb.set_label("IoU düşüşü (kırmızı) · mavi = LoRA ile RGB'den bile iyi · şeffaf = hasarsız")
    plt.savefig(OUT_PNG, dpi=150, bbox_inches="tight")
    print("DONE —", OUT_PNG, "+", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()
