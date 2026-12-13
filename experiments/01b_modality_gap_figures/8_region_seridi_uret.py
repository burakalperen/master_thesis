"""LoRA etki seridi (v2): tum_bolgeler_dogrulama_sonuc.json'daki 1000 goruntu,
goruntu-ortalamasi Δ = mIoU(LoRA@gri) - mIoU(gri)'ye gore siralanir; uc grup
secilir ve her goruntu protokolun K=8 bolgesiyle cizilir:

  iyilesen  : en buyuk Δ'li 50 goruntu   -> 8_region_seridi_iyilesen_1..5.png
  orta      : siralamanin ortasindaki 50 -> 8_region_seridi_orta_1..5.png
  kotulesen : en kucuk Δ'li 50 (kotu en onde) -> 8_region_seridi_kotulesen_1..5.png

Sayfa duzeni: 5 satir x 2 yatay blok = 10 goruntu/PNG; her blok 4 kolon
(pseudo-GT | SAM@RGB | SAM@gri | SAM+LoRA@gri). Toplam 15 PNG / 150 goruntu.

Siralama tamamen JSON'dan (SAM'siz, tum-bolge protokolu); SAM yalnizca secilen
150 goruntunun K=8 cizimi icin kosulur (~25-30 dk, MPS). Basliktaki Δ JSON'un
tum-bolge ortalamasi, panel IoU'lari ise cizilen K=8 bolgenin ortalamasidir —
ikisi ayni yonde ama birebir ayni sayi olmak zorunda degildir.

Kullanim: python3 experiments/01b_modality_gap_figures/8_region_seridi_uret.py
"""

import importlib.util
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

spec = importlib.util.spec_from_file_location(
    "ev", os.path.join(os.environ.get("TEZ_BASE", "/Users/burak.ayaz/Desktop/burak_ws/master"), "experiments", "01_modality_gap/core/sam_lora_core.py"))
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

DEVICE = ev.DEVICE
EP = 7
ROWS_PER_FIG = 5                  # satir/blok
BLOCKS = 2                        # yan yana blok -> 10 goruntu/PNG
PAGES_PER_GROUP = 5               # grup basina PNG -> grup = 50 goruntu
GROUP_N = ROWS_PER_FIG * BLOCKS * PAGES_PER_GROUP
OUT_DIR = os.path.join(ev.BASE_DIR, "experiments", "soru1b_gorseller")
IN_JSON = os.path.join(ev.BASE_DIR, "experiments", "01_modality_gap",
                       "tum_bolgeler_dogrulama_sonuc.json")
COLORS = plt.get_cmap("tab10").colors     # 8 bolge icin 8 ayri renk

dataset = ev.PairedCocoDataset(ev.VAL_DIR, ev.IMG_SIZE, mask_dir=ev.VAL_MASK_DIR)
sam = ev.build_sam_with_lora()
state = torch.load(os.path.join(ev.CKPT_DIR, f"sam_lora_gray_epoch{EP}.pth"),
                   map_location="cpu")
_, unexpected = sam.load_state_dict(state, strict=False)
assert not unexpected

CONFIGS = [("SAM @ RGB", "rgb", False),
           ("SAM @ gri", "gray", False),
           (f"SAM + LoRA (ep{EP}) @ gri", "gray", True)]


@torch.no_grad()
def masks_for(sample, coords):
    out = {}
    for title, inp, lora in CONFIGS:
        ev.set_lora_enabled(sam, lora)
        x = sample[inp].unsqueeze(0).to(DEVICE)
        emb = sam.image_encoder(ev.preprocess_for_sam(x, sam))
        logits = ev.predict_region_masks(sam, emb, coords.to(DEVICE))
        out[title] = (logits > 0).cpu()
    return out


def iou(pred, target, h, w):
    p, t = pred[:h, :w].float(), target[:h, :w].float()
    inter = (p * t).sum()
    union = ((p + t) > 0).float().sum().clamp(min=1)
    return float(inter / union)


def panel(ax, img_t, h, w, masks, coords, title, title_color="black"):
    """masks: (K,S,S) bool — karartilmis goruntu ustunde dolgun renkli
    maskeler + ayni renkte keskin konturlar (maske sinirlari net okunur)."""
    img = img_t[:, :h, :w].permute(1, 2, 0).cpu().numpy() * 0.42
    ax.imshow(img)
    for k in range(masks.shape[0]):
        mm = masks[k, :h, :w].numpy().astype(bool)
        overlay = np.zeros((h, w, 4))
        overlay[mm] = (*COLORS[k % len(COLORS)], 0.65)
        ax.imshow(overlay)
        if mm.any():
            ax.contour(mm.astype(float), levels=[0.5],
                       colors=[COLORS[k % len(COLORS)]], linewidths=1.8)
    for k in range(coords.shape[0]):
        ax.plot(coords[k, 0, 0].item(), coords[k, 0, 1].item(), marker="*",
                markersize=11, color="white",
                markeredgecolor="black", markeredgewidth=0.6)
    ax.set_title(title, fontsize=10, color=title_color)
    ax.axis("off")


# --- 1) siralama: JSON'daki tum-bolge goruntu ortalamalari (SAM'siz) ---
data = json.load(open(IN_JSON))
ranked = sorted(((float(np.mean(v["lora"])) - float(np.mean(v["gri"])), int(k))
                 for k, v in data.items() if v), reverse=True)
mid0 = (len(ranked) - GROUP_N) // 2
GROUPS = [
    ("iyilesen", "LoRA'nın en çok iyileştirdiği görüntüler",
     ranked[:GROUP_N]),                                   # Δ buyukten kucuge
    ("orta", "Ortada kalan görüntüler (Δ ≈ medyan)",
     ranked[mid0:mid0 + GROUP_N]),
    ("kotulesen", "LoRA'nın kötüleştirdiği görüntüler",
     ranked[-GROUP_N:][::-1]),                            # en kotu en onde
]

# --- 2) cizim: sayfa sayfa (bellek icin), her goruntu K=8 bolge ---
for gname, gtitle, items in GROUPS:
    for page in range(PAGES_PER_GROUP):
        chunk = items[page * ROWS_PER_FIG * BLOCKS:(page + 1) * ROWS_PER_FIG * BLOCKS]
        if not chunk:
            break
        fig, axes = plt.subplots(ROWS_PER_FIG, 4 * BLOCKS,
                                 figsize=(16.8 * BLOCKS, 4.1 * ROWS_PER_FIG + 0.6))
        for ax in axes.ravel():
            ax.axis("off")
        for p, (delta, idx) in enumerate(chunk):
            r, c0 = p % ROWS_PER_FIG, (p // ROWS_PER_FIG) * 4
            s = dataset[idx]
            rng = np.random.RandomState(ev.SEED + idx)    # goruntu-bazli sabit
            coords, targets = ev.sample_region_prompts(s["mask"], ev.K_REGIONS, rng)
            if coords is None:
                continue
            h, w = s["size"]
            m = masks_for(s, coords)
            mi = {t: float(np.mean([iou(m[t][k], targets[k], h, w)
                                    for k in range(coords.shape[0])]))
                  for t, _, _ in CONFIGS}
            panel(axes[r, c0 + 0], s["rgb"], h, w, targets.bool(), coords,
                  f"pseudo-GT (val #{idx}) · Δ(LoRA−gri)={delta:+.3f}")
            panel(axes[r, c0 + 1], s["rgb"], h, w, m[CONFIGS[0][0]], coords,
                  f"{CONFIGS[0][0]} · ort. IoU {mi[CONFIGS[0][0]]:.2f}")
            panel(axes[r, c0 + 2], s["gray"], h, w, m[CONFIGS[1][0]], coords,
                  f"{CONFIGS[1][0]} · ort. IoU {mi[CONFIGS[1][0]]:.2f}",
                  title_color="#b40426")
            panel(axes[r, c0 + 3], s["gray"], h, w, m[CONFIGS[2][0]], coords,
                  f"{CONFIGS[2][0]} · ort. IoU {mi[CONFIGS[2][0]]:.2f}")
            print(f"  [{gname} {page + 1}] val #{idx} Δ={delta:+.3f} "
                  f"gri={mi[CONFIGS[1][0]]:.2f} lora={mi[CONFIGS[2][0]]:.2f}",
                  flush=True)
        fig.suptitle(f"{gtitle} — sayfa {page + 1}/{PAGES_PER_GROUP}",
                     fontsize=15, y=1.0)
        plt.tight_layout()
        out = os.path.join(OUT_DIR, f"8_region_seridi_{gname}_{page + 1}.png")
        plt.savefig(out, dpi=140, bbox_inches="tight")
        plt.close(fig)
        print("kaydedildi:", out, flush=True)

print("DONE", flush=True)
