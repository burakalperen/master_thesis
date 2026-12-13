"""Kritik vaka seridi (v2): grinin bozdugu ve LoRA'nin kurtardigi bolgeler.

Aday secimi artik 150-goruntuluk SAM taramasindan degil, 1000 goruntuluk
tum_bolgeler_dogrulama_sonuc.json'dan yapilir (SAM'siz, ~1600 aday):
  kriter: IoU(RGB) > 0.7 ve IoU(LoRA@gri) - IoU(gri) > 0.15,
  siralama: kurtarma miktari (LoRA - gri) buyukten kucuge,
  cesitlilik: goruntu basina en fazla 1 vaka.

Sayfa duzeni: 8 satir x 2 yatay blok = 16 vaka/PNG, 5 PNG = 80 vaka.
Blok = 4 kolon: GT bolge | SAM@RGB | SAM@gri | SAM+LoRA@gri (ayni 1 nokta).
Prompt'lar tum-bolge protokolunun goruntu-bazli sabit seed'iyle birebir
yeniden uretilir (all_region_prompts, SEED+idx) — JSON'daki satirla ayni nokta.

SAM yalnizca secilen 80 vakanin cizimi icin kosulur (~15 dk, MPS).
Cikti: kritik_vakalar_seridi_1..5.png (eski 4 sayfanin uzerine yazar).

Kullanim: python3 experiments/01b_modality_gap_figures/kritik_vakalar_seridi_uret.py
"""

import importlib.util
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

_tb_path = (os.path.join(os.environ.get("TEZ_BASE", "/Users/burak.ayaz/Desktop/burak_ws/master"), "experiments", "01_modality_gap/tum_bolgeler_dogrulama_olcum.py"))
spec = importlib.util.spec_from_file_location("tb", _tb_path)
tb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tb)
ev = tb.ev

DEVICE = ev.DEVICE
EP = 7
ROWS_PER_FIG = 8
BLOCKS = 2                              # 16 vaka/PNG
N_PAGES = 5                             # toplam 80 vaka
N_CASES = ROWS_PER_FIG * BLOCKS * N_PAGES
IN_JSON = tb.OUT_JSON
OUT_DIR = os.path.dirname(os.path.abspath(__file__))

dataset = ev.PairedCocoDataset(ev.VAL_DIR, ev.IMG_SIZE, mask_dir=ev.VAL_MASK_DIR)
sam = ev.build_sam_with_lora()
state = torch.load(os.path.join(ev.CKPT_DIR, f"sam_lora_gray_epoch{EP}.pth"),
                   map_location="cpu")
_, unexpected = sam.load_state_dict(state, strict=False)
assert not unexpected


@torch.no_grad()
def masks_for(sample, coords):
    out = {}
    for key, inp, lora in (("rgb", "rgb", False), ("gray", "gray", False),
                           ("lora", "gray", True)):
        ev.set_lora_enabled(sam, lora)
        x = sample[inp].unsqueeze(0).to(DEVICE)
        emb = sam.image_encoder(ev.preprocess_for_sam(x, sam))
        logits = ev.predict_region_masks(sam, emb, coords.to(DEVICE))
        out[key] = (logits > 0).cpu()
    return out


# --- 1) aday secimi: JSON'dan (SAM'siz) ---
data = json.load(open(IN_JSON))
candidates = []
for key, v in data.items():
    if v is None:
        continue
    for k, (i_rgb, i_gray, i_lora) in enumerate(zip(v["rgb"], v["gri"], v["lora"])):
        if i_rgb > 0.7 and (i_lora - i_gray) > 0.15:
            candidates.append((i_lora - i_gray, int(key), k, i_rgb, i_gray, i_lora))
candidates.sort(key=lambda c: -c[0])
seen, picked = set(), []
for c in candidates:                      # goruntu basina en fazla 1 vaka
    if c[1] not in seen:
        picked.append(c)
        seen.add(c[1])
    if len(picked) == N_CASES:
        break
print(f"aday {len(candidates)}, secilen {len(picked)} vaka", flush=True)


def case_prompt(idx, k, v):
    """JSON satirindaki bolgenin prompt'unu ayni seed'le yeniden uret."""
    s = dataset[idx]
    coords, targets, ids, _ = tb.all_region_prompts(s["mask"], idx)
    assert ids == v["ids"], f"val #{idx}: bolge listesi JSON ile uyusmuyor"
    return s, coords[k:k + 1], targets[k]


def show(ax, img_t, h, w, mask=None, color=(0.12, 0.47, 0.92),
         point=None, contour=None):
    img = img_t[:, :h, :w].permute(1, 2, 0).cpu().numpy()
    ax.imshow(img)
    if mask is not None:
        mm = mask[:h, :w].numpy().astype(bool)
        overlay = np.zeros((h, w, 4))
        overlay[mm] = (*color, 0.45)
        ax.imshow(overlay)
    if contour is not None:
        ax.contour(contour[:h, :w].numpy(), levels=[0.5],
                   colors=["#2ca02c"], linewidths=1.8)
    if point is not None:
        ax.plot(point[0], point[1], marker="*", markersize=14,
                color="yellow", markeredgecolor="black")
    ax.axis("off")


def draw_page(chosen, page_no, out_png):
    fig, axes = plt.subplots(ROWS_PER_FIG, 4 * BLOCKS,
                             figsize=(16 * BLOCKS, 4.1 * ROWS_PER_FIG + 0.5))
    for ax in axes.ravel():
        ax.axis("off")
    for p, (rescue, idx, k, i_rgb, i_gray, i_lora) in enumerate(chosen):
        r, c0 = p % ROWS_PER_FIG, (p // ROWS_PER_FIG) * 4
        s, coords, target = case_prompt(idx, k, data[str(idx)])
        h, w = s["size"]
        m = masks_for(s, coords)
        px, py = coords[0, 0, 0].item(), coords[0, 0, 1].item()

        show(axes[r, c0 + 0], s["rgb"], h, w, contour=target, point=(px, py))
        axes[r, c0 + 0].set_title(f"val #{idx} · pseudo-GT bölge", fontsize=11)
        show(axes[r, c0 + 1], s["rgb"], h, w, mask=m["rgb"][0], point=(px, py))
        axes[r, c0 + 1].set_title(f"SAM @ RGB · IoU {i_rgb:.2f}", fontsize=11)
        show(axes[r, c0 + 2], s["gray"], h, w, mask=m["gray"][0],
             color=(0.84, 0.15, 0.16), point=(px, py))
        axes[r, c0 + 2].set_title(f"SAM @ gri · IoU {i_gray:.2f}",
                                  fontsize=11, color="#b40426")
        show(axes[r, c0 + 3], s["gray"], h, w, mask=m["lora"][0], point=(px, py))
        axes[r, c0 + 3].set_title(f"SAM + LoRA (ep{EP}) @ gri · IoU {i_lora:.2f}",
                                  fontsize=11)
        print(f"  [sayfa {page_no}] val #{idx} bolge {k}: "
              f"gri {i_gray:.2f} → lora {i_lora:.2f} (rgb {i_rgb:.2f})", flush=True)
    fig.suptitle(f"Kritik vakalar: gri bozdu, LoRA kurtardı — "
                 f"sayfa {page_no}/{N_PAGES}", fontsize=15, y=1.0)
    plt.tight_layout()
    plt.savefig(out_png, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("kaydedildi:", out_png, flush=True)


for page in range(N_PAGES):
    chosen = picked[page * ROWS_PER_FIG * BLOCKS:(page + 1) * ROWS_PER_FIG * BLOCKS]
    if not chosen:
        break
    draw_page(chosen, page + 1,
              os.path.join(OUT_DIR, f"kritik_vakalar_seridi_{page + 1}.png"))

print("DONE", flush=True)
