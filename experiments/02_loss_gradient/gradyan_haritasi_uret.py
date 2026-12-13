"""Soru 2 — gradyan haritasi (saliency): kapali-dongu consistency loss'un
gradyani, modelin ciktisi x_rgb_pred uzerinde NEREYE bastiriyor?

Her ornek icin uc panel:
  1. modelin renklendirdigi cikti (x_rgb_pred),
  2. |d loss / d x_rgb_pred| isi haritasi (kanal normu, 99. yuzdelik normalize),
  3. isi haritasi + pseudo-GT bolge sinirlari (yesil kontur) ust uste —
     beklenen: gradyan enerjisi bolge SINIRLARINDA yogunlasir ("loss sinirlari
     koruyor" iddiasinin dogrudan gorseli).

Kurulum birim testiyle ayni: gri dala LoRA ep7'li donuk SAM (hedef, no_grad),
cikti dalina orijinal donuk SAM (gradyanli); U-Net = egitilmis kapali-dongu
checkpoint'i. Gradyan U-Net parametrelerine degil, dogrudan x_rgb_pred'e
(autograd.grad ile) alinir.

Kullanim: python3 experiments/02_loss_gradient/gradyan_haritasi_uret.py
Cikti:    experiments/02_loss_gradient/gradyan_haritasi.png
"""

import importlib.util
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

_here = os.path.join(os.environ.get("TEZ_BASE", "/Users/burak.ayaz/Desktop/burak_ws/master"), "experiments")

spec = importlib.util.spec_from_file_location(
    "gt", os.path.join(_here, "02_loss_gradient", "gradyan_birim_testi.py"))
gt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gt)          # UNet, ycbcr_to_rgb, dice_loss, encode_with_grad, ev
ev = gt.ev

DEVICE = ev.DEVICE
EP = 7
UNET_SIZE = 256
N_SHOW = 4                            # sayfa basina kac val goruntusu
PAGE = 1                              # 1 -> gradyan_haritasi.png (val #0-3),
                                      # 2 -> gradyan_haritasi_2.png (val #4-7), ...
_suffix = "" if PAGE == 1 else f"_{PAGE}"
OUT = os.path.join(_here, "02_loss_gradient",
                   f"gradyan_haritasi{_suffix}.png")


def boundaries(region_map, h, w):
    """Pseudo-GT bolge haritasinin sinir pikselleri (kontur cizimi icin)."""
    m = region_map[:h, :w]
    b = torch.zeros_like(m, dtype=torch.bool)
    b[:-1, :] |= m[:-1, :] != m[1:, :]
    b[:, :-1] |= m[:, :-1] != m[:, 1:]
    return b.float().numpy()


def main():
    print(f"device: {DEVICE}")
    dataset = ev.PairedCocoDataset(ev.VAL_DIR, ev.IMG_SIZE, mask_dir=ev.VAL_MASK_DIR)

    sam_pred = ev.build_sam_with_lora()
    ev.set_lora_enabled(sam_pred, False)          # cikti dali: orijinal SAM
    sam_gray = ev.build_sam_with_lora()
    state = torch.load(os.path.join(ev.CKPT_DIR, f"sam_lora_gray_epoch{EP}.pth"),
                       map_location="cpu")
    _, unexpected = sam_gray.load_state_dict(state, strict=False)
    assert not unexpected
    ev.set_lora_enabled(sam_gray, True)           # gri dal: LoRA ep7

    model = gt.UNet().to(DEVICE)
    model.load_state_dict(torch.load(gt.UNET_CKPT, map_location=DEVICE))
    model.eval()

    rng = np.random.RandomState(ev.SEED)
    rows = []
    for idx in range((PAGE - 1) * N_SHOW, PAGE * N_SHOW):
        s = dataset[idx]
        h, w = s["size"]
        coords, _ = ev.sample_region_prompts(s["mask"], ev.K_REGIONS, rng)
        if coords is None:
            continue
        coords = coords.to(DEVICE)

        gray256 = F.interpolate(s["gray"].unsqueeze(0), (UNET_SIZE, UNET_SIZE),
                                mode="bilinear", align_corners=False).to(DEVICE)
        y256 = gray256[:, :1]

        with torch.no_grad():                     # kapali-dongu hedefi
            g1024 = F.interpolate(gray256, (ev.IMG_SIZE, ev.IMG_SIZE),
                                  mode="bilinear", align_corners=False)
            emb_ref = sam_gray.image_encoder(ev.preprocess_for_sam(g1024, sam_gray))
            z_ref = ev.predict_region_masks(sam_gray, emb_ref, coords)
            target_soft = torch.sigmoid(z_ref)[:, :h, :w]

        with torch.no_grad():                     # cikti; gradyan x_hat'e alinacak
            pred = model(y256)
        x_hat = gt.ycbcr_to_rgb(y256, pred).detach().requires_grad_(True)

        x1024 = F.interpolate(x_hat, (ev.IMG_SIZE, ev.IMG_SIZE),
                              mode="bilinear", align_corners=False)
        emb = gt.encode_with_grad(sam_pred, ev.preprocess_for_sam(x1024, sam_pred))
        z = ev.predict_region_masks(sam_pred, emb, coords)[:, :h, :w]
        loss = (F.binary_cross_entropy_with_logits(z, target_soft)
                + gt.dice_loss(z, target_soft))
        (grad,) = torch.autograd.grad(loss, x_hat)

        gmag = grad[0].norm(dim=0).cpu().numpy()          # (256,256) kanal normu
        h256 = round(h * UNET_SIZE / ev.IMG_SIZE)
        w256 = round(w * UNET_SIZE / ev.IMG_SIZE)
        gmag = gmag[:h256, :w256]
        gmag = gmag / (np.percentile(gmag, 99) + 1e-12)   # robust normalize
        gmag = np.clip(gmag, 0, 1) ** 0.5                 # gamma: zayif sinyal gorunur

        rows.append((idx, s, x_hat[0, :, :h256, :w256].detach().cpu(),
                     gmag, float(loss.item()), h, w, h256, w256))
        print(f"  val #{idx}: loss={loss.item():.3f}", flush=True)

    fig, axes = plt.subplots(len(rows), 3, figsize=(12.6, 4.1 * len(rows)))
    if len(rows) == 1:
        axes = axes[None, :]
    for r, (idx, s, xh, gmag, lv, h, w, h256, w256) in enumerate(rows):
        axes[r, 0].imshow(xh.permute(1, 2, 0).numpy())
        axes[r, 0].set_title(f"x̂ — model çıktısı (val #{idx})", fontsize=11)

        axes[r, 1].imshow(gmag, cmap="inferno")
        axes[r, 1].set_title(f"|∂L/∂x̂| · loss={lv:.2f}", fontsize=11)

        axes[r, 2].imshow(gmag, cmap="inferno")
        b = boundaries(s["mask"], h, w)
        b256 = F.interpolate(torch.from_numpy(b)[None, None], (h256, w256),
                             mode="nearest")[0, 0].numpy()
        axes[r, 2].contour(b256, levels=[0.5], colors=["#00ff88"], linewidths=0.7)
        axes[r, 2].set_title("gradyan + pseudo-GT bölge sınırları", fontsize=11)
        for ax in axes[r]:
            ax.axis("off")

    plt.tight_layout()
    plt.savefig(OUT, dpi=150, bbox_inches="tight")
    print("DONE —", OUT)


if __name__ == "__main__":
    main()
