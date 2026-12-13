"""Soru 2 — loss puruzsuzluk kesiti: "sinyal her siddette kesintisiz mi?"

Modelin ciktisi x_rgb_pred'e kademeli sentetik bleeding uygulanir:
x(t) = (1-t)·x_pred + t·x_bled, t ∈ [0,1] (x_bled: bolge chroma'lari sinirdan
komsuya tasirilmis hali — Deney B'deki uretec). Her t icin kapali-dongu
consistency loss'u hesaplanir ve loss(t) egrisi cizilir.

Ayni grafige KARSILASTIRMA olarak loss'un threshold'lu (ayrik maske) hali de
cizilir: soft surum puruzsuz bir rampa cikarmali, threshold'lu surum basamakli
— "soft logit kullan, threshold'u loss disinda tut" tasarim kararinin sezgisel
kaniti. Tum forward'lar no_grad (yalnizca loss DEGERLERI olculur) — hizli.

Kullanim: python3 experiments/02_loss_gradient/puruzsuzluk_kesiti_uret.py
Cikti:    experiments/02_loss_gradient/puruzsuzluk_kesiti.png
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
spec.loader.exec_module(gt)          # UNet, ycbcr_to_rgb, dice_loss + ev
ev = gt.ev

DEVICE = ev.DEVICE
EP = 7
UNET_SIZE = 256
N_IMAGES = 3            # kac val goruntusunde kesit alinacak
N_STEPS = 25            # t orneklemesi (0 -> 1)
BLEED_R = 6             # 256 olcekli tasirma yaricapi (~1024'te 24 px)
OUT = os.path.join(_here, "02_loss_gradient", "puruzsuzluk_kesiti.png")


# ---- sentetik bleeding (Deney B uretecinin 256'lik hali) --------------------
def rgb_to_ycbcr(rgb):               # (3,S,S)
    r, g, b = rgb[0], rgb[1], rgb[2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = (b - y) * 0.564 + 0.5
    cr = (r - y) * 0.713 + 0.5
    return y, cb, cr


def ycbcr_to_rgb_1(y, cb, cr):
    r = y + 1.403 * (cr - 0.5)
    b = y + 1.773 * (cb - 0.5)
    g = (y - 0.299 * r - 0.114 * b) / 0.587
    return torch.stack([r, g, b]).clamp(0.0, 1.0)


def dilate(mask, radius):
    if radius == 0:
        return mask
    m = mask[None, None]
    m = F.max_pool2d(m, (2 * radius + 1, 1), stride=1, padding=(radius, 0))
    m = F.max_pool2d(m, (1, 2 * radius + 1), stride=1, padding=(0, radius))
    return m[0, 0]


def synth_bleed(rgb, region_map, radius):
    """Her bolgenin ortalama chroma'sini sinirdan `radius` px disari tasir
    (Y sabit). rgb (3,S,S), region_map (S,S) long."""
    y, cb, cr = rgb_to_ycbcr(rgb)
    cb_out, cr_out = cb.clone(), cr.clone()
    ids = torch.unique(region_map)
    ids = ids[ids > 0]
    for rid in ids:
        region = region_map == rid
        ring = (dilate(region.float(), radius) > 0) & ~region
        if ring.any():
            cb_out[ring] = cb[region].mean()
            cr_out[ring] = cr[region].mean()
    return ycbcr_to_rgb_1(y, cb_out, cr_out)


# ---- loss'un iki surumu -----------------------------------------------------
def soft_loss(z, target_soft):
    return float((F.binary_cross_entropy_with_logits(z, target_soft)
                  + gt.dice_loss(z, target_soft)).item())


def hard_loss(z, target_soft):
    """Ayni karsilastirmanin threshold'lu hali: 1 - mean IoU (ayrik maskeler).
    Soft surumle ayni bilgiye bakar ama ayrik oldugu icin basamakli cikar."""
    pred = (z > 0).float()
    tgt = (target_soft > 0.5).float()
    inter = (pred * tgt).sum(dim=(-2, -1))
    union = ((pred + tgt) > 0).float().sum(dim=(-2, -1)).clamp(min=1)
    return float((1 - inter / union).mean().item())


@torch.no_grad()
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

    ts = np.linspace(0.0, 1.0, N_STEPS)
    rng = np.random.RandomState(ev.SEED)
    curves = []
    for idx in range(N_IMAGES):
        s = dataset[idx]
        h, w = s["size"]
        coords, _ = ev.sample_region_prompts(s["mask"], ev.K_REGIONS, rng)
        if coords is None:
            continue
        coords = coords.to(DEVICE)

        gray256 = F.interpolate(s["gray"].unsqueeze(0), (UNET_SIZE, UNET_SIZE),
                                mode="bilinear", align_corners=False).to(DEVICE)
        y256 = gray256[:, :1]

        # kapali-dongu hedefi (sabit — t'den bagimsiz)
        g1024 = F.interpolate(gray256, (ev.IMG_SIZE, ev.IMG_SIZE),
                              mode="bilinear", align_corners=False)
        emb_ref = sam_gray.image_encoder(ev.preprocess_for_sam(g1024, sam_gray))
        z_ref = ev.predict_region_masks(sam_gray, emb_ref, coords)
        target_soft = torch.sigmoid(z_ref)[:, :h, :w]

        # x_pred ve tam-bleeding ucu
        pred = model(y256)
        x_hat = gt.ycbcr_to_rgb(y256, pred)[0]
        region256 = F.interpolate(s["mask"][None, None].float(),
                                  (UNET_SIZE, UNET_SIZE), mode="nearest")[0, 0].long().to(DEVICE)
        x_bled = synth_bleed(x_hat, region256, BLEED_R)

        soft_vals, hard_vals = [], []
        for t in ts:
            xt = (1 - t) * x_hat + t * x_bled
            x1024 = F.interpolate(xt[None], (ev.IMG_SIZE, ev.IMG_SIZE),
                                  mode="bilinear", align_corners=False)
            emb = sam_pred.image_encoder(ev.preprocess_for_sam(x1024, sam_pred))
            z = ev.predict_region_masks(sam_pred, emb, coords)[:, :h, :w]
            soft_vals.append(soft_loss(z, target_soft))
            hard_vals.append(hard_loss(z, target_soft))
        curves.append((idx, soft_vals, hard_vals))
        print(f"  val #{idx}: soft {soft_vals[0]:.3f} -> {soft_vals[-1]:.3f}", flush=True)

    fig, axes = plt.subplots(1, len(curves), figsize=(5.4 * len(curves), 4.2))
    if len(curves) == 1:
        axes = [axes]
    for ax, (idx, sv, hv) in zip(axes, curves):
        ax.plot(ts, sv, "o-", ms=3.5, color="#4c72b0",
                label="soft loss (BCE+Dice, bizimki)")
        ax2 = ax.twinx()
        ax2.plot(ts, hv, "s--", ms=3.5, color="#c44e52",
                 label="threshold'lu (1 − IoU)")
        ax.set_xlabel("bleeding şiddeti t")
        ax.set_ylabel("soft loss", color="#4c72b0")
        ax2.set_ylabel("threshold'lu loss", color="#c44e52")
        ax.set_title(f"val #{idx}", fontsize=11)
        lines = ax.get_lines() + ax2.get_lines()
        ax.legend(lines, [l.get_label() for l in lines], loc="upper left", fontsize=8)
    fig.suptitle("Loss pürüzsüzlük kesiti: x(t) = (1−t)·x̂ + t·bleed(x̂)", fontsize=12)
    plt.tight_layout()
    plt.savefig(OUT, dpi=150, bbox_inches="tight")
    print("DONE —", OUT)


if __name__ == "__main__":
    main()
