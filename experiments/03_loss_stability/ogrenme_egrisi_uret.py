"""Soru 2b — ogrenme egrisi: "egitim ise yariyor mu?"

Iki kisa egitim, ayni seed (ayni init + ayni veri sirasi), tek fark loss:
  (a) baseline        : yalniz chroma MSE
  (b) kapali dongu    : MSE + λ·(BCE+Dice), hedef = SAM(gri, LoRA ep7) soft maskeleri

Her EVAL_EVERY adimda egitim duraklatilip val mIoU olculur (ilk EVAL_IMAGES
goruntu, sabit prompt'lar, ORIJINAL SAM ile — metrik tarafsizligi). Beklenen
grafik: iki egri ayni noktadan (adim 0, ayni init) baslar; consistency'li egri
yukselir ve baseline'dan ayrisir -> "fark egitimden ve spesifik olarak bizim
terimden geliyor" tek bakista gorunur.

Konfigurasyon: N_STEPS=500, EVAL_EVERY=100, BATCH=4, LR=2e-4, λ=0.05, SEED=42.
Sure: ~1-1.5 saat MPS (baseline ~10 dk, kapali dongu ~40 dk, aralar ~30 dk).

Kullanim: python3 experiments/03_loss_stability/ogrenme_egrisi_uret.py
Ciktilar: ogrenme_egrisi_sonuc.json (tum sayilar) · ogrenme_egrisi.png
"""

import importlib.util
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

_m2 = os.path.join(os.environ.get("TEZ_BASE", "/Users/burak.ayaz/Desktop/burak_ws/master"), "experiments")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


gt = _load("gt", os.path.join(_m2, "02_loss_gradient",
                              "gradyan_birim_testi.py"))      # UNet, ycbcr, dice, encode
nk = _load("nk", os.path.join(_m2, "02_loss_gradient",
                              "negatif_kontrol_egitimi.py"))  # closed_loop_cons, rgb_to_y_cbcr_batch
ev = gt.ev

DEVICE = ev.DEVICE
EP = 7
UNET_SIZE = 256
N_STEPS = 500
EVAL_EVERY = 100
BATCH_SIZE = 4
LR = 2e-4
LAMBDA = 0.05
SEED = 42
EVAL_IMAGES = 100
EVAL_SEED = 0
TRAIN_DIR = os.path.join(ev.DATASET_DIR, "train")
TRAIN_MASKS = os.path.join(TRAIN_DIR, "masks")
OUT_JSON = os.path.join(_m2, "03_loss_stability", "ogrenme_egrisi_sonuc.json")
OUT_PNG = os.path.join(_m2, "03_loss_stability", "ogrenme_egrisi.png")


@torch.no_grad()
def eval_miou(model, sam_orig, val_dataset):
    """Ilk EVAL_IMAGES val goruntusunde modelin ciktisinin point-prompted
    mIoU'su (orijinal SAM, sabit EVAL_SEED -> her cagrida ayni prompt'lar)."""
    rng = np.random.RandomState(EVAL_SEED)
    ious = []
    for idx in range(EVAL_IMAGES):
        s = val_dataset[idx]
        h, w = s["size"]
        coords, targets = ev.sample_region_prompts(s["mask"], ev.K_REGIONS, rng)
        if coords is None:
            continue
        gray256 = F.interpolate(s["gray"].unsqueeze(0), (UNET_SIZE, UNET_SIZE),
                                mode="bilinear", align_corners=False).to(DEVICE)
        y256 = gray256[:, :1]
        x_hat = gt.ycbcr_to_rgb(y256, model(y256))
        x1024 = F.interpolate(x_hat, (ev.IMG_SIZE, ev.IMG_SIZE),
                              mode="bilinear", align_corners=False)
        emb = sam_orig.image_encoder(ev.preprocess_for_sam(x1024, sam_orig))
        logits = ev.predict_region_masks(sam_orig, emb, coords.to(DEVICE))
        pred = (logits[:, :h, :w] > 0).float()
        tgt = targets.to(DEVICE)[:, :h, :w]
        inter = (pred * tgt).sum(dim=(-2, -1))
        union = ((pred + tgt) > 0).float().sum(dim=(-2, -1)).clamp(min=1)
        ious.extend((inter / union).tolist())
    return float(np.mean(ious))


def run_variant(mode, sam_pred, sam_gray, train_dataset, val_dataset):
    """mode: 'baseline' | 'cl'. Donus: (eval_steps, eval_mious, hist)."""
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    model = gt.UNet().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                        num_workers=0,
                        generator=torch.Generator().manual_seed(SEED))
    rng = np.random.RandomState(SEED)
    hist = {"mse": [], "cons": []}
    eval_steps, eval_mious = [0], [eval_miou(model, sam_pred, val_dataset)]
    print(f"  [{mode}] adim 0 (init): val mIoU = {eval_mious[0]:.4f}", flush=True)

    step = 0
    done = False
    while not done:
        for batch in loader:
            gray = batch["gray"].to(DEVICE)
            rgb = batch["rgb"].to(DEVICE)
            gray256 = F.interpolate(gray, (UNET_SIZE, UNET_SIZE),
                                    mode="bilinear", align_corners=False)
            rgb256 = F.interpolate(rgb, (UNET_SIZE, UNET_SIZE),
                                   mode="bilinear", align_corners=False)
            y256 = gray256[:, :1]
            _, cbcr_gt = nk.rgb_to_y_cbcr_batch(rgb256)

            pred = model(y256)
            loss = F.mse_loss(pred, cbcr_gt)
            hist["mse"].append(float(loss.item()))
            cons_val = float("nan")

            if mode == "cl":
                i = step % y256.shape[0]
                x_hat = gt.ycbcr_to_rgb(y256[i:i + 1], pred[i:i + 1])
                h = batch["size"][0][i].item()
                w = batch["size"][1][i].item()
                cons = nk.closed_loop_cons(sam_pred, sam_gray, x_hat,
                                           y256[i:i + 1], batch["mask"][i],
                                           (h, w), rng, with_grad=True)
                if cons is not None:
                    loss = loss + LAMBDA * cons
                    cons_val = float(cons.item())
            hist["cons"].append(cons_val)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1

            if step % EVAL_EVERY == 0:
                m = eval_miou(model, sam_pred, val_dataset)
                eval_steps.append(step)
                eval_mious.append(m)
                print(f"  [{mode}] adim {step}/{N_STEPS}: val mIoU = {m:.4f}  "
                      f"(mse={np.mean(hist['mse'][-50:]):.4f})", flush=True)
            if step >= N_STEPS:
                done = True
                break
    return eval_steps, eval_mious, hist


def main():
    print(f"device: {DEVICE} | adim: {N_STEPS} | eval her {EVAL_EVERY} adimda "
          f"({EVAL_IMAGES} goruntu)")
    train_dataset = ev.PairedCocoDataset(TRAIN_DIR, ev.IMG_SIZE, mask_dir=TRAIN_MASKS)
    val_dataset = ev.PairedCocoDataset(ev.VAL_DIR, ev.IMG_SIZE, mask_dir=ev.VAL_MASK_DIR)

    sam_pred = ev.build_sam_with_lora()          # LoRA kapali = orijinal SAM
    ev.set_lora_enabled(sam_pred, False)         # (hem cikti dali hem METRIK bunu kullanir)
    sam_gray = ev.build_sam_with_lora()
    state = torch.load(os.path.join(ev.CKPT_DIR, f"sam_lora_gray_epoch{EP}.pth"),
                       map_location="cpu")
    _, unexpected = sam_gray.load_state_dict(state, strict=False)
    assert not unexpected
    ev.set_lora_enabled(sam_gray, True)          # gri dal: LoRA ep7

    results = {}
    for mode in ("baseline", "cl"):
        print(f"--- {mode} ---", flush=True)
        steps, mious, hist = run_variant(mode, sam_pred, sam_gray,
                                         train_dataset, val_dataset)
        results[mode] = {"eval_steps": steps, "eval_miou": mious,
                         "mse_hist": hist["mse"], "cons_hist": hist["cons"]}
        json.dump(results, open(OUT_JSON, "w"))   # ara kayit

    # grafik (JSON'dan da yeniden uretilebilir)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(results["baseline"]["eval_steps"], results["baseline"]["eval_miou"],
            "o--", color="#c44e52", label="baseline (yalnız MSE)")
    ax.plot(results["cl"]["eval_steps"], results["cl"]["eval_miou"],
            "o-", color="#4c72b0", label="+ consistency (kapalı döngü)")
    ax.set_xlabel("eğitim adımı")
    ax.set_ylabel(f"val mIoU ({EVAL_IMAGES} görüntü)")
    ax.set_title("Öğrenme eğrisi: consistency eğitimi işe yarıyor mu?")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=150, bbox_inches="tight")
    print("DONE —", OUT_JSON, "+", OUT_PNG)


if __name__ == "__main__":
    main()
