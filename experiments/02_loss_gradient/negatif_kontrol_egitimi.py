"""Soru 2 — 4. kanit: NEGATIF KONTROLLU mini egitim ("en garanti" test).

Ayni seed, ayni veri sirasi, ayni init ile uc kisa egitim (N_STEPS adim):
  (a) baseline : yalniz chroma MSE
  (b) gercek   : MSE + λ·kapali-dongu consistency (gradyan zinciri ACIK)
  (c) kopuk    : ayni terim ama x_rgb_pred SAM'e girmeden once detach()
                 edilir — zincir BILEREK kesik (loss degeri yine hesaplanir)

Beklenen sonuc:
  - (c) agirliklari (a) ile OZDES cikar (max|Δw| ≈ 0): gradyani akmayan terim,
    degeri hesaplansa bile modele tek bir bitlik etki edemez.
  - (b) agirliklari (a)'dan belirgin ayrisir ve (b)'nin consistency loss'u
    duserken (c)'ninki plato yapar: bizim zincirden akan gradyan gercek ve
    ogretiyor. Deney C'deki kazancin kaynaginin gradyan yolu oldugu boylece
    nedensel olarak gosterilir.

Kullanim: python3 experiments/02_loss_gradient/negatif_kontrol_egitimi.py
Cikti:    negatif_kontrol_sonuc.json + negatif_kontrol_egriler.png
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

_here = os.path.join(os.environ.get("TEZ_BASE", "/Users/burak.ayaz/Desktop/burak_ws/master"), "experiments")

spec = importlib.util.spec_from_file_location(
    "gt", os.path.join(_here, "02_loss_gradient", "gradyan_birim_testi.py"))
gt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gt)          # UNet, ycbcr_to_rgb, dice_loss, encode_with_grad, ev
ev = gt.ev

DEVICE = ev.DEVICE
EP = 7
UNET_SIZE = 256
N_STEPS = 400
BATCH_SIZE = 4
LR = 2e-4
LAMBDA = 0.05
SEED = 42
TRAIN_DIR = os.path.join(ev.DATASET_DIR, "train")
TRAIN_MASKS = os.path.join(TRAIN_DIR, "masks")
OUT_JSON = os.path.join(_here, "02_loss_gradient", "negatif_kontrol_sonuc.json")
OUT_PNG = os.path.join(_here, "02_loss_gradient", "negatif_kontrol_egriler.png")


def rgb_to_y_cbcr_batch(rgb):
    r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = (b - y) * 0.564 + 0.5
    cr = (r - y) * 0.713 + 0.5
    return y, torch.cat([cb, cr], dim=1)


def closed_loop_cons(sam_pred, sam_gray, x_hat, gray256_i, mask_i, size_sam, rng,
                     with_grad):
    """Kapali-dongu consistency; with_grad=False -> x_hat.detach() (kopuk)."""
    coords, _ = ev.sample_region_prompts(mask_i, ev.K_REGIONS, rng)
    if coords is None:
        return None
    coords = coords.to(DEVICE)
    h, w = size_sam
    with torch.no_grad():
        g1024 = F.interpolate(gray256_i.repeat(1, 3, 1, 1),
                              (ev.IMG_SIZE, ev.IMG_SIZE),
                              mode="bilinear", align_corners=False)
        emb_ref = sam_gray.image_encoder(ev.preprocess_for_sam(g1024, sam_gray))
        z_ref = ev.predict_region_masks(sam_gray, emb_ref, coords)
        target = torch.sigmoid(z_ref)[:, :h, :w]

    x_in = x_hat if with_grad else x_hat.detach()
    x1024 = F.interpolate(x_in, (ev.IMG_SIZE, ev.IMG_SIZE),
                          mode="bilinear", align_corners=False)
    if with_grad:
        emb = gt.encode_with_grad(sam_pred, ev.preprocess_for_sam(x1024, sam_pred))
        z = ev.predict_region_masks(sam_pred, emb, coords)[:, :h, :w]
    else:
        with torch.no_grad():
            emb = sam_pred.image_encoder(ev.preprocess_for_sam(x1024, sam_pred))
            z = ev.predict_region_masks(sam_pred, emb, coords)[:, :h, :w]
    return F.binary_cross_entropy_with_logits(z, target) + gt.dice_loss(z, target)


def run_variant(mode, sam_pred, sam_gray, dataset):
    """mode: 'baseline' | 'real' | 'detached'. Ayni seed'lerle kosar."""
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    model = gt.UNet().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True,
                        num_workers=0,
                        generator=torch.Generator().manual_seed(SEED))
    rng = np.random.RandomState(SEED)
    hist = {"mse": [], "cons": []}
    step = 0
    done = False
    while not done:
        for batch in loader:
            gray = batch["gray"].to(DEVICE)             # (B,3,1024,1024)
            rgb = batch["rgb"].to(DEVICE)
            gray256 = F.interpolate(gray, (UNET_SIZE, UNET_SIZE),
                                    mode="bilinear", align_corners=False)
            rgb256 = F.interpolate(rgb, (UNET_SIZE, UNET_SIZE),
                                   mode="bilinear", align_corners=False)
            y256 = gray256[:, :1]
            _, cbcr_gt = rgb_to_y_cbcr_batch(rgb256)

            pred = model(y256)
            loss = F.mse_loss(pred, cbcr_gt)
            hist["mse"].append(float(loss.item()))
            cons_val = float("nan")

            if mode != "baseline":
                i = step % y256.shape[0]
                x_hat = gt.ycbcr_to_rgb(y256[i:i + 1], pred[i:i + 1])
                h = batch["size"][0][i].item()
                w = batch["size"][1][i].item()
                cons = closed_loop_cons(sam_pred, sam_gray, x_hat,
                                        y256[i:i + 1], batch["mask"][i], (h, w),
                                        rng, with_grad=(mode == "real"))
                if cons is not None:
                    loss = loss + LAMBDA * cons
                    cons_val = float(cons.item())
            hist["cons"].append(cons_val)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            if step % 50 == 0:
                print(f"  [{mode}] adim {step}/{N_STEPS} "
                      f"mse={np.mean(hist['mse'][-50:]):.4f} "
                      f"cons={np.nanmean(hist['cons'][-50:] or [float('nan')]):.3f}",
                      flush=True)
            if step >= N_STEPS:
                done = True
                break
    weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return weights, hist


def max_weight_diff(wa, wb):
    return max(float((wa[k] - wb[k]).abs().max()) for k in wa)


def main():
    print(f"device: {DEVICE} | adim: {N_STEPS} | batch: {BATCH_SIZE} | λ={LAMBDA}")
    dataset = ev.PairedCocoDataset(TRAIN_DIR, ev.IMG_SIZE, mask_dir=TRAIN_MASKS)
    print(f"train: {len(dataset)} goruntu")

    sam_pred = ev.build_sam_with_lora()
    ev.set_lora_enabled(sam_pred, False)
    sam_gray = ev.build_sam_with_lora()
    state = torch.load(os.path.join(ev.CKPT_DIR, f"sam_lora_gray_epoch{EP}.pth"),
                       map_location="cpu")
    _, unexpected = sam_gray.load_state_dict(state, strict=False)
    assert not unexpected
    ev.set_lora_enabled(sam_gray, True)

    results = {}
    for mode in ("baseline", "detached", "real"):
        print(f"--- {mode} ---", flush=True)
        results[mode] = run_variant(mode, sam_pred, sam_gray, dataset)

    wa, wb, wc = (results[m][0] for m in ("baseline", "real", "detached"))
    d_ca = max_weight_diff(wc, wa)      # beklenen ~0: kopuk terim etkisiz
    d_ba = max_weight_diff(wb, wa)      # beklenen >> 0: gercek gradyan ogretiyor
    cons_real = [v for v in results["real"][1]["cons"] if not np.isnan(v)]
    cons_det = [v for v in results["detached"][1]["cons"] if not np.isnan(v)]

    summary = {
        "adim": N_STEPS,
        "max|Δw| (kopuk - baseline)": d_ca,
        "max|Δw| (gercek - baseline)": d_ba,
        "cons_loss gercek (ilk50 -> son50)":
            [float(np.mean(cons_real[:50])), float(np.mean(cons_real[-50:]))],
        "cons_loss kopuk (ilk50 -> son50)":
            [float(np.mean(cons_det[:50])), float(np.mean(cons_det[-50:]))],
        "beklenen": "kopuk-baseline ~0 (<1e-6); gercek-baseline >> 0; "
                    "gercek cons duser, kopuk plato",
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    json.dump(summary, open(OUT_JSON, "w"), indent=2, ensure_ascii=False)

    def smooth(v, k=25):
        v = np.asarray(v, dtype=float)
        return np.convolve(v, np.ones(k) / k, mode="valid") if len(v) >= k else v

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    axes[0].plot(smooth(cons_real), color="#4c72b0",
                 label="gerçek (zincir açık) — düşmeli")
    axes[0].plot(smooth(cons_det), color="#c44e52",
                 label="kopuk (detach) — plato yapmalı")
    axes[0].set_xlabel("consistency adımı"); axes[0].set_ylabel("BCE + Dice")
    axes[0].set_title("Consistency loss eğrileri"); axes[0].legend()

    bars = axes[1].bar(["kopuk − baseline", "gerçek − baseline"], [d_ca, d_ba],
                       color=["#c44e52", "#4c72b0"])
    axes[1].bar_label(bars, fmt="%.2e")
    axes[1].set_yscale("log")
    axes[1].set_ylabel("max |Δw| (log)")
    axes[1].set_title("Ağırlık farkları: kopuk terim modele dokunamıyor")
    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=150, bbox_inches="tight")
    print("DONE —", OUT_JSON, "+", OUT_PNG)


if __name__ == "__main__":
    main()
