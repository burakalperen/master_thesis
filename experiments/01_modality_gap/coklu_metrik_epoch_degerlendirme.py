"""Soru 1 — coklu metrik, tam val (1000 goruntu) epoch degerlendirmesi.

Her konfigurasyon (RGB referansi, LoRA'siz gri, 20 LoRA epoch'u) ayni 1000 val
goruntusunde, birebir ayni prompt'larla notlanir. Bolge basina dort metrik:

  - IoU            : kesisim/birlesim (ortalamasi mIoU)
  - Dice           : 2·kesisim/(alan_p+alan_t) (ortalamasi mDice)
  - Boundary IoU   : yalnizca sinir bantlari uzerinden IoU (bant genisligi =
                     goruntu koseninin %2'si; erozyon ayrilabilir max-pool ile,
                     Chebyshev yaklasimi)
  - AP@[.50:.95]   : COCO stili — SAM decoder'in kendi IoU-guven skoru ile
                     siralanmis kesinlik-duyarlilik egrisinden, 0.50..0.95
                     esiklerinin ortalamasi

Ek cikti: bolge basina IoU HISTOGRAMI (RGB / gri / LoRA ep7) — "gri kaybi
ortalamada kucuk cunku hasar dagilimin kuyrugunda" anlatisinin grafigi.

MALIYET UYARISI: 22 konfigurasyon x 1000 goruntu ≈ 22.000 SAM forward —
MPS'te ~7-8 saat (gece kosusu), Colab T4'te ~2.5-3 saat. Bu nedenle script
HER KONFIGURASYON BITTIGINDE ara sonucu JSON'a yazar; kesintide yeniden
baslatilirsa bitmis konfigurasyonlari atlayip kaldigi yerden devam eder.

Kullanim: python3 experiments/01_modality_gap/coklu_metrik_epoch_degerlendirme.py
Cikti: coklu_metrik_n1000.json — TUM metrikler (+ rgb/gri/ep7 icin bolge-basina
IoU listeleri) bu dosyada birikir; grafikler ayri scriptle, kosuyu tekrarlamadan
istendigi kadar yeniden uretilir: coklu_metrik_grafik_uret.py
"""

import importlib.util
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

spec = importlib.util.spec_from_file_location(
    "ev", os.path.join(os.environ.get("TEZ_BASE", "/Users/burak.ayaz/Desktop/burak_ws/master"), "experiments", "01_modality_gap/core/sam_lora_core.py"))
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

DEVICE = ev.DEVICE
N_IMAGES = 1000
EPOCHS = None            # None -> checkpoints/ altindaki tum epoch'lar
EP_HIST = 7              # histogramda gosterilecek LoRA epoch'u (resmi ckpt)
BOUNDARY_FRAC = 0.02     # sinir bandi = koseger * 0.02
AP_THRESHOLDS = [0.50 + 0.05 * i for i in range(10)]

_dir = os.path.dirname(os.path.abspath(__file__))
OUT_JSON = os.path.join(_dir, "coklu_metrik_n1000.json")
OUT_CURVES = os.path.join(_dir, "coklu_metrik_epoch_egrileri.png")
OUT_HIST = os.path.join(_dir, "iou_histogrami.png")


# ------------------------------------------------------------- metrik parçaları
def erode(mask, radius):
    """Binary erozyon (kare eleman, Chebyshev yaklasimi): ~maxpool(~m)."""
    if radius == 0:
        return mask
    inv = 1.0 - mask[None, None]
    inv = F.max_pool2d(inv, (2 * radius + 1, 1), stride=1, padding=(radius, 0))
    inv = F.max_pool2d(inv, (1, 2 * radius + 1), stride=1, padding=(0, radius))
    return (1.0 - inv[0, 0]).clamp(0, 1)


def boundary_band(mask, radius):
    """Maskenin ic sinir bandi: m \\ erode(m, d)."""
    return (mask - erode(mask, radius)).clamp(0, 1)


def region_metrics(pred, target, h, w):
    """pred/target: (S,S) float binary (gecerli kirpim verilir).
    Donus: (iou, dice, boundary_iou)."""
    p, t = pred[:h, :w], target[:h, :w]
    inter = (p * t).sum()
    union = ((p + t) > 0).float().sum().clamp(min=1)
    area = p.sum() + t.sum()
    iou = float(inter / union)
    dice = float(2 * inter / area.clamp(min=1))

    d = max(1, round(BOUNDARY_FRAC * float(np.hypot(h, w))))
    bp, bt = boundary_band(p, d), boundary_band(t, d)
    binter = (bp * bt).sum()
    bunion = ((bp + bt) > 0).float().sum().clamp(min=1)
    return iou, dice, float(binter / bunion)


def average_precision(scores, ious):
    """COCO stili AP@[.50:.95]: SAM'in guven skoruyla siralanmis listede,
    her esikte tum-nokta AP'si; esikler uzerinden ortalama."""
    order = np.argsort(-np.asarray(scores))
    ious = np.asarray(ious)[order]
    n = len(ious)
    aps = []
    for t in AP_THRESHOLDS:
        tp = (ious >= t).astype(float)
        cum_tp = np.cumsum(tp)
        precision = cum_tp / (np.arange(n) + 1)
        aps.append(float((precision * tp).sum() / n))   # Σ P(k)·ΔR(k), ΔR=1/n
    return float(np.mean(aps))


# -------------------------------------------------- SAM cagrisi (skorlu surum)
@torch.no_grad()
def predict_with_scores(sam, embedding, coords):
    """ev.predict_region_masks'in guven skoru da donduren hali."""
    labels = torch.ones(coords.shape[:2], device=coords.device)
    sparse, dense = sam.prompt_encoder(points=(coords, labels), boxes=None, masks=None)
    low_res, iou_pred = sam.mask_decoder(
        image_embeddings=embedding,
        image_pe=sam.prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse,
        dense_prompt_embeddings=dense,
        multimask_output=False,
    )
    logits = F.interpolate(low_res, (ev.IMG_SIZE, ev.IMG_SIZE),
                           mode="bilinear", align_corners=False)[:, 0]
    return logits, iou_pred[:, 0]


@torch.no_grad()
def evaluate_config(sam, loader, input_key, keep_per_region=False):
    """Bir konfigurasyonun tum metrikleri. Sabit seed -> ayni prompt'lar.
    keep_per_region=True ise bolge-basina IoU listesi de doner (histogram)."""
    rng = np.random.RandomState(ev.SEED)
    ious, dices, bious, scores = [], [], [], []
    n = 0
    for batch in tqdm(loader, desc=f"eval[{input_key}]", leave=False):
        x = batch[input_key].to(DEVICE)
        emb = sam.image_encoder(ev.preprocess_for_sam(x, sam))
        for i in range(x.shape[0]):
            coords, targets = ev.sample_region_prompts(batch["mask"][i], ev.K_REGIONS, rng)
            if coords is None:
                continue
            logits, sc = predict_with_scores(sam, emb[i:i + 1], coords.to(DEVICE))
            h, w = batch["size"][0][i].item(), batch["size"][1][i].item()
            pred = (logits > 0).float()
            tgt = targets.to(DEVICE)
            for k in range(coords.shape[0]):
                iou, dice, biou = region_metrics(pred[k], tgt[k], h, w)
                ious.append(iou)
                dices.append(dice)
                bious.append(biou)
                scores.append(float(sc[k]))
            n += 1
            if n >= N_IMAGES:
                break
        if n >= N_IMAGES:
            break
    out = {"mIoU": float(np.mean(ious)), "mDice": float(np.mean(dices)),
           "boundary_mIoU": float(np.mean(bious)),
           "AP_50_95": average_precision(scores, ious),
           "n_images": n, "n_regions": len(ious)}
    if keep_per_region:
        out["per_region_iou"] = [round(v, 4) for v in ious]
    return out


# ------------------------------------------------------------------------ main
def main():
    print(f"device: {DEVICE} | N_IMAGES={N_IMAGES}")
    dataset = ev.PairedCocoDataset(ev.VAL_DIR, ev.IMG_SIZE, mask_dir=ev.VAL_MASK_DIR)
    loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False,
                                         num_workers=0,
                                         pin_memory=DEVICE.type == "cuda")
    sam = ev.build_sam_with_lora()

    # kaldigi yerden devam: bitmis konfigurasyonlar atlanir
    results = json.load(open(OUT_JSON)) if os.path.exists(OUT_JSON) else {}

    def save():
        json.dump(results, open(OUT_JSON, "w"))

    configs = [("rgb_ref", "rgb", None), ("gray_ref", "gray", None)]
    epochs = EPOCHS or sorted(
        int(re.search(r"epoch(\d+)\.pth", f).group(1))
        for f in os.listdir(ev.CKPT_DIR)
        if re.match(r"sam_lora_gray_epoch\d+\.pth$", f))
    configs += [(f"ep{e}", "gray", e) for e in epochs]

    for name, key, epnum in configs:
        if name in results:
            print(f"[atla] {name} (zaten olculmus)")
            continue
        if epnum is None:
            ev.set_lora_enabled(sam, False)
        else:
            ev.set_lora_enabled(sam, True)
            state = torch.load(os.path.join(ev.CKPT_DIR,
                                            f"sam_lora_gray_epoch{epnum}.pth"),
                               map_location="cpu")
            _, unexpected = sam.load_state_dict(state, strict=False)
            assert not unexpected
        keep = name in ("rgb_ref", "gray_ref", f"ep{EP_HIST}")
        results[name] = evaluate_config(sam, loader, key, keep_per_region=keep)
        r = results[name]
        print(f"{name:>9}: mIoU={r['mIoU']:.4f} mDice={r['mDice']:.4f} "
              f"bIoU={r['boundary_mIoU']:.4f} AP={r['AP_50_95']:.4f}", flush=True)
        save()

    print("DONE —", OUT_JSON)
    print("grafikler icin: python3 experiments/01_modality_gap/coklu_metrik_grafik_uret.py")


if __name__ == "__main__":
    main()
