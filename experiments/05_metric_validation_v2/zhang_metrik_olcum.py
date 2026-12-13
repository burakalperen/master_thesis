"""Zhang hasadi — GERCEK tasma uzerinde 4 metrigin ayirt etme gucu (sentetik 2AFC'nin
gercek-veri karsiligi).

Girdi: zhang_onay_tasmali_adaylar.json / zhang_onay_tasmasiz_adaylar.json (ilk N_PER).
  A = tasmali bolgeler (Kim kriteri + sizinti), B = tasmasiz-yanlis-renk bolgeler.
Her bolge icin Zhang ciktisi uzerinde:
  SC      : SAM(Zhang ciktisi) bolge maskesi vs pseudo-GT maske IoU (orijinal SAM, LoRA kapali);
            ayrica SC_gt = SAM(GT resmi) ayni prompt -> dusus = SC_gt - SC (bolge zorlugu sadelesir)
  PSNR    : bolge maskesi icinde Zhang vs GT
  LPIPS   : bolge bbox kirpmasi (min 64 px), Zhang vs GT
  CDR     : Kim 2021 CDR, yalnizca bolge sinirina (<=3 px) dusen GT-kume-siniri pikselleri
Prompt: bolge icinden deterministik rastgele nokta (RandomState(SEED + 1000*idx + rid)).
Istatistik: AUC = P(metrik A'yi B'den daha kotu puanlar) (Mann-Whitney), Cohen d.
  Kotu yon: SC/PSNR/CDR dusuk, LPIPS yuksek.

Kullanim: python3 experiments/05_metric_validation_v2/zhang_metrik_olcum.py [N_PER=50]
Cikti:    experiments/05_metric_validation_v2/zhang_metrik_olcum_sonuc.json + tablo
"""

import importlib.util
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from skimage.morphology import binary_dilation, disk

_here = os.path.dirname(os.path.abspath(__file__))
_soru3 = os.path.join(_here, "..", "04_metric_case_study")


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_soru3, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sb = _load("sentetik_bleeding_gorseli_uret")      # psnr, lpips_dist, ev
cd = _load("cdr_ve_coklu_kontrol_degerlendirme")  # _slic_ab, CDR_K
ev = sb.ev
DEVICE = ev.DEVICE

N_PER = int(sys.argv[1]) if len(sys.argv) > 1 else 50
OUT_DIR = os.path.join(_here, "zhang_cikti")
OUT_JSON = os.path.join(_here, "zhang_metrik_olcum_sonuc.json")
LPIPS_MIN = 64
CDR_BAND = 3


def region_cdr(lg, lo, region, h, w):
    """CDR, yalnizca bolge sinirinin +-CDR_BAND px bandindaki GT-kume-siniri piksellerinde."""
    k = cd.CDR_K
    m = k // 2
    offsets = [(dy, dx) for dy in range(-m, m + 1) for dx in range(-m, m + 1) if (dy, dx) != (0, 0)]
    cg, co = lg[m:h - m, m:w - m], lo[m:h - m, m:w - m]
    diff_cnt = np.zeros_like(cg, dtype=np.int32)
    same_out = np.zeros_like(cg, dtype=np.int32)
    for dy, dx in offsets:
        ng = lg[m + dy:h - m + dy, m + dx:w - m + dx]
        no = lo[m + dy:h - m + dy, m + dx:w - m + dx]
        d = ng != cg
        diff_cnt += d
        same_out += d & (no == co)
    band = binary_dilation(region, disk(CDR_BAND)) & ~(region & ~binary_dilation(~region, disk(CDR_BAND)))
    band = band[m:h - m, m:w - m]
    sel = (diff_cnt > 0) & band
    if sel.sum() == 0:
        return float("nan")
    return float(np.mean(1.0 - same_out[sel] / diff_cnt[sel]))


@torch.no_grad()
def sam_embed(sam, img_1024):
    return sam.image_encoder(ev.preprocess_for_sam(img_1024.unsqueeze(0).to(DEVICE), sam))


@torch.no_grad()
def sam_iou(sam, emb, coord, target, h, w):
    logits = ev.predict_region_masks(sam, emb, coord.to(DEVICE))
    pred = (logits[0, :h, :w] > 0).float()
    t = target.to(DEVICE)[:h, :w]
    inter = (pred * t).sum()
    union = ((pred + t) > 0).float().sum().clamp(min=1)
    return float(inter / union)


def auc_and_d(a, b, lower_is_worse):
    """AUC = P(A daha kotu); d = (ort_B - ort_A)/pooled sd, isaret 'A daha kotu' yonunde."""
    a, b = np.array(a, float), np.array(b, float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if lower_is_worse:
        wins = (a[:, None] < b[None, :]).mean() + 0.5 * (a[:, None] == b[None, :]).mean()
        diff = b.mean() - a.mean()
    else:
        wins = (a[:, None] > b[None, :]).mean() + 0.5 * (a[:, None] == b[None, :]).mean()
        diff = a.mean() - b.mean()
    sd = np.sqrt(((a.var(ddof=1) * (len(a) - 1)) + (b.var(ddof=1) * (len(b) - 1))) / (len(a) + len(b) - 2))
    return float(wins), float(diff / sd) if sd > 0 else float("nan"), len(a), len(b)


def main():
    A = json.load(open(os.path.join(_here, "zhang_onay_tasmali_adaylar.json")))[:N_PER]
    B = json.load(open(os.path.join(_here, "zhang_onay_tasmasiz_adaylar.json")))[:N_PER]
    cases = [("tasmali", c) for c in A] + [("tasmasiz", c) for c in B]
    by_img = {}
    for grp, c in cases:
        by_img.setdefault(c["val_idx"], []).append((grp, c))
    print(f"device: {DEVICE} | {len(A)} tasmali + {len(B)} tasmasiz bolge, {len(by_img)} goruntu", flush=True)

    dataset = ev.PairedCocoDataset(ev.VAL_DIR, ev.IMG_SIZE, mask_dir=ev.VAL_MASK_DIR)
    sam = ev.build_sam_with_lora()
    ev.set_lora_enabled(sam, False)

    records = []
    for n, (idx, items) in enumerate(sorted(by_img.items()), 1):
        s = dataset[idx]
        h, w = s["size"]
        gt = s["rgb"]
        zh_np = np.asarray(Image.open(os.path.join(OUT_DIR, f"val_{idx:04d}.png"))).astype(np.float32) / 255
        zh = torch.zeros_like(gt)
        zh[:, :h, :w] = torch.from_numpy(zh_np).permute(2, 0, 1)
        emb_zh, emb_gt = sam_embed(sam, zh), sam_embed(sam, gt)
        lg = cd._slic_ab(gt[:, :h, :w].permute(1, 2, 0).numpy())
        lo = cd._slic_ab(zh_np)
        for grp, c in items:
            rid = c["rid"]
            region_t = (s["mask"] == rid)
            region = region_t[:h, :w].numpy()
            rng = np.random.RandomState(ev.SEED + 1000 * idx + rid)
            ys, xs = torch.where(region_t[:h, :w])
            j = rng.randint(len(ys))
            coord = torch.tensor([[[float(xs[j]), float(ys[j])]]])
            sc = sam_iou(sam, emb_zh, coord, region_t.float(), h, w)
            sc_gt = sam_iou(sam, emb_gt, coord, region_t.float(), h, w)
            mask3 = torch.from_numpy(region)[None].float()
            mse = (((zh[:, :h, :w] - gt[:, :h, :w]) ** 2) * mask3).sum() / (mask3.sum() * 3)
            psnr = float("inf") if mse == 0 else float(10 * np.log10(1 / mse.item()))
            y0, y1, x0, x1 = c["bbox"]
            cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
            half = max((max(y1 - y0, x1 - x0) + 16) // 2, LPIPS_MIN // 2)
            a0, b0 = max(0, min(cy - half, h - 2 * half)), max(0, min(cx - half, w - 2 * half))
            a1, b1 = min(h, a0 + 2 * half), min(w, b0 + 2 * half)
            lp = sb.lpips_dist(zh[:, a0:a1, b0:b1], gt[:, a0:a1, b0:b1])
            cdr_v = region_cdr(lg, lo, region, h, w)
            records.append({"grup": grp, "vaka": c["vaka"], "val_idx": idx, "rid": rid,
                            "SC": round(sc, 4), "SC_gt": round(sc_gt, 4), "SC_dusus": round(sc_gt - sc, 4),
                            "PSNR": None if psnr == float("inf") else round(psnr, 2),
                            "LPIPS": round(lp, 4), "CDR": None if np.isnan(cdr_v) else round(cdr_v, 4)})
        print(f"  [{n}/{len(by_img)}] val #{idx}: {len(items)} bolge", flush=True)
        json.dump(records, open(OUT_JSON, "w"), indent=1)

    print("\n=== GERCEK TASMA (Zhang ECCV16) — A: tasmali vs B: tasmasiz-yanlis-renk ===")
    print(f"{'metrik':10s} {'AUC':>6s} {'Cohen d':>8s} {'ort A':>8s} {'ort B':>8s}   (nA/nB)")
    out = {}
    for m, lower in [("SC", True), ("SC_dusus", False), ("PSNR", True), ("LPIPS", False), ("CDR", True)]:
        a = [r[m] for r in records if r["grup"] == "tasmali" and r[m] is not None]
        b = [r[m] for r in records if r["grup"] == "tasmasiz" and r[m] is not None]
        auc, d, na, nb = auc_and_d(a, b, lower)
        out[m] = {"auc": round(auc, 3), "d": round(d, 3), "mean_A": round(float(np.mean(a)), 4),
                  "mean_B": round(float(np.mean(b)), 4), "nA": na, "nB": nb}
        print(f"{m:10s} {auc:6.3f} {d:8.2f} {np.mean(a):8.3f} {np.mean(b):8.3f}   ({na}/{nb})")
    json.dump({"records": records, "ozet": out}, open(OUT_JSON, "w"), indent=1)
    print("DONE —", OUT_JSON)


if __name__ == "__main__":
    main()
