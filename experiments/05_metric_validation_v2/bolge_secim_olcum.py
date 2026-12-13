"""Bolge-bazli 2AFC — yalnizca kullanicinin SECTIGI bolgelerde (bolge_secim/ klasorunde
kalan PNG'ler; silinenler elendi sayilir). Varyantlar manifest parametreleriyle birebir
yeniden uretilir (bolge_secim_uret.py ile ayni fonksiyonlar).

Her secili bolge icin 4 goruntu: orijinal | tasma (sinir-bandi x16, bu bolge) | kontrol-1
(ic-kayma) | kontrol-2 (ic-ton). Metrikler bolge uzerinde:
  SC    : SAM bolge IoU (prompt: RandomState(SEED+1000*idx+rid) ile bolge icinden nokta), orijinal SAM
  PSNR  : bolge+halka (RING) icinde, varyant vs orijinal
  LPIPS : bolge kirpmasi (manifest crop), varyant vs orijinal
  CDR   : Kim 2021 CDR, bolge sinirinin +-3 px bandindaki GT-kume-siniri piksellerinde
2AFC: her bolgede "tasma, kontrolden daha kotu puan aldi mi?" (beraberlik 0.5); AUC, Cohen d.
Ayrica tasma-vs-orijinal SC dususu (hasar-kosullu analiz icin).

Kullanim: python3 experiments/05_metric_validation_v2/bolge_secim_olcum.py
Cikti:    experiments/05_metric_validation_v2/bolge_secim_olcum_sonuc.json + tablo
"""

import importlib.util
import json
import math
import os
import sys

import numpy as np
import torch
from skimage.morphology import binary_dilation, disk

_here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("bu", os.path.join(_here, "bolge_secim_uret.py"))
bu = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bu)
sb, cd, ev = bu.sb, bu.cd, bu.ev
DEVICE = ev.DEVICE
OUT_JSON = os.path.join(_here, "bolge_secim_olcum_sonuc.json")
CDR_BAND = 3


def region_cdr(lg, lo, region, h, w):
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
    sel = (diff_cnt > 0) & band[m:h - m, m:w - m]
    if sel.sum() == 0:
        return float("nan")
    return float(np.mean(1.0 - same_out[sel] / diff_cnt[sel]))


@torch.no_grad()
def sam_iou(sam, img, coord, target, h, w):
    emb = sam.image_encoder(ev.preprocess_for_sam(img.unsqueeze(0).to(DEVICE), sam))
    logits = ev.predict_region_masks(sam, emb, coord.to(DEVICE))
    pred = (logits[0, :h, :w] > 0).float()
    t = target.to(DEVICE)[:h, :w]
    inter = (pred * t).sum()
    union = ((pred + t) > 0).float().sum().clamp(min=1)
    return float(inter / union)


def stats(a, b, lower_is_worse):
    """a: tasma, b: kontrol (eslesmis). 2AFC = tasma daha kotu secilme orani; AUC; Cohen d."""
    a, b = np.array(a, float), np.array(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    a, b = a[ok], b[ok]
    if lower_is_worse:
        afc = np.mean((a < b) + 0.5 * (a == b))
        auc = (a[:, None] < b[None, :]).mean() + 0.5 * (a[:, None] == b[None, :]).mean()
        diff = b.mean() - a.mean()
    else:
        afc = np.mean((a > b) + 0.5 * (a == b))
        auc = (a[:, None] > b[None, :]).mean() + 0.5 * (a[:, None] == b[None, :]).mean()
        diff = a.mean() - b.mean()
    sd = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return float(afc * 100), float(auc), float(diff / sd) if sd > 0 else float("nan"), int(len(a))


def main():
    manifest = json.load(open(bu.MANIFEST))
    kept = sorted(k for k in manifest if os.path.exists(os.path.join(bu.OUT_DIR, k + ".png")))
    print(f"manifest {len(manifest)} bolge; secili (klasorde kalan) {len(kept)}; elenen {len(manifest) - len(kept)}")
    if not kept:
        sys.exit("secili bolge yok")
    dataset = ev.PairedCocoDataset(ev.VAL_DIR, ev.IMG_SIZE, mask_dir=ev.VAL_MASK_DIR)
    sam = ev.build_sam_with_lora()
    ev.set_lora_enabled(sam, False)

    records = []
    by_img = {}
    for k in kept:
        by_img.setdefault(manifest[k]["val_idx"], []).append(k)
    for n, (idx, keys) in enumerate(sorted(by_img.items()), 1):
        s = dataset[idx]
        h, w = s["size"]
        rgb, rm = s["rgb"], s["mask"]
        alt = cd.chroma_subsample(rgb, bu.FACTOR)
        lg = cd._slic_ab(rgb[:, :h, :w].permute(1, 2, 0).numpy())
        for k in keys:
            p = manifest[k]
            rid = p["rid"]
            region, edge, band, ring, core = bu.region_masks(rm, rid, h, w)
            zone = region | ring
            variants = {"tasma": bu.band_subsample(rgb, alt, band),
                        "ic_kayma": bu.core_shift(rgb, core, p["ic_delta"], p["ic_angle"]),
                        "ic_ton": bu.core_hue(rgb, core, p["hue"])}
            rng = np.random.RandomState(ev.SEED + 1000 * idx + rid)
            ys, xs = torch.where(region[:h, :w])
            j = rng.randint(len(ys))
            coord = torch.tensor([[[float(xs[j]), float(ys[j])]]])
            target = region.float()
            a0, b0, ch, cw = p["crop"]
            rec = {"key": k, "val_idx": idx, "rid": rid, "ic_tavan": p["ic_tavan"], "hue_tavan": p["hue_tavan"]}
            rec["orijinal"] = {"SC": sam_iou(sam, rgb, coord, target, h, w), "PSNR": None, "LPIPS": 0.0,
                               "CDR": 1.0}
            for name, img in variants.items():
                mse = bu.local_mse(img, rgb, zone)
                reg_np = region[:h, :w].numpy()
                rec[name] = {"SC": sam_iou(sam, img, coord, target, h, w),
                             "PSNR": None if mse == 0 else 10 * math.log10(1 / mse),
                             "LPIPS": sb.lpips_dist(img[:, a0:a0 + ch, b0:b0 + cw], rgb[:, a0:a0 + ch, b0:b0 + cw]),
                             "CDR": region_cdr(lg, cd._slic_ab(img[:, :h, :w].permute(1, 2, 0).numpy()), reg_np, h, w)}
            records.append(rec)
        json.dump({"records": records}, open(OUT_JSON, "w"), indent=1)
        print(f"  [{n}/{len(by_img)}] val #{idx}: {len(keys)} bolge", flush=True)

    print(f"\n=== BOLGE-BAZLI 2AFC (secili {len(records)} bolge) — tasma (sinir-bandi x16) vs kontrol ===")
    summary = {}
    for ctrl in ["ic_kayma", "ic_ton"]:
        print(f"\n--- kontrol: {ctrl} ---")
        print(f"{'metrik':7s} {'2AFC':>6s} {'AUC':>6s} {'d':>6s} {'ort tasma':>10s} {'ort kontrol':>12s}  n")
        for m, lower in [("SC", True), ("PSNR", True), ("LPIPS", False), ("CDR", True)]:
            a = [r["tasma"][m] if r["tasma"][m] is not None else np.nan for r in records]
            b = [r[ctrl][m] if r[ctrl][m] is not None else np.nan for r in records]
            afc, auc, d, n = stats(a, b, lower)
            summary[f"{ctrl}/{m}"] = {"2afc": round(afc, 1), "auc": round(auc, 3), "d": round(d, 2), "n": n,
                                     "mean_tasma": round(float(np.nanmean(a)), 4), "mean_ctrl": round(float(np.nanmean(b)), 4)}
            print(f"{m:7s} {afc:6.1f} {auc:6.3f} {d:6.2f} {np.nanmean(a):10.3f} {np.nanmean(b):12.3f}  {n}")
    drops = np.array([r["orijinal"]["SC"] - r["tasma"]["SC"] for r in records])
    print(f"\nSC dususu (orijinal -> tasma): ort {drops.mean():+.3f} | >=0.03: {(drops >= 0.03).sum()}/{len(drops)}")
    hasarli = [r for r in records if r["orijinal"]["SC"] - r["tasma"]["SC"] >= 0.03]
    if hasarli:
        for ctrl in ["ic_kayma", "ic_ton"]:
            a = [r["tasma"]["SC"] for r in hasarli]
            b = [r[ctrl]["SC"] for r in hasarli]
            afc, auc, d, n = stats(a, b, True)
            summary[f"hasarli/{ctrl}/SC"] = {"2afc": round(afc, 1), "n": n}
            print(f"hasar-kosullu (dusus>=0.03, n={n}) SC 2AFC vs {ctrl}: {afc:.1f}")
    json.dump({"records": records, "ozet": summary}, open(OUT_JSON, "w"), indent=1)
    print("DONE —", OUT_JSON)


if __name__ == "__main__":
    main()
