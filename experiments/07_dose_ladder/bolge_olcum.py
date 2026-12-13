"""Bolge-bazli olcum — eslenmis-doz ayirt etme (tek doz) ve doz-tepki monotonlugu (5 doz) icin TEK script.
Set: README 'Ureteç ve kontrol seti karari' (3 tasma + 4 kontrol), bolge secimi uretec_kontrol_karsilastirma
manifest'inden (klasordeki PNG'ler; eleme silmeden elenenler.txt ile, istatistikte uygulanir).

Bolge basina: her varyant her dozda bolge+halka icinde hedef PSNR'a ikili aramayla eslenir (CPU havuzunda
paralel; 34 dB icin manifestteki parametreler aynen kullanilir -> panel ile birebir ayni goruntu), ana surec
goruntuyu parametreden yeniden uretir ve SAM'den (orijinal, LoRA kapali) gecirir. Skor: secili bolgede tek
seed'li nokta prompt'u ile IoU + Boundary-IoU + yumusak skorlar (soft_iou, ce_gt, ce_orj, soft_iou_orj; bkz. soft_scores); yerel PSNR (bolge+halka), LPIPS (bolge kirpimi), CDR (ilk N_CDR
bolge, bolge sinir bandinda). Ara kayitli: her bolgeden sonra JSON yazilir; kesilirse ayni komut eksik
(bolge, varyant, doz) hucrelerini tamamlar, olculmusleri atlar (yumusak skoru olmayan eski hucreler yeniden olculur). Tek-doz ve 5-doz kosulari ayni JSON'a yazar.

Kullanim: python3 experiments/07_dose_ladder/bolge_olcum.py [DOZLAR=42,38,34,30,26] [N_BOLGE=0(hepsi)] [N_CDR=50] [N_WORKERS=3]
  ornek 2AFC:       ... 34 0 50 6
  ornek monotonluk: ... 42,38,34,30,26 100 50 6
Cikti: experiments/07_dose_ladder/bolge_olcum_sonuc.json  (log: bolge_olcum.log, kabukta yonlendir)
"""
import importlib.util
import json
import math
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

_here = os.path.dirname(os.path.abspath(__file__))
DOZLAR = [float(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "42,38,34,30,26").split(",")]
N_BOLGE = int(sys.argv[2]) if len(sys.argv) > 2 else 0
N_CDR = int(sys.argv[3]) if len(sys.argv) > 3 else 50
N_WORKERS = int(sys.argv[4]) if len(sys.argv) > 4 else 3
BOUNDARY_FRAC = 0.02
CDR_BAND = 3              # experiments/05_metric_validation_v2/bolge_secim_olcum ile ayni
ITERS = 18
_BRACKET_CUR = (0.0, 1.0)
OUT_JSON = os.path.join(_here, "bolge_olcum_sonuc.json")
MANIFEST = os.path.join(_here, "uretec_kontrol_karsilastirma_manifest.json")
PANEL_DIR = os.path.join(_here, "uretec_kontrol_karsilastirma")
VARYANTLAR = ["T1_diffusion", "T2_altorn", "T3_Aprime", "K1_global", "K2_ton", "K3_ic", "K4_bant"]
_MAN_KEYS = {"T1_diffusion": "sigma", "T2_altorn": "factor", "T3_Aprime": "s_leak",
             "K1_global": "delta_g", "K2_ton": "theta", "K3_ic": "delta_i", "K4_bant": "delta_b"}


def _load_uk():
    spec = importlib.util.spec_from_file_location("uk", os.path.join(_here, "uretec_kontrol_karsilastirma.py"))
    uk = importlib.util.module_from_spec(spec)
    _argv = sys.argv; sys.argv = [sys.argv[0]]
    spec.loader.exec_module(uk)
    sys.argv = _argv
    return uk


# ---------------- varyant uretimi (parametreden) ----------------
def make_variant(uk, name, p, rgb, region, dist, core, ones, ang):
    if name == "T1_diffusion": return uk.color_diffusion(rgb, p)
    if name == "T2_altorn":    return uk.chroma_subsample(rgb, p)
    if name == "T3_Aprime":    return uk.neighbor_leak(rgb, region, dist, p)
    if name == "K1_global":    return uk.weighted_shift(rgb, ones, p, ang["g"])
    if name == "K2_ton":       return uk.weighted_hue(rgb, ones, p)
    if name == "K3_ic":        return uk.weighted_shift(rgb, core, p, ang["i"])
    if name == "K4_bant":      return uk.weighted_shift(rgb, uk.leak_weight(dist, ang["s_leak"]), p, ang["b"])
    raise KeyError(name)


_BRACKET = {"T1_diffusion": (0.3, 80.0), "T2_altorn": (1.0, 256.0), "T3_Aprime": (0.25, 96.0),
            "K1_global": (0.0, 0.6), "K2_ton": (0.0, math.pi), "K3_ic": (0.0, 0.6), "K4_bant": (0.0, 0.6)}


def match(uk, fn, rgb, target, zone):
    """Ikili arama; hedefe EN YAKIN MSE'li parametre (alt-ornekleme parcali-sabit). (p, tavan)."""
    lo, hi = _BRACKET_CUR
    m_hi = uk.bu.local_mse(fn(hi), rgb, zone)
    if m_hi < target:
        return hi, True
    best = (abs(m_hi - target), hi)
    for _ in range(ITERS):
        mid = (lo + hi) / 2
        m = uk.bu.local_mse(fn(mid), rgb, zone)
        best = min(best, (abs(m - target), mid))
        if m < target: lo = mid
        else: hi = mid
    return best[1], False


# ---------------- CPU isci: bir bolge icin eksik (varyant, doz) parametrelerini bul ----------------
_W = {}


def _worker_init():
    torch.set_num_threads(1)
    # isci yalnizca CPU'da parametre arar; sb modulunun import aninda yukledigi LPIPS agi (MPS) gereksiz
    # ve 6 kopyasi 16 GB'i doldurur -> import'u engelle (sb: ImportError -> LPIPS_NET=None)
    sys.modules["lpips"] = None
    _W["uk"] = _load_uk()
    _W["ds"] = _W["uk"].ev.PairedCocoDataset(_W["uk"].ev.VAL_DIR, _W["uk"].ev.IMG_SIZE, mask_dir=_W["uk"].ev.VAL_MASK_DIR)


def _worker(job):
    global _BRACKET_CUR
    key, man, todo = job          # todo: [(varyant, doz)]
    uk, ds = _W["uk"], _W["ds"]
    s = ds[man["val_idx"]]
    h, w = s["size"]; rgb, rm = s["rgb"], s["mask"]
    region, edge, band, ring, core = uk.bu.region_masks(rm, man["rid"], h, w)
    zone = region | ring
    dist = uk.outside_distance(region, h, w)
    ones = torch.ones_like(core)
    ang = {"g": man["ang_g"], "i": man["ang_i"], "b": man["ang_b"], "s_leak": man["s_leak"]}
    out = {}
    for name, doz in todo:
        target = 10 ** (-doz / 10)
        if name == "K4_bant":
            # bant agirligi o dozdaki A' s'sine baglanir (varsa bu kosuda bulunan, yoksa manifest)
            ang["s_leak"] = out.get(("T3_Aprime", doz), {}).get("p") or man.get("s_known", {}).get(f"{doz:g}") or man["s_leak"]
        _BRACKET_CUR = _BRACKET[name]
        p, tavan = match(uk, lambda q: make_variant(uk, name, q, rgb, region, dist, core, ones, ang), rgb, target, zone)
        img = make_variant(uk, name, p, rgb, region, dist, core, ones, ang)
        out[(name, doz)] = {"p": p, "tavan": tavan, "s_leak": ang["s_leak"],
                            "psnr_local": 10 * math.log10(1 / max(uk.bu.local_mse(img, rgb, zone), 1e-12))}
    return key, out


# ---------------- ana surec: SAM + metrikler ----------------
def erode(mask, radius):
    if radius == 0:
        return mask
    inv = 1.0 - mask[None, None]
    inv = F.max_pool2d(inv, (2 * radius + 1, 1), stride=1, padding=(radius, 0))
    inv = F.max_pool2d(inv, (1, 2 * radius + 1), stride=1, padding=(0, radius))
    return (1.0 - inv[0, 0]).clamp(0, 1)


def boundary_iou(p, t, d):
    bp, bt = (p - erode(p, d)).clamp(0, 1), (t - erode(t, d)).clamp(0, 1)
    return float((bp * bt).sum() / ((bp + bt) > 0).float().sum().clamp(min=1))


@torch.no_grad()
def sam_scores(uk, sam, img, coord, target, h, w):
    ev, dev = uk.ev, uk.ev.DEVICE
    emb = sam.image_encoder(ev.preprocess_for_sam(img.unsqueeze(0).to(dev), sam))
    logits = ev.predict_region_masks(sam, emb, coord.to(dev))
    pred = (logits[0, :h, :w] > 0).float()
    t = target.to(dev)[:h, :w]
    iou = float((pred * t).sum() / ((pred + t) > 0).float().sum().clamp(min=1))
    d = max(1, round(BOUNDARY_FRAC * float(np.hypot(h, w))))
    return iou, boundary_iou(pred, t, d), logits[0, :h, :w]


@torch.no_grad()
def soft_scores(logits, target, ref_logits):
    """Yumusak skorlar (egitimdeki loss'un gordugu sinyal; ikili esik yok):
    soft_iou: sigmoid(logit) ile GT bolge arasinda yumusak IoU
    ce_gt   : BCE(logit, GT bolge)  (piksel ortalamasi)
    ce_orj  : BCE(logit, orijinal goruntunun ikili tahmini) = loss'taki CE(mask1, mask2) benzeri; orijinalde kendi tahmini
    soft_iou_orj: sigmoid(logit) ile sigmoid(orijinal logit) arasinda yumusak IoU"""
    t = target.to(logits.device)[:logits.shape[0], :logits.shape[1]]
    pr, p0 = torch.sigmoid(logits), torch.sigmoid(ref_logits)
    m0 = (ref_logits > 0).float()
    return {"soft_iou": float((pr * t).sum() / (pr + t - pr * t).sum().clamp(min=1e-6)),
            "ce_gt": float(F.binary_cross_entropy_with_logits(logits, t)),
            "ce_orj": float(F.binary_cross_entropy_with_logits(logits, m0)),
            "soft_iou_orj": float((pr * p0).sum() / (pr + p0 - pr * p0).sum().clamp(min=1e-6))}


def region_cdr(uk, lg, lo, region, h, w):
    from skimage.morphology import binary_dilation, disk
    cd = uk.cd
    k = cd.CDR_K; m = k // 2
    offsets = [(dy, dx) for dy in range(-m, m + 1) for dx in range(-m, m + 1) if (dy, dx) != (0, 0)]
    cg, co = lg[m:h - m, m:w - m], lo[m:h - m, m:w - m]
    diff_cnt = np.zeros_like(cg, dtype=np.int32); same_out = np.zeros_like(cg, dtype=np.int32)
    for dy, dx in offsets:
        ng = lg[m + dy:h - m + dy, m + dx:w - m + dx]; no = lo[m + dy:h - m + dy, m + dx:w - m + dx]
        d = ng != cg; diff_cnt += d; same_out += d & (no == co)
    band = binary_dilation(region, disk(CDR_BAND)) & ~(region & ~binary_dilation(~region, disk(CDR_BAND)))
    sel = (diff_cnt > 0) & band[m:h - m, m:w - m]
    return float("nan") if sel.sum() == 0 else float(np.mean(1.0 - same_out[sel] / diff_cnt[sel]))


def save(results):
    tmp = OUT_JSON + ".tmp"
    json.dump(results, open(tmp, "w"), indent=1)
    os.replace(tmp, OUT_JSON)


def main():
    man_all = json.load(open(MANIFEST))
    man_db = float(man_all["target_db"])
    keys = sorted((k for k in man_all["uretilen"] if os.path.exists(os.path.join(PANEL_DIR, k + ".png"))),
                  key=lambda k: (man_all["uretilen"][k]["val_idx"], man_all["uretilen"][k]["rid"]))
    if N_BOLGE > 0:
        keys = keys[:N_BOLGE]
    results = json.load(open(OUT_JSON)) if os.path.exists(OUT_JSON) else {}
    dz = lambda d: f"{d:g}"
    jobs = []
    for i, k in enumerate(keys):
        m = man_all["uretilen"][k]
        r = results.get(k, {})
        todo = [(v, d) for d in DOZLAR for v in VARYANTLAR
                if "soft_iou" not in r.get("varyant", {}).get(v, {}).get(dz(d), {})]
        if "soft_iou" not in r.get("orijinal", {}) or todo or (i < N_CDR and r.get("orijinal", {}).get("cdr") is None):
            # 34 dB (manifest dozu) icin parametreler manifestten: arama yok, panel ile birebir ayni
            pre = {}
            for v, d in list(todo):
                if abs(d - man_db) < 1e-6:
                    pre[(v, d)] = {"p": m[_MAN_KEYS[v]], "tavan": m["tavan"][VARYANTLAR.index(v)], "s_leak": m["s_leak"], "psnr_local": None}
                    todo.remove((v, d))
            m = dict(m, s_known={d: rec["p"] for d, rec in r.get("varyant", {}).get("T3_Aprime", {}).items()})
            jobs.append((k, m, todo, pre, i < N_CDR))
    print(f"secili bolge {len(keys)} | dozlar {DOZLAR} | olculecek bolge {len(jobs)} | workers {N_WORKERS} | device {_load_uk().ev.DEVICE}", flush=True)
    if not jobs:
        print("eksik hucre yok, DONE"); return

    uk = _load_uk()
    ev = uk.ev
    ds = ev.PairedCocoDataset(ev.VAL_DIR, ev.IMG_SIZE, mask_dir=ev.VAL_MASK_DIR)
    sam = ev.build_sam_with_lora(); ev.set_lora_enabled(sam, False); sam.eval()

    ctx = mp.get_context("spawn")
    pool = ctx.Pool(N_WORKERS, initializer=_worker_init)
    param_iter = pool.imap(_worker, [(k, m, todo) for k, m, todo, _, _ in jobs])
    t0 = time.time()
    for n, (k, m, todo, pre, do_cdr) in enumerate(jobs, 1):
        tb = time.time()
        _, found = next(param_iter)
        params = {**pre, **found}
        s = ds[m["val_idx"]]
        h, w = s["size"]; rgb, rm = s["rgb"], s["mask"]
        region, edge, band, ring, core = uk.bu.region_masks(rm, m["rid"], h, w)
        zone = region | ring
        dist = uk.outside_distance(region, h, w)
        ones = torch.ones_like(core)
        rng = np.random.RandomState(ev.SEED + 1000 * m["val_idx"] + m["rid"])
        ys, xs = torch.where(region[:h, :w]); j = rng.randint(len(ys))
        coord = torch.tensor([[[float(xs[j]), float(ys[j])]]])
        target = region.float()
        a0, b0, ch, cw = uk.bu.crop_box(region, h, w)
        reg_np = region[:h, :w].numpy()
        lg = uk.cd._slic_ab(rgb[:, :h, :w].permute(1, 2, 0).numpy()) if do_cdr else None

        r = results.setdefault(k, {"val_idx": m["val_idx"], "rid": m["rid"], "d_gt": m["d_gt"],
                                   "prompt": [float(xs[j]), float(ys[j])], "crop": [a0, b0, ch, cw], "varyant": {}})
        iou, biou, ref_logits = sam_scores(uk, sam, rgb, coord, target, h, w)
        cdr0 = 1.0 if do_cdr else r.get("orijinal", {}).get("cdr")
        r["orijinal"] = {"iou": iou, "biou": biou, "cdr": cdr0, **soft_scores(ref_logits, target, ref_logits)}
        for (v, d), pr in params.items():
            ang = {"g": m["ang_g"], "i": m["ang_i"], "b": m["ang_b"], "s_leak": pr["s_leak"]}
            img = make_variant(uk, v, pr["p"], rgb, region, dist, core, ones, ang)
            iou, biou, lg_v = sam_scores(uk, sam, img, coord, target, h, w)
            mse = uk.bu.local_mse(img, rgb, zone)
            rec = {"p": pr["p"], "tavan": pr["tavan"], "hedef_db": d, **soft_scores(lg_v, target, ref_logits),
                   "psnr_local": None if mse == 0 else 10 * math.log10(1 / mse),
                   "iou": iou, "biou": biou,
                   "lpips": uk.sb.lpips_dist(img[:, a0:a0 + ch, b0:b0 + cw], rgb[:, a0:a0 + ch, b0:b0 + cw]),
                   "cdr": region_cdr(uk, lg, uk.cd._slic_ab(img[:, :h, :w].permute(1, 2, 0).numpy()), reg_np, h, w) if do_cdr else None}
            if v == "K4_bant": rec["s_leak"] = pr["s_leak"]
            r["varyant"].setdefault(v, {})[dz(d)] = rec
        save(results)
        el = time.time() - t0
        print(f"[{n}/{len(jobs)}] {k}  {len(params)} hucre  {time.time() - tb:.0f}s  toplam {el / 60:.1f}dk  kalan ~{el / n * (len(jobs) - n) / 60:.0f}dk", flush=True)
    pool.close(); pool.join()
    print("DONE —", OUT_JSON)


if __name__ == "__main__":
    main()
