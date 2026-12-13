"""Adim B1 + B2 (rapor maddeleri 10 ve 11): SAM kosar, MPS.
B1 — halka POZITIF KONTROL doz merdiveninde (ayni 50 bolge, ayni prompt, ayni yerel-PSNR eslemesi, 42→26 dB):
     halka_yerel : secili bolgenin ortalama chroma'si sinirin disina r px SERT dolgu (Deney B operatorunun tek-bolge hali)
     halka_global: Deney B operatorunun kendisi (sb.synth_bleed, tum bolgeler, tamsayi r), yerel PSNR'a eslenmis
     Soru: Deney B ile doz merdiveni neden celisti — uyaran mi, protokol mu? Halka bu protokolde de dusuyorsa → uyaran.
B2 — kriter (4): gercek hata yonunde interpolasyon, chroma(α) = (1−α)·GT + α·baseline U-Net (Deney C), Y = GT,
     α ∈ {0.25, 0.5, 0.75, 1}; tum 458 bolge.
Girdi (salt okuma): meeting5/duyarlilik_secicilik_v2/bolge_olcum_sonuc.json (bolge, prompt, orijinal skor),
     bolge_olcum.py / uretec_kontrol_karsilastirma.py / gradyan_birim_testi.py fonksiyonlari, checkpoints/unet_baseline.pth
Ara kayit: cikti/b1_<mod>.partial.json (yalniz bu scriptin kendi dosyasi). Son cikti: cikti/b1_<mod>.json (+ .md istatistik).
Kullanim: python3 b1_halka_interp.py halka [N_BOLGE=50]  |  python3 b1_halka_interp.py interp [N_BOLGE=0(hepsi)]
"""
import importlib.util, json, math, os, sys, time
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import numpy as np, torch, torch.nn.functional as F

_an = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _an)
from guvenli import KOK, DS2, CIKTI, yaz, oku_json

MOD = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else (50 if MOD == "halka" else 0)
assert MOD in ("halka", "interp")
DOZ = [42.0, 38.0, 34.0, 30.0, 26.0]; ALPHA = [0.25, 0.5, 0.75, 1.0]
TEST = os.environ.get("B1_TEST")  # deneme: ara kayit scratchpad'e, son cikti yazilmaz
PART = os.path.join(TEST, f"b1_{MOD}.partial.json") if TEST else os.path.join(CIKTI, f"b1_{MOD}.partial.json")


def _load(name, path, argv=None):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec)
    a = sys.argv; sys.argv = argv or [a[0]]; spec.loader.exec_module(m); sys.argv = a; return m


bo = _load("bo", os.path.join(DS2, "bolge_olcum.py"))
uk = bo._load_uk(); ev, sb, bu = uk.ev, uk.sb, uk.bu; DEV = ev.DEVICE


def halka_yerel(rgb, region, dist, r):
    y, cb, cr = sb.rgb_to_ycbcr(rgb); m = (dist > 0) & (dist <= r)
    cb2, cr2 = cb.clone(), cr.clone(); cb2[m] = cb[region].mean(); cr2[m] = cr[region].mean()
    return sb.ycbcr_to_rgb(y, cb2, cr2).clamp(0, 1)


def halka_global(rgb_d, rm_d, r):
    return sb.synth_bleed(rgb_d, rm_d, int(r)).clamp(0, 1).cpu()


def esle(fn, rgb, zone, target, lo, hi, tamsayi):
    """yerel MSE hedefe en yakin r (MSE r ile artan). (r, tavan)."""
    if bu.local_mse(fn(hi), rgb, zone) < target: return hi, True
    best = None
    for _ in range(16):
        mid = (lo + hi) // 2 if tamsayi else (lo + hi) / 2
        if tamsayi and mid in (lo, hi): break
        m = bu.local_mse(fn(mid), rgb, zone); e = abs(m - target)
        if best is None or e < best[0]: best = (e, mid)
        if m < target: lo = mid
        else: hi = mid
    for c in ((lo, hi) if tamsayi else ()):
        e = abs(bu.local_mse(fn(c), rgb, zone) - target)
        if best is None or e < best[0]: best = (e, c)
    return best[1], False


def main():
    R = oku_json(os.path.join(DS2, "bolge_olcum_sonuc.json"))
    keys = [k for k, r in R.items() if all(f"{d:g}" in r["varyant"].get("T1_diffusion", {}) for d in DOZ)] if MOD == "halka" \
        else sorted(R, key=lambda k: (R[k]["val_idx"], R[k]["rid"]))
    if N > 0: keys = keys[:N]
    res = oku_json(PART) if os.path.exists(PART) else {}
    ds = ev.PairedCocoDataset(ev.VAL_DIR, ev.IMG_SIZE, mask_dir=ev.VAL_MASK_DIR)
    sam = ev.build_sam_with_lora(); ev.set_lora_enabled(sam, False); sam.eval()
    if MOD == "interp":
        gt = _load("gt", os.path.join(KOK, "meeting2", "soru2a_loss_differentiable", "gradyan_birim_testi.py"))
        unet = gt.UNet().to(DEV); unet.load_state_dict(torch.load(os.path.join(ev.CKPT_DIR, "unet_baseline.pth"), map_location=DEV)); unet.eval()
        base_cache = {}
    print(f"mod {MOD} | bolge {len(keys)} | kayitli {len(res)} | device {DEV}", flush=True); t0 = time.time()
    todo = [k for k in keys if k not in res]
    for n, k in enumerate(todo, 1):
        r0 = R[k]; s = ds[r0["val_idx"]]; h, w = s["size"]; rgb, rm = s["rgb"], s["mask"]
        region, edge, band, ring, core = bu.region_masks(rm, r0["rid"], h, w); zone = region | ring
        coord = torch.tensor([[r0["prompt"]]]); target = region.float()
        a0, b0, ch, cw = r0["crop"]
        iou0, biou0, _ = bo.sam_scores(uk, sam, rgb, coord, target, h, w)
        rec = {"val_idx": r0["val_idx"], "rid": r0["rid"], "orijinal": {"iou": iou0, "biou": biou0},
               "kayittaki_orijinal_iou": r0["orijinal"]["iou"], "varyant": {}}

        def olc(img):
            iou, biou, _ = bo.sam_scores(uk, sam, img, coord, target, h, w); mse = bu.local_mse(img, rgb, zone)
            return {"iou": iou, "biou": biou, "psnr_local": None if mse == 0 else 10 * math.log10(1 / mse),
                    "lpips": sb.lpips_dist(img[:, a0:a0 + ch, b0:b0 + cw], rgb[:, a0:a0 + ch, b0:b0 + cw])}

        if MOD == "halka":
            dist = uk.outside_distance(region, h, w); rgb_d, rm_d = rgb.to(DEV), rm.to(DEV)
            gen = {"halka_yerel": (lambda q: halka_yerel(rgb, region, dist, q), 0.5, 96.0, False),
                   "halka_global": (lambda q: halka_global(rgb_d, rm_d, q), 1, 96, True)}
            for v, (fn, lo, hi, ti) in gen.items():
                for d in DOZ:
                    p, tavan = esle(fn, rgb, zone, 10 ** (-d / 10), lo, hi, ti)
                    rec["varyant"].setdefault(v, {})[f"{d:g}"] = {"p": float(p), "tavan": tavan, **olc(fn(p))}
        else:
            vi = r0["val_idx"]
            if vi not in base_cache:
                base_cache.clear()
                with torch.no_grad():
                    g256 = F.interpolate(s["gray"].unsqueeze(0), (256, 256), mode="bilinear", align_corners=False).to(DEV)
                    out = gt.ycbcr_to_rgb(g256[:, :1], unet(g256[:, :1]))
                    base_cache[vi] = F.interpolate(out, (ev.IMG_SIZE, ev.IMG_SIZE), mode="bilinear", align_corners=False)[0].cpu()
            base = base_cache[vi]; y, cb, cr = sb.rgb_to_ycbcr(rgb); _, cbb, crb = sb.rgb_to_ycbcr(base)
            for a in ALPHA:
                img = sb.ycbcr_to_rgb(y, (1 - a) * cb + a * cbb, (1 - a) * cr + a * crb).clamp(0, 1)
                rec["varyant"].setdefault("interp", {})[f"{a:g}"] = olc(img)
        res[k] = rec
        tmp = PART + ".tmp"; json.dump(res, open(tmp, "w")); os.replace(tmp, PART)  # yalniz kendi ara dosyasi
        el = time.time() - t0
        print(f"[{n}/{len(todo)}] {k} {time.time()-t0 - (el - (el/n)):.0f}s  toplam {el/60:.1f}dk  kalan ~{el/n*(len(todo)-n)/60:.0f}dk", flush=True)
    if TEST: print(json.dumps(res)[:3000])
    else: yaz(f"b1_{MOD}.json", res)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
