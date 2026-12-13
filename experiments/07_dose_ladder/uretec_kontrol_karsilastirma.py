"""Nihai set (README 'Ureteç ve kontrol seti karari'): 3 tasma + 4 kontrol, ayni bolgede, esit yerel PSNR.
Inceleme icin (olcum yok). experiments/05_metric_validation_v2/uretec_karsilastirma.py formati, iki satir:
  ust : GT+kontur | 1 color diffusion (global) | 2 chroma alt-ornekleme (global) | 3 A' komsu-renk sizintisi (bolge rengi disari, exp(-d/s))
  alt : K1 global kayma | K2 ton dondurme (global) | K3 ic-bolge kaymasi | K4 bant kaydirma (A' ile ayni agirlik haritasi)
Doz: tum varyantlar bolge+halka icinde hedef PSNR'a (TARGET_DB) ikili aramayla eslenir; ulasamayan '(tavan)'.
Aday secim akisi (gozle eleme):
  1) python3 ... N_URET [TARGET_DB=34]  -> val indekslerini sirayla gezer, goruntu basina en iyi 1 bolge
     (d_gt en yuksek), N_URET yeni panel uretir; her uretilen anahtar manifest'e yazilir, son indeks saklanir.
  2) Kullanici begenmedigi PNG'leri SILER. Manifest'te kayit kaldigi icin tekrar uretilmez.
  3) Klasorde kalan < hedef ise ayni komut eksik kadar N_URET ile kaldigi indeksten devam eder.
  Olcum script'i klasordeki PNG adlarindan (val_idx, rid) okur.
Kullanim: python3 experiments/07_dose_ladder/uretec_kontrol_karsilastirma.py [N_URET=5] [TARGET_DB=34]
Cikti:    experiments/07_dose_ladder/uretec_kontrol_karsilastirma/valXXXX_rYY.png
          experiments/07_dose_ladder/uretec_kontrol_karsilastirma_manifest.json
"""
import json
import importlib.util, math, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt

_here = os.path.dirname(os.path.abspath(__file__))
_ARGV = list(sys.argv)
sys.argv = [sys.argv[0], "100", "32", "12"]
spec = importlib.util.spec_from_file_location("bu", os.path.join(_here, "..", "..", "experiments", "05_metric_validation_v2", "bolge_secim_uret.py"))
bu = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bu)
sb, cd, ev = bu.sb, bu.cd, bu.ev
N_URET = int(_ARGV[1]) if len(_ARGV) > 1 else 5
TARGET_DB = float(_ARGV[2]) if len(_ARGV) > 2 else 34.0
OUT_DIR = os.path.join(_here, "uretec_kontrol_karsilastirma")
MANIFEST = os.path.join(_here, "uretec_kontrol_karsilastirma_manifest.json")


def kalanlar():
    return sorted(f[:-4] for f in os.listdir(OUT_DIR) if f.endswith(".png"))


def clamp(x):
    return x.clamp(0, 1)


def gauss_blur(x, sigma):
    r = max(1, int(3 * sigma))
    k = torch.exp(-torch.arange(-r, r + 1).float() ** 2 / (2 * sigma ** 2))
    k = (k / k.sum())[None, None]
    x = F.pad(x[None, None], (r, r, r, r), mode="reflect")
    x = F.conv2d(x, k[:, :, None, :])
    return F.conv2d(x, k[:, :, :, None])[0, 0]


def color_diffusion(rgb, sigma):
    y, cb, cr = sb.rgb_to_ycbcr(rgb)
    return clamp(sb.ycbcr_to_rgb(y, gauss_blur(cb, sigma), gauss_blur(cr, sigma)))


def chroma_subsample(rgb, factor):
    return clamp(cd.chroma_subsample(rgb, float(factor)))


def outside_distance(region, h, w):
    """Bolge disindaki her piksel icin bolgeye uzaklik (px); bolge ici ve padding = 0."""
    r = region[:h, :w].numpy()
    d = np.zeros(region.shape, dtype=np.float32)
    d[:h, :w] = distance_transform_edt(~r)
    return torch.from_numpy(d)


def leak_weight(dist, s):
    return torch.where(dist > 0, torch.exp(-dist / s), torch.zeros_like(dist))


def neighbor_leak(rgb, region, dist, s):
    """A': bolgenin ortalama chroma'si sinirin disina exp(-d/s) agirligiyla karisir (yumusak aktarim)."""
    y, cb, cr = sb.rgb_to_ycbcr(rgb)
    wgt = leak_weight(dist, s)
    mcb, mcr = cb[region].mean(), cr[region].mean()
    return clamp(sb.ycbcr_to_rgb(y, cb + (mcb - cb) * wgt, cr + (mcr - cr) * wgt))


def weighted_shift(rgb, wgt, delta, angle):
    return clamp(bu.core_shift(rgb, wgt, delta, angle))


def weighted_hue(rgb, wgt, theta):
    return clamp(bu.core_hue(rgb, wgt, theta))


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    dataset = ev.PairedCocoDataset(ev.VAL_DIR, ev.IMG_SIZE, mask_dir=ev.VAL_MASK_DIR)
    target = 10 ** (-TARGET_DB / 10)
    man = json.load(open(MANIFEST)) if os.path.exists(MANIFEST) else {"target_db": TARGET_DB, "son_idx": 0, "uretilen": {}}
    if man["target_db"] != TARGET_DB:
        raise SystemExit(f"manifest {man['target_db']} dB ile uretilmis; ayni dozla devam et veya klasoru/manifesti sil")
    print(f"baslangic: klasorde {len(kalanlar())} panel, manifestte {len(man['uretilen'])} uretilen, son_idx={man['son_idx']}", flush=True)
    done, idx = 0, man["son_idx"]
    while done < N_URET and idx < len(dataset):
        s = dataset[idx]; idx += 1
        h, w = s["size"]; rgb, rm = s["rgb"], s["mask"]
        _, cb, cr = sb.rgb_to_ycbcr(rgb); ab = torch.stack([cb, cr])
        best = None
        for rid in torch.unique(rm):
            rid = int(rid)
            if rid <= 0: continue
            region, edge, band, ring, core = bu.region_masks(rm, rid, h, w)
            if int(region[:h, :w].sum()) < bu.MIN_AREA or int(edge[:h, :w].sum()) < bu.MIN_BOUNDARY or ring.sum() == 0 or (core > 0.5).sum() < bu.MIN_CORE:
                continue
            d_gt = float((ab[:, region].mean(1) - ab[:, ring].mean(1)).norm() * 255)
            if d_gt >= bu.DGT_MIN and (best is None or d_gt > best[0]):
                best = (d_gt, rid)
        if best is None:
            print(f"  val #{idx-1}: aday yok"); continue
        d_gt, rid = best
        key = f"val{idx-1:04d}_r{rid:02d}"
        if key in man["uretilen"]:
            print(f"  {key}: manifestte var, atlandi"); continue
        region, edge, band, ring, core = bu.region_masks(rm, rid, h, w)
        zone = region | ring
        dist = outside_distance(region, h, w)
        ones = torch.ones_like(core)
        rng = np.random.RandomState(ev.SEED + 1000 * (idx - 1) + rid)
        ang_g, ang_i, ang_b = rng.uniform(0, 2 * math.pi, 3)
        def mp(fn, lo, hi, iters=18):
            """Ikili arama; MSE(p) parcali-sabit olabilir (alt-ornekleme), bu yuzden hedefe EN YAKIN p dondurulur."""
            if bu.local_mse(fn(hi), rgb, zone) < target:
                return hi, True
            best = (abs(bu.local_mse(fn(hi), rgb, zone) - target), hi)
            for _ in range(iters):
                mid = (lo + hi) / 2
                m = bu.local_mse(fn(mid), rgb, zone)
                best = min(best, (abs(m - target), mid))
                if m < target: lo = mid
                else: hi = mid
            return best[1], False

        sig, t1 = mp(lambda p: color_diffusion(rgb, p), 0.3, 80.0)
        fac, t2 = mp(lambda p: chroma_subsample(rgb, p), 1.0, 256.0)
        ls, t3 = mp(lambda p: neighbor_leak(rgb, region, dist, p), 0.25, 96.0)
        wb = leak_weight(dist, ls)
        dg, t4 = mp(lambda p: weighted_shift(rgb, ones, p, ang_g), 0.0, 0.6)
        th, t5 = mp(lambda p: weighted_hue(rgb, ones, p), 0.0, math.pi)
        di, t6 = mp(lambda p: weighted_shift(rgb, core, p, ang_i), 0.0, 0.6)
        db, t7 = mp(lambda p: weighted_shift(rgb, wb, p, ang_b), 0.0, 0.6)

        ps = lambda v: 10 * math.log10(1 / max(bu.local_mse(v, rgb, zone), 1e-12))
        tv = lambda t: " (tavan)" if t else ""
        top = [("GT (beyaz: bölge sınırı)", rgb, True),
               (f"T1 color diffusion σ={sig:.1f}{tv(t1)} · {ps(color_diffusion(rgb, sig)):.1f} dB", color_diffusion(rgb, sig), False),
               (f"T2 alt-örnekleme global ×{fac:.1f}{tv(t2)} · {ps(chroma_subsample(rgb, fac)):.1f} dB", chroma_subsample(rgb, fac), False),
               (f"T3 A′ komşu sızıntı s={ls:.1f}px{tv(t3)} · {ps(neighbor_leak(rgb, region, dist, ls)):.1f} dB", neighbor_leak(rgb, region, dist, ls), False)]
        bot = [(f"K1 global kayma δ={dg:.3f}{tv(t4)} · {ps(weighted_shift(rgb, ones, dg, ang_g)):.1f} dB", weighted_shift(rgb, ones, dg, ang_g), False),
               (f"K2 ton döndürme {math.degrees(th):.0f}°{tv(t5)} · {ps(weighted_hue(rgb, ones, th)):.1f} dB", weighted_hue(rgb, ones, th), False),
               (f"K3 iç-bölge kayma δ={di:.3f}{tv(t6)} · {ps(weighted_shift(rgb, core, di, ang_i)):.1f} dB", weighted_shift(rgb, core, di, ang_i), False),
               (f"K4 bant kaydırma δ={db:.3f} s={ls:.1f}{tv(t7)} · {ps(weighted_shift(rgb, wb, db, ang_b)):.1f} dB", weighted_shift(rgb, wb, db, ang_b), False)]
        a0, b0, ch, cw = bu.crop_box(region, h, w)
        fig, axes = plt.subplots(2, 4, figsize=(4.2 * 4, 4.6 * 2))
        for ax, (name, img, contour) in zip(axes.flat, top + bot):
            crop = img[:, a0:a0 + ch, b0:b0 + cw].permute(1, 2, 0).numpy()
            ax.imshow(np.clip(crop, 0, 1))
            if contour:
                ax.contour(region[a0:a0 + ch, b0:b0 + cw].numpy(), levels=[0.5], colors="white", linewidths=1.0)
            ax.set_title(name, fontsize=9); ax.axis("off")
        fig.suptitle(f"{key} — GT bölge–çevre renk farkı {d_gt:.0f} · hedef {TARGET_DB:.0f} dB bölge+halka içinde · üst: taşma, alt: kontrol", fontsize=10)
        plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, key + ".png"), dpi=100, bbox_inches="tight"); plt.close(fig)
        man["uretilen"][key] = {"val_idx": idx - 1, "rid": rid, "d_gt": round(d_gt, 2),
                                "sigma": sig, "factor": fac, "s_leak": ls, "delta_g": dg, "theta": th,
                                "delta_i": di, "delta_b": db, "ang_g": ang_g, "ang_i": ang_i, "ang_b": ang_b,
                                "tavan": [t1, t2, t3, t4, t5, t6, t7]}
        man["son_idx"] = idx
        json.dump(man, open(MANIFEST, "w"), indent=1)
        done += 1
        print(f"  {key} uretildi  sigma={sig:.1f} fac={fac:.1f} s={ls:.1f} tavan={[t1,t2,t3,t4,t5,t6,t7]}", flush=True)
    man["son_idx"] = idx
    json.dump(man, open(MANIFEST, "w"), indent=1)
    k = kalanlar(); u = len(man["uretilen"])
    print(f"DONE — bu kosuda {done} uretildi; klasorde kalan {len(k)}, toplam uretilen {u}, silinen {u - len(k)}, son_idx={idx}")


if __name__ == "__main__":
    main()
