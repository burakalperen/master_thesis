"""Luminans katmanlama (06.12.2026): metrik yumusak taşmayi 'luminans sinirli' bolgelerde mi gormuyor?
Doz merdiveni kaydindaki (bolge_olcum_sonuc.json) her bolge icin sinir bandinda luminans kontrasti
(|Y_ic - Y_dis|, 7x7 yerel ortalama, kenar piksellerinde) ve chroma kontrasti (||CbCr_ic - CbCr_dis||)
hesaplanir; bolgeler luminans kontrastina (ve chroma/luminans oranina) gore katmanlanir, mevcut skorlar
(SAM yok, yeniden uretim yok) katman icinde yeniden okunur.
  (a) 34 dB tek doz, n=458: ceyrekler; Δ(doz − orijinal) IoU/bIoU, bootstrap GA, dusen bolge %.
  (b) 5 doz, n=50: medyan bolmesi; varyant x doz ortalamasi + Spearman.
Kullanim: python3 luminans_katman.py      Cikti: luminans_katman_ozet.md, luminans_katman_sonuc.json
"""
import importlib.util, json, os, sys
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

_here = os.path.dirname(os.path.abspath(__file__))
sys.modules["lpips"] = None
spec = importlib.util.spec_from_file_location("bo", os.path.join(_here, "bolge_olcum.py"))
bo = importlib.util.module_from_spec(spec); _argv = sys.argv; sys.argv = [sys.argv[0]]; spec.loader.exec_module(bo); sys.argv = _argv
uk = bo._load_uk(); ev = uk.ev
TASMA = ["T1_diffusion", "T2_altorn", "T3_Aprime"]; KONTROL = ["K1_global", "K2_ton", "K3_ic", "K4_bant"]
AD = {"T1_diffusion": "diffusion", "T2_altorn": "alt-örn.", "T3_Aprime": "A′ sızıntı",
      "K1_global": "global kayma", "K2_ton": "ton dönd.", "K3_ic": "iç-bölge", "K4_bant": "bant kayd."}
DOZLAR = ["42", "38", "34", "30", "26"]
rng = np.random.RandomState(0)


def _box(x, r=3):
    return F.avg_pool2d(x[None, None], 2 * r + 1, stride=1, padding=r)[0, 0]


def sinir_kontrast(rgb, region, edge, h, w):
    """rgb (3,S,S) [0,1]; region/edge bool. Kenar piksellerinde ic/dis yerel ortalama farki."""
    r, g, b = rgb[0], rgb[1], rgb[2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = (b - y) * 0.564; cr = (r - y) * 0.713
    reg = region.float(); out = 1.0 - reg
    def loc(ch, m):   # m icindeki yerel ortalama
        return _box(ch * m) / _box(m).clamp(min=1e-6)
    e = edge.clone(); e[h:, :] = False; e[:, w:] = False
    # kenar pikseli bolgenin icinde; dis ortalama icin 1 px disari (dilate) kullanmak yerine box filtre yeter
    dy = (loc(y, reg) - loc(y, out)).abs()[e]
    dc = torch.sqrt((loc(cb, reg) - loc(cb, out)) ** 2 + (loc(cr, reg) - loc(cr, out)) ** 2)[e]
    return float(dy.mean()), float(dc.mean())


def boot_ci(dd):
    dd = np.asarray(dd, float); dd = dd[~np.isnan(dd)]
    if len(dd) < 3: return np.nan, np.nan, np.nan, 0
    bs = [rng.choice(dd, len(dd)).mean() for _ in range(2000)]
    return dd.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), len(dd)


def main():
    R = json.load(open(bo.OUT_JSON))
    ds = ev.PairedCocoDataset(ev.VAL_DIR, ev.IMG_SIZE, mask_dir=ev.VAL_MASK_DIR)
    cache_p = os.path.join(_here, "luminans_katman_sonuc.json")
    K = json.load(open(cache_p)) if os.path.exists(cache_p) else {}
    for n, (k, r) in enumerate(R.items(), 1):
        if k in K: continue
        s = ds[r["val_idx"]]; h, w = s["size"]
        region, edge, band, ring, core = uk.bu.region_masks(s["mask"], r["rid"], h, w)
        ly, lc = sinir_kontrast(s["rgb"], region, edge, h, w)
        K[k] = {"lum": ly, "chr": lc, "oran": lc / (ly + 1e-3), "alan": int(region[:h, :w].sum())}
        if n % 50 == 0: print(f"[{n}/{len(R)}] kontrast", flush=True); json.dump(K, open(cache_p, "w"))
    json.dump(K, open(cache_p, "w"))
    keys = list(R.keys()); lum = np.array([K[k]["lum"] for k in keys]); oran = np.array([K[k]["oran"] for k in keys])
    L = ["# Luminans katmanlama — metrik yumuşak taşmayı luminans sınırlı bölgelerde mi görmüyor? (06.12.2026)", "",
         f"n={len(keys)} bölge. Sınır luminans kontrastı |Y_iç−Y_dış| (kenar pikselleri, 7×7 yerel ort.): "
         f"medyan {np.median(lum):.3f}, çeyrekler {np.percentile(lum,25):.3f} / {np.percentile(lum,75):.3f}. "
         f"Chroma kontrastı medyan {np.median([K[k]['chr'] for k in keys]):.3f}; chroma/luminans oranı medyan {np.median(oran):.2f}.", ""]

    def delta(k, v, doz, m):
        rec = R[k]["varyant"].get(v, {}).get(doz); o = R[k]["orijinal"].get(m)
        if rec is None or rec.get(m) is None or o is None or rec.get("tavan"): return np.nan
        return float(rec[m]) - float(o)

    # (a) 34 dB, ceyrekler
    for ad, deger, etik in (("luminans kontrastı", lum, "Q1 = en düşük luminans kontrastı (eş-luminanslı sınırlar)"),
                            ("chroma/luminans oranı", oran, "Q4 = sınırı en çok rengin tanımladığı bölgeler")):
        q = np.percentile(deger, [25, 50, 75]); kat = np.digitize(deger, q)   # 0..3
        L += [f"## (a) 34 dB tek doz, {ad} çeyrekleri — {etik}", "",
              "| metrik | varyant | Q1 Δ [%95 GA] (düşen %) | Q2 | Q3 | Q4 Δ [%95 GA] (düşen %) | Q1−Q4 |", "|---|---|---|---|---|---|---|"]
        for m, mn in (("iou", "SC"), ("biou", "bIoU")):
            for v in TASMA + ["K4_bant", "K1_global"]:
                cells = []; means = []
                for qi in range(4):
                    dd = np.array([delta(k, v, "34", m) for k, c in zip(keys, kat) if c == qi])
                    mu, lo, hi, n = boot_ci(dd); means.append(mu)
                    dus = 100 * np.nanmean(dd < 0) if n else np.nan
                    cells.append(f"{mu:+.3f} [{lo:+.3f}, {hi:+.3f}] ({dus:.0f}%, n={n})" if qi in (0, 3) else f"{mu:+.3f}")
                L.append(f"| {mn} | {AD[v]} | " + " | ".join(cells) + f" | {means[0]-means[3]:+.3f} |")
        L.append("")
    # kontrastla surekli iliski
    L += ["### Δ(34 dB) ile sınır kontrastının Spearman korelasyonu (bölge düzeyi)", "", "| metrik | varyant | ρ(luminans) | ρ(chroma/lum oranı) | n |", "|---|---|---|---|---|"]
    for m, mn in (("iou", "SC"), ("biou", "bIoU")):
        for v in TASMA + ["K4_bant"]:
            dd = np.array([delta(k, v, "34", m) for k in keys]); ok = ~np.isnan(dd)
            L.append(f"| {mn} | {AD[v]} | {spearmanr(lum[ok], dd[ok]).correlation:+.2f} | {spearmanr(oran[ok], dd[ok]).correlation:+.2f} | {ok.sum()} |")
    L.append("")
    # (b) 5 doz, medyan bolmesi
    full = [k for k in keys if all(len(R[k]["varyant"].get(v, {})) >= 5 for v in TASMA + KONTROL)]
    lf = np.array([K[k]["lum"] for k in full]); med = np.median(lf)
    L += [f"## (b) 5 doz, n={len(full)} bölge, luminans kontrastı medyan bölmesi (medyan {med:.3f})", ""]
    for m, mn in (("iou", "SC"), ("biou", "bIoU")):
        for lab, sel in (("düşük luminans kontrastı", lf < med), ("yüksek luminans kontrastı", lf >= med)):
            ks = [k for k, s_ in zip(full, sel) if s_]
            L += [f"### {mn} — {lab} (n={len(ks)})", "", "| varyant | orijinal | " + " | ".join(d + " dB" for d in DOZLAR) + " | Δ26 [%95 GA] | kesin monoton % | Spearman ρ |", "|---|" + "---|" * (len(DOZLAR) + 4)]
            for v in TASMA + KONTROL:
                o = np.array([float(R[k]["orijinal"][m]) for k in ks])
                cols = []; per = []
                for k in ks:
                    per.append([float(R[k]["varyant"][v][d][m]) if R[k]["varyant"][v].get(d, {}).get(m) is not None else np.nan for d in DOZLAR])
                per = np.array(per)
                mono = np.mean([np.all(np.diff(np.concatenate([[oo], row])) < 0) for oo, row in zip(o, per) if not np.isnan(row).any()]) * 100
                rhos = [spearmanr(np.arange(6), np.concatenate([[oo], row])).correlation for oo, row in zip(o, per) if not np.isnan(row).any()]
                mu, lo, hi, n = boot_ci(per[:, -1] - o)
                L.append(f"| {AD[v]} | {o.mean():.3f} | " + " | ".join(f"{np.nanmean(per[:, j]):.3f}" for j in range(5)) +
                         f" | {mu:+.3f} [{lo:+.3f}, {hi:+.3f}] | {mono:.0f} | {np.nanmean(rhos):+.2f} |")
            L.append("")
    open(os.path.join(_here, "luminans_katman_ozet.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
