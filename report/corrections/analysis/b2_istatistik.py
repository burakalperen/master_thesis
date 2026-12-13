"""Adim B istatistik: b1_halka.json + b1_interp.json (+ karsilastirma icin mevcut doz merdiveni kaydi, salt okuma).
Halka: hedef doz yerine OLCULEN yerel PSNR da raporlanir (halka ayrik piksel adimli, 42 dB'ye inemeyebilir).
Cikti: output/b2_halka_ozet.md, output/b2_interp_ozet.md (hangi girdi varsa)
"""
import os, sys
import numpy as np
from scipy.stats import spearmanr, wilcoxon
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from guvenli import CIKTI, DS2, yaz, oku_json

rng = np.random.RandomState(0)
DOZ = ["42", "38", "34", "30", "26"]; dnum = np.array([42, 38, 34, 30, 26.])


def ci(x):
    x = np.asarray(x, float); bs = x[rng.randint(0, len(x), (5000, len(x)))].mean(1)
    return np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def fmt(x):
    lo, hi = ci(x); return f"{'**' if (lo > 0 or hi < 0) else ''}{np.mean(x):+.3f} [{lo:+.3f}, {hi:+.3f}]"


def halka():
    H = oku_json(os.path.join(CIKTI, "b1_halka.json")); R = oku_json(os.path.join(DS2, "bolge_olcum_sonuc.json"))
    keys = list(H)
    chk = np.max([abs(H[k]["orijinal"]["iou"] - H[k]["kayittaki_orijinal_iou"]) for k in keys])
    L = [f"# B1 — Halka pozitif kontrolü, doz merdiveni protokolünde ({len(keys)} bölge)", "",
         f"Tekrar üretim kontrolü: orijinal IoU kayıtla en büyük fark {chk:.2e} (aynı bölge, aynı prompt, aynı SAM).", ""]
    for met, ad in (("iou", "SC (bölge IoU)"), ("biou", "Boundary-IoU")):
        L += [f"## {ad}: varyant × hedef doz ortalaması", "",
              "| varyant | orijinal | " + " | ".join(f"{d} dB" for d in DOZ) + " | 26 dB − orijinal [%95 GA] | medyan | düşen % | ort ρ (>0 beklenen) | tavan |",
              "|---|---|" + "---|" * (len(DOZ) + 5)]
        rows = [("halka_yerel", "halka (yerel, sert)", H), ("halka_global", "halka (Deney B operatörü)", H)] + \
               [(v, a, R) for v, a in (("T1_diffusion", "diffusion"), ("T2_altorn", "alt-örnekleme"), ("T3_Aprime", "A′ sızıntı"), ("K4_bant", "bant kaydırma (kontrol)"))]
        for v, a, src in rows:
            arr, o, tv = [], [], 0
            for k in keys:
                rv = src[k]["varyant"].get(v, {})
                if all(d in rv for d in DOZ):
                    arr.append([rv[d][met] for d in DOZ]); o.append(src[k]["orijinal"][met]); tv += any(rv[d]["tavan"] for d in DOZ)
            arr, o = np.array(arr), np.array(o); dd = arr[:, -1] - o
            rh = [spearmanr(dnum, x).correlation for x in arr if np.std(x) > 0]
            L.append(f"| {a} | {o.mean():.3f} | " + " | ".join(f"{x:.3f}" for x in arr.mean(0)) +
                     f" | {fmt(dd)} | {np.median(dd):+.4f} | {np.mean(dd < 0)*100:.0f} | {np.nanmean(rh):+.2f} | {tv} |")
        L.append("")
    L += ["## Gerçekleşen yerel PSNR (hedef dozlarda ortalama, dB)", "", "| varyant | " + " | ".join(DOZ) + " |", "|---|" + "---|" * len(DOZ)]
    for v in ("halka_yerel", "halka_global"):
        L.append(f"| {v} | " + " | ".join(f"{np.mean([min(H[k]['varyant'][v][d]['psnr_local'] or 99, 99) for k in keys]):.1f}" for d in DOZ) + " |")
    # ayni gerceklesen PSNR'da kiyas: 26 dB hedefinde halka vs A' (eslenmis cift)
    L += ["", "## Eşleşmiş kıyas (26 dB hedef): halka − A′ sızıntı, bölge başına", ""]
    for v in ("halka_yerel", "halka_global"):
        x = [H[k]["varyant"][v]["26"]["iou"] - R[k]["varyant"]["T3_Aprime"]["26"]["iou"] for k in keys]
        L.append(f"- {v} − A′ (SC): {fmt(x)}; Wilcoxon p = {wilcoxon(x).pvalue:.1e}")
    yaz("b2_halka_ozet.md", "\n".join(L) + "\n")


def interp():
    I = oku_json(os.path.join(CIKTI, "b1_interp.json")); keys = list(I); A = ["0.25", "0.5", "0.75", "1"]
    L = [f"# B2 — Kriter (4): gerçek hata yönünde interpolasyon ({len(keys)} bölge; GT chroma → Deney C baseline chroma, Y = GT)", "",
         "| metrik | α=0 (orijinal) | " + " | ".join(f"α={a}" for a in A) + " | α=1 − orijinal [%95 GA] | kesin monoton % (α 0→1) | ort ρ(α, skor) (<0 beklenen) |",
         "|---|---|" + "---|" * (len(A) + 3)]
    for met in ("iou", "biou"):
        arr = np.array([[I[k]["orijinal"][met]] + [I[k]["varyant"]["interp"][a][met] for a in A] for k in keys])
        mono = np.mean([np.all(np.diff(x) < 0) for x in arr]) * 100
        rh = [spearmanr([0, .25, .5, .75, 1], x).correlation for x in arr if np.std(x) > 0]
        L.append(f"| {met} | " + " | ".join(f"{x:.3f}" for x in arr.mean(0)) + f" | {fmt(arr[:, -1] - arr[:, 0])} | {mono:.0f} | {np.nanmean(rh):+.2f} |")
    ps = np.array([[I[k]["varyant"]["interp"][a]["psnr_local"] or np.nan for a in A] for k in keys])
    lp = np.array([[I[k]["varyant"]["interp"][a]["lpips"] for a in A] for k in keys])
    L += ["", "| | " + " | ".join(f"α={a}" for a in A) + " |", "|---|" + "---|" * len(A),
          "| yerel PSNR (dB) | " + " | ".join(f"{x:.1f}" for x in np.nanmean(ps, 0)) + " |",
          "| LPIPS | " + " | ".join(f"{x:.3f}" for x in lp.mean(0)) + " |", "",
          "Rastgele sıra altında 5 noktada kesin monoton düşüş olasılığı %0.83. Kriter (4): ortalama SC α ile monoton düşer."]
    yaz("b2_interp_ozet.md", "\n".join(L) + "\n")


if __name__ == "__main__":
    for ad, md, fn in (("b1_halka.json", "b2_halka_ozet.md", halka), ("b1_interp.json", "b2_interp_ozet.md", interp)):
        if os.path.exists(os.path.join(CIKTI, md)): print("zaten var, atlandi:", md)
        elif os.path.exists(os.path.join(CIKTI, ad)): fn()
        else: print("girdi yok, atlandi:", ad)
