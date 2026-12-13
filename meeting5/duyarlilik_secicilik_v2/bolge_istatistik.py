"""bolge_olcum_sonuc.json -> iki test (SAM'siz, saniyelik):
  1) Eslenmis-doz ayirt etme ("2AFC"): DOZ_2AFC kademesinde her bolgede tasma vs kontrol cifti; metrik tasmayi
     daha kotu sayma orani (beraberlik 0.5) = AUC, eslesmis Cohen d, Wilcoxon p, bootstrap %95 GA.
     3 tasma x 4 kontrol x 5 metrik (SC=IoU, bIoU, PSNR_yerel, LPIPS, CDR). Hasar-kosullu alt tablo
     (orijinal->tasma SC dususu >= HASAR_ESIK).
  2) Doz-tepki monotonlugu (>=2 doz varsa): varyant x doz ortalama skor, bolge-ici kesin monoton dusus orani,
     Spearman(skor, doz), kademe basina secicilik orani = ort dusus(tasma)/ort dusus(kontrol) bootstrap GA ile,
     bIoU vs IoU dususu; 2x2 figur.
  Her iki test 'tam kume' ve (varsa) elenenler.txt ile 'elenmis alt kume' icin ayri raporlanir.
Kullanim: python3 meeting5/duyarlilik_secicilik_v2/bolge_istatistik.py [DOZ_2AFC=34]
Cikti:    eslenmis_doz_ozet.md, monotonluk_ozet.md, monotonluk_egrileri.png
"""
import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr, wilcoxon

_here = os.path.dirname(os.path.abspath(__file__))
DOZ_2AFC = sys.argv[1] if len(sys.argv) > 1 else "34"
HASAR_ESIK = 0.03
N_BOOT = 2000
TASMA = ["T1_diffusion", "T2_altorn", "T3_Aprime"]
KONTROL = ["K1_global", "K2_ton", "K3_ic", "K4_bant"]
METRIK = [("iou", True, "SC"), ("biou", True, "bIoU"), ("soft_iou", True, "SC_soft"), ("ce_orj", False, "CE_orj"),
          ("psnr_local", True, "PSNR"), ("lpips", False, "LPIPS"), ("cdr", True, "CDR")]
AD = {"T1_diffusion": "diffusion", "T2_altorn": "alt-örn.", "T3_Aprime": "A′ sızıntı",
      "K1_global": "global kayma", "K2_ton": "ton dönd.", "K3_ic": "iç-bölge", "K4_bant": "bant kayd."}
rng = np.random.RandomState(0)


def val(rec, m):
    if rec is None: return np.nan
    v = rec.get(m)
    return np.nan if v is None else float(v)


def afc_stats(a, b, lower_is_worse):
    """a: tasma, b: kontrol (eslesmis). Oran = metrik tasmayi daha kotu sayan cift orani (beraberlik 0.5)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b)); a, b = a[ok], b[ok]
    n = len(a)
    if n < 3: return dict(n=n)
    diff = (a - b) if lower_is_worse else (b - a)          # negatif = tasma daha kotu
    worse = np.where(diff < 0, 1.0, np.where(diff > 0, 0.0, 0.5))
    rate = worse.mean()
    boots = [worse[rng.randint(0, n, n)].mean() for _ in range(N_BOOT)]
    sd = diff.std(ddof=1)
    d = float(-diff.mean() / sd) if sd > 0 else 0.0
    try: p = wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
    except ValueError: p = float("nan")
    return dict(n=n, rate=100 * rate, lo=100 * np.percentile(boots, 2.5), hi=100 * np.percentile(boots, 97.5),
                d=d, p=p, ma=float(np.nanmean(a)), mb=float(np.nanmean(b)))


def eslenmis_doz(R, baslik, out):
    out.append(f"\n## {baslik} — doz {DOZ_2AFC} dB, n={len(R)} bölge\n")
    out.append("Oran = metriğin taşmalı kopyayı kontrolden daha bozuk saydığı çift yüzdesi (50 = ayırt edemiyor); [%95 GA]; d = eşleşmiş Cohen d; p = Wilcoxon.\n")
    for T in TASMA:
        out.append(f"\n### Taşma: {AD[T]}\n")
        out.append("| kontrol | metrik | n | oran % [GA] | d | p | ort taşma | ort kontrol |\n|---|---|---|---|---|---|---|---|")
        for K in KONTROL:
            for m, lw, ad in METRIK:
                a = [val(r["varyant"].get(T, {}).get(DOZ_2AFC), m) for r in R]
                b = [val(r["varyant"].get(K, {}).get(DOZ_2AFC), m) for r in R]
                s = afc_stats(a, b, lw)
                if s["n"] < 3: out.append(f"| {AD[K]} | {ad} | {s['n']} | – | | | | |"); continue
                out.append(f"| {AD[K]} | {ad} | {s['n']} | {s['rate']:.1f} [{s['lo']:.1f}, {s['hi']:.1f}] | {s['d']:+.2f} | {s['p']:.1e} | {s['ma']:.3f} | {s['mb']:.3f} |")
    # dususler ve tavan
    out.append("\n### Orijinale göre ortalama değişim (doz %s dB)\n" % DOZ_2AFC)
    out.append("| varyant | n | ΔSC | ΔbIoU | CE_orj | PSNR_yerel | LPIPS | CDR | tavan |\n|---|---|---|---|---|---|---|---|---|")
    for V in TASMA + KONTROL:
        recs = [(r, r["varyant"].get(V, {}).get(DOZ_2AFC)) for r in R]
        recs = [(r, x) for r, x in recs if x is not None]
        if not recs: continue
        dsc = np.nanmean([x["iou"] - r["orijinal"]["iou"] for r, x in recs])
        dbi = np.nanmean([x["biou"] - r["orijinal"]["biou"] for r, x in recs])
        dce = np.nanmean([val(x, "ce_orj") for _, x in recs])
        ps = np.nanmean([val(x, "psnr_local") for _, x in recs]); lp = np.nanmean([val(x, "lpips") for _, x in recs])
        cd = np.nanmean([val(x, "cdr") for _, x in recs]); tv = sum(x["tavan"] for _, x in recs)
        out.append(f"| {AD[V]} | {len(recs)} | {dsc:+.4f} | {dbi:+.4f} | {dce:.4f} | {ps:.1f} | {lp:.3f} | {cd:.3f} | {tv} |")
    # hasar-kosullu
    out.append(f"\n### Hasar-koşullu (orijinal→taşma SC düşüşü ≥ {HASAR_ESIK}), SC oranı\n")
    out.append("| taşma | n | " + " | ".join(AD[K] for K in KONTROL) + " |\n|---|---|" + "---|" * len(KONTROL))
    for T in TASMA:
        H = [r for r in R if T in r["varyant"] and DOZ_2AFC in r["varyant"][T] and r["orijinal"]["iou"] - r["varyant"][T][DOZ_2AFC]["iou"] >= HASAR_ESIK]
        cells = []
        for K in KONTROL:
            s = afc_stats([val(r["varyant"][T].get(DOZ_2AFC), "iou") for r in H], [val(r["varyant"].get(K, {}).get(DOZ_2AFC), "iou") for r in H], True)
            cells.append(f"{s['rate']:.1f} [{s['lo']:.1f}, {s['hi']:.1f}]" if s["n"] >= 3 else "–")
        out.append(f"| {AD[T]} | {len(H)} | " + " | ".join(cells) + " |")


def monotonluk(R, dozlar, baslik, out, fig_path=None):
    out.append(f"\n## {baslik} — dozlar {dozlar} dB, n={len(R)} bölge\n")
    dnum = [float(d) for d in dozlar]
    curves = {}
    for m, lw, ad in METRIK:
        out.append(f"\n### {ad}: varyant × doz ortalaması (orijinal → kademeler)\n")
        out.append("| varyant | orijinal | " + " | ".join(f"{d} dB" for d in dozlar) + " | kesin monoton % | Spearman(ρ) | tavan |\n|---|---|" + "---|" * (len(dozlar) + 3))
        for V in TASMA + KONTROL:
            rows = []
            for r in R:
                vs = [val(r["varyant"].get(V, {}).get(d), m) for d in dozlar]
                if all(np.isfinite(vs)): rows.append((val(r["orijinal"], m) if m in ("iou", "biou") else np.nan, vs, [r["varyant"][V][d]["tavan"] for d in dozlar]))
            if not rows: continue
            arr = np.array([v for _, v, _ in rows]); o = np.array([x for x, _, _ in rows])
            sign = 1 if lw else -1                      # bozulma: lw metrikler duser, LPIPS yukselir
            mono = np.mean([np.all(np.diff(sign * v) < 0) for v in arr]) * 100
            rho = np.nanmean([spearmanr(dnum, sign * v).correlation for v in arr if np.std(v) > 0] or [np.nan])
            tv = int(np.sum([any(t) for _, _, t in rows]))
            curves[(m, V)] = (arr.mean(0), arr.std(0, ddof=1) / np.sqrt(len(arr)))
            o_str = f"{np.nanmean(o):.3f}" if np.isfinite(np.nanmean(o)) else "–"
            out.append(f"| {AD[V]} | {o_str} | " + " | ".join(f"{x:.3f}" for x in arr.mean(0)) + f" | {mono:.0f} | {rho:+.2f} | {tv} |")
    # secicilik: SC dususu tasma / kontrol, kademe basina
    out.append("\n### Seçicilik oranı (SC): ort. düşüş(taşma) / ort. düşüş(kontrol), bootstrap %95 GA\n")
    out.append("| taşma / kontrol | " + " | ".join(f"{d} dB" for d in dozlar) + " |\n|---|" + "---|" * len(dozlar))
    for T in TASMA:
        for K in KONTROL:
            cells = []
            for d in dozlar:
                pairs = [(r["orijinal"]["iou"] - r["varyant"][T][d]["iou"], r["orijinal"]["iou"] - r["varyant"][K][d]["iou"])
                         for r in R if d in r["varyant"].get(T, {}) and d in r["varyant"].get(K, {})]
                if len(pairs) < 5: cells.append("–"); continue
                a, b = np.array(pairs).T
                ratio = lambda ia: a[ia].mean() / max(b[ia].mean(), 1e-6)
                bs = [ratio(rng.randint(0, len(a), len(a))) for _ in range(N_BOOT)]
                cells.append(f"{ratio(np.arange(len(a))):.1f} [{np.percentile(bs, 2.5):.1f}, {np.percentile(bs, 97.5):.1f}]")
            out.append(f"| {AD[T]} / {AD[K]} | " + " | ".join(cells) + " |")
    if fig_path and curves:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 2, figsize=(12, 9))
        for ax, (m, _, ad) in zip(axes.flat, [x for x in METRIK if x[0] in ("iou", "biou", "ce_orj", "lpips")]):
            for V in TASMA + KONTROL:
                if (m, V) not in curves: continue
                mu, se = curves[(m, V)]
                ax.errorbar(dnum, mu, yerr=1.96 * se, marker="o" if V in TASMA else "s", ls="-" if V in TASMA else "--", label=AD[V], capsize=2)
            ax.set_xlabel("hedef PSNR (dB), sağ→sol doz artar"); ax.set_ylabel(ad); ax.invert_xaxis(); ax.grid(alpha=.3)
        axes[0, 0].legend(fontsize=8); fig.suptitle(f"{baslik}: doz-tepki (düz: taşma, kesik: kontrol; ±%95 GA)")
        plt.tight_layout(); plt.savefig(fig_path, dpi=110); plt.close(fig)
        out.append(f"\nFigür: `{os.path.basename(fig_path)}`")


def main():
    R_all = json.load(open(os.path.join(_here, "bolge_olcum_sonuc.json")))
    el_path = os.path.join(_here, "elenenler.txt")
    elenen = set()
    if os.path.exists(el_path):
        elenen = {ln.split()[0] for ln in open(el_path) if ln.strip() and not ln.startswith("#")}
    kumeler = [("Tam küme (otomatik seçim)", list(R_all.values()))]
    if elenen:
        kumeler.append((f"Gözle elenmiş alt küme ({len(elenen)} bölge çıkarıldı)", [v for k, v in R_all.items() if k not in elenen]))
    dozlar = sorted({d for r in R_all.values() for v in r["varyant"].values() for d in v}, key=float, reverse=True)
    dozlar_tam = [d for d in dozlar if sum(all(d in r["varyant"].get(V, {}) for V in TASMA + KONTROL) for r in R_all.values()) >= 5]

    out = [f"# Eşlenmiş-doz ayırt etme testi (meeting5, {len(R_all)} bölge, doz {DOZ_2AFC} dB)"]
    for ad, R in kumeler:
        R = [r for r in R if all(DOZ_2AFC in r["varyant"].get(V, {}) for V in TASMA + KONTROL)]
        eslenmis_doz(R, ad, out)
    open(os.path.join(_here, "eslenmis_doz_ozet.md"), "w").write("\n".join(out) + "\n")
    print("\n".join(out))

    if len(dozlar_tam) >= 2:
        out = [f"# Doz-tepki monotonluk testi (meeting5)"]
        for i, (ad, R) in enumerate(kumeler):
            R = [r for r in R if all(d in r["varyant"].get(V, {}) for V in TASMA + KONTROL for d in dozlar_tam)]
            monotonluk(R, dozlar_tam, ad, out, os.path.join(_here, "monotonluk_egrileri.png" if i == 0 else "monotonluk_egrileri_elenmis.png"))
        open(os.path.join(_here, "monotonluk_ozet.md"), "w").write("\n".join(out) + "\n")
        print("\n".join(out))
    else:
        print(f"\nmonotonluk: en az 2 tam doz gerekli (mevcut: {dozlar_tam}); atlandı")


if __name__ == "__main__":
    main()
