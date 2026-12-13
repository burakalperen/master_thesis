"""Tam tasarim v2 — 3 seed (42, 1, 2) birlesik ozet.
Her seed icin eslesmis fark (v2 − kendi kontrolu), seedler arasi ortalama ± std,
ve havuzlanmis (N goruntu x 3 seed; N = kayittaki goruntu sayisi) bootstrap %95 GA + Wilcoxon.
Kullanim: python3 tam_tasarim_seed_ozet.py     Cikti: tam_tasarim_seed_ozet.md
"""
import json, os
import numpy as np
from scipy.stats import wilcoxon
from tam_tasarim_istatistik import img_means
_here = os.path.dirname(os.path.abspath(__file__))
rng = np.random.RandomState(0)

SEEDS = [("seed 42", "Tam tasarım + SC v2 (hedef GT)", "Tam tasarım, yalnız MSE"),
         ("seed 1", "Tam tasarım + SC v2 (seed 1)", "Tam tasarım, yalnız MSE (seed 1)"),
         ("seed 2", "Tam tasarım + SC v2 (seed 2)", "Tam tasarım, yalnız MSE (seed 2)")]

def main():
    m2f = json.load(open(os.path.join(_here, "bagimsiz_segmentor_sonuc.json")))
    fs = json.load(open(os.path.join(_here, "bagimsiz_segmentor_fastsam_sonuc.json")))
    mets = [(m2f, "sam", "SAM-IoU"), (m2f, "m2f_ref", "M2F SAM'siz zincir"), (m2f, "m2f_pgt", "M2F pseudo-GT"),
            (fs, "fsam_ref", "FastSAM SAM'siz zincir"), (fs, "fsam_pt", "FastSAM nokta pGT"), (fs, "fsam_best", "FastSAM en-iyi")]
    n_img = len(m2f)
    L = [f"# Tam tasarım v2 − kontrol: 3 seed özeti ({n_img} val görüntüsü, K=8 bölge; havuz n={3*n_img})", "",
         "Her seed'de v2 modeli kendi seed'inin yalnız-MSE kontrolüyle eşleştirildi.", "",
         "| metrik | " + " | ".join(s[0] for s in SEEDS) + " | ort ± std (3 seed) | havuz Δ [%95 GA] | havuz p | Δ>0 % |",
         "|---|" + "---|" * (len(SEEDS) + 4)]
    for d, k, kn in mets:
        per, pool = [], []
        for _, a, b in SEEDS:
            x, y = img_means(d, a, k), img_means(d, b, k); n = min(len(x), len(y)); dd = x[:n] - y[:n]
            per.append(dd.mean()); pool.append(dd)
        pool = np.concatenate(pool)
        bs = [rng.choice(pool, len(pool)).mean() for _ in range(2000)]
        lo, hi = np.percentile(bs, 2.5), np.percentile(bs, 97.5); p = wilcoxon(pool).pvalue
        star = "**" if (lo > 0 or hi < 0) else ""
        L.append(f"| {kn} | " + " | ".join(f"{v:+.4f}" for v in per) +
                 f" | {np.mean(per):+.4f} ± {np.std(per, ddof=1):.4f} | {star}{pool.mean():+.4f}{star} [{lo:+.4f}, {hi:+.4f}] | {p:.1e} | {(pool>0).mean()*100:.0f} |")
    # PSNR / LPIPS / doygunluk
    rows = []
    for lab, a, b in SEEDS:
        dd = np.array([[r["pq"][a][j] - r["pq"][b][j] for j in (0, 1)] for r in m2f.values() if r["pq"] and a in r["pq"]])
        rows.append((lab, dd[:, 0].mean(), dd[:, 1].mean()))
    L += ["", "| | " + " | ".join(r[0] for r in rows) + " | ort ± std |", "|---|" + "---|" * (len(rows) + 1),
          "| ΔPSNR (dB) | " + " | ".join(f"{r[1]:+.3f}" for r in rows) + f" | {np.mean([r[1] for r in rows]):+.3f} ± {np.std([r[1] for r in rows], ddof=1):.3f} |",
          "| ΔLPIPS | " + " | ".join(f"{r[2]:+.4f}" for r in rows) + f" | {np.mean([r[2] for r in rows]):+.4f} ± {np.std([r[2] for r in rows], ddof=1):.4f} |"]
    lt = os.path.join(_here, "loss_tabani_sonuc.json")
    if os.path.exists(lt):
        j = json.load(open(lt))
        sat = lambda name: np.mean([r[name]["sat"] for r in j.values() if name in r])
        L += ["", "| doygunluk (HSV S, n=40) | " + " | ".join(s[0] for s in SEEDS) + " | ort ± std |", "|---|" + "---|" * (len(SEEDS) + 1)]
        for lab, idx in (("kontrol (yalnız MSE)", 2), ("v2 (+SC, hedef GT)", 1)):
            v = [sat(s[idx]) for s in SEEDS]
            L.append(f"| {lab} | " + " | ".join(f"{x:.3f}" for x in v) + f" | {np.mean(v):.3f} ± {np.std(v, ddof=1):.3f} |")
    open(os.path.join(_here, "tam_tasarim_seed_ozet.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))

if __name__ == "__main__":
    main()
