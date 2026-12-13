"""Tam tasarim 2x2 (+v2) esleşmiş farklar: her segmentorde Δ, bootstrap %95 GA, Wilcoxon, Δ>0 goruntu %.
Girdi: bagimsiz_segmentor_sonuc.json (SAM, M2F) + bagimsiz_segmentor_fastsam_sonuc.json (FastSAM).
Kullanim: python3 tam_tasarim_istatistik.py     Cikti: tam_tasarim_ozet.md
"""
import json, os, re
import numpy as np
from scipy.stats import wilcoxon
_here = os.path.dirname(os.path.abspath(__file__))
rng = np.random.RandomState(0)

def img_means(d, name, key):
    out = []
    for r in d.values():
        v = [reg["scores"][name][key] for reg in r["regions"] if reg["scores"].get(name, {}).get(key) is not None]
        if v: out.append(np.mean(v))
    return np.array(out)

def delta(d, a, b, key):
    x, y = img_means(d, a, key), img_means(d, b, key); n = min(len(x), len(y)); dd = x[:n] - y[:n]
    if n == 0: return None
    bs = [rng.choice(dd, len(dd)).mean() for _ in range(2000)]
    p = wilcoxon(dd).pvalue if np.any(dd != 0) else 1.0
    return dd.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), p, (dd > 0).mean() * 100

def main():
    m2f = json.load(open(os.path.join(_here, "bagimsiz_segmentor_sonuc.json")))
    fs = json.load(open(os.path.join(_here, "bagimsiz_segmentor_fastsam_sonuc.json")))
    names = list(next(r for r in m2f.values() if r["pq"])["pq"].keys())
    BASE, CTRL = "Baseline (yalnız MSE)", "Tam tasarım, yalnız MSE"
    pairs = [("maske girişi etkisi (yalnız MSE)", CTRL, BASE)]
    for n in names:
        if n.startswith("Tam tasarım + "):
            m = re.search(r"\(seed \d+\)", n); ctrl = f"{CTRL} {m.group(0)}" if m else CTRL  # her seed kendi kontroluyle
            pairs += [(f"loss etkisi: {n} − kontrol", n, ctrl), (f"{n} − Deney C baseline", n, BASE),
                      (f"{n} − Deney C +SC", n, "+ Consistency (pseudo-GT)")]
    NM_CTRL = "Maskesiz, yalnız MSE"
    for n in names:   # maskesiz ablasyon (notebooks/12_full_design_v2_nomask.ipynb)
        if n.startswith("Maskesiz + "):
            m = re.search(r"\(seed \d+\)", n); ctrl = f"{NM_CTRL} {m.group(0)}" if m else NM_CTRL
            full = n.replace("Maskesiz + SC v2", "Tam tasarım + SC v2").replace("(hedef GT)", "(hedef GT)")
            pairs += [(f"loss etkisi (maskesiz): {n} − kontrol", n, ctrl),
                      (f"maske girişi etkisi (SC altında): {full} − {n}", full, n),
                      (f"maske girişi etkisi (yalnız MSE): {ctrl.replace('Maskesiz', 'Tam tasarım')} − {ctrl}", ctrl.replace("Maskesiz", "Tam tasarım"), ctrl)]
    mets = [(m2f, "sam", "SAM-IoU"), (m2f, "m2f_ref", "M2F SAM'siz zincir"), (m2f, "m2f_pgt", "M2F pseudo-GT"),
            (fs, "fsam_ref", "FastSAM SAM'siz zincir"), (fs, "fsam_pt", "FastSAM nokta pGT"), (fs, "fsam_best", "FastSAM en-iyi")]
    L = ["# Tam tasarım — eşleşmiş farklar (görüntü düzeyi; bootstrap %95 GA; Wilcoxon)", "",
         "## Bölge ortalamaları", "", "| model | " + " | ".join(m[2] for m in mets) + " | PSNR | LPIPS |", "|---|" + "---|" * (len(mets) + 2)]
    for n in names:
        row = [f"{img_means(d, n, k).mean():.4f}" if len(img_means(d, n, k)) else "–" for d, k, _ in mets]
        pq = [r["pq"][n] for r in m2f.values() if r["pq"] and n in r["pq"]]
        pq = [f"{np.mean([q[0] for q in pq]):.2f}", f"{np.mean([q[1] for q in pq]):.4f}"] if (pq and n != "GT-RGB") else ["–", "–"]
        L.append(f"| {n} | " + " | ".join(row + pq) + " |")
    # I4 (07.12): tum satirlar icin Holm duzeltmesi; birincil (onceden ilan edilmis) karsilastirmalar = "loss etkisi" x
    # {SAM-IoU, M2F SAM'siz, FastSAM SAM'siz} (†), Holm yalniz bu aile icinde de verilir (p_Holm†).
    PRIMARY_MET = {"sam", "m2f_ref", "fsam_ref"}
    rows = []
    for lab, a, b in pairs:
        if a not in names or b not in names: continue
        for d, k, kn in mets:
            r = delta(d, a, b, k)
            if r is None: continue
            rows.append([lab, kn, r, lab.startswith("loss etkisi") and k in PRIMARY_MET])
        dd = np.array([[r["pq"][a][j] - r["pq"][b][j] for j in (0, 1)] for r in m2f.values() if r["pq"]])
        rows.append([lab, "PSNR / LPIPS", (dd[:, 0].mean(), dd[:, 1].mean()), False])
    def holm(ps):
        o = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
        for rank, i in enumerate(o): run = max(run, ps[i] * (len(ps) - rank)); adj[i] = min(1.0, run)
        return adj
    stat = [i for i, r in enumerate(rows) if r[1] != "PSNR / LPIPS"]; prim = [i for i in stat if rows[i][3]]
    h_all = dict(zip(stat, holm([rows[i][2][3] for i in stat]))); h_pr = dict(zip(prim, holm([rows[i][2][3] for i in prim])))
    L += ["", "## Farklar", "", f"† birincil karşılaştırma (loss etkisi × SAM-IoU / M2F SAM'siz / FastSAM SAM'siz; {len(prim)} test). "
          f"p_Holm: tüm {len(stat)} test içinde; p_Holm†: yalnız birincil aile içinde.", "",
          "| karşılaştırma | metrik | Δ | %95 GA | p | p_Holm | p_Holm† | Δ>0 % |", "|---|---|---|---|---|---|---|---|"]
    for i, (lab, kn, r, pr) in enumerate(rows):
        if kn == "PSNR / LPIPS":
            L.append(f"| {lab} | PSNR / LPIPS | {r[0]:+.3f} dB / {r[1]:+.4f} | | | | | |"); continue
        m, lo, hi, p, pc = r; star = "**" if (lo > 0 or hi < 0) else ""; tag = " †" if pr else ""
        hp = f"{h_pr[i]:.1e}" if pr else ""
        L.append(f"| {lab} | {kn}{tag} | {star}{m:+.4f}{star} | [{lo:+.4f}, {hi:+.4f}] | {p:.1e} | {h_all[i]:.1e} | {hp} | {pc:.0f} |")
    open(os.path.join(_here, "tam_tasarim_ozet.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))

if __name__ == "__main__":
    main()
