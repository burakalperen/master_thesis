"""Bagimsiz segmentor testi — istatistik. Girdi: bagimsiz_segmentor_sonuc.json.
Tablolar: model x {SAM-mIoU, M2F-IoU (pseudo-GT hedef), M2F-IoU (M2F-GT referans), PSNR, LPIPS};
Δ(+SC − baseline) goruntu-duzeyinde bootstrap %95 GA (bolgeler goruntu icinde bagimli -> goruntu
yeniden ornekleme); bolge basina ΔSAM ile ΔM2F Spearman; isaret uyumu.
Kullanim: python3 experiments/06_independent_segmentors/bagimsiz_segmentor_istatistik.py
Cikti:    bagimsiz_segmentor_ozet.md
"""
import json, os
import numpy as np
from scipy.stats import spearmanr, wilcoxon

_here = os.path.dirname(os.path.abspath(__file__))
import sys
SEG = sys.argv[1] if len(sys.argv) > 1 else "m2f"        # m2f | fastsam
CFG = {"m2f": ("bagimsiz_segmentor_sonuc.json", "bagimsiz_segmentor_ozet.md", "Mask2Former Swin-B COCO panoptic",
               [("sam", "SAM-IoU"), ("m2f_pgt", "M2F-IoU (hedef: pseudo-GT)"), ("m2f_ref", "M2F-IoU (hedef: M2F@GT)")]),
       "fastsam": ("bagimsiz_segmentor_fastsam_sonuc.json", "bagimsiz_segmentor_fastsam_ozet.md", "FastSAM-x (YOLOv8-seg CNN)",
               [("sam", "SAM-IoU"), ("fsam_pt", "FastSAM nokta (hedef: pseudo-GT)"),
                ("fsam_ref", "FastSAM nokta (hedef: FastSAM@GT)"), ("fsam_best", "FastSAM en-iyi-örtüşen (hedef: pseudo-GT)")])}[SEG]
R = json.load(open(os.path.join(_here, CFG[0])))
N_BOOT, SEED = 2000, 0
BASE, CONS = "Baseline (yalnız MSE)", ["+ Consistency (pseudo-GT)", "+ Consistency (kapalı döngü)"]
METRIK = CFG[3]

imgs = [k for k in sorted(R, key=int) if R[k]["regions"]]
models = list(R[imgs[0]]["pq"].keys())
CONS = [m for m in models if m.startswith("+ ")]          # v2 varyantlari JSON'da varsa otomatik


def img_mean(k, model, m):
    v = [r["scores"][model][m] for r in R[k]["regions"] if r["scores"][model][m] is not None]
    return float(np.mean(v)) if v else None


def boot_delta(a_img, b_img):
    """a,b: goruntu ortalamalari (eslesmis). Δ ort ve bootstrap GA (goruntu yeniden ornekleme)."""
    a, b = np.array(a_img), np.array(b_img); d = b - a
    rng = np.random.RandomState(SEED)
    bs = [d[rng.randint(len(d), size=len(d))].mean() for _ in range(N_BOOT)]
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


out = [f"# Bağımsız segmentör testi ({CFG[2]}) — n={len(imgs)} görüntü, "
       f"{sum(len(R[k]['regions']) for k in imgs)} bölge\n"]
out.append("## Model × metrik (bölge ortalaması; PSNR/LPIPS görüntü ortalaması)\n")
out.append("| model | " + " | ".join(n for _, n in METRIK) + " | PSNR | LPIPS |")
out.append("|---|" + "---|" * (len(METRIK) + 2))
for mo in models:
    row = []
    for m, _ in METRIK:
        v = [r["scores"][mo][m] for k in imgs for r in R[k]["regions"] if r["scores"][mo][m] is not None]
        row.append(f"{np.mean(v):.4f}")
    pq = np.array([R[k]["pq"][mo] for k in imgs], dtype=float)
    pq = pq[np.isfinite(pq[:, 0])]
    pq_s = f"{pq[:,0].mean():.2f} | {np.nanmean(pq[:,1]):.4f}" if len(pq) else "– | –"
    out.append(f"| {mo} | " + " | ".join(row) + f" | {pq_s} |")

out.append("\n## Δ(+SC − baseline), görüntü-düzeyinde eşleşmiş; bootstrap %95 GA; Wilcoxon p\n")
out.append("| varyant | metrik | Δ | %95 GA | p | görüntülerin %'sinde Δ>0 |")
out.append("|---|---|---|---|---|---|")
for co in CONS:
    for m, name in METRIK:
        a = [img_mean(k, BASE, m) for k in imgs]; b = [img_mean(k, co, m) for k in imgs]
        pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
        a, b = zip(*pairs)
        d, lo, hi = boot_delta(a, b)
        try: p = wilcoxon(b, a).pvalue
        except ValueError: p = float("nan")
        pos = 100 * np.mean(np.array(b) > np.array(a))
        out.append(f"| {co} | {name} | {d:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {p:.1e} | {pos:.0f} |")

out.append("\n## Bölge başına ΔSAM ile ΔM2F uyumu (baseline → +SC)\n")
out.append("| varyant | M2F hedefi | Spearman ρ | p | işaret uyumu % (Δ≠0 bölgeler) | n |")
out.append("|---|---|---|---|---|---|")
for co in CONS:
    for m, name in METRIK[1:]:
        ds, dm = [], []
        for k in imgs:
            for r in R[k]["regions"]:
                s0, s1 = r["scores"][BASE], r["scores"][co]
                if s0[m] is None or s1[m] is None: continue
                ds.append(s1["sam"] - s0["sam"]); dm.append(s1[m] - s0[m])
        ds, dm = np.array(ds), np.array(dm)
        rho, p = spearmanr(ds, dm)
        nz = (ds != 0) & (dm != 0)
        agree = 100 * np.mean(np.sign(ds[nz]) == np.sign(dm[nz])) if nz.any() else float("nan")
        out.append(f"| {co} | {name} | {rho:+.3f} | {p:.1e} | {agree:.0f} | {len(ds)} |")

ref = [r["ref_iou_pgt"] for k in imgs for r in R[k]["regions"] if r["ref_iou_pgt"] is not None]
out.append(f"\nSegmentör@GT referansının pseudo-GT ile örtüşmesi: ort {np.mean(ref):.3f}, medyan {np.median(ref):.3f}, "
           f"<0.5 olan bölge %{100*np.mean(np.array(ref)<0.5):.0f} (bu bölgelerde iki segmentör aynı nesneyi farklı bölüyor).")
open(os.path.join(_here, CFG[1]), "w").write("\n".join(out) + "\n")
print("\n".join(out))
