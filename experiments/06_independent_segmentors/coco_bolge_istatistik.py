"""I7: coco_bolge_sonuc.json -> coco_bolge_ozet.md. COCO insan maskesi hedefli SAM-IoU: duzeyler ve esleşmiş farklar
(goruntu ortalamasi; bootstrap %95 GA; Wilcoxon; Holm). Pseudo-GT hedefli degerlerle (bagimsiz_segmentor_sonuc.json "sam")
yan yana. Kullanim: python3 coco_bolge_istatistik.py
"""
import json, os, re
import numpy as np
from scipy.stats import wilcoxon
_here = os.path.dirname(os.path.abspath(__file__)); rng = np.random.RandomState(0)

def img_means(d, name, key=None, filt=None):
    out = []
    for r in d.values():
        regs = [g for g in r["regions"] if name in g["scores"] and (filt is None or filt(g))]
        v = [g["scores"][name] if key is None else g["scores"][name][key] for g in regs]
        if v: out.append(np.mean(v))
    return np.array(out)

def delta(d, a, b, key=None, filt=None):
    x, y = img_means(d, a, key, filt), img_means(d, b, key, filt); n = min(len(x), len(y)); dd = x[:n] - y[:n]
    if n == 0: return None
    bs = [rng.choice(dd, len(dd)).mean() for _ in range(2000)]
    return dd.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), (wilcoxon(dd).pvalue if np.any(dd != 0) else 1.0), (dd > 0).mean() * 100, n

def pooled(d, pairs_ab, filt=None):
    dd = np.concatenate([img_means(d, a, None, filt) - img_means(d, b, None, filt) for a, b in pairs_ab])
    bs = [rng.choice(dd, len(dd)).mean() for _ in range(2000)]
    return dd.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), (wilcoxon(dd).pvalue if np.any(dd != 0) else 1.0), (dd > 0).mean() * 100, len(dd)

def holm(ps):
    o = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for rank, i in enumerate(o): run = max(run, ps[i] * (len(ps) - rank)); adj[i] = min(1.0, run)
    return adj

def main():
    cc = json.load(open(os.path.join(_here, "coco_bolge_sonuc.json")))
    pg = json.load(open(os.path.join(_here, "bagimsiz_segmentor_sonuc.json")))
    names = list(next(r for r in cc.values() if r["regions"])["regions"][0]["scores"].keys())
    allregs = [g for r in cc.values() for g in r["regions"]]
    n_img = sum(1 for r in cc.values() if r["regions"]); n_reg = len(allregs)
    gt = np.array([g["scores"]["GT-RGB"] for g in allregs])
    L = [f"# COCO insan-maskesi hedefli SAM-IoU (I7 dairesellik kontrolü) — {n_img} val görüntüsü, {n_reg} instance (K≤8, alan ≥ 32²)", "",
         "Bölgeler SAM pseudo-GT'den değil COCO anotasyonundan; prompt instance içinden rastgele piksel; hedef COCO maskesi.",
         f"Tek nokta prompt'u parça/bütün belirsizliği taşır: SAM GT-RGB'de instance'ların yalnız %{100*(gt>=0.5).mean():.0f}'inde IoU ≥ 0.5, "
         f"%{100*(gt>=0.7).mean():.0f}'inde ≥ 0.7 alıyor. Bu yüzden iki katman: tüm instance'lar ve SAM'in GT'de çözebildiği (GT-RGB IoU ≥ 0.5) instance'lar.", "",
         "## Düzeyler (tüm instance'lar)", "", "| model | SAM-IoU, hedef COCO | hedef COCO, GT-IoU≥0.5 alt kümesi | SAM-IoU, hedef pseudo-GT (mevcut protokol) |", "|---|---|---|---|"]
    f05 = lambda g: g["scores"]["GT-RGB"] >= 0.5
    for n in names:
        a = img_means(cc, n); a5 = img_means(cc, n, None, f05); b = img_means(pg, n, "sam")
        L.append(f"| {n} | {a.mean():.4f} | {a5.mean():.4f} | " + (f"{b.mean():.4f} |" if len(b) else "– |"))
    pairs = []
    for n in names:
        for pre, ctrl_base in (("Tam tasarım + ", "Tam tasarım, yalnız MSE"), ("Maskesiz + ", "Maskesiz, yalnız MSE"), ("+ Consistency", "Baseline (yalnız MSE)")):
            if n.startswith(pre):
                m = re.search(r"\(seed \d+\)", n); ctrl = f"{ctrl_base} {m.group(0)}" if m else ctrl_base
                if ctrl in names: pairs.append((f"loss etkisi: {n} − kontrol", n, ctrl))
    for a, b, lab in (("Tam tasarım, yalnız MSE", "Maskesiz, yalnız MSE", "maske etkisi (MSE)"),
                      ("Tam tasarım + SC v2 (hedef GT)", "Maskesiz + SC v2 (hedef GT)", "maske etkisi (SC)"),
                      ("Baseline (yalnız MSE)", "Gri giriş 256→1024", "baseline − gri-256"), ("Baseline (yalnız MSE)", "Gri giriş", "baseline − gri-1024"),
                      ("GT-RGB 256→1024", "GT-RGB", "GT-256 − GT"), ("GT-RGB", "Gri giriş", "GT − gri")):
        if a in names and b in names: pairs.append((lab, a, b))
    v2 = [("Tam tasarım + SC v2 (hedef GT)", "Tam tasarım, yalnız MSE"), ("Tam tasarım + SC v2 (seed 1)", "Tam tasarım, yalnız MSE (seed 1)"),
          ("Tam tasarım + SC v2 (seed 2)", "Tam tasarım, yalnız MSE (seed 2)")]
    v2 = [(a, b) for a, b in v2 if a in names and b in names]
    from scipy.stats import spearmanr
    for title, filt in (("tüm instance'lar", None), ("SAM'in GT'de çözebildiği instance'lar (GT-RGB IoU ≥ 0.5)", f05)):
        rows = []
        for lab, a, b in pairs:
            rc, rp = delta(cc, a, b, None, filt), delta(pg, a, b, "sam")
            if rc: rows.append((lab, rc, rp))
        if v2: rows.append(("v2 havuz (3 seed) − kontrol", pooled(cc, v2, filt), pooled(pg, [(a, b) for a, b in v2]) if False else None))
        hc = holm([r[1][3] for r in rows])
        L += ["", f"## Eşleşmiş farklar (görüntü düzeyi) — {title}", "", "| karşılaştırma | Δ hedef COCO | %95 GA | p | p_Holm | Δ>0 % | n | Δ hedef pseudo-GT | GA |", "|---|---|---|---|---|---|---|---|---|"]
        for (lab, rc, rp), h in zip(rows, hc):
            m, lo, hi, p, pc, n = rc; st = "**" if (lo > 0 or hi < 0) else ""
            pp = f"{rp[0]:+.4f} | [{rp[1]:+.4f}, {rp[2]:+.4f}]" if rp else "– | –"
            L.append(f"| {lab} | {st}{m:+.4f}{st} | [{lo:+.4f}, {hi:+.4f}] | {p:.1e} | {h:.1e} | {pc:.0f} | {n} | {pp} |")
    L += ["", "## Görüntü düzeyi korelasyon (hedef COCO vs hedef pseudo-GT, tüm instance'lar)", "", "| model | Spearman ρ | n |", "|---|---|---|"]
    for n in names:
        a, b = img_means(cc, n), img_means(pg, n, "sam"); k = min(len(a), len(b))
        if k > 5: L.append(f"| {n} | {spearmanr(a[:k], b[:k])[0]:+.2f} | {k} |")
    open(os.path.join(_here, "coco_bolge_ozet.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))

if __name__ == "__main__":
    main()
