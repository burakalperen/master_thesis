"""I7d: cdr_model_sonuc.json -> cdr_model_ozet.md. Duzeyler; esleşmiş farklar (goruntu duzeyi bootstrap %95 GA, Wilcoxon);
v2 3 seed goruntu-kume havuzu. Yuksek iyi."""
import json, os, re
import numpy as np
from scipy.stats import wilcoxon
_here = os.path.dirname(os.path.abspath(__file__)); rng = np.random.RandomState(0)
def ci(dd):
    dd = dd[~np.isnan(dd)]; bs = [rng.choice(dd, len(dd)).mean() for _ in range(3000)]
    p = wilcoxon(dd).pvalue if np.any(dd != 0) else 1.0
    return dd.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), p, (dd > 0).mean() * 100, len(dd)
def main():
    res = json.load(open(os.path.join(_here, "cdr_model_sonuc.json")))
    names = list(next(iter(res.values())).keys()); keys = sorted(res, key=int)
    arr = {n: np.array([res[k].get(n, np.nan) for k in keys], dtype=float) for n in names}
    L = [f"# Model çıktılarında CDR (I7d, 08.12.2026) — {len(keys)} val görüntüsü, 1024 çözünürlük (Bölüm 4 protokolü); yüksek iyi", "",
         "| model | CDR ort |", "|---|---|"] + [f"| {n} | {np.nanmean(arr[n]):.4f} |" for n in names]
    pairs = []
    for n in names:
        for pre, cb in (("Tam tasarım + ", "Tam tasarım, yalnız MSE"), ("Maskesiz + ", "Maskesiz, yalnız MSE"), ("+ Consistency", "Baseline (yalnız MSE)")):
            if n.startswith(pre):
                m = re.search(r"\(seed \d+\)", n); c = f"{cb} {m.group(0)}" if m else cb
                if c in names: pairs.append((f"loss etkisi: {n} − kontrol", n, c))
    for a, b, lab in (("Tam tasarım, yalnız MSE", "Maskesiz, yalnız MSE", "maske etkisi (MSE)"), ("Tam tasarım + SC v2 (hedef GT)", "Maskesiz + SC v2 (hedef GT)", "maske etkisi (SC)"),
                      ("Baseline (yalnız MSE)", "Gri giriş 256→1024", "baseline − gri-256"), ("GT-RGB", "Baseline (yalnız MSE)", "GT − baseline")):
        if a in names and b in names: pairs.append((lab, a, b))
    L += ["", "| karşılaştırma | Δ CDR | %95 GA | p | Δ>0 % | n |", "|---|---|---|---|---|---|"]
    for lab, a, b in pairs:
        m, lo, hi, p, pc, n = ci(arr[a] - arr[b]); st = "**" if (lo > 0 or hi < 0) else ""
        L.append(f"| {lab} | {st}{m:+.4f}{st} | [{lo:+.4f}, {hi:+.4f}] | {p:.1e} | {pc:.0f} | {n} |")
    v2 = [("Tam tasarım + SC v2 (hedef GT)", "Tam tasarım, yalnız MSE"), ("Tam tasarım + SC v2 (seed 1)", "Tam tasarım, yalnız MSE (seed 1)"), ("Tam tasarım + SC v2 (seed 2)", "Tam tasarım, yalnız MSE (seed 2)")]
    v2 = [(a, b) for a, b in v2 if a in names and b in names]
    if v2:
        dd = np.mean([arr[a] - arr[b] for a, b in v2], axis=0); m, lo, hi, p, pc, n = ci(dd); st = "**" if (lo > 0 or hi < 0) else ""
        L.append(f"| v2 havuz ({len(v2)} seed, görüntü-küme) − kontrol | {st}{m:+.4f}{st} | [{lo:+.4f}, {hi:+.4f}] | {p:.1e} | {pc:.0f} | {n} |")
    open(os.path.join(_here, "cdr_model_ozet.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))
if __name__ == "__main__":
    main()
