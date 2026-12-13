"""G3: Boundary-IoU ile v2 − kontrol (3 seed, kendi kontrolu), bolge IoU ile yan yana. Cikti biou_ozet.md"""
import json, os, numpy as np
from scipy.stats import wilcoxon
from tam_tasarim_istatistik import img_means
from tam_tasarim_seed_ozet import SEEDS
_here = os.path.dirname(os.path.abspath(__file__)); rng = np.random.RandomState(0)

def main():
    d = json.load(open(os.path.join(_here, "bagimsiz_segmentor_sonuc.json")))
    n_img = sum(1 for r in d.values() if r["regions"] and "biou" in r["regions"][0]["scores"].get(SEEDS[0][1], {}))
    L = [f"# G3 — Boundary-IoU vs bölge IoU: v2 − kontrol (3 seed, n={n_img} val görüntüsü, havuz n={3*n_img})", "",
         "Sınır şeridi d = 0.02·hypot(h,w) (doz merdiveniyle aynı tanım). Her seed kendi yalnız-MSE kontrolüyle.", "",
         "| metrik | seed 42 | seed 1 | seed 2 | ort ± std | havuz Δ [%95 GA] | p | Δ>0 % |", "|---|---|---|---|---|---|---|---|"]
    for k, kn in (("sam", "bölge IoU (SC)"), ("biou", "Boundary-IoU")):
        per, pool = [], []
        for _, a, b in SEEDS:
            x, y = img_means(d, a, k), img_means(d, b, k); n = min(len(x), len(y)); dd = x[:n] - y[:n]; per.append(dd.mean()); pool.append(dd)
        pool = np.concatenate(pool); bs = [rng.choice(pool, len(pool)).mean() for _ in range(2000)]
        lo, hi = np.percentile(bs, 2.5), np.percentile(bs, 97.5); star = "**" if lo > 0 or hi < 0 else ""
        L.append(f"| {kn} | " + " | ".join(f"{v:+.4f}" for v in per) + f" | {np.mean(per):+.4f} ± {np.std(per, ddof=1):.4f} | {star}{pool.mean():+.4f}{star} [{lo:+.4f}, {hi:+.4f}] | {wilcoxon(pool).pvalue:.1e} | {(pool>0).mean()*100:.0f} |")
    L += ["", "## Seviyeler (görüntü ortalaması)", "", "| model | bölge IoU | Boundary-IoU |", "|---|---|---|"]
    for n in ["Gri giriş", "GT-RGB"] + [m for s in SEEDS for m in (s[2], s[1])]:
        L.append(f"| {n} | {img_means(d, n, 'sam').mean():.3f} | {img_means(d, n, 'biou').mean():.3f} |")
    # bolge duzeyi: Δbiou ile Δsam korelasyonu
    from scipy.stats import spearmanr
    ds_, db_ = [], []
    for _, a, b in SEEDS:
        for r in d.values():
            for reg in r["regions"]:
                if "biou" in reg["scores"].get(a, {}) and "biou" in reg["scores"].get(b, {}):
                    ds_.append(reg["scores"][a]["sam"] - reg["scores"][b]["sam"]); db_.append(reg["scores"][a]["biou"] - reg["scores"][b]["biou"])
    L += ["", f"Bölge düzeyi Spearman(Δbölge IoU, ΔBoundary-IoU) = {spearmanr(ds_, db_).correlation:+.2f} (n={len(ds_)})"]
    open(os.path.join(_here, "biou_ozet.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))

if __name__ == "__main__":
    main()
