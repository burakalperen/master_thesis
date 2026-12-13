"""Adim C1 (rapor maddesi 8): gri-256 referansini 300 val goruntusune genisletir.
experiments/06_independent_segmentors/gri256_referans.py'yi oldugu gibi kullanir; YALNIZ cikti yollari yeni dosyalara cevrilir
(mevcut gri256_referans_sonuc.json / _ozet.md'ye dokunulmaz). Sonra model − gri-256 farklari (goruntu-duzeyi GA).
Cikti: output/c1_gri256_300_sonuc.json, output/c1_gri256_300_ham_ozet.md, output/c1_gri256_300.md
"""
import importlib.util, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from guvenli import BS, CIKTI, yaz, oku_json

OUT_JSON = os.path.join(CIKTI, "c1_gri256_300_sonuc.json"); OUT_MD = os.path.join(CIKTI, "c1_gri256_300_ham_ozet.md")
for p in (OUT_JSON, OUT_MD, os.path.join(CIKTI, "c1_gri256_300.md")):
    if os.path.exists(p): raise FileExistsError(p)

spec = importlib.util.spec_from_file_location("g256", os.path.join(BS, "gri256_referans.py"))
g = importlib.util.module_from_spec(spec); a = sys.argv; sys.argv = [a[0], "300"]; spec.loader.exec_module(g); sys.argv = a
g.OUT_JSON, g.OUT_MD, g.N_IMG = OUT_JSON, OUT_MD, 300
g.main()

# --- model − gri-256 (300 goruntu) ---
rng = np.random.RandomState(0)
G = oku_json(OUT_JSON)
M = oku_json(os.path.join(BS, "bagimsiz_segmentor_sonuc.json")); Fj = oku_json(os.path.join(BS, "bagimsiz_segmentor_fastsam_sonuc.json"))


def gi(i, k):
    v = [r[k] for r in G[i]["regions"] if r.get(k) is not None]; return np.mean(v) if v else np.nan


def mi(d, i, n, k):
    v = [r["scores"][n][k] for r in d[i]["regions"] if r["scores"].get(n, {}).get(k) is not None]; return np.mean(v) if v else np.nan


def ci(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]; bs = x[rng.randint(0, len(x), (5000, len(x)))].mean(1)
    lo, hi = np.percentile(bs, 2.5), np.percentile(bs, 97.5)
    return f"{'**' if (lo > 0 or hi < 0) else ''}{x.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"


ids = [i for i in G if G[i]["regions"]]
# kontrol 1: bolge kimlikleri olcum kaydiyla ayni mi; kontrol 2: ilk 100 goruntu eski gri256 kaydini tekrar uretiyor mu
rid_bad = sum(1 for i in ids if [r["rid"] for r in G[i]["regions"]] != [r["rid"] for r in M[i]["regions"]])
G100 = oku_json(os.path.join(BS, "gri256_referans_sonuc.json"))
rep = max(abs((a[k] or 0) - (b[k] or 0)) for i in G100 for a, b in zip(G[i]["regions"], G100[i]["regions"]) for k in ("sam", "m2f_ref", "fsam_ref"))
print(f"rid uyusmayan goruntu: {rid_bad}; eski 100 goruntuyle en buyuk fark: {rep:.2e}")
K = [(M, "sam"), (M, "m2f_ref"), (Fj, "fsam_ref"), (Fj, "fsam_pt"), (Fj, "fsam_best")]
L = [f"# C1 — model − gri-256, {len(ids)} val görüntüsü (görüntü düzeyi bootstrap %95 GA)", "",
     f"Kontroller: bölge kimliği uyuşmayan görüntü = {rid_bad}; ilk 100 görüntüde eski gri-256 kaydıyla en büyük fark = {rep:.2e}.", "",
     "| model − gri-256 | SAM-IoU | M2F SAM'siz | FastSAM SAM'siz | FastSAM nokta pGT | FastSAM en-iyi |", "|---|---|---|---|---|---|"]
for n in ("Baseline (yalnız MSE)", "+ Consistency (pseudo-GT)", "+ Consistency (kapalı döngü)", "Tam tasarım, yalnız MSE",
          "Tam tasarım, yalnız MSE (seed 1)", "Tam tasarım, yalnız MSE (seed 2)", "Tam tasarım + SC v2 (hedef GT)", "Maskesiz, yalnız MSE", "Maskesiz + SC v2 (hedef GT)"):
    L.append(f"| {n} | " + " | ".join(ci([mi(d, i, n, k) - gi(i, k) for i in ids]) for d, k in K) + " |")
# yalniz-MSE kontrollerinin 3 seed ortalamasi − gri
L += ["", "| 3 seed yalnız-MSE kontrol ortalaması − gri-256 | " + " | ".join(
    ci([np.mean([mi(d, i, n, k) for n in ("Tam tasarım, yalnız MSE", "Tam tasarım, yalnız MSE (seed 1)", "Tam tasarım, yalnız MSE (seed 2)")]) - gi(i, k) for i in ids])
    for d, k in K) + " |"]
yaz("c1_gri256_300.md", "\n".join(L) + "\n")
