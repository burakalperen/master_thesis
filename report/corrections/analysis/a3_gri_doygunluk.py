"""Adim A3 (rapor maddeleri 1, 5, 8, 15): salt okuma.
(a) model − gri-256, uc zincir + okumalar, goruntu-duzeyi bootstrap GA (ilk 100 val; gri-256 kaydi yalniz 100).
(b) doygunluk (HSV S, n=40): eslesmis farklar + GA — "SC soluklastiriyor" iddiasi hangi modelde dogru?
(c) toplama duzeyi: tablolardaki satirlar bolge ortalamasi, Δ goruntu ortalamasi (madde 15).
Girdi: experiments/06_independent_segmentors/{bagimsiz_segmentor_sonuc, bagimsiz_segmentor_fastsam_sonuc, gri256_referans_sonuc, loss_tabani_sonuc}.json
Cikti: report/corrections/output/a3_gri_doygunluk.md
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from guvenli import BS, yaz, oku_json

rng = np.random.RandomState(0); B = 5000
m2f = oku_json(os.path.join(BS, "bagimsiz_segmentor_sonuc.json"))
fs = oku_json(os.path.join(BS, "bagimsiz_segmentor_fastsam_sonuc.json"))
g256 = oku_json(os.path.join(BS, "gri256_referans_sonuc.json"))
lt = oku_json(os.path.join(BS, "loss_tabani_sonuc.json"))


def ci(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    bs = x[rng.randint(0, len(x), (B, len(x)))].mean(1)
    lo, hi = np.percentile(bs, 2.5), np.percentile(bs, 97.5)
    return f"{'**' if (lo > 0 or hi < 0) else ''}{x.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"


def model_img(d, i, name, key):
    v = [r["scores"][name][key] for r in d[i]["regions"] if r["scores"].get(name, {}).get(key) is not None]
    return np.mean(v) if v else np.nan


def gri_img(i, key):
    v = [r[key] for r in g256[i]["regions"] if r.get(key) is not None]
    return np.mean(v) if v else np.nan


L = ["# A3 — gri-256 karşılaştırması, doygunluk, toplama düzeyi", "",
     "## (a) model − gri-256 (ilk 100 val, 786 bölge; görüntü düzeyi bootstrap %95 GA)", "",
     "| model − gri-256 | SAM-IoU | M2F SAM'siz | FastSAM SAM'siz | FastSAM nokta pGT | FastSAM en-iyi |", "|---|---|---|---|---|---|"]
ids = [i for i in g256 if g256[i]["regions"]]
KEYS = [(m2f, "sam"), (m2f, "m2f_ref"), (fs, "fsam_ref"), (fs, "fsam_pt"), (fs, "fsam_best")]
for n in ("Baseline (yalnız MSE)", "+ Consistency (pseudo-GT)", "+ Consistency (kapalı döngü)",
          "Tam tasarım, yalnız MSE", "Tam tasarım + SC v2 (hedef GT)", "Maskesiz, yalnız MSE", "Maskesiz + SC v2 (hedef GT)"):
    cells = [ci([model_img(d, i, n, k) - gri_img(i, k) for i in ids]) for d, k in KEYS]
    L.append(f"| {n} | " + " | ".join(cells) + " |")
L += ["", "Raporun 'baseline üç puanlayıcıda da grinin altında' cümlesi FastSAM için tablodaki SAM'siz zinciri değil",
      "'en-iyi' okumasını kullanıyor; SAM'siz zincir sütunu yukarıda.", ""]

L += ["## (b) Doygunluk (HSV S ortalaması, n=40 val; eşleşmiş fark, bootstrap %95 GA)", "",
      "| karşılaştırma | ne sınıyor | Δ doygunluk |", "|---|---|---|"]
sat = lambda n: np.array([lt[i][n]["sat"] for i in lt])
PAIRS = [("Deney C pGT − Deney C baseline", "GT hedefli SC, giriş Y", "+ Consistency (pseudo-GT)", "Baseline (yalnız MSE)"),
         ("Deney C kapalı döngü − Deney C baseline", "**gri hedefli** SC, giriş Y", "+ Consistency (kapalı döngü)", "Baseline (yalnız MSE)"),
         ("v1 − tam tasarım MSE", "**gri hedefli** SC, giriş [Y,m1]", "Tam tasarım + SC", "Tam tasarım, yalnız MSE"),
         ("v2 − tam tasarım MSE (seed 42)", "GT hedefli SC, giriş [Y,m1]", "Tam tasarım + SC v2 (hedef GT)", "Tam tasarım, yalnız MSE"),
         ("v2 − kontrol (seed 1)", "", "Tam tasarım + SC v2 (seed 1)", "Tam tasarım, yalnız MSE (seed 1)"),
         ("v2 − kontrol (seed 2)", "", "Tam tasarım + SC v2 (seed 2)", "Tam tasarım, yalnız MSE (seed 2)"),
         ("maskesiz v2 − maskesiz MSE", "GT hedefli SC, giriş Y (ızgara)", "Maskesiz + SC v2 (hedef GT)", "Maskesiz, yalnız MSE"),
         ("tam tasarım MSE − maskesiz MSE", "maske girişi, yalnız MSE", "Tam tasarım, yalnız MSE", "Maskesiz, yalnız MSE"),
         ("tam tasarım MSE − Deney C baseline", "maske girişi + ızgara reçetesi, yalnız MSE", "Tam tasarım, yalnız MSE", "Baseline (yalnız MSE)")]
for lab, ne, a, b in PAIRS:
    L.append(f"| {lab} | {ne} | {ci(sat(a) - sat(b))} |")
L += ["", "Mutlak değerler: " + ", ".join(f"{n} {sat(n).mean():.3f}" for n in lt[next(iter(lt))].keys()), ""]

L += ["## (c) Toplama düzeyi (madde 15)", "",
      "| model (ilk 100 val, SAM-IoU) | bölge ortalaması | görüntü ortalaması |", "|---|---|---|"]
ids100 = list(m2f.keys())[:100]
for n in ("Gri giriş", "GT-RGB", "Baseline (yalnız MSE)", "+ Consistency (pseudo-GT)", "+ Consistency (kapalı döngü)"):
    reg = [r["scores"][n]["sam"] for i in ids100 for r in m2f[i]["regions"] if r["scores"].get(n, {}).get("sam") is not None]
    im = [model_img(m2f, i, n, "sam") for i in ids100]
    L.append(f"| {n} | {np.mean(reg):.4f} | {np.nanmean(im):.4f} |")
L += ["", "Rapordaki tablo satırları bölge ortalaması, Δ sütunları görüntü düzeyi eşleşmiş fark: +0.041 (satır farkı) ≠ +0.038 (Δ).",
      "Deney C tablosu (0.720 / 0.647 / 0.620, PSNR 23.11) Colab notebook'unun kendi değerlendirmesinden; lokal script aynı",
      "görüntülerde farklı sayı veriyor (baseline 0.634, PSNR 23.39) ve fark görüntü sayısından değil (200 görüntüde de 0.642).",
      "İki tablo farklı değerlendirme kodundan; mutlak değerler kıyaslanmamalı, Δ'lar tutarlı (+0.044 / +0.038)."]
yaz("a3_gri_doygunluk.md", "\n".join(L) + "\n")
