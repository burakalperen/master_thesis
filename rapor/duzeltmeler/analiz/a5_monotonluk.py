"""Adim A5 (rapor maddesi 9 + Spearman yonu): doz merdiveni kaydindan, SAM kosmadan.
- 'kesin monoton' tanimi (bolge_istatistik.py): 5 doz (42→26 dB) boyunca np.diff(skor) < 0. Rastgele sira altinda olasilik 1/5! = %0.83.
- Spearman: spearmanr(dB, skor). dB azaldikca (doz artinca) skor dusuyorsa rho > 0 → BEKLENEN yon.
- Bolge dagilimi: 26 dB − orijinal Δ'nin ortalamasi, medyani, dusen bolge orani; ortalama ile medyan neden ayrisiyor.
Girdi: meeting5/duyarlilik_secicilik_v2/bolge_olcum_sonuc.json (salt okuma)
Cikti: rapor/duzeltmeler/cikti/a5_monotonluk.md
"""
import os, sys
import numpy as np
from scipy.stats import spearmanr, wilcoxon
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from guvenli import DS2, yaz, oku_json

R = oku_json(os.path.join(DS2, "bolge_olcum_sonuc.json"))
DOZ = ["42", "38", "34", "30", "26"]; dnum = np.array([42, 38, 34, 30, 26.])
V = [("T1_diffusion", "diffusion (taşma)"), ("T2_altorn", "alt-örnekleme (taşma)"), ("T3_Aprime", "A′ sızıntı (taşma)"),
     ("K1_global", "global kayma (kontrol)"), ("K2_ton", "ton döndürme (kontrol)"), ("K3_ic", "iç-bölge (kontrol)"), ("K4_bant", "bant kaydırma (kontrol)")]
rng = np.random.RandomState(0)


def ci(x):
    bs = x[rng.randint(0, len(x), (5000, len(x)))].mean(1)
    return np.percentile(bs, 2.5), np.percentile(bs, 97.5)


# rastgele-sira referansi (simulasyon, baglar yok)
sim = np.mean([np.all(np.diff(rng.rand(5)) < 0) for _ in range(200000)]) * 100
L = ["# A5 — Doz merdiveni: monotonluk referansı, Spearman yönü, bölge dağılımı", "",
     f"Rastgele sıra altında 5 dozda kesin monoton düşüş olasılığı: 1/120 = %0.83 (simülasyon %{sim:.2f}).", "",
     "Spearman `spearmanr(dB, skor)`: dB küçüldükçe (doz arttıkça) skor düşüyorsa ρ > 0 → **beklenen yön**.", ""]
for met, ad in (("iou", "SC (bölge IoU)"), ("biou", "Boundary-IoU")):
    L += [f"## {ad}", "", "| varyant | n | kesin monoton % | ort ρ (ρ>0 = beklenen) | ρ>0 bölge % | 26 dB − orijinal: ort [%95 GA] | medyan | düşen bölge % | Wilcoxon p |",
          "|---|---|---|---|---|---|---|---|---|"]
    for k, ad2 in V:
        arr, o = [], []
        for r in R.values():
            vv = r["varyant"].get(k, {})
            if all(d in vv and vv[d].get(met) is not None for d in DOZ) and r["orijinal"].get(met) is not None:
                arr.append([vv[d][met] for d in DOZ]); o.append(r["orijinal"][met])
        if not arr: continue
        arr, o = np.array(arr), np.array(o)
        mono = np.mean([np.all(np.diff(v) < 0) for v in arr]) * 100
        rh = np.array([spearmanr(dnum, v).correlation for v in arr if np.std(v) > 0])
        dd = arr[:, -1] - o; lo, hi = ci(dd)
        p = wilcoxon(dd).pvalue if np.any(dd != 0) else 1
        L.append(f"| {ad2} | {len(arr)} | {mono:.0f} | {np.nanmean(rh):+.2f} | {np.mean(rh > 0)*100:.0f} | {dd.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] | "
                 f"{np.median(dd):+.4f} | {np.mean(dd < 0)*100:.0f} | {p:.1e} |")
    L.append("")
L += ["Okuma: 'kesin monoton %' rastgele düzeyin (%0.8) çok üstünde ve taşma ile kontrol varyantlarında benzer; doğru kıyas kontrollerle.",
      "Ortalama ile medyan ayrışıyorsa, ortalamayı az sayıda büyük sıçrama (maskenin başka bölgeye atlaması/geri dönmesi) belirliyor demektir."]
yaz("a5_monotonluk.md", "\n".join(L) + "\n")
