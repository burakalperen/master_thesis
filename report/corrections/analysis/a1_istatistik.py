"""Adim A1 + A2 (rapor maddeleri 2, 4, 8, 14): mevcut olcum kayitlarindan, SAM kosmadan.
A1: v2 − kontrol (3 seed) icin dogru guven araliklari:
    (eski) havuz: 900 satiri bagimsiz sayan bootstrap (raporun yontemi, yeniden uretim)
    (yeni) goruntu-kume: her goruntude 3 seed ortalamasi, 300 goruntu uzerinde bootstrap
    (yeni) iki seviye: once seed'ler, sonra goruntuler yeniden orneklenir
    (yeni) seed-duzeyi t (df=2)
    + Holm: onceden ilan edilen 3 ana zincir (SAM, M2F SAM'siz, FastSAM SAM'siz), goruntu-kume Wilcoxon
A2: ayni protokolde (300 val, seed 42) Deney C / v1 / v2 / maskesiz yan yana; baseline − gri her zincirde.
Girdi (salt okuma): experiments/06_independent_segmentors/bagimsiz_segmentor_sonuc.json, ..._fastsam_sonuc.json
Cikti: report/corrections/output/a1_istatistik.md, a1_istatistik.json
"""
import os, sys
import numpy as np
from scipy.stats import wilcoxon, t as tdist
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from guvenli import BS, yaz, oku_json

B = 5000
m2f = oku_json(os.path.join(BS, "bagimsiz_segmentor_sonuc.json"))
fs = oku_json(os.path.join(BS, "bagimsiz_segmentor_fastsam_sonuc.json"))
METS = [(m2f, "sam", "SAM-IoU"), (m2f, "m2f_ref", "M2F SAM'siz"), (fs, "fsam_ref", "FastSAM SAM'siz"),
        (m2f, "m2f_pgt", "M2F pseudo-GT"), (fs, "fsam_pt", "FastSAM nokta pGT"), (fs, "fsam_best", "FastSAM en-iyi")]
M2, FS = "M2F SAM'siz", "FastSAM SAM'siz"
ANA = ["SAM-IoU", "M2F SAM'siz", "FastSAM SAM'siz"]
SEEDS = [("seed 42", "Tam tasarım + SC v2 (hedef GT)", "Tam tasarım, yalnız MSE"),
         ("seed 1", "Tam tasarım + SC v2 (seed 1)", "Tam tasarım, yalnız MSE (seed 1)"),
         ("seed 2", "Tam tasarım + SC v2 (seed 2)", "Tam tasarım, yalnız MSE (seed 2)")]
IDS = sorted(m2f.keys(), key=lambda k: list(m2f.keys()).index(k))  # kayit sirasi = val sirasi


def img_score(d, iid, name, key):
    v = [reg["scores"][name][key] for reg in d[iid]["regions"]
         if reg["scores"].get(name, {}).get(key) is not None]
    return np.mean(v) if v else np.nan


def dvec(d, key, a, b, ids):
    """goruntu duzeyi eslesmis fark (anahtarla hizali)."""
    return np.array([img_score(d, i, a, key) - img_score(d, i, b, key) for i in ids])


def boot_ci(x, rng):
    x = x[~np.isnan(x)]
    bs = x[rng.randint(0, len(x), (B, len(x)))].mean(1)
    return np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def holm(ps):
    o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, min(1, (m - r) * ps[i])); adj[i] = run
    return adj


def seed_analizi(ids, etiket, rng):
    L = [f"### v2 − kontrol, 3 seed, {len(ids)} val görüntüsü ({etiket})", "",
         "| metrik | ort Δ | (eski) havuz GA, n=3N | (yeni) görüntü-küme GA | (yeni) iki seviye GA | (yeni) seed-t GA (df=2) | Wilcoxon p (küme) | Holm p |",
         "|---|---|---|---|---|---|---|---|"]
    out, ps = {}, {}
    for d, key, kn in METS:
        D = np.stack([dvec(d, key, a, b, ids) for _, a, b in SEEDS])  # 3 x N
        ok = ~np.isnan(D).any(0); D = D[:, ok]
        pool = D.ravel(); lo0, hi0 = boot_ci(pool, rng)
        clus = D.mean(0); lo1, hi1 = boot_ci(clus, rng)
        # iki seviye: seed'leri (3, iadeli) sonra goruntuleri yeniden ornekle
        n = D.shape[1]; sidx = rng.randint(0, 3, (B, 3)); iidx = rng.randint(0, n, (B, n))
        two = np.array([D[sidx[k]][:, iidx[k]].mean() for k in range(B)])
        lo2, hi2 = np.percentile(two, 2.5), np.percentile(two, 97.5)
        sm = D.mean(1); se = sm.std(ddof=1) / np.sqrt(3); q = tdist.ppf(0.975, 2)
        lo3, hi3 = sm.mean() - q * se, sm.mean() + q * se
        p = wilcoxon(clus).pvalue
        out[kn] = dict(mean=float(clus.mean()), seed=[float(x) for x in sm], havuz=[lo0, hi0], kume=[lo1, hi1],
                       iki_seviye=[lo2, hi2], seed_t=[lo3, hi3], p_kume=float(p), n=int(n))
        if kn in ANA: ps[kn] = p
    adj = dict(zip(ps.keys(), holm(np.array(list(ps.values())))))
    f = lambda c: ("**" if (c[0] > 0 or c[1] < 0) else "") + f"[{c[0]:+.3f}, {c[1]:+.3f}]"
    for kn, r in out.items():
        r["p_holm"] = float(adj[kn]) if kn in adj else None
        ph = "" if r["p_holm"] is None else "%.1e" % r["p_holm"]
        L.append(f"| {kn} | {r['mean']:+.4f} | {f(r['havuz'])} | {f(r['kume'])} | {f(r['iki_seviye'])} | {f(r['seed_t'])} | "
                 f"{r['p_kume']:.1e} | {ph} |")
    L += ["", "Kalın: GA sıfırı dışlıyor. Holm yalnız önceden ilan edilmiş 3 ana zincire uygulandı.", ""]
    return L, out


def kars(a, b, ids, rng):
    row = {}
    for d, key, kn in METS[:3]:
        x = dvec(d, key, a, b, ids); x = x[~np.isnan(x)]
        lo, hi = boot_ci(x, rng); row[kn] = (float(x.mean()), lo, hi, float(wilcoxon(x).pvalue) if np.any(x != 0) else 1.0)
    pq = [(m2f[i]["pq"][a][0] - m2f[i]["pq"][b][0], m2f[i]["pq"][a][1] - m2f[i]["pq"][b][1]) for i in ids
          if m2f[i]["pq"] and a in m2f[i]["pq"] and b in m2f[i]["pq"]]
    row["pq"] = (float(np.mean([q[0] for q in pq])), float(np.mean([q[1] for q in pq]))) if pq else None
    return row


def main():
    rng = np.random.RandomState(0)
    L = ["# A1/A2 — İstatistik düzeltmeleri (salt okuma, mevcut kayıtlar)", ""]
    res = {}
    for ids, et in ((IDS[:300], "300 val"), (IDS[:100], "ilk 100 val")):
        l, o = seed_analizi(ids, et, rng); L += l; res[et] = o

    ids = IDS[:300]
    L += ["## A2 — Aynı protokolde yan yana (300 val, seed 42; görüntü düzeyi bootstrap %95 GA)", "",
          "| karşılaştırma | giriş / hedef / prompt | SAM-IoU | M2F SAM'siz | FastSAM SAM'siz | ΔPSNR / ΔLPIPS |", "|---|---|---|---|---|---|"]
    K = [("Deney C pGT − Deney C baseline", "Y / GT / nokta K=8", "+ Consistency (pseudo-GT)", "Baseline (yalnız MSE)"),
         ("Deney C kapalı döngü − Deney C baseline", "Y / gri(LoRA) / nokta K=8", "+ Consistency (kapalı döngü)", "Baseline (yalnız MSE)"),
         ("Deney C pGT − Deney C kapalı döngü", "hedef farkı (GT − gri)", "+ Consistency (pseudo-GT)", "+ Consistency (kapalı döngü)"),
         ("v1 − tam tasarım MSE", "[Y,m1] / gri(LoRA) / ızgara 8×8", "Tam tasarım + SC", "Tam tasarım, yalnız MSE"),
         ("v2 − tam tasarım MSE", "[Y,m1] / GT / ızgara 8×8", "Tam tasarım + SC v2 (hedef GT)", "Tam tasarım, yalnız MSE"),
         ("v2 − v1", "hedef farkı (GT − gri), aynı mimari", "Tam tasarım + SC v2 (hedef GT)", "Tam tasarım + SC"),
         ("maskesiz v2 − maskesiz MSE", "Y / GT / ızgara 8×8", "Maskesiz + SC v2 (hedef GT)", "Maskesiz, yalnız MSE"),
         ("maskesiz v2 − Deney C pGT", "prompt farkı (ızgara − nokta)", "Maskesiz + SC v2 (hedef GT)", "+ Consistency (pseudo-GT)"),
         ("maskesiz MSE − Deney C baseline", "aynı reçete olmalı (tekrar)", "Maskesiz, yalnız MSE", "Baseline (yalnız MSE)")]
    g = lambda r: ("**" if (r[1] > 0 or r[2] < 0) else "") + f"{r[0]:+.3f} [{r[1]:+.3f}, {r[2]:+.3f}]"
    res["A2"] = {}
    for lab, ac, a, b in K:
        r = kars(a, b, ids, rng); res["A2"][lab] = r
        pq = f"{r['pq'][0]:+.2f} / {r['pq'][1]:+.3f}" if r["pq"] else "–"
        L.append(f"| {lab} | {ac} | {g(r['SAM-IoU'])} | {g(r[M2])} | {g(r[FS])} | {pq} |")

    L += ["", "## Madde 8 — model − gri (aynı 300 / ilk 100 görüntü; gri = 'Gri giriş' kaydı)", "",
          "Not: kayıttaki 'Gri giriş' çözünürlüğü raporun gri-256 düzeltmesinden ayrı kontrol edilmeli (A5).", "",
          "| model − gri | görüntü | SAM-IoU | M2F SAM'siz | FastSAM SAM'siz |", "|---|---|---|---|---|"]
    res["gri"] = {}
    for n in ("Baseline (yalnız MSE)", "+ Consistency (pseudo-GT)", "Tam tasarım, yalnız MSE", "Tam tasarım + SC v2 (hedef GT)"):
        for ids2, et in ((IDS[:100], "100"), (IDS[:300], "300")):
            r = kars(n, "Gri giriş", ids2, rng); res["gri"][f"{n} | {et}"] = r
            L.append(f"| {n} | {et} | {g(r['SAM-IoU'])} | {g(r[M2])} | {g(r[FS])} |")
    yaz("a1_istatistik.md", "\n".join(L) + "\n")
    yaz("a1_istatistik.json", res)


if __name__ == "__main__":
    main()
