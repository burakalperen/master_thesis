"""Seri J ozeti: tum seri modelleri icin kontrol farki (COCO insan maskesi SAM-IoU, CDR, SAM-IoU pGT, M2F SAM'siz, PSNR, LPIPS).
Kontrol: arch=unet -> 'Maskesiz, yalnız MSE' (nomask_mse); arch=region -> 'Seri region_mse'. Goruntu duzeyi bootstrap %95 GA, Wilcoxon.
Kullanim: python3 experiments/08_local_series/summarize.py -> experiments/08_local_series/summary.md"""
import json, os, re, numpy as np
from scipy.stats import wilcoxon
B = os.environ.get("TEZ_BASE", "/Users/burak.ayaz/Desktop/burak_ws/master"); D = os.path.join(B, "experiments", "06_independent_segmentors"); S = os.path.join(B, "checkpoints", "seri")
EK = os.environ.get("OLCUM_EK", "")   # "_heldout": val 300-999 dosyalari -> experiments/08_local_series/ozet_heldout.md
rng = np.random.RandomState(0)
def ci(dd):
    dd = np.array(dd, float); dd = dd[~np.isnan(dd)]
    if len(dd) < 5: return "–"
    bs = [rng.choice(dd, len(dd)).mean() for _ in range(3000)]; p = wilcoxon(dd).pvalue if np.any(dd != 0) else 1.0
    lo, hi = np.percentile(bs, 2.5), np.percentile(bs, 97.5); st = "**" if (lo > 0 or hi < 0) else ""
    return f"{st}{dd.mean():+.4f}{st} [{lo:+.4f}, {hi:+.4f}] p={p:.1e} n={len(dd)}"
def img_means(d, name, key=None, filt=None):
    out = {}
    for k, r in d.items():
        regs = [g for g in r["regions"] if name in g["scores"] and (filt is None or filt(g))]
        v = [g["scores"][name] if key is None else g["scores"][name][key] for g in regs]; v = [x for x in v if x is not None]
        if v: out[k] = np.mean(v)
    return out
def paired(a, b):
    ks = sorted(set(a) & set(b)); return [a[k] - b[k] for k in ks]
def main():
    cc = json.load(open(os.path.join(D, f"coco_bolge_sonuc{EK}.json"))); pg = json.load(open(os.path.join(D, f"bagimsiz_segmentor_sonuc{EK}.json")))
    cd = json.load(open(os.path.join(D, f"cdr_model_sonuc{EK}.json")))
    tags = sorted(f[4:-5] for f in os.listdir(S) if f.startswith("cfg_"))
    names = {t: None for t in tags}
    any_rec = next(r for r in cc.values() if r["regions"])
    for n in any_rec["regions"][0]["scores"]:
        for t in tags:
            if n.startswith(f"Seri {t} ["): names[t] = n
    post = [n for n in any_rec["regions"][0]["scores"] if n.startswith("Test-zamanı")]   # K5 test-zamani baseline (cfg yok)
    def kontrol(t, cfg):
        """unet -> maskesiz MSE; region_mse* -> maskesiz MSE; region_bolge* -> ayni haritali region_mse; _s<k> ekli -> ayni seed'li kontrol."""
        m = re.search(r"_s(\d+)$", t); sfx = m.group(0) if m else ""; base = t[: -len(sfx)] if sfx else t
        if cfg["arch"] == "unet" or base.startswith("region_mse"):
            return names.get(f"nomask_mse{sfx}") if sfx else "Maskesiz, yalnız MSE"
        gri = cfg.get("region_dir", "masks") != "masks"
        return names.get(("region_mse_gri" if gri else "region_mse") + sfx) or "Maskesiz, yalnız MSE"
    f05 = lambda g: g["scores"]["GT-RGB"] >= 0.5
    L = [f"# Seri J — lokal tarama özeti{' (HELD-OUT val 300–999)' if EK else ''} (kontrol farkları; görüntü düzeyi bootstrap %95 GA; kalın = GA sıfırı dışlıyor)", "",
         "Kontrol: unet → `Maskesiz, yalnız MSE`; region (pGT) → `Seri region_mse`; region (gri-SAM haritası, J5) → `Seri region_mse_gri`; region_mse* → maskesiz MSE. COCO = insan maskesi hedefli SAM-IoU (birincil), çözülebilir = GT-IoU≥0.5 katmanı.", "",
         "| varyant | kontrol | COCO Δ (tümü) | COCO Δ (çözülebilir) | CDR Δ | SAM-IoU pGT Δ | M2F SAM'siz Δ | ΔPSNR / ΔLPIPS |", "|---|---|---|---|---|---|---|---|"]
    def satir(n, ctrl):
        row = [ci(paired(img_means(cc, n), img_means(cc, ctrl))), ci(paired(img_means(cc, n, None, f05), img_means(cc, ctrl, None, f05))),
               ci(paired({k: cd[k][n] for k in cd if n in cd[k]}, {k: cd[k][ctrl] for k in cd if ctrl in cd[k]})),
               ci(paired(img_means(pg, n, "sam"), img_means(pg, ctrl, "sam"))), ci(paired(img_means(pg, n, "m2f_ref"), img_means(pg, ctrl, "m2f_ref")))]
        pq = [(r["pq"][n][0] - r["pq"][ctrl][0], r["pq"][n][1] - r["pq"][ctrl][1]) for r in pg.values() if r.get("pq") and n in r["pq"] and ctrl in r["pq"]]
        pqs = f"{np.mean([q[0] for q in pq]):+.2f} dB / {np.mean([q[1] for q in pq]):+.4f}" if pq else "–"
        L.append(f"| {n} | {ctrl} | " + " | ".join(row) + f" | {pqs} |")
    for t in tags:
        n = names[t]; cfg = json.load(open(os.path.join(S, f"cfg_{t}.json")))
        if n is None: L.append(f"| {t} | – | ölçülmedi | | | | | |"); continue
        ctrl = kontrol(t, cfg)
        if ctrl is None or ctrl == n: L.append(f"| {n} | kontrol ölçülmedi | | | | | | |"); continue
        satir(n, ctrl)
    for n in post: satir(n, "Maskesiz, yalnız MSE")
    # J6: seed havuzu — ayni seed'li ciftlerin goruntu farklari birlestirilir (seed 42 + _s1 + _s2)
    havuz = {}
    for t in tags:
        m = re.search(r"_s(\d+)$", t); base = t[: -len(m.group(0))] if m else t
        if names.get(t) and base in tags and names.get(base): havuz.setdefault(base, []).append(t)
    for base, ts in havuz.items():
        if len(ts) < 2: continue
        ds = {k: [] for k in ("coco", "coco05", "cdr", "sam", "m2f")}; pqs = []; seeds = []
        for t in ts:
            n = names[t]; ctrl = kontrol(t, json.load(open(os.path.join(S, f"cfg_{t}.json"))))
            if not ctrl or ctrl == n or ctrl not in any_rec["regions"][0]["scores"]: continue
            seeds.append(t)
            ds["coco"] += paired(img_means(cc, n), img_means(cc, ctrl)); ds["coco05"] += paired(img_means(cc, n, None, f05), img_means(cc, ctrl, None, f05))
            ds["cdr"] += paired({k: cd[k][n] for k in cd if n in cd[k]}, {k: cd[k][ctrl] for k in cd if ctrl in cd[k]})
            ds["sam"] += paired(img_means(pg, n, "sam"), img_means(pg, ctrl, "sam")); ds["m2f"] += paired(img_means(pg, n, "m2f_ref"), img_means(pg, ctrl, "m2f_ref"))
            pqs += [(r["pq"][n][0] - r["pq"][ctrl][0], r["pq"][n][1] - r["pq"][ctrl][1]) for r in pg.values() if r.get("pq") and n in r["pq"] and ctrl in r["pq"]]
        if len(seeds) < 2: continue
        L.append(f"| **{base} — {len(seeds)} seed havuzu** ({', '.join(seeds)}) | aynı seed'li kontrol | " + " | ".join(ci(ds[k]) for k in ("coco", "coco05", "cdr", "sam", "m2f"))
                 + f" | {np.mean([q[0] for q in pqs]):+.2f} dB / {np.mean([q[1] for q in pqs]):+.4f} |")
    L += ["", "## Düzeyler", "", "| model | COCO (tümü) | CDR | SAM-IoU pGT | M2F SAM'siz | PSNR | LPIPS |", "|---|---|---|---|---|---|---|"]
    for n in ["Maskesiz, yalnız MSE", "Maskesiz + SC v2 (hedef GT)"] + [names[t] for t in tags if names[t]] + post:
        a = img_means(cc, n); c = [cd[k][n] for k in cd if n in cd[k]]; s = img_means(pg, n, "sam"); m = img_means(pg, n, "m2f_ref")
        if not a or not c or not s: continue
        pq = [r["pq"][n] for r in pg.values() if r.get("pq") and n in r["pq"]]
        L.append(f"| {n} | {np.mean(list(a.values())):.4f} | {np.mean(c):.4f} | {np.mean(list(s.values())):.4f} | {np.mean(list(m.values())):.4f} | "
                 f"{np.mean([q[0] for q in pq]):.2f} | {np.mean([q[1] for q in pq]):.4f} |")
    open(os.path.join(B, "experiments", "08_local_series", f"summary{EK}.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))
if __name__ == "__main__":
    main()
