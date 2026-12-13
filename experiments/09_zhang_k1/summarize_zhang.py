"""K1 ozeti: Zhang tabaninda dort satir, kontrol farklari (goruntu duzeyi bootstrap %95 GA, Wilcoxon).
Kontrol: "Zhang kontrol" (fine-tune, enjeksiyon yok). Satirlar: kontrol − Zhang orijinal (fine-tune ne yapti),
rehber − kontrol, hakem − kontrol, medyan − kontrol; ayrica Maskesiz MSE ve Seri region_mse_gri − maskesiz MSE (eski taban, kiyas).
Renklilik (Hasler-Susstrunk) pq[2]'den; eski kayitlarda yoksa "–". Kullanim: python3 experiments/09_zhang_k1/summarize_zhang.py -> experiments/09_zhang_k1/summary_zhang.md"""
import json, os, sys, numpy as np
_here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(_here), "08_local_series"))
from summarize import B, D, EK, ci, img_means, paired   # Seri J ozet araclari

KONTROL = "Zhang kontrol [kontrol]"; ORIG = "Zhang orijinal (fine-tune yok)"


def main():
    cc = json.load(open(os.path.join(D, f"coco_bolge_sonuc{EK}.json"))); pg = json.load(open(os.path.join(D, f"bagimsiz_segmentor_sonuc{EK}.json")))
    cd = json.load(open(os.path.join(D, f"cdr_model_sonuc{EK}.json")))
    names = sorted({n for r in pg.values() for n in r.get("pq", {})})
    zh = [n for n in names if n.startswith("Zhang")]
    f05 = lambda g: g["scores"]["GT-RGB"] >= 0.5
    def row(n, ctrl):
        d = [ci(paired(img_means(cc, n), img_means(cc, ctrl))), ci(paired(img_means(cc, n, None, f05), img_means(cc, ctrl, None, f05))),
             ci(paired(img_means(pg, n, "m2f_ref"), img_means(pg, ctrl, "m2f_ref"))), ci(paired({k: cd[k][n] for k in cd if n in cd[k]}, {k: cd[k][ctrl] for k in cd if ctrl in cd[k]})),
             ci(paired(img_means(pg, n, "sam"), img_means(pg, ctrl, "sam")))]
        pq = [(r["pq"][n], r["pq"][ctrl]) for r in pg.values() if r.get("pq") and n in r["pq"] and ctrl in r["pq"]]
        dps = np.mean([a[0] - b[0] for a, b in pq]); dlp = np.mean([a[1] - b[1] for a, b in pq])
        cf = [a[2] - b[2] for a, b in pq if len(a) > 2 and len(b) > 2]
        return f"| {n} | {ctrl} | " + " | ".join(d) + f" | {dps:+.2f} dB / {dlp:+.4f} | {np.mean(cf):+.1f} |" if cf else f"| {n} | {ctrl} | " + " | ".join(d) + f" | {dps:+.2f} dB / {dlp:+.4f} | – |"
    L = [f"# K1 — Zhang tabaninda dort satir{' (HELD-OUT)' if EK else ''} (kontrol farklari; bootstrap %95 GA; kalin = GA sifiri dışlıyor)", "",
         "| varyant | kontrol | COCO Δ (tümü) | COCO Δ (çözülebilir) | M2F SAM'siz Δ | CDR Δ | SAM-IoU pGT Δ | ΔPSNR / ΔLPIPS | Δrenklilik |", "|---|---|---|---|---|---|---|---|---|"]
    if KONTROL in names and ORIG in names: L.append(row(KONTROL, ORIG))
    for n in zh:
        if n in (KONTROL, ORIG): continue
        if KONTROL in names: L.append(row(n, KONTROL))
    for n, c in [("Seri region_mse_gri [region/mse λ=0.0]", "Maskesiz, yalnız MSE"), ("Test-zamanı bölge medyanı (maskesiz MSE)", "Maskesiz, yalnız MSE")]:
        if n in names and c in names: L.append(row(n, c))
    L += ["", "## Düzeyler", "", "| model | COCO (tümü) | COCO (çözülebilir) | M2F SAM'siz | CDR | SAM-IoU pGT | PSNR | LPIPS | renklilik |", "|---|---|---|---|---|---|---|---|---|"]
    for n in ["Gri giriş 256→1024", "GT-RGB 256→1024", "Maskesiz, yalnız MSE", "Maskesiz + SC v2 (hedef GT)"] + zh:
        a = img_means(cc, n); a5 = img_means(cc, n, None, f05); m = img_means(pg, n, "m2f_ref"); s = img_means(pg, n, "sam"); c = [cd[k][n] for k in cd if n in cd[k]]
        pq = [r["pq"][n] for r in pg.values() if r.get("pq") and n in r["pq"]]
        if not a or not pq: continue
        cf = [q[2] for q in pq if len(q) > 2]
        L.append(f"| {n} | {np.mean(list(a.values())):.4f} | {np.mean(list(a5.values())):.4f} | {np.mean(list(m.values())):.4f} | {np.mean(c) if c else float('nan'):.4f} | {np.mean(list(s.values())):.4f} | "
                 f"{np.mean([q[0] for q in pq if np.isfinite(q[0])]):.2f} | {np.mean([q[1] for q in pq]):.4f} | {np.mean(cf):.1f} |" if cf else
                 f"| {n} | {np.mean(list(a.values())):.4f} | {np.mean(list(a5.values())):.4f} | {np.mean(list(m.values())):.4f} | {np.mean(c) if c else float('nan'):.4f} | {np.mean(list(s.values())):.4f} | "
                 f"{np.mean([q[0] for q in pq if np.isfinite(q[0])]):.2f} | {np.mean([q[1] for q in pq]):.4f} | – |")
    open(os.path.join(_here, f"summary_zhang{EK}.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
