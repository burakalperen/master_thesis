"""Meeting 5 — duyarlilik + secicilik v2 ISTATISTIGI (SAM'siz, saniyelik).
duyarlilik_secicilik_sonuc.json'dan:
  * kademe tablolari: her varyant icin mIoU / bIoU / PSNR / LPIPS / CDR (goruntu-ortalamali)
  * dusus = metrik(orijinal) - metrik(varyant), goruntu bazinda
  * secicilik orani = mean(dusus_tasma) / mean(dusus_kontrol), goruntu-bazli bootstrap %95 GA
  * monotonluk (5/5 kademe), Wilcoxon (tasma vs kontrol dususu, eslesmis)
  * 2x2 figur: mIoU / bIoU / LPIPS / CDR, x = doz kademesi, A, B ve kontrol egrileri
Kullanim: python3 meeting5/duyarlilik_secicilik_v2/duyarlilik_secicilik_istatistik.py
Cikti:    duyarlilik_secicilik_ozet.md, duyarlilik_secicilik_egrileri.png
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

_here = os.path.dirname(os.path.abspath(__file__))
IN_JSON = os.path.join(_here, "duyarlilik_secicilik_sonuc.json")
OUT_MD = os.path.join(_here, "duyarlilik_secicilik_ozet.md")
OUT_PNG = os.path.join(_here, "duyarlilik_secicilik_egrileri.png")
DOSES = [2, 4, 8, 16, 32]
ALPHAS = [0.25, 0.5, 0.75, 1.0]
N_BOOT = 2000
SEED = 0


def img_metric(v, key):
    if key in ("iou", "biou"):
        return float(np.mean(v[key]))
    x = v.get(key)
    return float("nan") if x is None else float(x)


def collect(results, variant, key):
    """Goruntu-bazli deger dizisi (varyanti olan goruntuler)."""
    return np.array([img_metric(r["variants"][variant], key)
                     for r in results.values() if variant in r["variants"]])


def drops(results, variant, key):
    """Goruntu-bazli dusus: orijinal - varyant (LPIPS'te varyant - orijinal)."""
    out = []
    for r in results.values():
        if variant not in r["variants"]:
            continue
        o, v = img_metric(r["variants"]["orijinal"], key), img_metric(r["variants"][variant], key)
        out.append(v - o if key == "lpips" else o - v)
    return np.array(out)


def boot_ratio(a, b, rng):
    """mean(a)/mean(b) icin goruntu-bazli bootstrap %95 GA (a, b ayni goruntuler)."""
    n = len(a)
    idx = rng.randint(0, n, size=(N_BOOT, n))
    num, den = a[idx].mean(1), b[idx].mean(1)
    den = np.where(np.abs(den) < 1e-9, np.nan, den)
    r = num / den
    return float(np.nanpercentile(r, 2.5)), float(np.nanpercentile(r, 97.5))


def fmt(x, nd=4):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def main():
    with open(IN_JSON) as f:
        results = json.load(f)
    n = len(results)
    rng = np.random.RandomState(SEED)
    lines = [f"# Duyarlılık + seçicilik v2 — özet ({n} görüntü)\n"]

    # ---- kademe tablolari ----
    keys = [("iou", "mIoU"), ("biou", "bIoU"), ("psnr", "PSNR"), ("lpips", "LPIPS"), ("cdr", "CDR")]
    for gen, ctrl, title in (("A", "C1A", "A — kenar-duyarlı sızıntı vs C1 bant kaydırma"),
                             ("B", "C1B", "B — chroma alt-örnekleme vs C1 bant kaydırma")):
        lines.append(f"\n## {title}\n")
        lines.append("| s | " + " | ".join(f"{m} taşma | {m} kontrol" for _, m in keys) + " | n |")
        lines.append("|---|" + "---|---|" * len(keys) + "---|")
        o = {k: np.nanmean(collect(results, "orijinal", k)) for k, _ in keys}
        lines.append("| 0 | " + " | ".join(f"{fmt(o[k])} | {fmt(o[k])}" for k, _ in keys) + f" | {n} |")
        for s in DOSES:
            cells = []
            for k, _ in keys:
                cells.append(f"{fmt(np.nanmean(collect(results, f'{gen} s={s}', k)))} | "
                             f"{fmt(np.nanmean(collect(results, f'{ctrl} s={s}', k)))}")
            lines.append(f"| {s} | " + " | ".join(cells) + f" | {len(collect(results, f'{gen} s={s}', 'iou'))} |")

        # secicilik + monotonluk
        lines.append(f"\n**Seçicilik (düşüş oranı taşma/kontrol, bootstrap %95 GA) ve Wilcoxon p:**\n")
        lines.append("| s | mIoU oran [GA] | bIoU oran [GA] | LPIPS oran [GA] | CDR oran [GA] | mIoU Wilcoxon p |")
        lines.append("|---|---|---|---|---|---|")
        for s in DOSES:
            cells = []
            for k in ("iou", "biou", "lpips", "cdr"):
                a, b = drops(results, f"{gen} s={s}", k), drops(results, f"{ctrl} s={s}", k)
                m = ~(np.isnan(a) | np.isnan(b))
                a, b = a[m], b[m]
                if len(a) < 3 or abs(b.mean()) < 1e-9:
                    cells.append("—")
                    continue
                lo, hi = boot_ratio(a, b, rng)
                cells.append(f"{a.mean() / b.mean():.1f}× [{lo:.1f}, {hi:.1f}]")
            a, b = drops(results, f"{gen} s={s}", "iou"), drops(results, f"{ctrl} s={s}", "iou")
            try:
                p = wilcoxon(a, b, alternative="greater").pvalue
            except ValueError:
                p = float("nan")
            lines.append(f"| {s} | " + " | ".join(cells) + f" | {p:.1e} |")
        curve = [np.nanmean(collect(results, f"{gen} s={s}", "iou")) for s in DOSES]
        mono = all(curve[i] > curve[i + 1] for i in range(len(curve) - 1)) and o["iou"] > curve[0]
        bcurve = [np.nanmean(collect(results, f"{gen} s={s}", "biou")) for s in DOSES]
        lines.append(f"\nMonotonluk (mIoU, 0→32): **{'EVET' if mono else 'HAYIR'}** — "
                     + " → ".join(f"{v:.3f}" for v in [o['iou']] + curve))
        lines.append(f"bIoU düşüşü s=32: {o['biou'] - bcurve[-1]:.3f} vs mIoU düşüşü {o['iou'] - curve[-1]:.3f} "
                     f"→ sınır metriği {'daha dik' if (o['biou'] - bcurve[-1]) > (o['iou'] - curve[-1]) else 'daha dik DEĞİL'}")
        tav = [np.mean([r["variants"][f"{ctrl} s={s}"]["tavan"] for r in results.values()
                        if f"{ctrl} s={s}" in r["variants"]]) for s in DOSES]
        lines.append("Kontrol tavan oranı (hedef MSE'ye ulaşamayan görüntüler): "
                     + ", ".join(f"s={s}: {t:.0%}" for s, t in zip(DOSES, tav)))

    # ---- ek kontroller C2 / C3 (A'ya eslenmis) ----
    lines.append("\n## Ek kontroller (A'nın MSE'sine eşlenmiş; ilk N_CTRL_EXTRA görüntü)\n")
    lines.append("| s | A mIoU | C2 iç-bölge mIoU | C3 global mIoU | A PSNR | C2 PSNR | C3 PSNR | n | C2 tavan | C3 tavan |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for s in DOSES:
        sub = {k: r for k, r in results.items() if f"C2 s={s}" in r["variants"]}
        if not sub:
            continue
        g = lambda v, key: np.nanmean([img_metric(r["variants"][v], key) for r in sub.values()])
        t2 = np.mean([r["variants"][f"C2 s={s}"]["tavan"] for r in sub.values()])
        t3 = np.mean([r["variants"][f"C3 s={s}"]["tavan"] for r in sub.values()])
        lines.append(f"| {s} | {g(f'A s={s}', 'iou'):.4f} | {g(f'C2 s={s}', 'iou'):.4f} | {g(f'C3 s={s}', 'iou'):.4f} | "
                     f"{g(f'A s={s}', 'psnr'):.1f} | {g(f'C2 s={s}', 'psnr'):.1f} | {g(f'C3 s={s}', 'psnr'):.1f} | "
                     f"{len(sub)} | {t2:.0%} | {t3:.0%} |")

    # ---- D: interpolasyon ----
    lines.append("\n## D — gerçek hata yönünde interpolasyon (GT → baseline U-Net chroma)\n")
    lines.append("| α | mIoU | bIoU | PSNR | LPIPS | CDR |")
    lines.append("|---|---|---|---|---|---|")
    o = {k: np.nanmean(collect(results, "orijinal", k)) for k, _ in keys}
    lines.append("| 0 | " + " | ".join(fmt(o[k]) for k, _ in keys) + " |")
    dcurve = []
    for a in ALPHAS:
        vals = [np.nanmean(collect(results, f"D a={a}", k)) for k, _ in keys]
        dcurve.append(vals[0])
        lines.append(f"| {a} | " + " | ".join(fmt(v) for v in vals) + " |")
    mono_d = all(x > y for x, y in zip([o["iou"]] + dcurve[:-1], dcurve))
    lines.append(f"\nMonotonluk (mIoU, α 0→1): **{'EVET' if mono_d else 'HAYIR'}**")

    # ---- Y kontrolu ----
    dy = max(img_metric(v, "dY_max") for r in results.values() for v in r["variants"].values())
    lines.append(f"\n|ΔY|max (tüm varyantlar): {dy:.4f}  (0 beklenir; clamp kaynaklı küçük sapma kabul)")

    with open(OUT_MD, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))

    # ---- figur ----
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    panels = [("iou", "mIoU"), ("biou", "Boundary-IoU"), ("lpips", "LPIPS"), ("cdr", "CDR")]
    x = [0] + DOSES
    for ax, (k, label) in zip(axes.ravel(), panels):
        o = np.nanmean(collect(results, "orijinal", k))
        for v, style, name in (("A", "-o", "A kenar-duyarlı sızıntı"), ("C1A", "--o", "C1 kontrol (A'ya eş-PSNR)"),
                               ("B", "-s", "B chroma alt-örnekleme"), ("C1B", "--s", "C1 kontrol (B'ye eş-PSNR)"),
                               ("C2", ":^", "C2 iç-bölge (A'ya eş-PSNR)"), ("C3", ":v", "C3 global (A'ya eş-PSNR)")):
            ys = [o] + [np.nanmean(collect(results, f"{v} s={s}", k)) for s in DOSES]
            if np.all(np.isnan(ys[1:])):
                continue
            ax.plot(range(len(x)), ys, style, label=name, color={"A": "C3", "C1A": "C3", "B": "C0", "C1B": "C0",
                                                                "C2": "C2", "C3": "C7"}[v])
        ax.set_xticks(range(len(x)))
        ax.set_xticklabels([str(s) for s in x])
        ax.set_xlabel("doz s (px / çarpan)")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"Duyarlılık (düz çizgi) ve seçicilik (kesikli = eş-PSNR kontrol) — {n} görüntü, orijinal SAM, K=8")
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=130)
    print(f"-> {OUT_MD}\n-> {OUT_PNG}")


if __name__ == "__main__":
    main()
