"""Soru 3 — 2AFC istatistikleri: metrik_2afc_olcum_sonuc.json'dan, SAM'siz,
saniyelik. Her eslesmis cift icin metrik basina uc sayi:

  - 2AFC dogrulugu: kac goruntude tasmali varyanti ikizinden kotu siraladi
    (beraberlik = 0.5 puan — standart 2AFC kurali)
  - AUC: goruntu-bazi bozulma skorlari uzerinden tasmali/tasmasiz ayirma
    gucu, esiksiz (1.0 mukemmel, 0.5 yazi-tura)
  - Cohen's d: iki bozulma dagiliminin ayrikligi (buyuk = genis marj)

Bozulma skoru tanimlari (hepsinde buyuk = daha bozuk):
  mIoU: miou(orijinal) - miou(v) · PSNR: -psnr(v) · LPIPS: lpips(v)
  CDR: 1 - cdr(v)

Kullanim: python3 experiments/04_metric_case_study/metrik_2afc_istatistik.py
"""

import json
import os

import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
IN_JSON = os.path.join(_here, "metrik_2afc_olcum_sonuc.json")

PAIRS = [
    ("bleeding r=32", "kontrol (eşit-PSNR @r32)"),
    ("bleeding r=32", "kontrol (eşit-LPIPS @r32)"),
    ("altörnekleme ×16", "kontrol (eşit-PSNR @×16)"),
]
# metrik -> (anahtar, "bozulma skoru" fonksiyonu; buyuk = daha bozuk)
METRICS = {
    "mIoU":  lambda v, o: o["miou"] - v["miou"],
    "PSNR":  lambda v, o: -(v["psnr"] if v["psnr"] is not None else 1e9),
    "LPIPS": lambda v, o: v["lpips"],
    "CDR":   lambda v, o: 1.0 - v["cdr"],
}


def auc(pos, neg):
    """Mann-Whitney AUC: P(pos > neg) + 0.5*P(esit)."""
    pos, neg = np.asarray(pos), np.asarray(neg)
    gt = (pos[:, None] > neg[None, :]).mean()
    eq = (pos[:, None] == neg[None, :]).mean()
    return gt + 0.5 * eq


def cohens_d(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    sp = np.sqrt((pos.var(ddof=1) + neg.var(ddof=1)) / 2)
    return (pos.mean() - neg.mean()) / sp if sp > 0 else float("inf")


def main():
    data = json.load(open(IN_JSON))
    rows = [v for v in data.values() if v is not None]
    print(f"{len(rows)} goruntu okundu — {IN_JSON}\n")

    for a, b in PAIRS:
        print(f"=== {a}  ↔  {b} ===")
        print(f"{'metrik':8s} {'2AFC':>12s} {'AUC':>7s} {'Cohen d':>9s}")
        for name, score in METRICS.items():
            da = [score(r[a], r["orijinal"]) for r in rows]
            db = [score(r[b], r["orijinal"]) for r in rows]
            wins = sum(1.0 if x > y else (0.5 if x == y else 0.0)
                       for x, y in zip(da, db))
            print(f"{name:8s} {wins:6.1f}/{len(rows):<5d} "
                  f"{auc(da, db):7.3f} {cohens_d(da, db):9.2f}")
        print()


if __name__ == "__main__":
    main()
