"""Ortak yardimcilar: yalniz okuma yollari + ustune yazmayan cikti yazici.
Tum ciktilar report/corrections/output/ altina gider; dosya varsa HATA verir (mevcut hicbir dosya ezilmez).
"""
import os, json

KOK = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
CIKTI = os.path.join(KOK, "report", "corrections", "output")
BS = os.path.join(KOK, "experiments", "06_independent_segmentors")
DS2 = os.path.join(KOK, "experiments", "07_dose_ladder")


def yaz(ad, icerik):
    yol = os.path.join(CIKTI, ad)
    if os.path.exists(yol):
        raise FileExistsError(f"{yol} zaten var; ustune yazilmaz. Yeni ad ver.")
    with open(yol, "x") as f:  # 'x' modu: dosya varsa acmaz
        f.write(icerik if isinstance(icerik, str) else json.dumps(icerik, indent=1, ensure_ascii=False))
    print("yazildi:", yol)
    return yol


def oku_json(yol):
    with open(yol) as f:
        return json.load(f)
