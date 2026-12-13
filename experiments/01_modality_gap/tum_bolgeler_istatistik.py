"""Soru 1a — tüm-bölge istatistikleri: tum_bolgeler_dogrulama_sonuc.json'dan,
SAM'siz, saniyelik. Koşu sürerken de çalışır (ara kayıttaki görüntülerle).

Bastıkları:
  1. Konfig ortalamaları (bölge- ve görüntü-ortalaması) + açık + kapanma %
     — K=8 doğrulaması: sıralama (RGB > LoRA > gri) ve ~%70 korunuyor mu?
  2. Grinin hasar dağılımı: % hasarsız / hafif / çöküş / gri>RGB
     — "hasar kuyrukta" iddiasının 1000-görüntülük sayısı
  3. LoRA bilançosu (griye göre iyi mi kötü mü):
     - tüm bölgelerde: % artan / değişmez / azalan, ortalama değişim
     - hasarlı bölgelerde (gri kaybı >= 0.1): % iyileşen, % tam kurtarılan
     - hasarsız bölgelerde: % gerileyen + ortalama bedel
  4. COCO boyut kırılımı (küçük/orta/büyük) konfig ortalamaları

Kullanim: python3 experiments/01_modality_gap/tum_bolgeler_istatistik.py
"""

import json
import os

import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
IN_JSON = os.path.join(_here, "tum_bolgeler_dogrulama_sonuc.json")

EPS = 0.01                 # "degismez" bandi (olcum gurultusunun icinde)
DMG = 0.10                 # "hasarli bolge" esigi (gri kaybi)
SIZE_SMALL, SIZE_MED = 32 * 32, 96 * 96


def main():
    data = json.load(open(IN_JSON))
    rows, areas = [], []
    n_img = 0
    for r in data.values():
        if r is None:
            continue
        n_img += 1
        rows.extend(zip(r["rgb"], r["gri"], r["lora"]))
        areas.extend(r["areas"])
    a = np.array(rows)
    rgb, gri, lora = a[:, 0], a[:, 1], a[:, 2]
    areas = np.array(areas)
    print(f"{n_img} goruntu, {len(a)} bolge — {IN_JSON}\n")

    # 1 — konfig ortalamalari + kapanma
    def kapanma(r, g, l):
        return 100 * (l - g) / (r - g) if r > g else float("nan")
    print("=== 1. Konfig ortalamalari (K=8 dogrulamasi) ===")
    print(f"bolge-ort.:   RGB {rgb.mean():.4f} / gri {gri.mean():.4f} / "
          f"LoRA {lora.mean():.4f}  → acik {rgb.mean() - gri.mean():.4f}, "
          f"kapanma %{kapanma(rgb.mean(), gri.mean(), lora.mean()):.0f}")
    img_means = {}
    for k, v in (("rgb", rgb), ("gri", gri), ("lora", lora)):
        img_means[k] = []
    i0 = 0
    for r in data.values():
        if r is None:
            continue
        n = len(r["rgb"])
        img_means["rgb"].append(rgb[i0:i0 + n].mean())
        img_means["gri"].append(gri[i0:i0 + n].mean())
        img_means["lora"].append(lora[i0:i0 + n].mean())
        i0 += n
    mr, mg, ml = (float(np.mean(img_means[k])) for k in ("rgb", "gri", "lora"))
    print(f"goruntu-ort.: RGB {mr:.4f} / gri {mg:.4f} / LoRA {ml:.4f}  "
          f"→ kapanma %{kapanma(mr, mg, ml):.0f}")
    print("(K=8 referansi: RGB 0.8178 / gri 0.7619 / LoRA 0.8010 — kapanma %70)\n")

    # 2 — grinin hasar dagilimi
    dg = rgb - gri
    print("=== 2. Grinin hasari (RGB → gri) ===")
    print(f"hasarsiz (|fark|<0.05): %{100 * np.mean(np.abs(dg) < 0.05):.1f}")
    print(f"hafif    (0.05–0.5):    %{100 * np.mean((dg >= 0.05) & (dg < 0.5)):.1f}")
    print(f"cokus    (>0.5):        %{100 * np.mean(dg >= 0.5):.1f}")
    print(f"gri > RGB (gurultu):    %{100 * np.mean(dg <= -0.05):.1f}\n")

    # 3 — LoRA bilancosu (griye gore iyi mi kotu mu)
    dl = lora - gri
    print("=== 3. LoRA bilancosu (gri → gri+LoRA) ===")
    print(f"tum bolgeler: artan %{100 * np.mean(dl > EPS):.1f} / "
          f"degismez %{100 * np.mean(np.abs(dl) <= EPS):.1f} / "
          f"azalan %{100 * np.mean(dl < -EPS):.1f}  (ort. {dl.mean():+.4f})")
    dmg = dg >= DMG
    print(f"hasarli bolgeler (gri kaybi>={DMG}, n={int(dmg.sum())}): "
          f"iyilesen %{100 * np.mean(dl[dmg] > EPS):.1f} / "
          f"tam kurtarilan %{100 * np.mean((rgb[dmg] - lora[dmg]) < 0.05):.1f}")
    ok = ~dmg
    kot = dl[ok] < -EPS
    print(f"hasarsiz bolgeler (n={int(ok.sum())}): gerileyen %{100 * np.mean(kot):.1f}"
          + (f" (ort. bedel {dl[ok][kot].mean():+.4f})" if kot.any() else "") + "\n")

    # 4 — boyut kirilimi
    print("=== 4. Boyut kirilimi (COCO esikleri) ===")
    for label, m in (("kucuk <32^2", areas < SIZE_SMALL),
                     ("orta", (areas >= SIZE_SMALL) & (areas < SIZE_MED)),
                     ("buyuk >=96^2", areas >= SIZE_MED)):
        if not m.any():
            continue
        print(f"{label:14s} n={int(m.sum()):<6d} RGB {rgb[m].mean():.4f} / "
              f"gri {gri[m].mean():.4f} / LoRA {lora[m].mean():.4f}  "
              f"kapanma %{kapanma(rgb[m].mean(), gri[m].mean(), lora[m].mean()):.0f}")


if __name__ == "__main__":
    main()
