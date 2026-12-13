"""Soru 1a — sağlamlık kontrolü (SADECE ÖLÇÜM): K=8 örneklemesi yerine
görüntüdeki TÜM bölgelerle modalite açığı doğrulaması.

İtiraz: "0.818→0.762 farkı, val'deki 27.613 bölgenin %28'ini (K=8/görüntü)
örneklediğiniz için böyle çıkmış olmasın?" Bu koşu aynı üç konfigürasyonu
(RGB / gri / gri+LoRA ep7 — hepsi aynı nokta prompt'ları) 1000 val
görüntüsünde, görüntü başına TÜM bölgelerle (üst sınır MAX_REGIONS) ölçer.

Başarı ölçütü: RGB > LoRA > gri sıralaması ve açığın ~%70 kapanma oranı
korunmalı; mutlak mIoU küçük bölgelerin gürültüsüyle biraz düşebilir.

Grafik YOK — ham sonuçlar bölge bölge JSON'a yazılır (bölge id, alan,
3 konfig IoU'su). Boyut kırılımı / histogram / eğri sonradan bu JSON'dan
çizilir; ölçüm tekrarlanmaz. Konsola özet tablo basar (özet de JSON'dan
yeniden üretilebilir).

ARA KAYITLI: her görüntüden sonra JSON'a yazar; kesilirse aynı komutla
kaldığı görüntüden devam eder. ~10-12 sn/görüntü -> 1000 görüntü ~3 saat.

Kullanim: python3 meeting2/soru1a_metrikler/tum_bolgeler_dogrulama_olcum.py
Cikti:    tum_bolgeler_dogrulama_sonuc.json
"""

import importlib.util
import json
import os

import numpy as np
import torch

_here = os.path.dirname(os.path.abspath(__file__))

spec = importlib.util.spec_from_file_location(
    "ev", os.path.join(_here, "unnecessary",
                       "epoch_bazinda_miou_degerlendirme.py"))
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

DEVICE = ev.DEVICE
EP = 7                               # resmi gri-SAM checkpoint'i
N_IMAGES = 1000
MAX_REGIONS = 48                     # goruntu basina bolge ust siniri
OUT_JSON = os.path.join(_here, "tum_bolgeler_dogrulama_sonuc.json")

# COCO boyut esikleri (piksel alani): kucuk < 32^2, orta < 96^2, buyuk geri kalan
SIZE_SMALL, SIZE_MED = 32 * 32, 96 * 96


def all_region_prompts(region_map, idx, max_regions=MAX_REGIONS):
    """TUM bolgeler (ust sinira kadar), bolge basina 1 nokta; goruntu-bazli
    sabit seed (SEED+idx) -> kosular arasi birebir ayni prompt'lar.
    Donus: coords (K,1,2), targets (K,S,S), ids, areas."""
    rng = np.random.RandomState(ev.SEED + idx)
    ids = torch.unique(region_map)
    ids = ids[ids > 0]
    if len(ids) == 0:
        return None, None, None, None
    if len(ids) > max_regions:
        ids = ids[rng.choice(len(ids), size=max_regions, replace=False)]
    coords, targets, areas = [], [], []
    for rid in ids:
        t = region_map == rid
        ys, xs = torch.where(t)
        j = rng.randint(len(ys))
        coords.append([float(xs[j]), float(ys[j])])
        targets.append(t.float())
        areas.append(int(len(ys)))
    return (torch.tensor(coords).unsqueeze(1), torch.stack(targets),
            [int(r) for r in ids], areas)


@torch.no_grad()
def config_ious(sam, sample, coords, targets, input_key, lora_on):
    ev.set_lora_enabled(sam, lora_on)
    x = sample[input_key].unsqueeze(0).to(DEVICE)
    emb = sam.image_encoder(ev.preprocess_for_sam(x, sam))
    h, w = sample["size"]
    ious = []
    for s0 in range(0, coords.shape[0], 16):      # decoder parcali (bellek)
        logits = ev.predict_region_masks(sam, emb, coords[s0:s0 + 16].to(DEVICE))
        pred = (logits[:, :h, :w] > 0).float()
        t = targets[s0:s0 + 16].to(DEVICE)[:, :h, :w]
        inter = (pred * t).sum(dim=(-2, -1))
        union = ((pred + t) > 0).float().sum(dim=(-2, -1)).clamp(min=1)
        ious.extend(round(v, 4) for v in (inter / union).tolist())
    return ious


def size_bin(area):
    return "kucuk" if area < SIZE_SMALL else ("orta" if area < SIZE_MED else "buyuk")


def summarize(results):
    """Ozet tablo — tamamen JSON'dan, yeniden uretilebilir."""
    keys = ["rgb", "gri", "lora"]
    region = {k: [] for k in keys}                       # bolge-ortalamasi
    image = {k: [] for k in keys}                        # goruntu-ortalamasi
    by_size = {b: {k: [] for k in keys} for b in ("kucuk", "orta", "buyuk")}
    for r in results.values():
        if r is None:
            continue
        for k in keys:
            region[k].extend(r[k])
            image[k].append(float(np.mean(r[k])))
        for a, *vals in zip(r["areas"], r["rgb"], r["gri"], r["lora"]):
            b = size_bin(a)
            for k, v in zip(keys, vals):
                by_size[b][k].append(v)

    def row(label, d):
        rgb, gri, lora = (float(np.mean(d[k])) for k in keys)
        kapanma = (lora - gri) / (rgb - gri) if rgb > gri else float("nan")
        n = len(d["rgb"])
        print(f"{label:22s} n={n:<7d} RGB={rgb:.4f}  gri={gri:.4f} "
              f"LoRA={lora:.4f}  acik={rgb - gri:+.4f}  kapanma=%{100 * kapanma:.0f}")

    print("\n=== TUM BOLGELER dogrulamasi ===")
    row("bolge-ortalamasi", region)
    row("goruntu-ortalamasi", image)
    for b in ("kucuk", "orta", "buyuk"):
        row(f"  boyut: {b}", by_size[b])
    print("(K=8 referansi, 1000 goruntu: RGB 0.8178 / gri 0.7619 / "
          "LoRA ep7 0.8010 — kapanma %70)")


def main():
    print(f"device: {DEVICE}")
    dataset = ev.PairedCocoDataset(ev.VAL_DIR, ev.IMG_SIZE, mask_dir=ev.VAL_MASK_DIR)
    sam = ev.build_sam_with_lora()
    state = torch.load(os.path.join(ev.CKPT_DIR, f"sam_lora_gray_epoch{EP}.pth"),
                       map_location="cpu")
    _, unexpected = sam.load_state_dict(state, strict=False)
    assert not unexpected

    results = {}
    if os.path.exists(OUT_JSON):
        results = json.load(open(OUT_JSON))
        print(f"ara kayit: {len(results)} goruntu hazir, devam ediliyor", flush=True)

    for idx in range(N_IMAGES):
        key = str(idx)
        if key in results:
            continue
        s = dataset[idx]
        coords, targets, ids, areas = all_region_prompts(s["mask"], idx)
        if coords is None:
            results[key] = None
            json.dump(results, open(OUT_JSON, "w"))
            continue
        results[key] = {
            "ids": ids, "areas": areas,
            "rgb": config_ious(sam, s, coords, targets, "rgb", lora_on=False),
            "gri": config_ious(sam, s, coords, targets, "gray", lora_on=False),
            "lora": config_ious(sam, s, coords, targets, "gray", lora_on=True),
        }
        json.dump(results, open(OUT_JSON, "w"))          # ara kayit
        done = sum(1 for v in results.values() if v is not None)
        if done % 25 == 0:
            print(f"  {done} goruntu bitti (son: val #{idx})", flush=True)

    summarize(results)
    print("DONE —", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()
