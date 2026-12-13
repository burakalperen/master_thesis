"""Soru 3 — sentetik bleeding gorseli: elle bleeding ekledigimizde goruntu
nasil gozukuyor ve metrikler (mIoU / PSNR / LPIPS) ne veriyor?

Deney B'nin (notebooks/06_eval_bleeding_sensitivity.ipynb, 500 goruntu) goruntu-bazli,
gorsel ozeti. Satir = bir val goruntusu; sutunlar:

  1. orijinal GT
  2. bleeding r=8    (her bolgenin ortalama chroma'si 8 px komsuya tasirilir)
  3. bleeding r=16
  4. bleeding r=32
  5. esit-PSNR kontrol (r=32'nin MSE'siyle eslesen global chroma kaymasi —
     tasma YOK, sadece renkler global yanlis)

Protokol: 1-click (ana protokolle ayni), ama goruntu basina K=8 degil TUM
bolgeler olculur (goruntu-bazli gurultuyu dusurmek icin; iou_dusus_haritasi
ile ayni yaklasim). Goruntu secimi kriterli: ilk N_SCAN goruntu orijinal ve
r=16 bleeding ile olculur, mIoU kaybi en buyuk N_SHOW goruntu gosterilir
(cherry-pick degil — "hasarin gorunur oldugu" ornekler, kritik_vakalar
seridindeki mantikla). Zoom kutusu, IoU'su en cok dusen bolgenin sinirina
ortalanir; tasma halesi buyutmede gozle secilir.

NOT (onceki surum): bolge basina 3-nokta prompt'u denendi; cok-nokta SAM'i
renk ipucundan bagimsizlastirdigi icin bleeding hasarini silikleştirdi/ters
cevirdi — hasar sinyali 1-click belirsizliginde yasiyor. 1-nokta'ya donuldu.

Kullanim: python3 experiments/04_metric_case_study/sentetik_bleeding_gorseli_uret.py
Ciktilar: sentetik_bleeding_gorseli.png · sentetik_bleeding_gorseli_sonuc.json
"""

import importlib.util
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

_here = os.path.dirname(os.path.abspath(__file__))

spec = importlib.util.spec_from_file_location(
    "ev", os.path.join(_here, "..", "01_modality_gap", "core",
                       "sam_lora_core.py"))
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

DEVICE = ev.DEVICE
N_SCAN = 40                                  # hasar taramasi (orijinal + r=16)
N_PAGES = 5                                  # sayfa sayisi (sayfa basina 3 satir)
PER_PAGE = 3                                 # sayfa basina goruntu
MAX_REGIONS = 48                             # goruntu basina bolge ust siniri
RADII = [8, 16, 32]                          # bleeding siddetleri
SCAN_R = 16                                  # secim bu siddetteki kayba gore
ZOOM = 300                                   # zoom kutusu kenari (1024 olceginde)
OUT_JSON = os.path.join(_here, "sentetik_bleeding_gorseli_sonuc.json")
SCAN_JSON = os.path.join(_here, "sentetik_bleeding_tarama.json")


def out_png(page):
    return os.path.join(_here, f"sentetik_bleeding_gorseli_{page}.png")


# ---- sentetik bleeding operatoru (notebooks/06_eval_bleeding_sensitivity.ipynb'den) ----

def rgb_to_ycbcr(rgb):
    r, g, b = rgb[0], rgb[1], rgb[2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = (b - y) * 0.564 + 0.5
    cr = (r - y) * 0.713 + 0.5
    return y, cb, cr


def ycbcr_to_rgb(y, cb, cr):
    r = y + 1.403 * (cr - 0.5)
    b = y + 1.773 * (cb - 0.5)
    g = (y - 0.299 * r - 0.114 * b) / 0.587
    return torch.stack([r, g, b]).clamp(0.0, 1.0)


def dilate(mask, radius):
    if radius == 0:
        return mask
    m = mask[None, None]
    m = F.max_pool2d(m, (2 * radius + 1, 1), stride=1, padding=(radius, 0))
    m = F.max_pool2d(m, (1, 2 * radius + 1), stride=1, padding=(0, radius))
    return m[0, 0]


def synth_bleed(rgb, region_map, radius):
    """Y sabit; her bolgenin ortalama chroma'si `radius` px komsuya tasar."""
    if radius == 0:
        return rgb
    y, cb, cr = rgb_to_ycbcr(rgb)
    cb_out, cr_out = cb.clone(), cr.clone()
    ids = torch.unique(region_map)
    ids = ids[ids > 0]
    for rid in ids:
        region = region_map == rid
        ring = (dilate(region.float(), radius) > 0) & ~region
        if ring.any():
            cb_out[ring] = cb[region].mean()
            cr_out[ring] = cr[region].mean()
    return ycbcr_to_rgb(y, cb_out, cr_out)


def chroma_shift(rgb, delta):
    y, cb, cr = rgb_to_ycbcr(rgb)
    return ycbcr_to_rgb(y, cb + delta, cr + delta)


def match_mse_shift(rgb, target_mse, h, w, hi=0.5, iters=20):
    lo = 0.0
    for _ in range(iters):
        mid = (lo + hi) / 2
        shifted = chroma_shift(rgb, mid)
        if F.mse_loss(shifted[:, :h, :w], rgb[:, :h, :w]).item() < target_mse:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def psnr(a, b):
    mse = F.mse_loss(a, b).item()
    return float("inf") if mse == 0 else 10.0 * np.log10(1.0 / mse)


try:
    import lpips as lpips_lib
    LPIPS_NET = lpips_lib.LPIPS(net="alex", verbose=False).to(DEVICE)
    LPIPS_NET.eval()
    for p in LPIPS_NET.parameters():
        p.requires_grad_(False)
except Exception as exc:
    LPIPS_NET = None
    print(f"[uyari] lpips yok ({exc}); LPIPS sutunu nan")


@torch.no_grad()
def lpips_dist(a, b):
    if LPIPS_NET is None:
        return float("nan")
    return LPIPS_NET(a[None].to(DEVICE) * 2 - 1, b[None].to(DEVICE) * 2 - 1).item()


def all_region_prompts(region_map, idx, max_regions=MAX_REGIONS):
    """TUM bolgeler (ust sinira kadar), bolge basina 1 nokta. Goruntu-bazli
    sabit seed (SEED+idx) -> tarama ve final ayni prompt'lari uretir.
    Donus: coords (K,1,2), targets (K,S,S), ids."""
    rng = np.random.RandomState(ev.SEED + idx)
    ids = torch.unique(region_map)
    ids = ids[ids > 0]
    if len(ids) == 0:
        return None, None, None
    if len(ids) > max_regions:
        ids = ids[rng.choice(len(ids), size=max_regions, replace=False)]
    coords, targets = [], []
    for rid in ids:
        t = region_map == rid
        ys, xs = torch.where(t)
        j = rng.randint(len(ys))
        coords.append([float(xs[j]), float(ys[j])])
        targets.append(t.float())
    return torch.tensor(coords).unsqueeze(1), torch.stack(targets), ids


@torch.no_grad()
def image_ious(sam, img, coords, targets, h, w):
    """Bolge basina IoU listesi; decoder 16'lik parcalarla cagrilir."""
    emb = sam.image_encoder(ev.preprocess_for_sam(img.unsqueeze(0).to(DEVICE), sam))
    ious = []
    for s0 in range(0, coords.shape[0], 16):
        logits = ev.predict_region_masks(sam, emb, coords[s0:s0 + 16].to(DEVICE))
        pred = (logits[:, :h, :w] > 0).float()
        t = targets[s0:s0 + 16].to(DEVICE)[:, :h, :w]
        inter = (pred * t).sum(dim=(-2, -1))
        union = ((pred + t) > 0).float().sum(dim=(-2, -1)).clamp(min=1)
        ious.extend((inter / union).tolist())
    return ious


def zoom_box(region_map, rid, h, w, size=ZOOM):
    """IoU'su en cok dusen bolgenin sinirina ortalanmis (y0, x0, zh, zw)."""
    region = (region_map == rid)
    edge = region ^ (dilate(region.float(), 1) > 0)
    edge[h:, :] = False
    edge[:, w:] = False
    ys, xs = torch.where(edge)
    if len(ys) == 0:
        ys, xs = torch.where(region)
    cy, cx = int(ys.float().mean()), int(xs.float().mean())
    y0 = max(0, min(cy - size // 2, h - size))
    x0 = max(0, min(cx - size // 2, w - size))
    return y0, x0, min(size, h), min(size, w)


def main():
    print(f"device: {DEVICE}")
    dataset = ev.PairedCocoDataset(ev.VAL_DIR, ev.IMG_SIZE, mask_dir=ev.VAL_MASK_DIR)
    sam = ev.build_sam_with_lora()
    ev.set_lora_enabled(sam, False)          # orijinal SAM, LoRA kapali

    # --- 1. tarama: orijinal vs r=SCAN_R bleeding, tum bolgeler ---
    # (bir kez kosar, SCAN_JSON'a yazilir; sonraki kosular cache'den okur)
    if os.path.exists(SCAN_JSON):
        scan = json.load(open(SCAN_JSON))
        print(f"tarama cache'den: {SCAN_JSON} ({len(scan)} goruntu)", flush=True)
    else:
        print(f"hasar taramasi: ilk {N_SCAN} goruntu (orijinal + r={SCAN_R})",
              flush=True)
        scan = {}
        for idx in range(N_SCAN):
            s = dataset[idx]
            h, w = s["size"]
            coords, targets, ids = all_region_prompts(s["mask"], idx)
            if coords is None:
                continue
            i_orig = image_ious(sam, s["rgb"], coords, targets, h, w)
            i_bled = image_ious(sam, synth_bleed(s["rgb"], s["mask"], SCAN_R),
                                coords, targets, h, w)
            drops = [a - b for a, b in zip(i_orig, i_bled)]
            scan[str(idx)] = {"drop": float(np.mean(drops)),
                              "rid": int(ids[int(np.argmax(drops))]),
                              "miou_orig": float(np.mean(i_orig)),
                              "miou_r16": float(np.mean(i_bled))}
            if (idx + 1) % 10 == 0:
                print(f"  {idx + 1}/{N_SCAN}", flush=True)
        json.dump(scan, open(SCAN_JSON, "w"), indent=1)

    order = sorted(scan.items(), key=lambda kv: -kv[1]["drop"])
    results = {}

    # --- 2. sayfa sayfa: hasar siralamasinda 3'erli gruplar ---
    for page in range(1, N_PAGES + 1):
        group = order[(page - 1) * PER_PAGE:page * PER_PAGE]
        if not group:
            break
        print(f"sayfa {page}: "
              f"{[(k, round(v['drop'], 3)) for k, v in group]}", flush=True)
        panels = []
        for key, info in group:
            idx = int(key)
            s = dataset[idx]
            h, w = s["size"]
            rgb = s["rgb"]
            coords, targets, _ = all_region_prompts(s["mask"], idx)
            zb = zoom_box(s["mask"], info["rid"], h, w)

            variants = [("orijinal", rgb)]
            for r in RADII:
                variants.append((f"bleeding r={r}",
                                 synth_bleed(rgb, s["mask"], r)))
            bled_ref = variants[-1][1]       # r = RADII[-1]
            target_mse = F.mse_loss(bled_ref[:, :h, :w], rgb[:, :h, :w]).item()
            delta = match_mse_shift(rgb, target_mse, h, w)
            variants.append((f"kontrol (eşit-PSNR, r={RADII[-1]})",
                             chroma_shift(rgb, delta)))

            # orijinal ve r=SCAN_R mIoU'lari taramada olculdu -> yeniden olcme
            cached = {"orijinal": info["miou_orig"],
                      f"bleeding r={SCAN_R}": info["miou_r16"]}
            row, res = [], {}
            for name, img in variants:
                if name in cached:
                    m = cached[name]
                else:
                    m = float(np.mean(image_ious(sam, img, coords, targets, h, w)))
                p = psnr(img[:, :h, :w], rgb[:, :h, :w])
                l = lpips_dist(img[:, :h, :w], rgb[:, :h, :w])
                row.append((name, img[:, :h, :w], m, p, l))
                res[name] = {"miou": round(m, 4),
                             "psnr": None if p == float("inf") else round(p, 2),
                             "lpips": round(l, 4)}
                print(f"  val #{idx} | {name:28s} mIoU={m:.3f} "
                      f"PSNR={'inf' if p == float('inf') else f'{p:.1f}'} "
                      f"LPIPS={l:.3f}", flush=True)
            results[str(idx)] = res
            panels.append((idx, row, zb))

        ncol = len(panels[0][1])
        fig, axes = plt.subplots(len(panels), ncol,
                                 figsize=(3.8 * ncol, 4.3 * len(panels)))
        if len(panels) == 1:
            axes = axes[None, :]
        for r, (idx, row, (zy, zx, zh, zw)) in enumerate(panels):
            for c, (name, img, m, p, l) in enumerate(row):
                ax = axes[r, c]
                im = img.permute(1, 2, 0).numpy()
                ax.imshow(im)
                ps = "∞" if p == float("inf") else f"{p:.1f} dB"
                ax.set_title(f"{name}\nmIoU {m:.3f} · PSNR {ps} · LPIPS {l:.3f}",
                             fontsize=9)
                ax.add_patch(mpatches.Rectangle((zx, zy), zw, zh, fill=False,
                                                edgecolor="white", linewidth=1.3))
                ax.axis("off")
                # zoom kutusu: sag-alt kosede buyutulmus sinir yakin plani
                axin = ax.inset_axes([0.60, 0.0, 0.40, 0.40])
                axin.imshow(im[zy:zy + zh, zx:zx + zw])
                axin.set_xticks([])
                axin.set_yticks([])
                for sp in axin.spines.values():
                    sp.set_edgecolor("white")
                    sp.set_linewidth(1.6)
        plt.tight_layout()
        plt.savefig(out_png(page), dpi=150, bbox_inches="tight")
        plt.close(fig)
        json.dump(results, open(OUT_JSON, "w"), indent=1)   # ara kayit
        print(f"sayfa {page} kaydedildi — {out_png(page)}", flush=True)

    print("DONE —", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()
