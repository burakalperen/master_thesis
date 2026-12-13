"""Sinir chroma kontrasti testi: +SC, pseudo-GT sinirlarinda rengi baseline'dan daha keskin mi ayiriyor?
Ayni 100 val / ayni bolge protokolu. Her bolge icin:
  ic serit  = bolge \\ erode(bolge, W)      dis serit = dilate(bolge, W) \\ bolge      (W px, 1024 olcegi)
  kontrast  = || mean(CbCr | ic) − mean(CbCr | dis) || * 255
  ic_std    = bolge icinde CbCr std'lerinin ortalamasi * 255   (ic tutarlilik)
  serit_grad = sinir seridinde (ic ∪ dis) chroma gradyan buyuklugu ortalamasi * 255  (yerel keskinlik)
Her cikti (gri, GT, baseline, +SC x2) icin; SAM-IoU (sigma=0) chroma_bulanik_sam_sonuc.json'dan alinir
(ayni bolge sirasi) -> Δkontrast ile ΔSAM korelasyonu. SAM yok, egitim yok.
Kullanim: python3 experiments/06_independent_segmentors/sinir_kontrast_testi.py [N_IMG=100] [W=6]
Cikti: sinir_kontrast_sonuc.json, sinir_kontrast_ozet.md
"""
import importlib.util, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

_here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("bo", os.path.join(_here, "bagimsiz_segmentor_olcum.py"))
_argv = sys.argv; sys.argv = [sys.argv[0]]
bo = importlib.util.module_from_spec(spec); spec.loader.exec_module(bo)
sys.argv = _argv
ev, gt, DEVICE = bo.ev, bo.gt, bo.DEVICE
N_IMG = int(sys.argv[1]) if len(sys.argv) > 1 else 100
W = int(sys.argv[2]) if len(sys.argv) > 2 else 6
OUT_JSON = os.path.join(_here, "sinir_kontrast_sonuc.json")
OUT_MD = os.path.join(_here, "sinir_kontrast_ozet.md")
SAM_JSON = os.path.join(_here, "chroma_bulanik_sam_sonuc.json")
BASE, CONS = "Baseline (yalnız MSE)", ["+ Consistency (pseudo-GT)", "+ Consistency (kapalı döngü)"]


def dilate(m, r):
    return F.max_pool2d(m[None, None].float(), 2 * r + 1, stride=1, padding=r)[0, 0] > 0


def erode(m, r):
    return ~dilate(~m, r)


def chroma(img):
    r, g, b = img[0], img[1], img[2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    return torch.stack([(b - y) * 0.564, (r - y) * 0.713])      # (2,H,W), merkez 0


def grad_mag(c):
    gx = c[:, :, 1:] - c[:, :, :-1]; gy = c[:, 1:, :] - c[:, :-1, :]
    gx = F.pad(gx, (0, 1, 0, 0)); gy = F.pad(gy, (0, 0, 0, 1))
    return (gx ** 2 + gy ** 2).sum(0).sqrt()


def main():
    dataset = ev.PairedCocoDataset(ev.VAL_DIR, ev.IMG_SIZE, mask_dir=ev.VAL_MASK_DIR)
    rng = np.random.RandomState(ev.SEED); picks = {}
    for idx in range(N_IMG):
        rm = dataset[idx]["mask"]
        coords, _ = ev.sample_region_prompts(rm, ev.K_REGIONS, rng)
        picks[idx] = None if coords is None else [int(rm[int(c[0, 1]), int(c[0, 0])]) for c in coords]
    unets = {n: bo.load_unet(f) for n, f in bo.MODELS if f not in (None, "gt")}
    sam_res = json.load(open(SAM_JSON)) if os.path.exists(SAM_JSON) else {}
    results = {}
    t0 = time.time()
    with torch.no_grad():
        for idx in range(N_IMG):
            s = dataset[idx]; h, w = s["size"]
            rec = {"regions": []}
            if picks[idx] is None:
                results[str(idx)] = rec; continue
            gray = s["gray"]
            gray256 = F.interpolate(gray[None], (bo.UNET_SIZE, bo.UNET_SIZE), mode="bilinear", align_corners=False).to(DEVICE)
            imgs = {}
            for name, f in bo.MODELS:
                if f is None:   imgs[name] = gray
                elif f == "gt": imgs[name] = s["rgb"]
                else:
                    out = gt.ycbcr_to_rgb(gray256[:, :1], unets[name](gray256[:, :1]))
                    imgs[name] = F.interpolate(out, (ev.IMG_SIZE, ev.IMG_SIZE), mode="bilinear", align_corners=False)[0].cpu()
            ch = {n: chroma(imgs[n][:, :h, :w]) for n in imgs}
            gm = {n: grad_mag(ch[n]) for n in imgs}
            sam_regs = sam_res.get(str(idx), {}).get("regions", [])
            for j, rid in enumerate(picks[idx]):
                region = (s["mask"] == rid)[:h, :w]
                inner = region & ~erode(region, W)
                outer = dilate(region, W) & ~region
                if inner.sum() == 0 or outer.sum() == 0: continue
                strip = inner | outer
                r = {"j": j, "rid": rid, "area": int(region.sum()), "m": {}}
                for n in imgs:
                    c = ch[n]
                    r["m"][n] = {"kontrast": float((c[:, inner].mean(1) - c[:, outer].mean(1)).norm() * 255),
                                 "ic_std": float(c[:, region].std(1).mean() * 255),
                                 "serit_grad": float(gm[n][strip].mean() * 255),
                                 "sam": (sam_regs[j]["scores"][n]["0"] if j < len(sam_regs) and sam_regs[j]["rid"] == rid else None)}
                rec["regions"].append(r)
            results[str(idx)] = rec
            if (idx + 1) % 20 == 0:
                print(f"  {idx+1}/{N_IMG}  {(time.time()-t0)/60:.1f}dk", flush=True)
    json.dump(results, open(OUT_JSON, "w"), ensure_ascii=False)

    # ---- ozet
    imgs_k = [k for k in results if results[k]["regions"]]
    models = list(results[imgs_k[0]]["regions"][0]["m"].keys())
    OLC = [("kontrast", f"sınır kontrastı (iç−dış, ±{W}px)"), ("ic_std", "iç std"), ("serit_grad", "şerit gradyanı")]
    out = [f"# Sınır chroma kontrastı testi — n={len(imgs_k)} görüntü, {sum(len(results[k]['regions']) for k in imgs_k)} bölge, W={W}px\n",
           "Chroma ölçeği 0–255. Bölge ortalaması.\n", "| model | " + " | ".join(n for _, n in OLC) + " | SAM-IoU |", "|---|" + "---|" * (len(OLC) + 1)]
    for mo in models:
        vals = [np.mean([r["m"][mo][o] for k in imgs_k for r in results[k]["regions"]]) for o, _ in OLC]
        sv = [r["m"][mo]["sam"] for k in imgs_k for r in results[k]["regions"] if r["m"][mo]["sam"] is not None]
        out.append(f"| {mo} | " + " | ".join(f"{v:.2f}" for v in vals) + f" | {np.mean(sv):.4f} |" if sv else " | – |")
    out += ["\n## Δ(+SC − baseline), görüntü-düzeyi eşleşmiş, bootstrap %95 GA\n", "| varyant | " + " | ".join(n for _, n in OLC) + " |", "|---|" + "---|" * len(OLC)]
    brng = np.random.RandomState(0)
    for co in CONS:
        cells = []
        for o, _ in OLC:
            d = np.array([np.mean([r["m"][co][o] - r["m"][BASE][o] for r in results[k]["regions"]]) for k in imgs_k])
            bs = [d[brng.randint(len(d), size=len(d))].mean() for _ in range(2000)]
            cells.append(f"{d.mean():+.2f} [{np.percentile(bs,2.5):+.2f}, {np.percentile(bs,97.5):+.2f}]")
        out.append(f"| {co} | " + " | ".join(cells) + " |")
    out += ["\n## Bölge başına Δölçüm ile ΔSAM-IoU (baseline → +SC) Spearman\n", "| varyant | " + " | ".join(n for _, n in OLC) + " |", "|---|" + "---|" * len(OLC)]
    for co in CONS:
        cells = []
        for o, _ in OLC:
            dm, ds = [], []
            for k in imgs_k:
                for r in results[k]["regions"]:
                    if r["m"][co]["sam"] is None or r["m"][BASE]["sam"] is None: continue
                    dm.append(r["m"][co][o] - r["m"][BASE][o]); ds.append(r["m"][co]["sam"] - r["m"][BASE]["sam"])
            rho, p = spearmanr(dm, ds)
            cells.append(f"ρ={rho:+.3f} (p={p:.1e}, n={len(dm)})")
        out.append(f"| {co} | " + " | ".join(cells) + " |")
    # GT'ye gore konum: kontrast GT'yi asiyor mu
    out.append("\n## Kontrastın GT'ye oranı (bölge ort.)\n")
    for mo in models:
        ratio = np.mean([r["m"][mo]["kontrast"] / max(r["m"]["GT-RGB"]["kontrast"], 1e-6) for k in imgs_k for r in results[k]["regions"] if r["m"]["GT-RGB"]["kontrast"] > 2])
        out.append(f"- {mo}: {ratio:.2f}")
    open(OUT_MD, "w").write("\n".join(out) + "\n"); print("\n".join(out))


if __name__ == "__main__":
    main()
