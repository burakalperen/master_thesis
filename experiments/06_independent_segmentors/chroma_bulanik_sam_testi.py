"""Olasi hata 1 testi: +SC'nin SAM kazanci yuksek frekansli chroma deseninden mi geliyor?
Ayni 100 val / ayni bolge-prompt protokolu (bagimsiz_segmentor_olcum ile birebir). Bes ciktinin
(gri, GT, baseline, +SC x2) YALNIZCA Cb/Cr kanali Gaussian ile bulanir (sigma px, 1024 olceginde;
Y degismez -> SAM'in luminans yapisi ayni), orijinal SAM nokta-prompt bolge IoU'su yeniden olculur.
Beklenti: kazanc desen ise sigma buyudukce Δ(+SC − baseline) sifira iner; semantik ise kalir.
Cikti: chroma_bulanik_sam_sonuc.json (devam edebilir) + chroma_bulanik_sam_ozet.md
Kullanim: python3 experiments/06_independent_segmentors/chroma_bulanik_sam_testi.py [N_IMG=100] [SIGMALAR=0,2,6]
"""
import importlib.util, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

_here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("bo", os.path.join(_here, "bagimsiz_segmentor_olcum.py"))
_argv = sys.argv; sys.argv = [sys.argv[0]]
bo = importlib.util.module_from_spec(spec); spec.loader.exec_module(bo)
sys.argv = _argv
ev, gt, DEVICE = bo.ev, bo.gt, bo.DEVICE
N_IMG = int(sys.argv[1]) if len(sys.argv) > 1 else 100
SIGMALAR = [float(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "0,2,6").split(",")]
OUT_JSON = os.path.join(_here, "chroma_bulanik_sam_sonuc.json")
OUT_MD = os.path.join(_here, "chroma_bulanik_sam_ozet.md")
BASE, CONS = "Baseline (yalnız MSE)", ["+ Consistency (pseudo-GT)", "+ Consistency (kapalı döngü)"]


def rgb_to_ycbcr(x):
    r, g, b = x[0], x[1], x[2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    return y, 0.5 + (b - y) * 0.564, 0.5 + (r - y) * 0.713


def ycbcr_to_rgb(y, cb, cr):
    r = y + (cr - 0.5) / 0.713; b = y + (cb - 0.5) / 0.564
    g = (y - 0.299 * r - 0.114 * b) / 0.587
    return torch.stack([r, g, b]).clamp(0, 1)


def gauss_blur(x, sigma):
    r = max(1, int(3 * sigma))
    k = torch.exp(-torch.arange(-r, r + 1, device=x.device).float() ** 2 / (2 * sigma ** 2))
    k = (k / k.sum())[None, None]
    x = F.pad(x[None, None], (r, r, r, r), mode="reflect")
    x = F.conv2d(x, k[:, :, None, :])
    return F.conv2d(x, k[:, :, :, None])[0, 0]


def chroma_blur(img, sigma):
    if sigma == 0: return img
    y, cb, cr = rgb_to_ycbcr(img)
    return ycbcr_to_rgb(y, gauss_blur(cb, sigma), gauss_blur(cr, sigma))


def save(results):
    tmp = OUT_JSON + ".tmp"
    with open(tmp, "w") as f: json.dump(results, f, ensure_ascii=False)
    os.replace(tmp, OUT_JSON)


def ozet(results):
    imgs = [k for k in sorted(results, key=int) if results[k]["regions"]]
    models = list(results[imgs[0]]["regions"][0]["scores"].keys())
    sig_keys = list(results[imgs[0]]["regions"][0]["scores"][models[0]].keys())
    out = [f"# Chroma bulanıklık testi (SAM-IoU, orijinal SAM) — n={len(imgs)} görüntü, "
           f"{sum(len(results[k]['regions']) for k in imgs)} bölge\n",
           "Yalnızca Cb/Cr Gaussian ile bulanık (σ px, 1024 ölçeği), Y aynen. Bölge IoU ortalaması.\n",
           "| model | " + " | ".join(f"σ={s}" for s in sig_keys) + " |", "|---|" + "---|" * len(sig_keys)]
    for mo in models:
        row = [np.mean([r["scores"][mo][s] for k in imgs for r in results[k]["regions"]]) for s in sig_keys]
        out.append(f"| {mo} | " + " | ".join(f"{v:.4f}" for v in row) + " |")
    out += ["\n## Δ(+SC − baseline), görüntü-düzeyi eşleşmiş, bootstrap %95 GA\n",
            "| varyant | " + " | ".join(f"σ={s}" for s in sig_keys) + " |", "|---|" + "---|" * len(sig_keys)]
    rng = np.random.RandomState(0)
    for co in CONS:
        cells = []
        for s in sig_keys:
            d = np.array([np.mean([r["scores"][co][s] - r["scores"][BASE][s] for r in results[k]["regions"]]) for k in imgs])
            bs = [d[rng.randint(len(d), size=len(d))].mean() for _ in range(2000)]
            cells.append(f"{d.mean():+.4f} [{np.percentile(bs,2.5):+.4f}, {np.percentile(bs,97.5):+.4f}]")
        out.append(f"| {co} | " + " | ".join(cells) + " |")
    open(OUT_MD, "w").write("\n".join(out) + "\n"); print("\n".join(out))


@torch.no_grad()
def main():
    results = json.load(open(OUT_JSON)) if os.path.exists(OUT_JSON) else {}
    todo = [i for i in range(N_IMG) if str(i) not in results]
    print(f"device {DEVICE} | N_IMG {N_IMG} | sigmalar {SIGMALAR} | yapilacak {len(todo)}", flush=True)
    if todo:
        dataset = ev.PairedCocoDataset(ev.VAL_DIR, ev.IMG_SIZE, mask_dir=ev.VAL_MASK_DIR)
        rng = np.random.RandomState(ev.SEED); picks = {}
        for idx in range(N_IMG):
            rm = dataset[idx]["mask"]
            coords, _ = ev.sample_region_prompts(rm, ev.K_REGIONS, rng)
            picks[idx] = None if coords is None else (coords, [int(rm[int(c[0, 1]), int(c[0, 0])]) for c in coords])
        sam = ev.build_sam_with_lora(); ev.set_lora_enabled(sam, False); sam.eval()
        unets = {n: bo.load_unet(f) for n, f in bo.MODELS if f not in (None, "gt")}
        t0 = time.time()
        for n_done, idx in enumerate(todo, 1):
            tb = time.time()
            s = dataset[idx]; h, w = s["size"]
            rec = {"h": h, "w": w, "regions": []}
            if picks[idx] is None:
                results[str(idx)] = rec; save(results); continue
            coords, rids = picks[idx]
            targets = torch.stack([(s["mask"] == rid) for rid in rids])
            gray = s["gray"]
            gray256 = F.interpolate(gray[None], (bo.UNET_SIZE, bo.UNET_SIZE), mode="bilinear", align_corners=False).to(DEVICE)
            imgs = {}
            for name, f in bo.MODELS:
                if f is None:   imgs[name] = gray.to(DEVICE)
                elif f == "gt": imgs[name] = s["rgb"].to(DEVICE)
                else:
                    out = gt.ycbcr_to_rgb(gray256[:, :1], unets[name](gray256[:, :1]))
                    imgs[name] = F.interpolate(out, (ev.IMG_SIZE, ev.IMG_SIZE), mode="bilinear", align_corners=False)[0]
            masks = {(n, sg): bo.sam_region_masks(sam, chroma_blur(imgs[n], sg)[None], coords) for n in imgs for sg in SIGMALAR}
            for j in range(coords.shape[0]):
                tgt = targets[j][:h, :w] > 0
                r = {"j": j, "rid": rids[j], "scores": {n: {f"{sg:g}": bo.iou_bool(masks[(n, sg)][j][:h, :w], tgt) for sg in SIGMALAR} for n in imgs}}
                rec["regions"].append(r)
            results[str(idx)] = rec; save(results)
            el = time.time() - t0
            print(f"[{n_done}/{len(todo)}] val #{idx}  {time.time()-tb:.0f}s  toplam {el/60:.1f}dk  kalan ~{el/n_done*(len(todo)-n_done)/60:.0f}dk", flush=True)
    ozet(results)
    print("DONE —", OUT_JSON)


if __name__ == "__main__":
    main()
