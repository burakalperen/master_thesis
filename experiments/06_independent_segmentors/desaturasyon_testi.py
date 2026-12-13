"""Desaturasyon testi: +SC'nin SAM kazanci sadece "daha az renk" mi?
Ayni 100 val / ayni bolge protokolu, orijinal SAM nokta-prompt bolge IoU'su (istege bagli FastSAM).
Varyantlar:
  baseline x alpha  (alpha in ALPHAS; chroma Cb/Cr merkez etrafinda olceklenir, Y aynen; alpha=0 -> gri)
  +SC x beta        (beta = goruntu basina sat(baseline)/sat(+SC): +SC'yi baseline doygunluguna cikar)
  +SC x 1           (kontrol)
Okuma: baseline x ~0.85 (+SC'nin doygunlugu) +SC'nin kazancini veriyorsa ve +SC x beta kazanci
kaybediyorsa, SC loss'un SAM'e ogrettigi sey desaturasyon.
Kullanim: python3 experiments/06_independent_segmentors/desaturasyon_testi.py [N_IMG=100] [ALPHAS=1,0.85,0.7,0.5,0.25,0] [FASTSAM=0]
Cikti: desaturasyon_sonuc.json (devam edebilir), desaturasyon_ozet.md
"""
import importlib.util, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

_here = os.path.dirname(os.path.abspath(__file__))
def _load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_here, fn))
    m = importlib.util.module_from_spec(spec); a = sys.argv; sys.argv = [sys.argv[0]]
    spec.loader.exec_module(m); sys.argv = a; return m
bo = _load("bo", "bagimsiz_segmentor_olcum.py")
ev, gt, DEVICE = bo.ev, bo.gt, bo.DEVICE
N_IMG = int(sys.argv[1]) if len(sys.argv) > 1 else 100
ALPHAS = [float(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "1,0.85,0.7,0.5,0.25,0").split(",")]
USE_FSAM = bool(int(sys.argv[3])) if len(sys.argv) > 3 else False
OUT_JSON = os.path.join(_here, "desaturasyon_sonuc.json")
OUT_MD = os.path.join(_here, "desaturasyon_ozet.md")
BASE, CONS = "Baseline (yalnız MSE)", ["+ Consistency (pseudo-GT)", "+ Consistency (kapalı döngü)"]


def rgb_to_ycc(x):
    r, g, b = x[0], x[1], x[2]; y = 0.299 * r + 0.587 * g + 0.114 * b
    return y, (b - y) * 0.564, (r - y) * 0.713
def ycc_to_rgb(y, cb, cr):
    r = y + cr / 0.713; b = y + cb / 0.564; g = (y - 0.299 * r - 0.114 * b) / 0.587
    return torch.stack([r, g, b]).clamp(0, 1)
def scale_chroma(img, a):
    y, cb, cr = rgb_to_ycc(img); return ycc_to_rgb(y, cb * a, cr * a)
def sat(img, h, w):
    _, cb, cr = rgb_to_ycc(img[:, :h, :w]); return float(torch.stack([cb, cr]).norm(dim=0).mean())


def save(results):
    tmp = OUT_JSON + ".tmp"; json.dump(results, open(tmp, "w"), ensure_ascii=False); os.replace(tmp, OUT_JSON)


def ozet(results):
    imgs = [k for k in sorted(results, key=int) if results[k]["regions"]]
    keys = list(results[imgs[0]]["regions"][0]["sam"].keys())
    out = [f"# Desatürasyon testi — n={len(imgs)} görüntü, {sum(len(results[k]['regions']) for k in imgs)} bölge\n"]
    for metric in (["sam", "fsam"] if USE_FSAM else ["sam"]):
        out += [f"\n## {metric.upper()} bölge IoU ortalaması\n", "| varyant | IoU | Δ vs baseline×1 [%95 GA] |", "|---|---|---|"]
        rng = np.random.RandomState(0)
        for k in keys:
            v = np.mean([r[metric][k] for i in imgs for r in results[i]["regions"]])
            d = np.array([np.mean([r[metric][k] - r[metric]["baseline×1"] for r in results[i]["regions"]]) for i in imgs])
            bs = [d[rng.randint(len(d), size=len(d))].mean() for _ in range(2000)]
            out.append(f"| {k} | {v:.4f} | {d.mean():+.4f} [{np.percentile(bs,2.5):+.4f}, {np.percentile(bs,97.5):+.4f}] |")
    beta = [results[i]["beta"] for i in imgs if "beta" in results[i]]
    out.append(f"\nβ (sat baseline / sat +SC, görüntü başına) ort {np.mean([b[0] for b in beta]):.3f} / {np.mean([b[1] for b in beta]):.3f}")
    open(OUT_MD, "w").write("\n".join(out) + "\n"); print("\n".join(out))


@torch.no_grad()
def main():
    results = json.load(open(OUT_JSON)) if os.path.exists(OUT_JSON) else {}
    todo = [i for i in range(N_IMG) if str(i) not in results]
    print(f"device {DEVICE} | N_IMG {N_IMG} | alphas {ALPHAS} | fastsam {USE_FSAM} | yapilacak {len(todo)}", flush=True)
    if todo:
        dataset = ev.PairedCocoDataset(ev.VAL_DIR, ev.IMG_SIZE, mask_dir=ev.VAL_MASK_DIR)
        rng = np.random.RandomState(ev.SEED); picks = {}
        for idx in range(N_IMG):
            rm = dataset[idx]["mask"]; coords, _ = ev.sample_region_prompts(rm, ev.K_REGIONS, rng)
            picks[idx] = None if coords is None else (coords, [int(rm[int(c[0, 1]), int(c[0, 0])]) for c in coords])
        sam = ev.build_sam_with_lora(); ev.set_lora_enabled(sam, False); sam.eval()
        fsam = _load("bf", "bagimsiz_segmentor_olcum_fastsam.py").FSAM() if USE_FSAM else None
        bf = _load("bf2", "bagimsiz_segmentor_olcum_fastsam.py") if USE_FSAM else None
        unets = {n: bo.load_unet(f) for n, f in bo.MODELS if f not in (None, "gt")}
        t0 = time.time()
        for n_done, idx in enumerate(todo, 1):
            tb = time.time(); s = dataset[idx]; h, w = s["size"]
            rec = {"regions": []}
            if picks[idx] is None: results[str(idx)] = rec; save(results); continue
            coords, rids = picks[idx]; targets = torch.stack([(s["mask"] == rid) for rid in rids])
            g256 = F.interpolate(s["gray"][None], (256, 256), mode="bilinear", align_corners=False).to(DEVICE)
            outs = {n: F.interpolate(gt.ycbcr_to_rgb(g256[:, :1], unets[n](g256[:, :1])), (1024, 1024), mode="bilinear", align_corners=False)[0] for n in unets}
            sb_ = sat(outs[BASE], h, w)
            betas = [sb_ / max(sat(outs[c], h, w), 1e-6) for c in CONS]
            rec["beta"] = betas
            var = {f"baseline×{a:g}": scale_chroma(outs[BASE], a) for a in ALPHAS}
            for c, b in zip(CONS, betas):
                var[f"{c}×1"] = outs[c]; var[f"{c}×β"] = scale_chroma(outs[c], b)
            sam_m = {k: bo.sam_region_masks(sam, v[None], coords) for k, v in var.items()}
            fs = {k: fsam.masks(v, h, w) for k, v in var.items()} if USE_FSAM else None
            ref = bf.point_mask(*fsam.masks(s["rgb"].to(DEVICE), h, w), 0, 0) if False else None
            for j in range(coords.shape[0]):
                tgt = targets[j][:h, :w] > 0
                x, y = min(int(coords[j, 0, 0]), w - 1), min(int(coords[j, 0, 1]), h - 1)
                r = {"j": j, "rid": rids[j], "sam": {k: bo.iou_bool(sam_m[k][j][:h, :w], tgt) for k in var}}
                if USE_FSAM:
                    r["fsam"] = {}
                    for k in var:
                        pm = bf.point_mask(*fs[k], x, y); r["fsam"][k] = bo.iou_bool(pm, tgt) if pm is not None else 0.0
                rec["regions"].append(r)
            results[str(idx)] = rec; save(results)
            el = time.time() - t0
            print(f"[{n_done}/{len(todo)}] val #{idx}  {time.time()-tb:.0f}s  toplam {el/60:.1f}dk  kalan ~{el/n_done*(len(todo)-n_done)/60:.0f}dk", flush=True)
    ozet(results); print("DONE —", OUT_JSON)


if __name__ == "__main__":
    main()
