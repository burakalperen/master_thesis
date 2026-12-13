"""Cozunurluk duzeltmesi: bagimsiz segmentor tablolarina Gri-256 referansi (gri goruntu 256'ya indirilip
1024'e bilinear buyutulmus = U-Net ciktilarinin Y yolu) ekler. Ayni 100 val / ayni bolge protokolu.
Mask2Former (m2f_pgt, m2f_ref) ve FastSAM (fsam_pt, fsam_ref, fsam_best) + SAM skorlari.
Cikti: gri256_referans_sonuc.json, gri256_referans_ozet.md (baseline ve gri-1024 ile yan yana)
Kullanim: python3 experiments/06_independent_segmentors/gri256_referans.py [N_IMG=100]
"""
import importlib.util, json, os, sys, time
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import numpy as np, torch, torch.nn.functional as F

_here = os.path.dirname(os.path.abspath(__file__))
def _load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_here, fn))
    m = importlib.util.module_from_spec(spec); a = sys.argv; sys.argv = [sys.argv[0]]
    spec.loader.exec_module(m); sys.argv = a; return m
bo = _load("bo", "bagimsiz_segmentor_olcum.py"); bf = _load("bf", "bagimsiz_segmentor_olcum_fastsam.py")
ev, DEVICE = bo.ev, bo.DEVICE
N_IMG = int(sys.argv[1]) if len(sys.argv) > 1 else 100
OUT_JSON = os.path.join(_here, "gri256_referans_sonuc.json"); OUT_MD = os.path.join(_here, "gri256_referans_ozet.md")


@torch.no_grad()
def main():
    dataset = ev.PairedCocoDataset(ev.VAL_DIR, ev.IMG_SIZE, mask_dir=ev.VAL_MASK_DIR)
    rng = np.random.RandomState(ev.SEED); picks = {}
    for idx in range(N_IMG):
        rm = dataset[idx]["mask"]; coords, _ = ev.sample_region_prompts(rm, ev.K_REGIONS, rng)
        picks[idx] = None if coords is None else (coords, [int(rm[int(c[0, 1]), int(c[0, 0])]) for c in coords])
    sam = ev.build_sam_with_lora(); ev.set_lora_enabled(sam, False); sam.eval()
    m2f = bo.M2F(); fsam = bf.FSAM()
    res = {}; t0 = time.time()
    for idx in range(N_IMG):
        s = dataset[idx]; h, w = s["size"]; rec = {"regions": []}
        if picks[idx] is None: res[str(idx)] = rec; continue
        coords, rids = picks[idx]; targets = torch.stack([(s["mask"] == rid) for rid in rids])
        g256 = F.interpolate(s["gray"][None], (256, 256), mode="bilinear", align_corners=False)
        g = F.interpolate(g256, (1024, 1024), mode="bilinear", align_corners=False)[0].to(DEVICE)
        sam_m = bo.sam_region_masks(sam, g[None], coords)
        seg_g, seg_gt = m2f.segmap(g, h, w), m2f.segmap(s["rgb"].to(DEVICE), h, w)
        fs_g, fs_gt = fsam.masks(g, h, w), fsam.masks(s["rgb"].to(DEVICE), h, w)
        for j in range(coords.shape[0]):
            tgt = targets[j][:h, :w] > 0
            x, y = min(int(coords[j, 0, 0]), w - 1), min(int(coords[j, 0, 1]), h - 1)
            _, ref_m = bo.best_overlap(seg_gt, tgt); ref_f = bf.point_mask(*fs_gt, x, y); pm = bf.point_mask(*fs_g, x, y)
            rec["regions"].append({"j": j, "rid": rids[j],
                "sam": bo.iou_bool(sam_m[j][:h, :w], tgt),
                "m2f_pgt": bo.best_overlap(seg_g, tgt)[0],
                "m2f_ref": bo.best_overlap(seg_g, ref_m)[0] if ref_m is not None else None,
                "fsam_pt": bo.iou_bool(pm, tgt) if pm is not None else 0.0,
                "fsam_ref": (bo.iou_bool(pm, ref_f) if pm is not None else 0.0) if ref_f is not None else None,
                "fsam_best": bf.best_mask(fs_g[0], tgt)[0]})
        res[str(idx)] = rec
        if (idx + 1) % 20 == 0: print(f"  {idx+1}/{N_IMG}  {(time.time()-t0)/60:.1f}dk", flush=True)
    json.dump(res, open(OUT_JSON, "w"), ensure_ascii=False)
    # ozet: gri-256 vs gri-1024 vs baseline (mevcut JSON'lardan)
    M = json.load(open(os.path.join(_here, "bagimsiz_segmentor_sonuc.json")))
    Fj = json.load(open(os.path.join(_here, "bagimsiz_segmentor_fastsam_sonuc.json")))
    def mean_of(R, model, key):
        v = [r["scores"][model][key] for k in R for r in R[k]["regions"] if r["scores"][model][key] is not None]; return np.mean(v)
    def mean_g(key):
        v = [r[key] for k in res for r in res[k]["regions"] if r[key] is not None]; return np.mean(v)
    rows = [("sam", "SAM-IoU", M), ("m2f_pgt", "M2F (hedef pseudo-GT)", M), ("m2f_ref", "M2F (hedef M2F@GT)", M),
            ("fsam_pt", "FastSAM nokta (pseudo-GT)", Fj), ("fsam_ref", "FastSAM nokta (FastSAM@GT)", Fj), ("fsam_best", "FastSAM en-iyi-örtüşen", Fj)]
    out = [f"# Gri-256 referansı (çözünürlük düzeltmesi) — n={len([k for k in res if res[k]['regions']])} görüntü\n",
           "| metrik | gri-1024 (eski satır) | **gri-256 (doğru referans)** | baseline | +SC pseudo-GT | +SC kapalı döngü | baseline − gri-256 |", "|---|---|---|---|---|---|---|"]
    for key, name, R in rows:
        g1024 = mean_of(R, "Gri giriş", key); g256 = mean_g(key); b = mean_of(R, "Baseline (yalnız MSE)", key)
        c1 = mean_of(R, "+ Consistency (pseudo-GT)", key); c2 = mean_of(R, "+ Consistency (kapalı döngü)", key)
        out.append(f"| {name} | {g1024:.4f} | **{g256:.4f}** | {b:.4f} | {c1:.4f} | {c2:.4f} | {b-g256:+.4f} |")
    open(OUT_MD, "w").write("\n".join(out) + "\n"); print("\n".join(out)); print("DONE")


if __name__ == "__main__":
    main()
