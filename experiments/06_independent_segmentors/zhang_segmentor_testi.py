"""Guclu renklendirici (Zhang ECCV16) yapiyi bozuyor mu? Ayni 100 val / ayni bolge protokolu.
Varyantlar bu koşuda: gri-1024 (Zhang'in Y'si tam cozunurluk -> adil referans), GT-RGB, Zhang ciktisi
(experiments/05_metric_validation_v2/zhang_cikti/val_XXXX.png, h x w). gri-256 ve baseline sutunlari onceki JSON'lardan alinir.
Skorlar: SAM-IoU, M2F SAM'siz zincir (m2f_ref), FastSAM nokta SAM'siz zincir (fsam_ref) + pseudo-GT hedefliler.
Cikti: zhang_segmentor_sonuc.json, zhang_segmentor_ozet.md
Kullanim: python3 experiments/06_independent_segmentors/zhang_segmentor_testi.py [N_IMG=100]
"""
import importlib.util, json, os, sys, time
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import numpy as np, torch
from PIL import Image

_here = os.path.dirname(os.path.abspath(__file__))
def _load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_here, fn))
    m = importlib.util.module_from_spec(spec); a = sys.argv; sys.argv = [sys.argv[0]]
    spec.loader.exec_module(m); sys.argv = a; return m
bo = _load("bo", "bagimsiz_segmentor_olcum.py"); bf = _load("bf", "bagimsiz_segmentor_olcum_fastsam.py")
ev, DEVICE = bo.ev, bo.DEVICE
N_IMG = int(sys.argv[1]) if len(sys.argv) > 1 else 100
ZHANG_DIR = os.path.join(_here, "..", "..", "experiments", "05_metric_validation_v2", "zhang_cikti")
OUT_JSON = os.path.join(_here, "zhang_segmentor_sonuc.json"); OUT_MD = os.path.join(_here, "zhang_segmentor_ozet.md")
KEYS = ["sam", "m2f_pgt", "m2f_ref", "fsam_pt", "fsam_ref", "fsam_best"]


def load_zhang(idx, h, w):
    im = np.asarray(Image.open(os.path.join(ZHANG_DIR, f"val_{idx:04d}.png")).convert("RGB")).astype(np.float32) / 255
    t = torch.zeros(3, 1024, 1024); t[:, :h, :w] = torch.from_numpy(im).permute(2, 0, 1)[:, :h, :w]
    return t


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
        if picks[idx] is None or not os.path.exists(os.path.join(ZHANG_DIR, f"val_{idx:04d}.png")):
            res[str(idx)] = rec; continue
        coords, rids = picks[idx]; targets = torch.stack([(s["mask"] == rid) for rid in rids])
        imgs = {"Gri-1024": s["gray"].to(DEVICE), "GT-RGB": s["rgb"].to(DEVICE), "Zhang": load_zhang(idx, h, w).to(DEVICE)}
        sam_m = {n: bo.sam_region_masks(sam, imgs[n][None], coords) for n in imgs}
        seg = {n: m2f.segmap(imgs[n], h, w) for n in imgs}
        fs = {n: fsam.masks(imgs[n], h, w) for n in imgs}
        for j in range(coords.shape[0]):
            tgt = targets[j][:h, :w] > 0
            x, y = min(int(coords[j, 0, 0]), w - 1), min(int(coords[j, 0, 1]), h - 1)
            _, ref_m = bo.best_overlap(seg["GT-RGB"], tgt); ref_f = bf.point_mask(*fs["GT-RGB"], x, y)
            r = {"j": j, "rid": rids[j], "scores": {}}
            for n in imgs:
                pm = bf.point_mask(*fs[n], x, y)
                r["scores"][n] = {"sam": bo.iou_bool(sam_m[n][j][:h, :w], tgt),
                                  "m2f_pgt": bo.best_overlap(seg[n], tgt)[0],
                                  "m2f_ref": bo.best_overlap(seg[n], ref_m)[0] if ref_m is not None else None,
                                  "fsam_pt": bo.iou_bool(pm, tgt) if pm is not None else 0.0,
                                  "fsam_ref": (bo.iou_bool(pm, ref_f) if pm is not None else 0.0) if ref_f is not None else None,
                                  "fsam_best": bf.best_mask(fs[n][0], tgt)[0]}
            rec["regions"].append(r)
        res[str(idx)] = rec
        if (idx + 1) % 10 == 0: print(f"  {idx+1}/{N_IMG}  {(time.time()-t0)/60:.1f}dk", flush=True)
    json.dump(res, open(OUT_JSON, "w"), ensure_ascii=False)

    # ---- ozet (gri-256 ve baseline onceki JSON'lardan)
    G = json.load(open(os.path.join(_here, "gri256_referans_sonuc.json")))
    M = json.load(open(os.path.join(_here, "bagimsiz_segmentor_sonuc.json"))); Fj = json.load(open(os.path.join(_here, "bagimsiz_segmentor_fastsam_sonuc.json")))
    imgs_k = [k for k in res if res[k]["regions"]]
    def mz(n, key): v = [r["scores"][n][key] for k in imgs_k for r in res[k]["regions"] if r["scores"][n][key] is not None]; return np.mean(v)
    def mg(key): v = [r[key] for k in imgs_k for r in G[k]["regions"] if r[key] is not None]; return np.mean(v)
    def mb(key):
        R = M if key.startswith("m2f") or key == "sam" else Fj
        v = [r["scores"]["Baseline (yalnız MSE)"][key] for k in imgs_k for r in R[k]["regions"] if r["scores"]["Baseline (yalnız MSE)"][key] is not None]; return np.mean(v)
    def delta_ci(key, n_a, n_b):   # goruntu-duzeyi eslesmis, Zhang(n_b) − Gri-1024(n_a)
        d = np.array([np.mean([r["scores"][n_b][key] - r["scores"][n_a][key] for r in res[k]["regions"] if r["scores"][n_b][key] is not None and r["scores"][n_a][key] is not None]) for k in imgs_k])
        rng = np.random.RandomState(0); bs = [d[rng.randint(len(d), size=len(d))].mean() for _ in range(2000)]
        return f"{d.mean():+.4f} [{np.percentile(bs,2.5):+.4f}, {np.percentile(bs,97.5):+.4f}]"
    NAMES = {"sam": "SAM-IoU", "m2f_pgt": "M2F (hedef pseudo-GT)", "m2f_ref": "M2F SAM'siz zincir", "fsam_pt": "FastSAM nokta (pseudo-GT)", "fsam_ref": "FastSAM SAM'siz zincir", "fsam_best": "FastSAM en-iyi-örtüşen"}
    out = [f"# Zhang ECCV16 çıktıları — bağımsız segmentörler, n={len(imgs_k)} görüntü, {sum(len(res[k]['regions']) for k in imgs_k)} bölge\n",
           "Zhang'ın Y'si tam çözünürlük → adil referans **gri-1024**. gri-256 / baseline (U-Net, 256) bağlam için.\n",
           "| metrik | GT-RGB | gri-1024 | **Zhang** | Zhang − gri-1024 [%95 GA] | gri-256 | baseline (U-Net) |", "|---|---|---|---|---|---|---|"]
    for key in KEYS:
        out.append(f"| {NAMES[key]} | {mz('GT-RGB', key):.4f} | {mz('Gri-1024', key):.4f} | **{mz('Zhang', key):.4f}** | {delta_ci(key, 'Gri-1024', 'Zhang')} | {mg(key):.4f} | {mb(key):.4f} |")
    open(OUT_MD, "w").write("\n".join(out) + "\n"); print("\n".join(out)); print("DONE")


if __name__ == "__main__":
    main()
