"""Bagimsiz segmentor testi, 2. tur: FastSAM (ultralytics, YOLOv8-seg CNN, SA-1B %2, SAM agirligi yok).
Protokol bagimsiz_segmentor_olcum.py ile AYNI (ilk N_IMG val, K=8, SEED=0 -> ayni bolge/prompt).
FastSAM "her sey" modunda maske kumesi uretir; nokta prompt'u bizde:
  - fsam_pt   : prompt noktasini iceren maskeler arasinda EN YUKSEK guvenli maske, IoU vs pseudo-GT
  - fsam_ref  : ayni maske vs referans; referans = FastSAM@GT-RGB'de ayni noktayi iceren en guvenli maske
                (SAM'siz zincir: hedef de skor da FastSAM)
  - fsam_best : tum maskeler icinde pseudo-GT ile en cok ortusen (Mask2Former'daki gibi, orakl secim)
  - sam       : orijinal SAM nokta prompt'u (kontrol)
Cikti: bagimsiz_segmentor_fastsam_sonuc.json (devam edebilir).
Kullanim: python3 experiments/06_independent_segmentors/bagimsiz_segmentor_olcum_fastsam.py [N_IMG=100]
"""
import importlib.util, json, os, sys, time
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

_here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("bo", os.path.join(_here, "bagimsiz_segmentor_olcum.py"))
_argv = sys.argv; sys.argv = [sys.argv[0]]
bo = importlib.util.module_from_spec(spec); spec.loader.exec_module(bo)
sys.argv = _argv
ev, gt, DEVICE = bo.ev, bo.gt, bo.DEVICE
N_IMG = int(sys.argv[1]) if len(sys.argv) > 1 else 100
OUT_JSON = os.path.join(_here, "bagimsiz_segmentor_fastsam_sonuc.json")
FSAM_WEIGHTS = os.path.join(_here, "FastSAM-x.pt")   # ultralytics resmi surumu (github.com/ultralytics/assets v8.1.0)
FSAM_CONF, FSAM_IOU, FSAM_IMGSZ = 0.25, 0.9, 1024


class FSAM:
    def __init__(self):
        from ultralytics import FastSAM
        # ultralytics 8.1 checkpoint'i pickle'li model nesnesi; torch>=2.6 weights_only varsayilanini
        # yalnizca bu yukleme icin kapat (dosya ultralytics'in resmi surumunden)
        _load = torch.load
        torch.load = lambda *a, **k: _load(*a, **{**k, "weights_only": False})
        try: self.model = FastSAM(FSAM_WEIGHTS)
        finally: torch.load = _load
        # ultralytics 8.1.0 kusuru: tum-goruntu kutusuyla IoU>0.9 olan 2+ kutu cikinca postprocess'te skaler
        # atama patliyor (val #119). Yalniz ilk (NMS sirasinda en yuksek guvenli) kutu alinir; tek-kutu yolu ayni.
        import ultralytics.models.fastsam.predict as _fp
        _bi = _fp.bbox_iou
        def _bi_first(*a, **k):
            idx = _bi(*a, **k); return idx[:1] if idx.numel() > 1 else idx
        _fp.bbox_iou = _bi_first

    @torch.no_grad()
    def masks(self, img_chw, h, w):
        """(3,H,W) [0,1] -> (masks (N,h,w) bool, conf (N,)) ; N=0 olabilir."""
        arr = (img_chw[:, :h, :w].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        res = self.model(Image.fromarray(arr), device=str(DEVICE), retina_masks=True, imgsz=FSAM_IMGSZ,
                         conf=FSAM_CONF, iou=FSAM_IOU, verbose=False)[0]
        if res.masks is None:
            return torch.zeros(0, h, w, dtype=torch.bool), torch.zeros(0)
        m = res.masks.data.cpu() > 0.5
        if m.shape[-2:] != (h, w):
            m = F.interpolate(m[None].float(), (h, w), mode="nearest")[0] > 0.5
        return m, res.boxes.conf.cpu()


def point_mask(masks, conf, x, y):
    """Noktayi iceren maskeler arasinda en yuksek guvenli; yoksa None."""
    if masks.shape[0] == 0: return None
    hit = masks[:, y, x]
    if not hit.any(): return None
    idx = torch.where(hit)[0]
    return masks[idx[conf[idx].argmax()]]


def best_mask(masks, ref):
    best, bm = 0.0, None
    for m in masks:
        v = bo.iou_bool(m, ref)
        if v > best: best, bm = v, m
    return best, bm


def save(results):
    tmp = OUT_JSON + ".tmp"
    with open(tmp, "w") as f: json.dump(results, f, ensure_ascii=False)
    os.replace(tmp, OUT_JSON)


@torch.no_grad()
def main():
    results = json.load(open(OUT_JSON)) if os.path.exists(OUT_JSON) else {}
    # Gorüntü, kayitta yoksa VEYA listedeki bir model (yeni checkpoint) o kayitta olculmemisse yeniden olculur
    _names = [n for n, _ in bo.MODELS]
    def _eksik(i):
        r = results.get(str(i));  return r is None or (r["regions"] and any(n not in r["pq"] for n in _names))
    todo = [i for i in range(N_IMG) if _eksik(i)]
    print(f"device {DEVICE} | N_IMG {N_IMG} | yapilacak {len(todo)}", flush=True)
    if not todo: print("DONE (eksik yok)"); return
    dataset = ev.PairedCocoDataset(ev.VAL_DIR, ev.IMG_SIZE, mask_dir=ev.VAL_MASK_DIR)
    rng = np.random.RandomState(ev.SEED); picks = {}
    for idx in range(N_IMG):
        rm = dataset[idx]["mask"]
        coords, _ = ev.sample_region_prompts(rm, ev.K_REGIONS, rng)
        picks[idx] = None if coords is None else (coords, [int(rm[int(c[0, 1]), int(c[0, 0])]) for c in coords])
    sam = ev.build_sam_with_lora(); ev.set_lora_enabled(sam, False); sam.eval()
    fsam = FSAM()
    unets = {n: bo.load_unet(f) for n, f in bo.MODELS if f not in bo.REF}

    t0 = time.time()
    for n_done, idx in enumerate(todo, 1):
        tb = time.time()
        s = dataset[idx]; h, w = s["size"]
        rec = {"h": h, "w": w, "regions": [], "pq": {}}
        if picks[idx] is None:
            results[str(idx)] = rec; save(results); continue
        # Kismi kayit: goruntu zaten olculmusse yalniz EKSIK modeller hesaplanir (GT-RGB referans icin
        # yeniden uretilir, kaydedilmez); bolge/prompt secimi deterministik oldugundan j sirasi aynidir.
        old = results.get(str(idx)); partial = bool(old and old.get("regions"))
        need = {n for n, _ in bo.MODELS if not partial or n not in old["pq"]}
        if partial: rec = old
        coords, rids = picks[idx]
        targets = torch.stack([(s["mask"] == rid) for rid in rids])
        gray = s["gray"]
        gray256 = F.interpolate(gray[None], (bo.UNET_SIZE, bo.UNET_SIZE), mode="bilinear", align_corners=False).to(DEVICE)
        rgb256 = F.interpolate(s["rgb"][None], (bo.UNET_SIZE, bo.UNET_SIZE), mode="bilinear", align_corners=False).to(DEVICE)
        h256, w256 = round(h * bo.UNET_SIZE / ev.IMG_SIZE), round(w * bo.UNET_SIZE / ev.IMG_SIZE)
        imgs = {}
        for name, f in bo.MODELS:
            if name not in need and name != "GT-RGB": continue
            if f is None:   img1024, img256 = gray.to(DEVICE), gray256
            elif f == "gt": img1024, img256 = s["rgb"].to(DEVICE), rgb256
            elif f in ("gray256", "gt256"):
                img256 = gray256 if f == "gray256" else rgb256
                img1024 = F.interpolate(img256, (ev.IMG_SIZE, ev.IMG_SIZE), mode="bilinear", align_corners=False)[0]
            else:
                out = bo.unet_forward(s["name"], f, unets[name], gray256)
                img1024, img256 = F.interpolate(out, (ev.IMG_SIZE, ev.IMG_SIZE), mode="bilinear", align_corners=False)[0], out
            imgs[name] = img1024
            if name in need: rec["pq"][name] = [bo.psnr(img256[0, :, :h256, :w256], rgb256[0, :, :h256, :w256]),
                               bo.lpips_val(img256[0, :, :h256, :w256], rgb256[0, :, :h256, :w256])]
        sam_m = {n: bo.sam_region_masks(sam, imgs[n][None], coords) for n in imgs}
        fs = {n: fsam.masks(imgs[n], h, w) for n in imgs}
        rec.setdefault("n_masks", {}).update({n: int(fs[n][0].shape[0]) for n in imgs if n in need})

        for j in range(coords.shape[0]):
            tgt = targets[j][:h, :w] > 0
            x, y = int(coords[j, 0, 0]), int(coords[j, 0, 1])
            x, y = min(x, w - 1), min(y, h - 1)
            ref = point_mask(*fs["GT-RGB"], x, y)
            if partial: r = rec["regions"][j]
            else:
                r = {"j": j, "rid": rids[j], "coord": [x, y], "area": int(tgt.sum()),
                     "ref_iou_pgt": bo.iou_bool(ref, tgt) if ref is not None else None, "scores": {}}
                rec["regions"].append(r)
            for n in imgs:
                if n not in need: continue
                pm = point_mask(*fs[n], x, y)
                r["scores"][n] = {"sam": bo.iou_bool(sam_m[n][j][:h, :w], tgt),
                                  "fsam_pt": bo.iou_bool(pm, tgt) if pm is not None else 0.0,
                                  "fsam_ref": (bo.iou_bool(pm, ref) if pm is not None else 0.0) if ref is not None else None,
                                  "fsam_best": best_mask(fs[n][0], tgt)[0]}
        results[str(idx)] = rec; save(results)
        el = time.time() - t0
        print(f"[{n_done}/{len(todo)}] val #{idx}  {len(rec['regions'])} bolge  {len(need)} model{' (eksik)' if partial else ''}  {time.time()-tb:.0f}s  "
              f"toplam {el/60:.1f}dk  kalan ~{el/n_done*(len(todo)-n_done)/60:.0f}dk", flush=True)
    print("DONE —", OUT_JSON)


if __name__ == "__main__":
    main()
