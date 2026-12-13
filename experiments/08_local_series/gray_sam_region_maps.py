"""J5 (09.12.2026) — gri girişten bölge haritası, oracle olmayan: LoRA'lı gri-SAM (ep7) + pGT ile AYNI AMG ayarı
(16x16 izgara, pred_iou 0.88, stability 0.95, min_area 100; notebooks/02_sam_pseudo_gt_masks.ipynb) gri görüntüye uygulanır.
Çıktı: dataset/<split>/masks_gray_lora/<ad>.png (bölge id haritası, en büyük önce boyanır, 0 = kapsanmayan).
Devam edebilir (var olan atlanır). Kullanım: python3 experiments/08_local_series/gray_sam_region_maps.py <split> [limit]
"""
import os, sys, time, gc, importlib.util
import numpy as np, torch
from PIL import Image
from segment_anything import SamAutomaticMaskGenerator
from segment_anything.utils.transforms import ResizeLongestSide

BASE = os.environ.get("TEZ_BASE", "/Users/burak.ayaz/Desktop/burak_ws/master")
spec = importlib.util.spec_from_file_location("ev", os.path.join(BASE, "experiments/01_modality_gap/core/sam_lora_core.py"))
ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)
LORA = os.path.join(BASE, "checkpoints", "sam_lora_gray_epoch7.pth")
USE_LORA = os.environ.get("HARITA_LORA", "1") != "0"          # K4: HARITA_LORA=0 -> orijinal SAM (LoRA yok), masks_gray_nolora
OUT_NAME = "masks_gray_lora" if USE_LORA else "masks_gray_nolora"
CFG = dict(points_per_side=16, pred_iou_thresh=0.88, stability_score_thresh=0.95, min_mask_region_area=100, points_per_batch=64)

if ev.DEVICE == "mps" or str(ev.DEVICE) == "mps":
    _o = ResizeLongestSide.apply_coords
    ResizeLongestSide.apply_coords = lambda self, c, s: _o(self, c, s).astype(np.float32)


# MPS hizlandirma: image_encoder.get_rel_pos her ileri geciste ayni (q,k,rel_pos) icin interpolate yapiyor (~1.3 s/goruntu);
# sonucu onbellekle. Deterministik, cikti birebir ayni.
import segment_anything.modeling.image_encoder as _ie
_rp_cache = {}
_orig_get_rel_pos = _ie.get_rel_pos
def _cached_get_rel_pos(q_size, k_size, rel_pos):
    key = (q_size, k_size, id(rel_pos))
    if key not in _rp_cache: _rp_cache[key] = _orig_get_rel_pos(q_size, k_size, rel_pos)
    return _rp_cache[key]
_ie.get_rel_pos = _cached_get_rel_pos


def region_map(masks, shape):
    rm = np.zeros(shape, dtype=np.uint16 if len(masks) > 255 else np.uint8)
    for rid, m in enumerate(sorted(masks, key=lambda m: m["area"], reverse=True), start=1):
        rm[m["segmentation"]] = rid
    return rm


def main():
    split = sys.argv[1]; limit = int(sys.argv[2]) if len(sys.argv) > 2 else None
    gray_dir = os.path.join(BASE, "dataset", split, "gray"); out_dir = os.path.join(BASE, "dataset", split, OUT_NAME)
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(n for n in os.listdir(gray_dir) if n.lower().endswith((".jpg", ".png", ".jpeg")))
    if limit: names = names[:limit]
    todo = [n for n in names if not os.path.exists(os.path.join(out_dir, os.path.splitext(n)[0] + ".png"))]
    print(f"{split}: {len(names)} görüntü, {len(todo)} yapılacak, device {ev.DEVICE}", flush=True)
    if not todo: print("DONE"); return
    sam = ev.build_sam_with_lora()
    if USE_LORA:
        missing, unexpected = sam.load_state_dict(torch.load(LORA, map_location="cpu"), strict=False)
        assert not unexpected, unexpected
    ev.set_lora_enabled(sam, USE_LORA); sam.eval(); print(f"LoRA: {USE_LORA} -> {OUT_NAME}", flush=True)
    gen = SamAutomaticMaskGenerator(sam, **CFG)
    t0 = time.time()
    for k, n in enumerate(todo, 1):
        with Image.open(os.path.join(gray_dir, n)) as im: img = np.array(im.convert("RGB"))   # gri 3 kanal (L=L=L)
        with torch.no_grad(): masks = gen.generate(img)
        Image.fromarray(region_map(masks, img.shape[:2])).save(os.path.join(out_dir, os.path.splitext(n)[0] + ".png"))
        nm = len(masks); del masks; gc.collect()
        if torch.backends.mps.is_available(): torch.mps.empty_cache()   # MPS onbellegi buyuyunce sistem belleğe tasiyor, 2. goruntuden itibaren 10x yavasliyordu
        if k % 20 == 0 or k == len(todo) or k <= 3:
            el = time.time() - t0; print(f"[{k}/{len(todo)}] {n} {nm} bölge  {el/60:.1f}dk  kalan ~{el/k*(len(todo)-k)/60:.0f}dk", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
