"""I7 / A2 (07.12.2026): dairesellik kontrolu. Olcum bolgeleri SAM pseudo-GT'den DEGIL, COCO insan anotasyonu
(instances_val2017, polygon; iscrowd=0) instance maskelerinden alinir. Her goruntude K=8 instance (alan >= 32^2 px,
orijinal cozunurlukte), prompt = instance icinden rastgele piksel (rng ev.SEED), hedef = COCO maskesi (1024, pad'li).
Skor: orijinal SAM nokta-maskesi IoU (bo.MODELS'teki tum girdiler: gri, GT, 256 referanslari, U-Net'ler).
Kullanim: python3 coco_bolge_olcum.py [N_IMG=300]   Devam edebilir; eksik model varsa yalniz o hesaplanir.
Cikti: coco_bolge_sonuc.json
"""
import importlib.util, json, os, sys, time
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import numpy as np, torch, torch.nn.functional as F
from PIL import Image, ImageDraw
_here = os.path.dirname(os.path.abspath(__file__))
N_IMG = int(sys.argv[1]) if len(sys.argv) > 1 else 300
sys.argv = [sys.argv[0]]
spec = importlib.util.spec_from_file_location("bo", os.path.join(_here, "bagimsiz_segmentor_olcum.py"))
bo = importlib.util.module_from_spec(spec); spec.loader.exec_module(bo)
ev, DEVICE = bo.ev, bo.DEVICE
ANN = os.path.join(ev.BASE_DIR, "raw_dataset", "annotations_dl", "annotations", "instances_val2017.json")
I0 = bo.I0; OUT_JSON = os.path.join(_here, f"coco_bolge_sonuc{bo.OLCUM_EK}.json")   # held-out: bkz. bagimsiz_segmentor_olcum
MIN_AREA = 32 * 32


def coco_masks(ann, img_meta):
    """Goruntu icin (instance_id, kategori, 1024-pad'li bool maske) listesi; polygon doldurma PIL ile (pycocotools yok)."""
    W, H = img_meta["width"], img_meta["height"]; out = []
    for a in ann:
        if a["iscrowd"] or a["area"] < MIN_AREA or not isinstance(a["segmentation"], list): continue
        im = Image.new("L", (W, H), 0); dr = ImageDraw.Draw(im)
        for poly in a["segmentation"]:
            if len(poly) >= 6: dr.polygon([(poly[i], poly[i + 1]) for i in range(0, len(poly), 2)], fill=1)
        scale = ev.IMG_SIZE / max(W, H); nw, nh = round(W * scale), round(H * scale)
        m = torch.from_numpy(np.array(im.resize((nw, nh), Image.NEAREST)).astype(bool))
        m = F.pad(m, (0, ev.IMG_SIZE - nw, 0, ev.IMG_SIZE - nh), value=False)
        if m.sum() >= MIN_AREA * scale * scale: out.append((a["id"], a["category_id"], m))
    return out


@torch.no_grad()
def main():
    results = json.load(open(OUT_JSON)) if os.path.exists(OUT_JSON) else {}
    names = [n for n, _ in bo.MODELS]
    def _eksik(i):
        r = results.get(str(i)); return r is None or (r["regions"] and any(n not in r["regions"][0]["scores"] for n in names))
    todo = [i for i in range(I0, N_IMG) if _eksik(i)]
    print(f"device {DEVICE} | N_IMG {N_IMG} | yapilacak {len(todo)} | modeller {len(names)}", flush=True)
    if not todo: print("DONE (eksik yok)"); return
    coco = json.load(open(ANN)); meta = {im["file_name"]: im for im in coco["images"]}
    by_img = {}
    for a in coco["annotations"]: by_img.setdefault(a["image_id"], []).append(a)
    dataset = ev.PairedCocoDataset(ev.VAL_DIR, ev.IMG_SIZE, mask_dir=ev.VAL_MASK_DIR)
    # Deterministik secim: tum N_IMG icin bastan (devam edilebilsin diye)
    rng = np.random.RandomState(ev.SEED); picks = {}
    for idx in range(I0, N_IMG):
        nm = dataset.names[idx]; ms = coco_masks(by_img.get(meta[nm]["id"], []), meta[nm])
        if not ms: picks[idx] = None; continue
        sel = rng.choice(len(ms), size=min(ev.K_REGIONS, len(ms)), replace=False)
        coords, tg, info = [], [], []
        for k in sel:
            iid, cat, m = ms[k]; ys, xs = torch.where(m); j = rng.randint(len(ys))
            coords.append([float(xs[j]), float(ys[j])]); tg.append(m); info.append((iid, cat))
        picks[idx] = (torch.tensor(coords).unsqueeze(1), torch.stack(tg), info)
    sam = ev.build_sam_with_lora(); ev.set_lora_enabled(sam, False); sam.eval()
    unets = {n: bo.load_unet(f) for n, f in bo.MODELS if f not in bo.REF}
    t0 = time.time()
    for n_done, idx in enumerate(todo, 1):
        s = dataset[idx]; h, w = s["size"]
        old = results.get(str(idx)); partial = bool(old and old.get("regions"))
        rec = old if partial else {"h": h, "w": w, "regions": []}
        if picks[idx] is None:
            results[str(idx)] = rec; json.dump(results, open(OUT_JSON, "w")); continue
        coords, targets, info = picks[idx]
        need = {n for n in names if not partial or n not in rec["regions"][0]["scores"]}
        gray = s["gray"]; gray = gray.repeat(3, 1, 1) if gray.shape[0] == 1 else gray
        gray256 = F.interpolate(gray[None], (bo.UNET_SIZE, bo.UNET_SIZE), mode="bilinear", align_corners=False).to(DEVICE)
        rgb256 = F.interpolate(s["rgb"][None], (bo.UNET_SIZE, bo.UNET_SIZE), mode="bilinear", align_corners=False).to(DEVICE)
        for name, f in bo.MODELS:
            if name not in need: continue
            if f is None:   img = gray.to(DEVICE)
            elif f == "gt": img = s["rgb"].to(DEVICE)
            elif f in ("gray256", "gt256"):
                img = F.interpolate(gray256 if f == "gray256" else rgb256, (ev.IMG_SIZE, ev.IMG_SIZE), mode="bilinear", align_corners=False)[0]
            else:
                img = F.interpolate(bo.unet_forward(s["name"], f, unets[name], gray256), (ev.IMG_SIZE, ev.IMG_SIZE), mode="bilinear", align_corners=False)[0]
            m = bo.sam_region_masks(sam, img[None], coords)
            for j in range(coords.shape[0]):
                tgt = targets[j][:h, :w]
                if not partial and len(rec["regions"]) <= j:
                    rec["regions"].append({"j": j, "ann_id": info[j][0], "cat": info[j][1], "coord": [float(coords[j, 0, 0]), float(coords[j, 0, 1])],
                                           "area": int(tgt.sum()), "scores": {}})
                rec["regions"][j]["scores"][name] = bo.iou_bool(m[j][:h, :w], tgt)
        results[str(idx)] = rec; json.dump(results, open(OUT_JSON, "w"))
        el = time.time() - t0
        print(f"[{n_done}/{len(todo)}] val #{idx}  {len(rec['regions'])} instance  {len(need)} model  toplam {el/60:.1f}dk  kalan ~{el/n_done*(len(todo)-n_done)/60:.0f}dk", flush=True)
    print("DONE —", OUT_JSON)


if __name__ == "__main__":
    main()
