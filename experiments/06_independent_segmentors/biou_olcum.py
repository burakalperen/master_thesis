"""G3 (06.12.2026): model kiyasina Boundary-IoU ekle. bagimsiz_segmentor_sonuc.json'daki her goruntu/bolge icin
ayni prompt'larla SAM (orijinal) maskeleri yeniden uretilir; bolge IoU'suna ek olarak sinir seridinde IoU
(doz merdiveniyle ayni tanim: bolge_olcum.boundary_iou, d = 0.02*hypot(h,w)) hesaplanir ve kayda
r["scores"][model]["biou"] olarak yazilir ("sam" yeniden hesaplanip tutarlilik kontrolu yapilir).
Kullanim: python3 biou_olcum.py [N_IMG=300]   Devam edebilir (biou olan goruntu atlanir).
"""
import importlib.util, json, os, sys, time
import numpy as np, torch, torch.nn.functional as F
_here = os.path.dirname(os.path.abspath(__file__))
N_IMG = int(sys.argv[1]) if len(sys.argv) > 1 else 300
sys.argv = [sys.argv[0]]
spec = importlib.util.spec_from_file_location("bo", os.path.join(_here, "bagimsiz_segmentor_olcum.py"))
bo = importlib.util.module_from_spec(spec); spec.loader.exec_module(bo)
ev, DEVICE = bo.ev, bo.DEVICE
BOUNDARY_FRAC = 0.02


def erode(mask, radius):
    inv = 1.0 - mask[None, None]
    inv = F.max_pool2d(inv, (2 * radius + 1, 1), stride=1, padding=(radius, 0))
    inv = F.max_pool2d(inv, (1, 2 * radius + 1), stride=1, padding=(0, radius))
    return (1.0 - inv[0, 0]).clamp(0, 1)


def boundary_iou(p, t, d):
    bp, bt = (p - erode(p, d)).clamp(0, 1), (t - erode(t, d)).clamp(0, 1)
    return float((bp * bt).sum() / ((bp + bt) > 0).float().sum().clamp(min=1))


@torch.no_grad()
def main():
    results = json.load(open(bo.OUT_JSON))
    # G3 sorusu v2 vs kontrol: yalniz gri, GT ve tam tasarim seed modelleri (BIOU_ALL=1 ile hepsi)
    sel = [(n, f) for n, f in bo.MODELS if os.environ.get("BIOU_ALL") or f in bo.REF
           or (f or "").startswith("full_design/unet_full_mse") or (f or "").startswith("full_design/unet_full_pgt")]
    bo.MODELS = sel
    names = [n for n, _ in bo.MODELS]
    todo = [i for i in range(N_IMG) if str(i) in results and results[str(i)]["regions"]
            and any("biou" not in results[str(i)]["regions"][0]["scores"].get(n, {}) for n in names)]
    print(f"device {DEVICE} | N_IMG {N_IMG} | yapilacak {len(todo)} | modeller {len(names)}", flush=True)
    if not todo: print("DONE (eksik yok)"); return
    dataset = ev.PairedCocoDataset(ev.VAL_DIR, ev.IMG_SIZE, mask_dir=ev.VAL_MASK_DIR)
    rng = np.random.RandomState(ev.SEED); picks = {}
    for idx in range(N_IMG):
        rm = dataset[idx]["mask"]
        coords, _ = ev.sample_region_prompts(rm, ev.K_REGIONS, rng)
        picks[idx] = None if coords is None else (coords, [int(rm[int(c[0, 1]), int(c[0, 0])]) for c in coords])
    sam = ev.build_sam_with_lora(); ev.set_lora_enabled(sam, False); sam.eval()
    unets = {n: bo.load_unet(f) for n, f in bo.MODELS if f not in bo.REF}
    t0 = time.time(); mism = 0
    for n_done, idx in enumerate(todo, 1):
        rec = results[str(idx)]; s = dataset[idx]; h, w = s["size"]
        coords, rids = picks[idx]
        assert [r["rid"] for r in rec["regions"]] == rids, f"rid uyusmazligi val #{idx}"
        targets = torch.stack([(s["mask"] == rid) for rid in rids]).float()
        gray = s["gray"]; gray = gray.repeat(3, 1, 1) if gray.shape[0] == 1 else gray
        gray256 = F.interpolate(gray[None], (bo.UNET_SIZE, bo.UNET_SIZE), mode="bilinear", align_corners=False).to(DEVICE)
        d = max(1, round(BOUNDARY_FRAC * float(np.hypot(h, w))))
        for name, f in bo.MODELS:
            if "biou" in rec["regions"][0]["scores"].get(name, {}): continue
            if name not in unets and f not in bo.REF: continue
            if f is None:   img = gray.to(DEVICE)
            elif f == "gt": img = s["rgb"].to(DEVICE)
            elif f in ("gray256", "gt256"):
                src = gray256 if f == "gray256" else F.interpolate(s["rgb"][None], (bo.UNET_SIZE, bo.UNET_SIZE), mode="bilinear", align_corners=False).to(DEVICE)
                img = F.interpolate(src, (ev.IMG_SIZE, ev.IMG_SIZE), mode="bilinear", align_corners=False)[0]
            else:
                out = bo.unet_forward(s["name"], f, unets[name], gray256)
                img = F.interpolate(out, (ev.IMG_SIZE, ev.IMG_SIZE), mode="bilinear", align_corners=False)[0]
            m = bo.sam_region_masks(sam, img[None], coords)   # (K,1024,1024) bool cpu
            for j, r in enumerate(rec["regions"]):
                p = m[j][:h, :w].float(); t = targets[j][:h, :w]
                iou = float((p * t).sum() / ((p + t) > 0).float().sum().clamp(min=1))
                if abs(iou - r["scores"][name]["sam"]) > 1e-3: mism += 1
                r["scores"][name]["biou"] = boundary_iou(p, t, d)
        bo.save(results)
        el = time.time() - t0
        print(f"[{n_done}/{len(todo)}] val #{idx}  {len(rec['regions'])} bolge  uyusmazlik {mism}  toplam {el/60:.1f}dk  kalan ~{el/n_done*(len(todo)-n_done)/60:.0f}dk", flush=True)
    print("DONE —", bo.OUT_JSON)


if __name__ == "__main__":
    main()
