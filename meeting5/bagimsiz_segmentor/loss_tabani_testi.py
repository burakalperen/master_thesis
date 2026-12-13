"""Tam-tasarim loss tabani: notebook'taki consistency loss'u (BCE+Dice, 8x8 izgara, low-res 256)
GT-RGB, gri giris ve model ciktilari uzerinde hesaplar. Soru: GT'de bile loss kac? (gri-dal LoRA ep7
SAM ile orijinal SAM'in yapisal farki = loss'un indirilemez tabani). Ek: ortalama doygunluk (HSV S).
Kullanim: python3 loss_tabani_testi.py [N_IMG=40]   Cikti: loss_tabani_sonuc.json, loss_tabani_ozet.md
"""
import importlib.util, json, os, sys
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import numpy as np, torch, torch.nn.functional as F
_here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("bo", os.path.join(_here, "bagimsiz_segmentor_olcum.py"))
bo = importlib.util.module_from_spec(spec); spec.loader.exec_module(bo)
ev, gt, DEVICE = bo.ev, bo.gt, bo.DEVICE
N_IMG = int(sys.argv[1]) if len(sys.argv) > 1 else 40
GRID, LOW = 8, 256
LORA_GRAY = os.path.join(ev.CKPT_DIR, "sam_lora_gray_epoch7.pth")

def grid_coords(h, w, g=GRID):
    ys = torch.linspace(0.5 / g, 1 - 0.5 / g, g) * h; xs = torch.linspace(0.5 / g, 1 - 0.5 / g, g) * w
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([xx.reshape(-1), yy.reshape(-1)], 1).unsqueeze(1).to(DEVICE)

@torch.no_grad()
def lowres(sam, img1024, coords):
    emb = sam.image_encoder(ev.preprocess_for_sam(img1024[None], sam))
    labels = torch.ones(coords.shape[:2], device=DEVICE)
    sp, de = sam.prompt_encoder(points=(coords, labels), boxes=None, masks=None)
    z, _ = sam.mask_decoder(image_embeddings=emb, image_pe=sam.prompt_encoder.get_dense_pe(),
                            sparse_prompt_embeddings=sp, dense_prompt_embeddings=de, multimask_output=False)
    return z[:, 0]

def dice(z, t, eps=1e-6):
    p = torch.sigmoid(z); inter = (p * t).sum((1, 2)); return (1 - (2 * inter + eps) / (p.sum((1, 2)) + t.sum((1, 2)) + eps)).mean()

def cons_loss(z2, target, h, w):
    z2, target = z2[:, :h, :w], target[:, :h, :w]
    return float(F.binary_cross_entropy_with_logits(z2, target) + dice(z2, target))

def saturation(rgb):  # (3,H,W) in [0,1] -> HSV S ortalamasi
    mx, mn = rgb.max(0).values, rgb.min(0).values
    return float(((mx - mn) / mx.clamp(min=1e-6)).mean())

def main():
    sam = ev.build_sam_with_lora(); ev.set_lora_enabled(sam, False)             # orijinal SAM (cikti dali)
    sam_gray = ev.build_sam_with_lora()
    st = torch.load(LORA_GRAY, map_location="cpu"); miss, unexp = sam_gray.load_state_dict(st, strict=False)
    assert not unexp; ev.set_lora_enabled(sam_gray, True); print(f"gri dal LoRA ep7: {len(st)} tensor")
    ds = ev.PairedCocoDataset(ev.VAL_DIR, ev.IMG_SIZE, mask_dir=ev.VAL_MASK_DIR)
    unets = {n: bo.load_unet(f) for n, f in bo.MODELS if f not in bo.REF}
    res = {}
    for idx in range(N_IMG):
        s = ds[idx]; h, w = s["size"]; hl, wl = h // 4, w // 4
        gray = s["gray"]; gray = gray.repeat(3, 1, 1) if gray.shape[0] == 1 else gray
        gray256 = F.interpolate(gray[None], (256, 256), mode="bilinear", align_corners=False).to(DEVICE)
        coords = grid_coords(h, w)
        # mask1: gri dal (LoRA) @ gri; ek referans: orijinal SAM @ gri
        z1 = lowres(sam_gray, gray.to(DEVICE), coords); t1 = torch.sigmoid(z1)
        z1o = lowres(sam, gray.to(DEVICE), coords); t1o = torch.sigmoid(z1o)
        imgs = {"Gri giriş": gray.to(DEVICE), "GT-RGB": s["rgb"].to(DEVICE)}
        for n, f in bo.MODELS:
            if f in bo.REF: continue
            out = bo.unet_forward(s["name"], f, unets[n], gray256)
            imgs[n] = F.interpolate(out, (ev.IMG_SIZE, ev.IMG_SIZE), mode="bilinear", align_corners=False)[0]
        rec = {}
        for n, im in imgs.items():
            z2 = lowres(sam, im, coords)
            rec[n] = {"loss_lora_hedef": cons_loss(z2, t1, hl, wl),      # notebook'taki loss (hedef: LoRA gri dal)
                      "loss_orij_hedef": cons_loss(z2, t1o, hl, wl),     # alternatif: hedef orijinal SAM @ gri
                      "sat": saturation(im[:, :h, :w].clamp(0, 1))}
        res[str(idx)] = rec
        print(f"[{idx+1}/{N_IMG}] " + " | ".join(f"{n[:12]} {v['loss_lora_hedef']:.3f}" for n, v in rec.items()), flush=True)
        json.dump(res, open(os.path.join(_here, "loss_tabani_sonuc.json"), "w"))
    names = list(next(iter(res.values())).keys())
    lines = [f"# Tam-tasarım loss tabanı — n={N_IMG} val görüntüsü, 8×8 ızgara, BCE+Dice (low-res 256)", "",
             "| görüntü | loss (hedef: LoRA ep7 gri dal = notebook) | loss (hedef: orijinal SAM @ gri) | doygunluk (HSV S) |", "|---|---|---|---|"]
    for n in names:
        a = np.mean([r[n]["loss_lora_hedef"] for r in res.values()]); b = np.mean([r[n]["loss_orij_hedef"] for r in res.values()])
        c = np.mean([r[n]["sat"] for r in res.values()])
        lines.append(f"| {n} | {a:.4f} | {b:.4f} | {c:.3f} |")
    open(os.path.join(_here, "loss_tabani_ozet.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines)); print("DONE")

if __name__ == "__main__":
    main()
