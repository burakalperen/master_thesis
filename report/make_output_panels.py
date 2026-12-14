"""Egitilmis modellerin renklendirme ciktilari: sabit rastgele 5 val goruntusu (seed 7, ilk 300'den), her deney icin bir panel.
Kullanim: python3 report/make_output_panels.py  -> report/fig/cikti_<deney>.jpg
Modeller olcum scriptinin (bagimsiz_segmentor_olcum.py) yukleyicisiyle yuklenir; cikti 256 px, padding kirpilir.
"""
import os, sys, importlib.util, numpy as np, torch, torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
BASE = os.environ.get("TEZ_BASE", "/Users/burak.ayaz/Desktop/burak_ws/master")
spec = importlib.util.spec_from_file_location("bo", os.path.join(BASE, "experiments/06_independent_segmentors/bagimsiz_segmentor_olcum.py"))
SECILEN = sys.argv[2:]   # panel anahtarlari (bo yuklenirken argv sifirlanir)
bo = importlib.util.module_from_spec(spec); sys.argv = [sys.argv[0], "300"]; spec.loader.exec_module(bo)
ev, gt = bo.ev, bo.gt
PANELS = {
 "deneyC":  ("Deney C", [("gri", None), ("GT", "gt"), ("yalnız MSE", "unet_baseline.pth"), ("+SC pGT", "unet_consistency.pth"), ("+SC kapalı d.", "unet_consistency_cl.pth")]),
 "v1":      ("Tam tasarım v1", [("gri", None), ("GT", "gt"), ("full_mse", "full_design/unet_full_mse.pth"), ("full_sc (v1)", "full_design/unet_full_sc.pth")]),
 "v2":      ("Tam tasarım v2, 3 seed", [("gri", None), ("GT", "gt"), ("MSE s42", "full_design/unet_full_mse.pth"), ("v2 s42", "full_design/unet_full_pgt.pth"), ("v2 s1", "full_design/unet_full_pgt_s1.pth"), ("v2 s2", "full_design/unet_full_pgt_s2.pth")]),
 "nomask":  ("Maskesiz ablasyon", [("gri", None), ("GT", "gt"), ("maskesiz MSE", "full_design/unet_nomask_mse.pth"), ("maskesiz v2", "full_design/unet_nomask_pgt.pth")]),
 "v3":      ("v3 (SC tam batch)", [("gri", None), ("GT", "gt"), ("full_mse", "full_design/unet_full_mse.pth"), ("v3 ızgara", "full_design/unet_full_v3grid.pth"), ("v3 bölge", "full_design/unet_full_v3region.pth")]),
 "zhangK1": ("K1: Zhang tabanı", [("gri", None), ("GT", "gt"), ("Zhang orijinal", "zhang/orig"), ("kontrol (fine-tune)", "zhang/zhang_kontrol.pth"), ("rehber (K1b)", "zhang/zhang_rehber_gri_injlr.pth"), ("hakem λ=1", "zhang/zhang_hakem_l1.pth"), ("hakem λ=5", "zhang/zhang_hakem_l5.pth"), ("medyan", "post/zhang_median_1.0"), ("oracle renk", "post/zhang_oraclemean_1.0")]),
 "seriJ":   ("Seri J", [("gri", None), ("GT", "gt"), ("maskesiz MSE", "full_design/unet_nomask_mse.pth"), ("bölge loss λ=1", "seri/unet_nomask_bolge_l1.pth"), ("VGG", "seri/unet_nomask_vgg_l002.pth"), ("region MSE", "seri/unet_region_mse.pth"), ("region+bölge", "seri/unet_region_bolge_l1.pth")]),
}
if SECILEN: PANELS = {k: v for k, v in PANELS.items() if k in SECILEN}
ds = ev.PairedCocoDataset(ev.VAL_DIR, ev.IMG_SIZE, mask_dir=ev.VAL_MASK_DIR)
rng = np.random.RandomState(7); IDX = sorted(rng.choice(300, 5, replace=False).tolist())
print("görüntüler:", IDX, [ds[i]["name"] for i in IDX])
name_by_f = {f: n for n, f in bo.MODELS}
T = 200
try: font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 15)
except Exception: font = ImageFont.load_default()

def to_pil(t256, h, w):
    h256, w256 = round(h * 256 / ev.IMG_SIZE), round(w * 256 / ev.IMG_SIZE)
    a = (t256[0, :, :h256, :w256].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    im = Image.fromarray(a); s = T / max(im.size); return im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)

with torch.no_grad():
    for key, (title, cols) in PANELS.items():
        models = {}
        for lab, f in cols:
            if f in bo.REF: continue
            if not (f in ("zhang/orig",) or f.startswith("post/")) and not os.path.exists(os.path.join(ev.CKPT_DIR, f)): print(f"[{key}] eksik: {f}"); break
            models[f] = bo.load_unet(f)
        else:
            rows = []
            for i in IDX:
                s = ds[i]; h, w = s["size"]
                gray = s["gray"]; gray256 = F.interpolate(gray[None], (256, 256), mode="bilinear", align_corners=False).to(bo.DEVICE)
                rgb256 = F.interpolate(s["rgb"][None], (256, 256), mode="bilinear", align_corners=False).to(bo.DEVICE)
                row = []
                for lab, f in cols:
                    if f is None: out = gray256
                    elif f == "gt": out = rgb256
                    else: out = bo.unet_forward(s["name"], f, models[f], gray256)
                    row.append(to_pil(out, h, w))
                rows.append(row)
            W = len(cols) * (T + 8) + 8; H = 30 + len(IDX) * (T + 8)
            canvas = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(canvas)
            for j, (lab, _) in enumerate(cols): d.text((8 + j * (T + 8), 8), lab, fill="black", font=font)
            for r, row in enumerate(rows):
                for j, im in enumerate(row): canvas.paste(im, (8 + j * (T + 8), 30 + r * (T + 8)))
            out = os.path.join(BASE, "report/fig", f"cikti_{key}.jpg"); canvas.convert("RGB").save(out, quality=85, optimize=True); print("yazıldı", out, canvas.size)
