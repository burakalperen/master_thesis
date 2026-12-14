"""Bagimsiz segmentor testi (dongusellik kontrolu): Deney C'nin uc U-Net ciktisini SAM yerine
Mask2Former (Swin-B, COCO panoptic, prompt'suz) ile yeniden skorlar.

Protokol Deney C / vaka incelemesiyle AYNI: ilk N_IMG val goruntusu, goruntu basina K=8 bolge
(ev.sample_region_prompts, SEED=0 -> ayni bolgeler, ayni prompt noktalari), ayni uc checkpoint
(+ gri giris referansi + GT-RGB tavani). Her goruntu varyanti icin:
  - SAM skoru (orijinal SAM, nokta prompt'u, bolge IoU)                       -> "sam"
  - Mask2Former panoptik haritasinda pseudo-GT bolgesiyle EN COK ORTUSEN segmentin IoU'su -> "m2f_pgt"
  - Hedef SAM'siz: GT-RGB'nin Mask2Former haritasinda pseudo-GT ile en cok ortusen segment
    REFERANS alinir; varyant haritasinda referansla en cok ortusen segmentin referansa IoU'su -> "m2f_ref"
    (zincirde SAM yok: hedef de skor da Mask2Former)
Ayrica goruntu PSNR / LPIPS (256, Deney C ile ayni).

Cikti: bagimsiz_segmentor_sonuc.json (goruntu basina kayit, yarida kalirsa devam eder).
Istatistik: bagimsiz_segmentor_istatistik.py
Kullanim: python3 experiments/06_independent_segmentors/bagimsiz_segmentor_olcum.py [N_IMG=100]
"""
import importlib.util, json, math, os, sys, time
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import numpy as np
import torch
import torch.nn.functional as F

_here = os.path.dirname(os.path.abspath(__file__))
_m2 = os.path.join(_here, "..", "..", "experiments")
spec = importlib.util.spec_from_file_location("gt", os.path.join(_m2, "02_loss_gradient", "gradyan_birim_testi.py"))
gt = importlib.util.module_from_spec(spec); spec.loader.exec_module(gt)      # UNet, ycbcr_to_rgb, ev
ev = gt.ev
DEVICE = ev.DEVICE
N_IMG = int(sys.argv[1]) if len(sys.argv) > 1 else 100
# Held-out (J6, 10.12): OLCUM_BASLA=300 ile val [300, N_IMG) olculur; OLCUM_EK="_heldout" cikti dosyasina eklenir;
# OLCUM_MODELLER=regex yalniz ad eslesen modelleri olcer (referanslar Gri giriş / GT-RGB daima kalir).
I0 = int(os.environ.get("OLCUM_BASLA", 0)); OLCUM_EK = os.environ.get("OLCUM_EK", "")
UNET_SIZE = 256
M2F_ID = "facebook/mask2former-swin-base-coco-panoptic"
OUT_JSON = os.path.join(_here, f"bagimsiz_segmentor_sonuc{OLCUM_EK}.json")
MODELS = [("Gri giriş", None), ("GT-RGB", "gt"),
          ("Baseline (yalnız MSE)", "unet_baseline.pth"),
          ("+ Consistency (pseudo-GT)", "unet_consistency.pth"),
          ("+ Consistency (kapalı döngü)", "unet_consistency_cl.pth")]
# v2 varyantlari (notebooks/09_colorization_v2.ipynb): checkpoint varsa otomatik eklenir
for _n, _f in [("+ Region loss (v2)", "unet_region.pth"), ("+ Hybrid critic (v2)", "unet_hybrid.pth")]:
    if os.path.exists(os.path.join(ev.CKPT_DIR, _f)):
        MODELS.append((_n, _f))
# TAM TASARIM (notebooks/10_full_design_v1.ipynb): giris [Y, gri-SAM sinir haritasi] (2 kanal); harita
# dataset/val/sam_gray_edges/<ad>.png onbelleginden (notebook'un urettigi, LoRA ep7, 8x8 izgara)
# Checkpoint'ler checkpoints/full_design/ alt klasorunde (Colab'dan getirilen)
FULL_DESIGN = {"full_design/unet_full_mse.pth": "Tam tasarım, yalnız MSE",
               "full_design/unet_full_sc.pth": "Tam tasarım + SC",
               "full_design/unet_full_pgt.pth": "Tam tasarım + SC v2 (hedef GT)"}   # notebooks/11_full_design_v2.ipynb
for _s in (1, 2, 3):   # seed tekrarlari (notebooks/11_full_design_v2.ipynb SEED=1,2,...)
    FULL_DESIGN[f"full_design/unet_full_mse_s{_s}.pth"] = f"Tam tasarım, yalnız MSE (seed {_s})"
    FULL_DESIGN[f"full_design/unet_full_pgt_s{_s}.pth"] = f"Tam tasarım + SC v2 (seed {_s})"
# v3 (notebooks/13_full_design_v3.ipynb): SC tam batch; prompt izgara / bolge; lambda etiketi (_l02, _l1) opsiyonel
for _mode, _ad in (("grid", "ızgara"), ("region", "bölge")):
    for _tag, _lad in (("", ""), ("_l02", ", λ=0.02"), ("_l1", ", λ=0.1")):
        FULL_DESIGN[f"full_design/unet_full_v3{_mode}{_tag}.pth"] = f"Tam tasarım + SC v3 ({_ad}{_lad})"
        for _s in (1, 2, 3):
            FULL_DESIGN[f"full_design/unet_full_v3{_mode}{_tag}_s{_s}.pth"] = f"Tam tasarım + SC v3 ({_ad}{_lad}) (seed {_s})"
EDGE_DIR = os.path.join(ev.VAL_DIR, "sam_gray_edges")
for _f, _n in FULL_DESIGN.items():
    if os.path.exists(os.path.join(ev.CKPT_DIR, _f)):
        MODELS.append((_n, _f))
# MASKESIZ ABLASYON (notebooks/12_full_design_v2_nomask.ipynb): giris yalniz Y (1 kanal), v2 reçetesi; FULL_DESIGN'da DEGIL
NOMASK = {"full_design/unet_nomask_mse.pth": "Maskesiz, yalnız MSE",
          "full_design/unet_nomask_pgt.pth": "Maskesiz + SC v2 (hedef GT)"}
for _s in (1, 2, 3):
    NOMASK[f"full_design/unet_nomask_mse_s{_s}.pth"] = f"Maskesiz, yalnız MSE (seed {_s})"
    NOMASK[f"full_design/unet_nomask_pgt_s{_s}.pth"] = f"Maskesiz + SC v2 (seed {_s})"
for _f, _n in NOMASK.items():
    if os.path.exists(os.path.join(ev.CKPT_DIR, _f)):
        MODELS.append((_n, _f))
# COZUNURLUK REFERANSLARI (I6, 07.12): 256'ya indirilip 1024'e buyutulmus gri (taban) ve GT (256-cikisli model tavani)
MODELS += [("Gri giriş 256→1024", "gray256"), ("GT-RGB 256→1024", "gt256")]
REF = (None, "gt", "gray256", "gt256")   # U-Net olmayan girdiler
# SERI J (09.12): lokal tarama modelleri checkpoints/seri/ altinda; cfg_<tag>.json mimariyi soyler (experiments/08_local_series/region_unet.py)
SERI_DIR = os.path.join(ev.CKPT_DIR, "seri")
if os.path.isdir(SERI_DIR):
    for _f in sorted(os.listdir(SERI_DIR)):
        if _f.startswith("unet_") and _f.endswith(".pth") and not _f.endswith("_last.pt"):
            _tag = _f[5:-4]; _cp = os.path.join(SERI_DIR, f"cfg_{_tag}.json")
            if os.path.exists(_cp) and os.path.exists(os.path.join(SERI_DIR, f"hist_{_tag}.json")):
                _c = json.load(open(_cp))
                MODELS.append((f"Seri {_tag} [{_c['arch']}/{_c['loss']} λ={_c['lam']}]", f"seri/{_f}"))
# K5 (10.12): test-zamani baseline, egitim yok — maskesiz MSE ciktisinin CbCr'si gri-SAM LoRA bolgesi (masks_gray_lora) icinde
# bolge medyaniyla degistirilir (tam / yarim karisim). Egitilmis bolge enjeksiyonu bunu gecmeli.
if os.path.exists(os.path.join(ev.CKPT_DIR, "full_design", "unet_nomask_mse.pth")):
    MODELS += [("Test-zamanı bölge medyanı (maskesiz MSE)", "post/median_1.0"), ("Test-zamanı bölge medyanı ½ (maskesiz MSE)", "post/median_0.5")]
# K1 (13.12): Zhang ECCV16 tabani. "zhang/orig" = onceden egitilmis Zhang, fine-tune yok (referans); checkpoints/zhang/zhang_<tag>.pth
# (cfg_<tag>.json: mode kontrol/rehber/hakem) -> "Zhang <tag> [mode]"; "post/zhang_median_<alpha>" = Zhang kontrol ciktisinda bolge medyani.
ZHANG_DIR = os.path.join(ev.CKPT_DIR, "zhang")
if os.path.isdir(os.path.join(ev.BASE_DIR, "src", "colorizers")):
    MODELS.append(("Zhang orijinal (fine-tune yok)", "zhang/orig"))
    if os.path.isdir(ZHANG_DIR):
        for _f in sorted(os.listdir(ZHANG_DIR)):
            if _f.startswith("zhang_") and _f.endswith(".pth"):
                _tag = _f[6:-4]; _cp = os.path.join(ZHANG_DIR, f"cfg_{_tag}.json")
                if os.path.exists(_cp) and os.path.exists(os.path.join(ZHANG_DIR, f"hist_{_tag}.json")) and not _tag.startswith("smoke"):
                    _c = json.load(open(_cp)); MODELS.append((f"Zhang {_tag} [{_c['mode']}" + (f" λ={_c['lam']}" if _c["mode"] == "hakem" else "") + "]", f"zhang/{_f}"))
        if os.path.exists(os.path.join(ZHANG_DIR, "zhang_kontrol.pth")) and os.path.exists(os.path.join(ZHANG_DIR, "hist_kontrol.json")):
            MODELS += [("Zhang kontrol + bölge medyanı (eğitimsiz)", "post/zhang_median_1.0"), ("Zhang kontrol + bölge medyanı ½ (eğitimsiz)", "post/zhang_median_0.5")]
            # Oracle renk testi (14.12): kontrol ciktisinda her gri-SAM bolgesinin ab ortalamasi GT'nin bolge ortalamasina kaydirilir
            # (bolge ici yapi korunur: ab + (mean_gt - mean_pred)); "flat" = bolge tamamen GT ortalamasina esitlenir (oracle renk + duzlestirme).
            # Soru: bagimsiz hakem icin kaldirac "hangi renk" mi, "yapi" mi?
            MODELS += [("Zhang kontrol + oracle bölge rengi (yapı korunur)", "post/zhang_oraclemean_1.0"), ("Zhang kontrol + oracle bölge rengi (düz)", "post/zhang_oracleflat_1.0")]
if os.environ.get("OLCUM_MODELLER"):
    import re as _re
    MODELS = [(_n, _f) for _n, _f in MODELS if _f in (None, "gt") or _re.search(os.environ["OLCUM_MODELLER"], _n)]

try:
    import lpips as lpips_lib
    LPIPS_NET = lpips_lib.LPIPS(net="alex", verbose=False).to(DEVICE).eval()
    for p in LPIPS_NET.parameters(): p.requires_grad_(False)
except Exception as exc:
    print(f"[uyari] lpips yok ({exc})"); LPIPS_NET = None


class UNet2(gt.UNet):
    """Tam tasarim U-Net'i: ilk konvolusyon 2 kanal (Y + sinir haritasi); geri kalani ayni."""
    def __init__(self):
        super().__init__()
        c0 = self.enc[0].block[0].out_channels
        self.enc[0].block[0] = torch.nn.Conv2d(2, c0, 3, padding=1, bias=False)


def _seri_cfg(fname):
    return json.load(open(os.path.join(ev.CKPT_DIR, "seri", "cfg_" + os.path.basename(fname)[5:-4] + ".json")))


_zm = None
def _zhang_mod():
    global _zm
    if _zm is None:
        import importlib.util as _iu
        _sp = _iu.spec_from_file_location("zhang_model", os.path.join(ev.BASE_DIR, "experiments", "09_zhang_k1", "zhang_region.py")); _zm = _iu.module_from_spec(_sp); _sp.loader.exec_module(_zm)
    return _zm


def _zhang_cfg(fname):
    return json.load(open(os.path.join(ZHANG_DIR, "cfg_" + os.path.basename(fname)[6:-4] + ".json")))


def load_unet(fname):
    if fname.startswith("post/zhang"): fname = "zhang/zhang_kontrol.pth"          # K1 medyan baseline: Zhang kontrol ciktisi
    if fname.startswith("zhang/"):
        Z = _zhang_mod()
        if fname == "zhang/orig": return Z.ZhangRegion("kontrol", pretrained=True).to(DEVICE).eval()
        _c = _zhang_cfg(fname); m = Z.ZhangRegion("rehber" if _c["mode"] == "rehber" else "kontrol", pretrained=False).to(DEVICE)
        m.load_state_dict(torch.load(os.path.join(ev.CKPT_DIR, fname), map_location=DEVICE)); m.eval(); return m
    if fname.startswith("post/"): fname = "full_design/unet_nomask_mse.pth"   # K5: egitilmis maskesiz MSE + test-zamani medyan
    if fname.startswith("seri/"):
        import importlib.util as _iu
        _sp = _iu.spec_from_file_location("seri_model", os.path.join(ev.BASE_DIR, "experiments", "08_local_series", "region_unet.py")); _sm = _iu.module_from_spec(_sp); _sp.loader.exec_module(_sm)
        m = _sm.build(_seri_cfg(fname)["arch"]).to(DEVICE)
    else:
        m = (UNet2() if fname in FULL_DESIGN else gt.UNet()).to(DEVICE)
    m.load_state_dict(torch.load(os.path.join(ev.CKPT_DIR, fname), map_location=DEVICE)); m.eval()
    return m


def edge_input(name):
    """val goruntusu icin gri-SAM sinir haritasi (1,1,256,256); yoksa hata (notebook onbellegi gerekli)."""
    from PIL import Image
    pth = os.path.join(EDGE_DIR, os.path.splitext(name)[0] + ".png")
    e = np.array(Image.open(pth)).astype(np.float32) / 255.0
    return torch.from_numpy(e)[None, None].to(DEVICE)


def region_input(name, region_dir="masks"):
    """val goruntusu icin bolge haritasi (1,256,256) long; RegionUNet girisi. region_dir: masks = pGT (oracle),
    masks_gray_lora = gri-SAM LoRA AMG (J5, oracle degil); cfg_<tag>.json 'region_dir' alanindan gelir."""
    from PIL import Image
    with Image.open(os.path.join(ev.VAL_DIR, region_dir, os.path.splitext(name)[0] + ".png")) as im:
        w, h = im.size; sc = UNET_SIZE / max(w, h); nw, nh = round(w * sc), round(h * sc)
        r = torch.from_numpy(np.array(im.resize((nw, nh), Image.NEAREST)).astype(np.int64))
    return F.pad(r, (0, UNET_SIZE - nw, 0, UNET_SIZE - nh), value=0)[None].to(DEVICE)


def region_median(cbcr, region, alpha):
    """(1,2,H,W) CbCr; (1,H,W) bolge id; bolge>0 icinde kanal medyaniyla alpha karisimi (K5 test-zamani baseline)."""
    out = cbcr.clone(); r = region[0]
    for rid in torch.unique(r).tolist():
        if rid == 0: continue
        m = r == rid; med = cbcr[0][:, m].median(dim=1).values[:, None]
        out[0][:, m] = alpha * med + (1 - alpha) * cbcr[0][:, m]
    return out


def zhang_forward(name, fname, model, gray256):
    """gray256 (1,3,256,256) [0,1] -> RGB (1,3,256,256). L gri goruntunun Lab-L'si; ab Zhang ciktisi (256'ya buyutulmus)."""
    Z = _zhang_mod(); L = Z.rgb_to_lab(gray256)[:, :1]
    reg = None
    if fname.startswith("zhang/zhang_"):
        _c = _zhang_cfg(fname)
        if _c["mode"] == "rehber": reg = region_input(name, _c.get("region_dir") or "masks_gray_lora")
    _, ab = model(L, region=reg)
    if fname.startswith("post/zhang_median"):
        ab = Z.region_median_ab(ab, region_input(name, "masks_gray_lora"), float(fname.split("_")[-1]))
    elif fname.startswith("post/zhang_oracle"):
        from PIL import Image as _Im
        with _Im.open(os.path.join(ev.VAL_DIR, "rgb", name)) as im:
            gt256, _ = ev.resize_longest_and_pad(im.convert("RGB"), UNET_SIZE)
        ab_gt = Z.rgb_to_lab(gt256[None].to(DEVICE))[:, 1:]; reg = region_input(name, "masks_gray_lora"); r = reg[0]
        out = ab.clone()
        for rid in torch.unique(r).tolist():
            if rid == 0: continue
            m = r == rid; mg = ab_gt[0][:, m].mean(1, keepdim=True)
            out[0][:, m] = mg if "flat" in fname else ab[0][:, m] + (mg - ab[0][:, m].mean(1, keepdim=True))
        ab = out
    return Z.lab_to_rgb(torch.cat([L, ab], 1))


def unet_forward(name, fname, model, gray256):
    if fname.startswith("zhang/") or fname.startswith("post/zhang"): return zhang_forward(name, fname, model, gray256)
    y = gray256[:, :1]
    if fname.startswith("post/"):
        return gt.ycbcr_to_rgb(y, region_median(model(y), region_input(name, "masks_gray_lora"), float(fname.split("_")[-1])))
    if fname.startswith("seri/"):
        _c = _seri_cfg(fname); reg = region_input(name, _c.get("region_dir", "masks")) if _c["arch"] == "region" else None
        return gt.ycbcr_to_rgb(y, model(y, region=reg))
    x = torch.cat([y, edge_input(name)], 1) if fname in FULL_DESIGN else y
    return gt.ycbcr_to_rgb(y, model(x))


def psnr(a, b):
    mse = F.mse_loss(a, b).item()
    return float("inf") if mse == 0 else 10.0 * math.log10(1.0 / mse)


def lpips_val(a, b):
    return float("nan") if LPIPS_NET is None else float(LPIPS_NET(a[None] * 2 - 1, b[None] * 2 - 1).item())


def iou_bool(p, t):
    inter = (p & t).sum().item(); union = (p | t).sum().item()
    return inter / union if union else 0.0


@torch.no_grad()
def sam_region_masks(sam, img1024, coords):
    emb = sam.image_encoder(ev.preprocess_for_sam(img1024, sam))
    return (ev.predict_region_masks(sam, emb, coords.to(DEVICE)) > 0).cpu()


class M2F:
    def __init__(self):
        from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
        self.proc = AutoImageProcessor.from_pretrained(M2F_ID)
        self.model = Mask2FormerForUniversalSegmentation.from_pretrained(M2F_ID).to(DEVICE).eval()

    @torch.no_grad()
    def segmap(self, img_chw, h, w):
        """(3,H,W) [0,1] -> (h,w) long segment id haritasi; -1 = atanmamis."""
        arr = (img_chw[:, :h, :w].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        inp = self.proc(images=arr, return_tensors="pt").to(DEVICE)
        out = self.model(**inp)
        out.class_queries_logits = out.class_queries_logits.float().cpu()
        out.masks_queries_logits = out.masks_queries_logits.float().cpu()
        res = self.proc.post_process_panoptic_segmentation(out, target_sizes=[(h, w)])[0]
        return res["segmentation"].long()


def best_overlap(segmap, ref):
    """ref (h,w) bool. Haritada ref ile en cok ortusen segment -> (iou, maske veya None)."""
    ids = torch.unique(segmap[ref]); ids = ids[ids >= 0]
    best, best_m = 0.0, None
    for i in ids.tolist():
        m = segmap == i
        v = iou_bool(m, ref)
        if v > best: best, best_m = v, m
    return best, best_m


def save(results):
    tmp = OUT_JSON + ".tmp"
    with open(tmp, "w") as f: json.dump(results, f, ensure_ascii=False)
    os.replace(tmp, OUT_JSON)


@torch.no_grad()
def main():
    results = json.load(open(OUT_JSON)) if os.path.exists(OUT_JSON) else {}
    # Gorüntü, kayitta yoksa VEYA listedeki bir model (yeni checkpoint) o kayitta olculmemisse yeniden olculur
    _names = [n for n, _ in MODELS]
    def _eksik(i):
        r = results.get(str(i));  return r is None or (r["regions"] and any(n not in r["pq"] for n in _names))
    todo = [i for i in range(I0, N_IMG) if _eksik(i)]
    print(f"device {DEVICE} | val [{I0},{N_IMG}) | yapilacak {len(todo)} | modeller {len(MODELS)} | cikti {OUT_JSON}", flush=True)
    if not todo: print("DONE (eksik yok)"); return
    dataset = ev.PairedCocoDataset(ev.VAL_DIR, ev.IMG_SIZE, mask_dir=ev.VAL_MASK_DIR)
    # Deney C / vaka protokolu: TEK rng (SEED) val sirasinda ilerler -> ayni bolge/nokta ciftleri.
    # Devam edebilmek icin tum N_IMG icin secimler bastan uretilir (coords + rid saklanir).
    rng = np.random.RandomState(ev.SEED); picks = {}
    for idx in range(I0, N_IMG):
        rm = dataset[idx]["mask"]
        coords, _ = ev.sample_region_prompts(rm, ev.K_REGIONS, rng)
        picks[idx] = None if coords is None else (coords, [int(rm[int(c[0, 1]), int(c[0, 0])]) for c in coords])
    sam = ev.build_sam_with_lora(); ev.set_lora_enabled(sam, False); sam.eval()
    m2f = M2F()
    unets = {n: load_unet(f) for n, f in MODELS if f not in REF}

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
        need = {n for n, _ in MODELS if not partial or n not in old["pq"]}
        if partial: rec = old
        coords, rids = picks[idx]
        targets = torch.stack([(s["mask"] == rid) for rid in rids])
        gray = s["gray"]; gray = gray.repeat(3, 1, 1) if gray.shape[0] == 1 else gray
        gray256 = F.interpolate(gray[None], (UNET_SIZE, UNET_SIZE), mode="bilinear", align_corners=False).to(DEVICE)
        rgb256 = F.interpolate(s["rgb"][None], (UNET_SIZE, UNET_SIZE), mode="bilinear", align_corners=False).to(DEVICE)
        h256, w256 = round(h * UNET_SIZE / ev.IMG_SIZE), round(w * UNET_SIZE / ev.IMG_SIZE)

        imgs = {}
        for name, f in MODELS:
            if name not in need and name != "GT-RGB": continue
            if f is None:   img1024, img256 = gray.to(DEVICE), gray256
            elif f == "gt": img1024, img256 = s["rgb"].to(DEVICE), rgb256
            elif f in ("gray256", "gt256"):
                img256 = gray256 if f == "gray256" else rgb256
                img1024 = F.interpolate(img256, (ev.IMG_SIZE, ev.IMG_SIZE), mode="bilinear", align_corners=False)[0]
            else:
                out = unet_forward(s["name"], f, unets[name], gray256)
                img1024, img256 = F.interpolate(out, (ev.IMG_SIZE, ev.IMG_SIZE), mode="bilinear", align_corners=False)[0], out
            imgs[name] = img1024
            if name in need: rec["pq"][name] = [psnr(img256[0, :, :h256, :w256], rgb256[0, :, :h256, :w256]),
                               lpips_val(img256[0, :, :h256, :w256], rgb256[0, :, :h256, :w256]),
                               _zhang_mod().colorfulness(img256[0, :, :h256, :w256].detach().cpu()) if os.path.exists(os.path.join(ev.BASE_DIR, "experiments", "09_zhang_k1", "zhang_region.py")) else float("nan")]

        sam_m = {n: sam_region_masks(sam, imgs[n][None], coords) for n in imgs}
        seg = {n: m2f.segmap(imgs[n], h, w) for n in imgs}

        for j in range(coords.shape[0]):
            tgt = targets[j][:h, :w] > 0
            ref_iou, ref = best_overlap(seg["GT-RGB"], tgt)        # SAM'siz referans
            if partial: r = rec["regions"][j]
            else:
                r = {"j": j, "rid": rids[j], "coord": [float(coords[j, 0, 0]), float(coords[j, 0, 1])],
                     "area": int(tgt.sum()), "ref_iou_pgt": ref_iou, "scores": {}}
                rec["regions"].append(r)
            for n in imgs:
                if n not in need: continue
                sc = {"sam": iou_bool(sam_m[n][j][:h, :w], tgt),
                      "m2f_pgt": best_overlap(seg[n], tgt)[0],
                      "m2f_ref": best_overlap(seg[n], ref)[0] if ref is not None else None}
                r["scores"][n] = sc
        results[str(idx)] = rec; save(results)
        el = time.time() - t0
        print(f"[{n_done}/{len(todo)}] val #{idx}  {len(rec['regions'])} bolge  {len(need)} model{' (eksik)' if partial else ''}  {time.time()-tb:.0f}s  "
              f"toplam {el/60:.1f}dk  kalan ~{el/n_done*(len(todo)-n_done)/60:.0f}dk", flush=True)
    print("DONE —", OUT_JSON)


if __name__ == "__main__":
    main()
