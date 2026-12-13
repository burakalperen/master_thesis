"""Seri J (09.12.2026) — lokal egitim (M4/MPS). Recete nomask notebook'uyla ayni: 5000 train, 5 epoch, batch 8, AdamW 2e-4,
seed 42, giris Y (256), cikti CbCr. Tek degisken: --arch / --loss / --lam.
  --arch unet|region        region = RegionUNet (bolge-kisitli ozellik enjeksiyonu; bolge = pseudo-GT haritasi, GT'den; ORACLE)
  --loss mse|bolge|vgg      bolge = bolge-ici chroma varyans menteşesi relu(var_pred_r - var_gt_r), alan agirlikli (SAM yok)
                            vgg   = VGG16 relu2_2 + relu3_3 ozellik MSE (algisal kontrol)
  --lam L                   ek terimin agirligi
Cikti: checkpoints/seri/unet_<tag>.pth, hist_<tag>.json, cfg_<tag>.json; devam: unet_<tag>_last.pt (epoch sonu).
Kullanim: python3 experiments/08_local_series/train_unet.py --tag nomask_bolge_l1 --arch unet --loss bolge --lam 1
"""
import argparse, json, os, sys, time
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
try:
    import certifi; os.environ.setdefault("SSL_CERT_FILE", certifi.where())
except ImportError:
    pass
import numpy as np, torch, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import region_unet as M

BASE = os.environ.get("TEZ_BASE", "/Users/burak.ayaz/Desktop/burak_ws/master")
DATASET = os.path.join(BASE, "dataset"); CKPT = os.path.join(BASE, "checkpoints", "seri"); os.makedirs(CKPT, exist_ok=True)
SIZE, BATCH, EPOCHS, LR, SEED = 256, 8, 5, 2e-4, 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


def resize_pad(img, size, nearest=False):
    w, h = img.size; sc = size / max(w, h); nw, nh = round(w * sc), round(h * sc)
    img = img.resize((nw, nh), Image.NEAREST if nearest else Image.BILINEAR)
    t = torch.from_numpy(np.array(img)); t = t.float() / 255.0 if not nearest else t.long()
    if t.ndim == 2 and not nearest: t = t[None]
    elif not nearest: t = t.permute(2, 0, 1)
    pad = (0, size - nw, 0, size - nh)
    return F.pad(t, pad, value=0), (nh, nw)


def rgb_to_ycbcr(rgb):
    r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    return y, torch.cat([(b - y) * 0.564 + 0.5, (r - y) * 0.713 + 0.5], 1)


def ycbcr_to_rgb(y, cbcr):
    cb, cr = cbcr[:, 0:1] - 0.5, cbcr[:, 1:2] - 0.5
    r = y + 1.403 * cr; b = y + 1.773 * cb; g = (y - 0.299 * r - 0.114 * b) / 0.587
    return torch.cat([r, g, b], 1).clamp(0, 1)


class DS(Dataset):
    def __init__(self, split, mask_dir="masks"):
        self.rgb = os.path.join(DATASET, split, "rgb"); self.msk = os.path.join(DATASET, split, mask_dir)
        self.names = sorted(n for n in os.listdir(self.rgb) if n.lower().endswith((".jpg", ".png", ".jpeg"))
                            and os.path.exists(os.path.join(self.msk, os.path.splitext(n)[0] + ".png")))

    def __len__(self): return len(self.names)

    def __getitem__(self, i):
        n = self.names[i]
        with Image.open(os.path.join(self.rgb, n)) as im: rgb, size = resize_pad(im.convert("RGB"), SIZE)
        with Image.open(os.path.join(self.msk, os.path.splitext(n)[0] + ".png")) as im: reg, _ = resize_pad(im, SIZE, nearest=True)
        y, cbcr = rgb_to_ycbcr(rgb[None])
        return {"y": y[0], "cbcr": cbcr[0], "rgb": rgb, "region": reg, "size": size, "name": n}


def region_var_hinge(pred, gt, region):
    """Alan agirlikli ortalama_r relu(var_r(pred) - var_r(gt)); bolge 0 haric. pred/gt (B,2,H,W), region (B,H,W)."""
    B, C, H, W = pred.shape; R = M.MAX_REG
    rid = (region.clamp(0, R - 1) + torch.arange(B, device=pred.device)[:, None, None] * R).reshape(-1)
    valid = (region.reshape(-1) > 0).to(pred.dtype)
    def stats(x):
        xf = x.permute(0, 2, 3, 1).reshape(-1, C)
        s = torch.zeros(B * R, C, device=x.device, dtype=x.dtype).index_add_(0, rid, xf * valid[:, None])
        s2 = torch.zeros(B * R, C, device=x.device, dtype=x.dtype).index_add_(0, rid, xf * xf * valid[:, None])
        n = torch.zeros(B * R, device=x.device, dtype=x.dtype).index_add_(0, rid, valid)
        mean = s / n.clamp(min=1)[:, None]; var = (s2 / n.clamp(min=1)[:, None] - mean ** 2).clamp(min=0)
        return var.sum(1), n                                         # bolge basina Cb+Cr varyansi, alan
    vp, n = stats(pred); vg, _ = stats(gt)
    hinge = F.relu(vp - vg)
    return (hinge * n).sum() / n.sum().clamp(min=1)


class VGGLoss(torch.nn.Module):
    def __init__(self):
        super().__init__()
        from torchvision.models import vgg16, VGG16_Weights
        f = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features.eval()
        for p in f.parameters(): p.requires_grad_(False)
        self.f = f; self.cuts = (9, 16)                                 # relu2_2, relu3_3
        self.register_buffer("m", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("s", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def feats(self, x):
        x = (x - self.m) / self.s; out = []
        for i, l in enumerate(self.f):
            x = l(x)
            if i in self.cuts: out.append(x)
            if i >= self.cuts[-1]: break
        return out

    def forward(self, a, b):
        return sum(F.mse_loss(fa, fb) for fa, fb in zip(self.feats(a), self.feats(b)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True); ap.add_argument("--arch", default="unet")
    ap.add_argument("--loss", default="mse"); ap.add_argument("--lam", type=float, default=0.0); ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--limit", type=int, default=None); ap.add_argument("--seed", type=int, default=SEED, help="J6: 3 seed tekrari")
    ap.add_argument("--mask_dir", default="masks", help="bölge haritası klasörü: masks = pGT (oracle), masks_gray_lora = gri-SAM LoRA (J5)")
    a = ap.parse_args()
    out = os.path.join(CKPT, f"unet_{a.tag}.pth"); hp = os.path.join(CKPT, f"hist_{a.tag}.json"); last = os.path.join(CKPT, f"unet_{a.tag}_last.pt")
    json.dump({"tag": a.tag, "arch": a.arch, "loss": a.loss, "lam": a.lam, "epochs": a.epochs, "seed": a.seed, "lr": LR, "batch": BATCH,
               "region_dir": a.mask_dir,
               "region_source": {"masks": "pseudo-GT (GT-RGB AMG), oracle", "masks_gray_lora": "gri-SAM LoRA ep7 AMG (gri giriş), oracle değil",
                                 "masks_gray_nolora": "gri orijinal SAM AMG, LoRA yok (K4), oracle değil"}.get(a.mask_dir, a.mask_dir), "date": time.strftime("%Y-%m-%d %H:%M")},
              open(os.path.join(CKPT, f"cfg_{a.tag}.json"), "w"), indent=1)
    if os.path.exists(out) and os.path.exists(hp) and not os.path.exists(last):
        print(f"[{a.tag}] tamamlanmis, atlaniyor"); return
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    model = M.build(a.arch).to(DEVICE); opt = torch.optim.AdamW(model.parameters(), lr=LR)
    ds = DS("train", a.mask_dir)
    if a.limit: ds.names = ds.names[:a.limit]
    dl = DataLoader(ds, batch_size=BATCH, shuffle=True, num_workers=0, generator=torch.Generator().manual_seed(a.seed))
    vgg = VGGLoss().to(DEVICE) if a.loss == "vgg" else None
    hist = {"mse": [], "ek": []}; step = 0; e0 = 1
    if os.path.exists(last):
        st = torch.load(last, map_location=DEVICE); model.load_state_dict(st["model"]); opt.load_state_dict(st["optimizer"])
        hist, step, e0 = st["history"], st["step"], st["epoch"] + 1; print(f"[{a.tag}] devam: epoch {e0}")
    print(f"[{a.tag}] {DEVICE} arch={a.arch} loss={a.loss} lam={a.lam} seed={a.seed} mask_dir={a.mask_dir} n={len(ds)}", flush=True)
    t0 = time.time()
    for ep in range(e0, a.epochs + 1):
        for b in dl:
            y, cbcr, reg = b["y"].to(DEVICE), b["cbcr"].to(DEVICE), b["region"].to(DEVICE)
            pred = model(y, region=reg if a.arch == "region" else None)
            lm = F.mse_loss(pred, cbcr); loss = lm; ek = float("nan")
            if a.loss == "bolge" and a.lam > 0:
                le = region_var_hinge(pred, cbcr, reg); loss = loss + a.lam * le; ek = le.item()
            elif a.loss == "vgg" and a.lam > 0:
                le = vgg(ycbcr_to_rgb(y, pred), b["rgb"].to(DEVICE)); loss = loss + a.lam * le; ek = le.item()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            hist["mse"].append(lm.item()); hist["ek"].append(ek); step += 1
            if step % 100 == 0:
                print(f"[{a.tag}] ep {ep} adim {step} mse {np.mean(hist['mse'][-100:]):.4f} ek {np.nanmean(hist['ek'][-100:] or [np.nan]):.4f} {(time.time()-t0)/60:.1f}dk", flush=True)
        torch.save(model.state_dict(), out)
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "history": hist, "step": step, "epoch": ep}, last)
        print(f"[{a.tag}] epoch {ep}/{a.epochs} kaydedildi ({(time.time()-t0)/60:.1f} dk)", flush=True)
    json.dump(hist, open(hp, "w")); os.remove(last); print(f"[{a.tag}] DONE")


if __name__ == "__main__":
    main()
