"""K1 (13.12.2026) — Zhang ECCV16 fine-tune, dort satirli tablo icin egitim. Recete Seri J ile ayni: 5000 train, 5 epoch,
batch 8, seed 42, 256 px; onceden egitilmis Zhang agirligindan baslar (BN istatistikleri donuk), AdamW lr 1e-5.
  --mode kontrol   Zhang + kendi siniflandirma loss'u (313 kutu, yeniden dengeleme). SAM yok.
  --mode rehber    + bolge enjeksiyonu (model8 256-kanal ozellige, sifir-init 1x1; harita --mask_dir, varsayilan gri-SAM LoRA)
  --mode hakem     + v2 SC loss: orijinal SAM @ cikti vs orijinal SAM @ GT (yumusak hedef), 8x8 izgara prompt, BCE+Dice,
                   her adimda --n_sc goruntu (bellek), agirlik --lam. SAM donuk, gradyan uzerinden gecer (checkpointing).
Cikti: checkpoints/zhang/zhang_<tag>.pth, cfg_<tag>.json, hist_<tag>.json; devam: zhang_<tag>_last.pt.
Kullanim: python3 experiments/09_zhang_k1/train_zhang.py --tag kontrol --mode kontrol
          python3 experiments/09_zhang_k1/train_zhang.py --tag rehber_gri --mode rehber --mask_dir masks_gray_lora
          python3 experiments/09_zhang_k1/train_zhang.py --tag hakem_l005 --mode hakem --lam 0.05 --n_sc 2
"""
import argparse, json, os, sys, time, importlib.util
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import numpy as np, torch, torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.checkpoint import checkpoint
_here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _here)
sys.path.insert(0, os.path.join(os.path.dirname(_here), "08_local_series"))   # DS, BASE, DEVICE: Seri J egitim altyapisi
import zhang_region as Z
from train_unet import DS, BASE, DEVICE, BATCH, EPOCHS, SEED

CKPT = os.path.join(BASE, "checkpoints", "zhang"); os.makedirs(CKPT, exist_ok=True)
PRIOR = os.path.join(CKPT, "prior_313.npy")
LR = 1e-5


def _load(name, rel):
    sp = importlib.util.spec_from_file_location(name, os.path.join(BASE, rel)); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m


class Hakem:
    """v2 SC loss: orijinal SAM (LoRA kapali) donuk; cikti 256 -> 1024, izgara prompt, hedef = SAM @ GT (ayni cozunurluk)."""
    def __init__(self, grid=8):
        self.ev = _load("ev", "experiments/01_modality_gap/core/sam_lora_core.py")
        self.sam = self.ev.build_sam_with_lora(); self.ev.set_lora_enabled(self.sam, False); self.sam.eval()
        self.grid = grid

    def encode(self, x1024, grad):
        enc = self.sam.image_encoder; x = self.ev.preprocess_for_sam(x1024, self.sam)
        if not grad:
            with torch.no_grad(): return enc(x)
        x = enc.patch_embed(x)
        if enc.pos_embed is not None: x = x + enc.pos_embed
        for blk in enc.blocks: x = checkpoint(blk, x, use_reentrant=False)
        return enc.neck(x.permute(0, 3, 1, 2))

    def logits(self, emb, coords):
        return self.ev.predict_region_masks(self.sam, emb, coords)

    def __call__(self, rgb_pred256, rgb_gt256, sizes):
        """rgb (n,3,256,256); sizes [(nh,nw)] gecerli alan (pad disi). -> BCE+Dice ortalamasi."""
        up = lambda t: F.interpolate(t, (self.ev.IMG_SIZE, self.ev.IMG_SIZE), mode="bilinear", align_corners=False)
        emb_p = self.encode(up(rgb_pred256), grad=True)
        with torch.no_grad(): emb_t = self.encode(up(rgb_gt256), grad=False)
        total = 0.0
        for i in range(rgb_pred256.shape[0]):
            nh, nw = sizes[0][i].item() * 4, sizes[1][i].item() * 4
            ys = torch.linspace(0.5, self.grid - 0.5, self.grid) / self.grid * nh; xs = torch.linspace(0.5, self.grid - 0.5, self.grid) / self.grid * nw
            coords = torch.stack(torch.meshgrid(xs, ys, indexing="xy"), -1).reshape(-1, 1, 2).to(DEVICE)
            with torch.no_grad(): tgt = torch.sigmoid(self.logits(emb_t[i:i + 1], coords))
            pred = self.logits(emb_p[i:i + 1], coords)
            bce = F.binary_cross_entropy_with_logits(pred, tgt)
            p = torch.sigmoid(pred); inter = (p * tgt).sum((-2, -1)); dice = (1 - (2 * inter + 1) / (p.sum((-2, -1)) + tgt.sum((-2, -1)) + 1)).mean()
            total = total + bce + dice
        return total / rgb_pred256.shape[0]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True); ap.add_argument("--mode", default="kontrol", choices=["kontrol", "rehber", "hakem"])
    ap.add_argument("--lam", type=float, default=0.0); ap.add_argument("--n_sc", type=int, default=2); ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--epochs", type=int, default=EPOCHS); ap.add_argument("--limit", type=int, default=None); ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--mask_dir", default="masks_gray_lora"); ap.add_argument("--no_pretrained", action="store_true")
    ap.add_argument("--inj_lr", type=float, default=None, help="K1b: enjeksiyon modulune ayri lr (sifir-init modul 1e-5 ile hareket etmiyor); None = tek lr")
    a = ap.parse_args()
    out = os.path.join(CKPT, f"zhang_{a.tag}.pth"); hp = os.path.join(CKPT, f"hist_{a.tag}.json"); last = os.path.join(CKPT, f"zhang_{a.tag}_last.pt")
    cfg = {"tag": a.tag, "arch": "zhang", "mode": a.mode, "lam": a.lam, "n_sc": a.n_sc, "lr": a.lr, "epochs": a.epochs, "seed": a.seed, "batch": BATCH,
           "region_dir": a.mask_dir if a.mode == "rehber" else None, "inj_lr": a.inj_lr, "pretrained": not a.no_pretrained, "bn": "frozen", "loss": "zhang313+" + ("sc" if a.mode == "hakem" else "none"),
           "date": time.strftime("%Y-%m-%d %H:%M")}
    json.dump(cfg, open(os.path.join(CKPT, f"cfg_{a.tag}.json"), "w"), indent=1)
    if os.path.exists(out) and os.path.exists(hp) and not os.path.exists(last):
        print(f"[{a.tag}] tamamlanmis, atlaniyor"); return
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    ds = DS("train", a.mask_dir)
    if a.limit: ds.names = ds.names[:a.limit]
    model = Z.ZhangRegion("rehber" if a.mode == "rehber" else "kontrol", pretrained=not a.no_pretrained).to(DEVICE)
    if not os.path.exists(PRIOR):
        print("[prior] train setinden kutu onceligi hesaplaniyor...", flush=True); t = time.time()
        np.save(PRIOR, Z.ab_prior(ds, model.centers.cpu(), n_max=a.limit)); print(f"[prior] {time.time()-t:.0f} s")
    weights = Z.rebalance_weights(np.load(PRIOR)).to(DEVICE)
    if a.inj_lr is not None and model.inj is not None:
        inj_p = list(model.inj.parameters()); inj_ids = {id(q) for q in inj_p}
        opt = torch.optim.AdamW([{"params": [q for q in model.parameters() if id(q) not in inj_ids], "lr": a.lr}, {"params": inj_p, "lr": a.inj_lr}])
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    dl = DataLoader(ds, batch_size=BATCH, shuffle=True, num_workers=0, generator=torch.Generator().manual_seed(a.seed))
    hakem = Hakem() if a.mode == "hakem" else None
    hist = {"zhang": [], "ek": []}; step = 0; e0 = 1
    if os.path.exists(last):
        st = torch.load(last, map_location=DEVICE); model.load_state_dict(st["model"]); opt.load_state_dict(st["optimizer"])
        hist, step, e0 = st["history"], st["step"], st["epoch"] + 1; print(f"[{a.tag}] devam: epoch {e0}")
    print(f"[{a.tag}] {DEVICE} mode={a.mode} lam={a.lam} n_sc={a.n_sc} lr={a.lr} seed={a.seed} n={len(ds)}", flush=True)
    t0 = time.time()
    for ep in range(e0, a.epochs + 1):
        model.train(); model.freeze_bn()
        for b in dl:
            rgb, reg = b["rgb"].to(DEVICE), b["region"].to(DEVICE)
            lab = Z.rgb_to_lab(rgb); L, ab_gt = lab[:, :1], lab[:, 1:]
            logits, ab = model(L, region=reg if a.mode == "rehber" else None)
            lz = Z.zhang_loss(logits, ab_gt, model.centers, weights); loss = lz; ek = float("nan")
            if hakem is not None and a.lam > 0:
                n = min(a.n_sc, rgb.shape[0])
                pred_rgb = Z.lab_to_rgb(torch.cat([L[:n], ab[:n]], 1))
                le = hakem(pred_rgb, rgb[:n], b["size"]); loss = loss + a.lam * le; ek = le.item()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            hist["zhang"].append(lz.item()); hist["ek"].append(ek); step += 1
            if step % 50 == 0:
                print(f"[{a.tag}] ep {ep} adim {step} zhang {np.mean(hist['zhang'][-50:]):.3f} ek {np.nanmean(hist['ek'][-50:] or [np.nan]):.4f} {(time.time()-t0)/60:.1f}dk", flush=True)
        torch.save(model.state_dict(), out)
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "history": hist, "step": step, "epoch": ep}, last)
        print(f"[{a.tag}] epoch {ep}/{a.epochs} kaydedildi ({(time.time()-t0)/60:.1f} dk)", flush=True)
    if model.inj is not None:
        hist["inj_weight_norm"] = float(model.inj.weight.norm()); hist["inj_weight_absmax"] = float(model.inj.weight.abs().max())
        print(f"[{a.tag}] enjeksiyon |W|={hist['inj_weight_norm']:.4f} maks={hist['inj_weight_absmax']:.4f}")
    json.dump(hist, open(hp, "w")); os.remove(last); print(f"[{a.tag}] DONE")


if __name__ == "__main__":
    main()
