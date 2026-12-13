"""Soru 2 — kapali-dongu consistency loss'un gradyan birim testi.

Test: MSE devre disi, YALNIZCA kapali-dongu consistency loss'tan backward
alinir (egitimdeki kurulumun aynisi: gri dala LoRA ep7'li donuk SAM,
cikti dalina orijinal donuk SAM). Beklenen:
  - U-Net'in 64/64 parametre grubu sifirdan farkli gradyan alir
    (sinyal loss -> SAM -> x_rgb_pred -> U-Net zincirinden gecer),
  - iki SAM'de de gradyan biriken parametre sayisi 0'dir (frozen critic).
Bonus: loss kafasina (BCE-with-logits + soft Dice) float64 mikro-gradcheck —
analitik turev sonlu farklarla sayisal olarak dogrulanir.

Kullanim: python3 meeting2/soru2a_loss_differentiable/gradyan_birim_testi.py
Cikti:    meeting2/soru2a_loss_differentiable/gradyan_birim_testi_sonuc.json
"""

import importlib.util
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

spec = importlib.util.spec_from_file_location(
    "ev", "/Users/burak.ayaz/Desktop/burak_ws/master/meeting2/"
          "soru1a_metrikler/unnecessary/epoch_bazinda_miou_degerlendirme.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

DEVICE = ev.DEVICE
EP = 7
UNET_SIZE = 256
UNET_CKPT = os.path.join(ev.CKPT_DIR, "unet_consistency_cl.pth")
OUT = os.path.join(ev.BASE_DIR, "meeting2", "soru2a_loss_differentiable",
                   "gradyan_birim_testi_sonuc.json")


# ---------------- U-Net (ablasyon notebook'uyla ayni mimari) ----------------
class ConvBlock(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
            nn.GroupNorm(8, c_out), nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
            nn.GroupNorm(8, c_out), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    def __init__(self, base=32):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8]
        self.enc = nn.ModuleList([ConvBlock(1, c[0]), ConvBlock(c[0], c[1]),
                                  ConvBlock(c[1], c[2]), ConvBlock(c[2], c[3])])
        self.pool = nn.MaxPool2d(2)
        self.mid = ConvBlock(c[3], c[3] * 2)
        self.up = nn.ModuleList([
            nn.ConvTranspose2d(c[3] * 2, c[3], 2, stride=2),
            nn.ConvTranspose2d(c[3], c[2], 2, stride=2),
            nn.ConvTranspose2d(c[2], c[1], 2, stride=2),
            nn.ConvTranspose2d(c[1], c[0], 2, stride=2)])
        self.dec = nn.ModuleList([ConvBlock(c[3] * 2, c[3]), ConvBlock(c[2] * 2, c[2]),
                                  ConvBlock(c[1] * 2, c[1]), ConvBlock(c[0] * 2, c[0])])
        self.head = nn.Conv2d(c[0], 2, 1)

    def forward(self, x):
        skips = []
        for enc in self.enc:
            x = enc(x)
            skips.append(x)
            x = self.pool(x)
        x = self.mid(x)
        for up, dec, skip in zip(self.up, self.dec, reversed(skips)):
            x = up(x)
            x = dec(torch.cat([x, skip], dim=1))
        return torch.sigmoid(self.head(x))


def ycbcr_to_rgb(y, cbcr):
    cb, cr = cbcr[:, 0:1] - 0.5, cbcr[:, 1:2] - 0.5
    r = y + 1.403 * cr
    b = y + 1.773 * cb
    g = (y - 0.299 * r - 0.114 * b) / 0.587
    return torch.cat([r, g, b], dim=1).clamp(0, 1)


def encode_with_grad(sam, x):
    """SAM encoder forward, gradient checkpointing'li (bellek icin); giris
    gradyani use_reentrant=False ile akar — egitimdeki encode_image'in aynisi."""
    enc = sam.image_encoder
    x = enc.patch_embed(x)
    if enc.pos_embed is not None:
        x = x + enc.pos_embed
    for blk in enc.blocks:
        x = checkpoint(blk, x, use_reentrant=False)
    return enc.neck(x.permute(0, 3, 1, 2))


def dice_loss(logits, target, eps=1.0):
    prob = torch.sigmoid(logits)
    inter = (prob * target).sum(dim=(-2, -1))
    union = prob.sum(dim=(-2, -1)) + target.sum(dim=(-2, -1))
    return (1 - (2 * inter + eps) / (union + eps)).mean()


def main():
    print(f"device: {DEVICE}")
    dataset = ev.PairedCocoDataset(ev.VAL_DIR, ev.IMG_SIZE, mask_dir=ev.VAL_MASK_DIR)

    # Iki donuk SAM: cikti dali = orijinal (LoRA bypass), gri dal = LoRA ep7
    sam_pred = ev.build_sam_with_lora()
    ev.set_lora_enabled(sam_pred, False)
    sam_gray = ev.build_sam_with_lora()
    state = torch.load(os.path.join(ev.CKPT_DIR, f"sam_lora_gray_epoch{EP}.pth"),
                       map_location="cpu")
    _, unexpected = sam_gray.load_state_dict(state, strict=False)
    assert not unexpected
    ev.set_lora_enabled(sam_gray, True)

    model = UNet().to(DEVICE)
    model.load_state_dict(torch.load(UNET_CKPT, map_location=DEVICE))
    model.train()           # gradyan testi; dropout/BN yok, sonucu etkilemez

    s = dataset[0]
    h, w = s["size"]
    rng = np.random.RandomState(ev.SEED)
    coords, _ = ev.sample_region_prompts(s["mask"], ev.K_REGIONS, rng)
    coords = coords.to(DEVICE)

    # --- gri dal (no_grad): kapali-dongu hedefi = SAM(gri)'nin soft maskeleri
    gray256 = F.interpolate(s["gray"].unsqueeze(0), (UNET_SIZE, UNET_SIZE),
                            mode="bilinear", align_corners=False).to(DEVICE)
    y256 = gray256[:, :1]                      # kanallar ozdes (gri)
    with torch.no_grad():
        g1024 = F.interpolate(gray256, (ev.IMG_SIZE, ev.IMG_SIZE),
                              mode="bilinear", align_corners=False)
        emb_ref = sam_gray.image_encoder(ev.preprocess_for_sam(g1024, sam_gray))
        z_ref = ev.predict_region_masks(sam_gray, emb_ref, coords)
        target_soft = torch.sigmoid(z_ref)[:, :h, :w]

    # --- cikti dali (GRADYANLI): U-Net -> x_rgb_pred -> orijinal SAM -> logits
    pred = model(y256)
    x_hat = ycbcr_to_rgb(y256, pred)
    x1024 = F.interpolate(x_hat, (ev.IMG_SIZE, ev.IMG_SIZE),
                          mode="bilinear", align_corners=False)
    emb = encode_with_grad(sam_pred, ev.preprocess_for_sam(x1024, sam_pred))
    z = ev.predict_region_masks(sam_pred, emb, coords)[:, :h, :w]

    loss = F.binary_cross_entropy_with_logits(z, target_soft) + dice_loss(z, target_soft)
    loss.backward()        # MSE yok — sinyalin tek kaynagi consistency

    unet_total = sum(1 for _ in model.parameters())
    unet_nonzero = sum(1 for p in model.parameters()
                       if p.grad is not None and p.grad.abs().sum() > 0)
    sam_pred_grads = sum(1 for p in sam_pred.parameters() if p.grad is not None)
    sam_gray_grads = sum(1 for p in sam_gray.parameters() if p.grad is not None)

    # --- bonus: loss kafasina float64 mikro-gradcheck (sayisal dogrulama)
    # Hedef SABIT olmali: gradcheck fonksiyonu cok kez cagirir, her cagrida
    # ayni girdiye ayni cikti beklenir (deterministiklik sarti).
    torch.manual_seed(0)
    tiny = torch.randn(2, 6, 6, dtype=torch.float64, requires_grad=True)
    t_fixed = torch.sigmoid(torch.randn(2, 6, 6, dtype=torch.float64))

    def loss_head(logits):
        return (F.binary_cross_entropy_with_logits(logits, t_fixed)
                + dice_loss(logits, t_fixed))

    gradcheck_ok = torch.autograd.gradcheck(loss_head, (tiny,), eps=1e-6, atol=1e-4)

    result = {
        "kapali_dongu_loss": float(loss.item()),
        "unet_gradyan_alan_parametre": f"{unet_nonzero}/{unet_total}",
        "sam_cikti_dali_gradyanli_parametre": sam_pred_grads,
        "sam_gri_dali_gradyanli_parametre": sam_gray_grads,
        "mikro_gradcheck_bce_dice": bool(gradcheck_ok),
        "beklenen": "U-Net 64/64, her iki SAM 0, gradcheck True",
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    assert unet_nonzero == unet_total, "GRADYAN ZINCIRI KOPUK!"
    assert sam_pred_grads == 0 and sam_gray_grads == 0, "SAM donuk degil!"
    json.dump(result, open(OUT, "w"), indent=2, ensure_ascii=False)
    print("kaydedildi:", OUT)


if __name__ == "__main__":
    main()
