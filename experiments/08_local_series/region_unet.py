"""Seri J (09.12.2026) — lokal tarama modelleri.
UNet: notebooks/12_full_design_v2_nomask.ipynb ile birebir ayni (base 32, in_ch 1). Kontrol = nomask_mse ile ayni mimari.
RegionUNet: ayni U-Net + bolge-kisitli ozellik enjeksiyonu (literatur: maske-attention / bolge fuzyonu; MT-Color, Cao 2021).
  Decoder'in 64 ve 128 cozunurluklu asamalarinda her bolgenin (pseudo-GT bolge haritasi, nearest kucultme) ozellik
  ortalamasi alinir, 1x1 conv ile geri eklenir: x <- x + W * mean_region(x). Farkli bolgelerin pikselleri yalniz kendi
  bolgesinin ozetini gorur. Bolge haritasi girise ek kanal olarak VERILMEZ (sinir-haritasi girisinden farki bu).
"""
import torch, torch.nn as nn, torch.nn.functional as F

MAX_REG = 256   # bolge kimligi ust siniri (uint8 pseudo-GT haritasi)


class ConvBlock(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.GroupNorm(8, c_out), nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.GroupNorm(8, c_out), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    def __init__(self, base=32, in_ch=1):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8]
        self.enc = nn.ModuleList([ConvBlock(in_ch, c[0]), ConvBlock(c[0], c[1]), ConvBlock(c[1], c[2]), ConvBlock(c[2], c[3])])
        self.pool = nn.MaxPool2d(2)
        self.mid = ConvBlock(c[3], c[3] * 2)
        self.up = nn.ModuleList([nn.ConvTranspose2d(c[3] * 2, c[3], 2, stride=2), nn.ConvTranspose2d(c[3], c[2], 2, stride=2),
                                 nn.ConvTranspose2d(c[2], c[1], 2, stride=2), nn.ConvTranspose2d(c[1], c[0], 2, stride=2)])
        self.dec = nn.ModuleList([ConvBlock(c[3] * 2, c[3]), ConvBlock(c[2] * 2, c[2]), ConvBlock(c[1] * 2, c[1]), ConvBlock(c[0] * 2, c[0])])
        self.head = nn.Conv2d(c[0], 2, 1)

    def forward(self, x, region=None):
        skips = []
        for enc in self.enc:
            x = enc(x); skips.append(x); x = self.pool(x)
        x = self.mid(x)
        for up, dec, skip in zip(self.up, self.dec, reversed(skips)):
            x = up(x); x = dec(torch.cat([x, skip], 1))
        return torch.sigmoid(self.head(x))


def region_mean(x, region):
    """x (B,C,H,W), region (B,H,W) long (0 = bolge yok) -> her pikselde kendi bolgesinin ortalamasi (B,C,H,W).
    Bolge 0 (pad/arka plan) icin ortalama sifir doner (enjeksiyon yok)."""
    B, C, H, W = x.shape
    rid = region.clamp(0, MAX_REG - 1) + torch.arange(B, device=x.device)[:, None, None] * MAX_REG   # (B,H,W) global kimlik
    rid = rid.reshape(-1)
    xf = x.permute(0, 2, 3, 1).reshape(-1, C)                                                       # (BHW, C)
    s = torch.zeros(B * MAX_REG, C, device=x.device, dtype=x.dtype).index_add_(0, rid, xf)
    n = torch.zeros(B * MAX_REG, device=x.device, dtype=x.dtype).index_add_(0, rid, torch.ones_like(rid, dtype=x.dtype))
    m = s / n.clamp(min=1)[:, None]
    m[torch.arange(B, device=x.device) * MAX_REG] = 0                                               # bolge 0 -> 0
    return m[rid].reshape(B, H, W, C).permute(0, 3, 1, 2)


class RegionUNet(UNet):
    """U-Net + bolge-kisitli ozellik enjeksiyonu (decoder asama 1 ve 2: 64 ve 128 px)."""

    def __init__(self, base=32, in_ch=1):
        super().__init__(base, in_ch)
        c = [base, base * 2, base * 4, base * 8]
        self.inj = nn.ModuleDict({"1": nn.Conv2d(c[2], c[2], 1), "2": nn.Conv2d(c[1], c[1], 1)})   # asama 1: 64 px / c[2]; asama 2: 128 px / c[1]
        for m in self.inj.values():
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)     # baslangicta duz U-Net ile ozdes (kontrolle ayni init)

    def forward(self, x, region=None):
        assert region is not None, "RegionUNet bolge haritasi ister"
        skips = []
        for enc in self.enc:
            x = enc(x); skips.append(x); x = self.pool(x)
        x = self.mid(x)
        for i, (up, dec, skip) in enumerate(zip(self.up, self.dec, reversed(skips))):
            x = up(x); x = dec(torch.cat([x, skip], 1))
            k = str(i)
            if k in self.inj:
                r = F.interpolate(region[:, None].float(), x.shape[-2:], mode="nearest")[:, 0].long()
                x = x + self.inj[k](region_mean(x, r))
        return torch.sigmoid(self.head(x))


def build(arch, in_ch=1):
    return {"unet": UNet, "region": RegionUNet}[arch](in_ch=in_ch)
