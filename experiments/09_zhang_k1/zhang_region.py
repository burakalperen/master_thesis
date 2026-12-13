"""K1 (13.12.2026) — Zhang ECCV16 (src/colorizers, richzhang portu) sarmalayici: bolge enjeksiyonu + Lab araclari.
ZhangRegion: ayni ECCVGenerator; model8'in son 1x1 conv'undan (256->313) ONCE, 256 kanalli 64x64 ozellikte
    F' = F + W * ortalama_R(F)   (W 1x1, sifir-init; bolge haritasi 256'dan nearest ile 64'e)
  mode "kontrol": enjeksiyon yok (W modulu de yok). mode "rehber": enjeksiyon var. Baslangicta ikisi ozdes.
Loss: Zhang siniflandirma — 313 ab kutusu, 5-NN gaussian (sigma 5) yumusak hedef, sinif yeniden dengeleme
  w_q ∝ ((1-λ) p_q + λ/Q)^-1, λ=0.5, E_p[w]=1 (Zhang vd. 2016, Denk. 3-4); p_q train setinden (prior_313.npy).
Lab <-> RGB torch'ta (differentiable; hakem modunda SAM'e RGB gerekir), skimage ile ayni formul (sRGB, D65).
"""
import os, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

_here = os.path.dirname(os.path.abspath(__file__))
BASE = os.environ.get("TEZ_BASE", os.path.dirname(os.path.dirname(_here)))   # experiments/08_local_series -> kok
import sys
sys.path.insert(0, os.path.join(BASE, "src"))
sys.path.insert(0, os.path.join(os.path.dirname(_here), "08_local_series"))
import colorizers                      # noqa: E402
from region_unet import region_mean          # noqa: E402  (experiments/08_local_series/region_unet.py, MAX_REG=256)

# ------------------------------------------------------------------ Lab (skimage rgb2lab / lab2rgb ile ayni)
_M = torch.tensor([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
_WHITE = torch.tensor([0.95047, 1.0, 1.08883]); _EPS, _KAPPA = 216 / 24389, 24389 / 27


def rgb_to_lab(rgb):
    """(B,3,H,W) [0,1] -> (B,3,H,W) L [0,100], a,b [~-110,110]."""
    r = rgb.clamp(0, 1); lin = torch.where(r <= 0.04045, r / 12.92, ((r + 0.055) / 1.055).clamp(min=1e-6) ** 2.4)
    xyz = torch.einsum("ij,bjhw->bihw", _M.to(rgb), lin) / _WHITE.to(rgb)[None, :, None, None]
    f = torch.where(xyz > _EPS, xyz.clamp(min=1e-6) ** (1 / 3), (_KAPPA * xyz + 16) / 116)
    L = 116 * f[:, 1] - 16; a = 500 * (f[:, 0] - f[:, 1]); b = 200 * (f[:, 1] - f[:, 2])
    return torch.stack([L, a, b], 1)


def lab_to_rgb(lab):
    """(B,3,H,W) Lab -> (B,3,H,W) [0,1] (clamp)."""
    L, a, b = lab[:, 0], lab[:, 1], lab[:, 2]
    fy = (L + 16) / 116; fx = fy + a / 500; fz = fy - b / 200
    def finv(t): return torch.where(t ** 3 > _EPS, t ** 3, (116 * t - 16) / _KAPPA)
    xyz = torch.stack([finv(fx), finv(fy), finv(fz)], 1) * _WHITE.to(lab)[None, :, None, None]
    lin = torch.einsum("ij,bjhw->bihw", torch.linalg.inv(_M).to(lab), xyz)
    rgb = torch.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin.clamp(min=1e-6) ** (1 / 2.4) - 0.055)
    return rgb.clamp(0, 1)


# ------------------------------------------------------------------ model
class ZhangRegion(nn.Module):
    def __init__(self, mode="kontrol", pretrained=True):
        super().__init__()
        self.net = colorizers.eccv16(pretrained=pretrained)
        self.mode = mode
        self.inj = nn.Conv2d(256, 256, 1) if mode == "rehber" else None
        if self.inj is not None:
            nn.init.zeros_(self.inj.weight); nn.init.zeros_(self.inj.bias)
        w = self.net.model_out.weight.detach()[:, :, 0, 0].T * self.net.ab_norm     # (313,2) kutu merkezleri (ab)
        self.register_buffer("centers", w.clone())

    def features(self, L, region=None):
        """L (B,1,H,W) Lab-L -> logits (B,313,H/4,W/4)."""
        n = self.net; x = n.model1(n.normalize_l(L))
        for m in (n.model2, n.model3, n.model4, n.model5, n.model6, n.model7): x = m(x)
        x = n.model8[:-1](x)                                                       # 256 kanal, H/4
        if self.inj is not None:
            assert region is not None, "rehber modu bolge haritasi ister"
            r = F.interpolate(region[:, None].float(), x.shape[-2:], mode="nearest")[:, 0].long()
            x = x + self.inj(region_mean(x, r))
        return n.model8[-1](x)

    def forward(self, L, region=None):
        """-> (logits (B,313,H/4,W/4), ab (B,2,H,W) kutu beklentisi, Zhang'in annealed-mean yerine T=1 ortalamasi)."""
        logits = self.features(L, region)
        ab = self.net.unnormalize_ab(self.net.upsample4(self.net.model_out(self.net.softmax(logits))))
        return logits, ab

    def freeze_bn(self):
        for m in self.net.modules():
            if isinstance(m, nn.BatchNorm2d): m.eval()


# ------------------------------------------------------------------ loss
def soft_encode(ab, centers, k=5, sigma=5.0):
    """ab (B,2,h,w) -> (B,313,h,w) 5-NN gaussian yumusak hedef (Zhang 2016, Bolum 2.2)."""
    B, _, h, w = ab.shape; pts = ab.permute(0, 2, 3, 1).reshape(-1, 2)
    d = torch.cdist(pts, centers)                                                   # (N,313)
    dk, ik = d.topk(k, dim=1, largest=False)
    wk = torch.exp(-dk ** 2 / (2 * sigma ** 2)); wk = wk / wk.sum(1, keepdim=True)
    t = torch.zeros(pts.shape[0], centers.shape[0], device=ab.device, dtype=ab.dtype).scatter_(1, ik, wk)
    return t.reshape(B, h, w, -1).permute(0, 3, 1, 2), ik[:, 0].reshape(B, h, w)


def rebalance_weights(prior, lam=0.5):
    q = len(prior); p = prior / prior.sum(); w = 1.0 / ((1 - lam) * p + lam / q); w = w / (p * w).sum()
    return torch.tensor(w, dtype=torch.float32)


def zhang_loss(logits, ab_gt256, centers, weights):
    """logits (B,313,h,w); ab_gt256 (B,2,256,256) -> h,w'ye ortalama ile indirilir. Agirlikli capraz entropi."""
    ab = F.adaptive_avg_pool2d(ab_gt256, logits.shape[-2:])
    target, nearest = soft_encode(ab, centers)
    logp = F.log_softmax(logits, 1)
    ce = -(target * logp).sum(1)                                                    # (B,h,w)
    return (weights.to(logits.device)[nearest] * ce).mean()


def ab_prior(ds, centers, n_max=None, size=64):
    """Train setinden kutu onceligi p_q: GT ab (size x size) en yakin kutuya sayilir."""
    counts = torch.zeros(centers.shape[0]); n = len(ds) if n_max is None else min(n_max, len(ds))
    for i in range(n):
        lab = rgb_to_lab(ds[i]["rgb"][None]); ab = F.adaptive_avg_pool2d(lab[:, 1:], size)
        _, nearest = soft_encode(ab, centers); counts += torch.bincount(nearest.reshape(-1), minlength=centers.shape[0]).float()
    return (counts + 1).numpy()


def region_median_ab(ab, region, alpha=1.0):
    """K5 medyan baseline'in Zhang surumu: ab (1,2,H,W), region (1,H,W); bolge>0 icinde kanal medyaniyla karisim."""
    out = ab.clone(); r = region[0]
    for rid in torch.unique(r).tolist():
        if rid == 0: continue
        m = r == rid; med = ab[0][:, m].median(dim=1).values[:, None]
        out[0][:, m] = alpha * med + (1 - alpha) * ab[0][:, m]
    return out


def colorfulness(rgb):
    """Hasler & Süsstrunk (2003) renklilik; rgb (3,H,W) [0,1]."""
    r, g, b = (rgb * 255).unbind(0); rg = r - g; yb = 0.5 * (r + g) - b
    return float(torch.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * torch.sqrt(rg.mean() ** 2 + yb.mean() ** 2))
