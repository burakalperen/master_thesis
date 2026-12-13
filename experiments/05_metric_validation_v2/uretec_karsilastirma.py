"""4 tasma uretecini ayni bolgede yan yana gosterir (inceleme icin, olcum yok).
Ilk N_IMG goruntude bolge adayi olan ilk 10 goruntu, her birinde d_gt en yuksek 1 bolge.
Paneller: GT+kontur | 1 color diffusion (chroma Gaussian, sinir bandi, esit-MSE)
  | 2 chroma alt-ornekleme GLOBAL xFACTOR | 3 sinir-bandi alt-ornekleme xFACTOR +-BAND_R
  | 4 kenar-duyarli sizinti (guided filter, guclendirilmis eps=GF_EPS_STRONG, +-BAND_R)
Dozlar: 3 referans; 1 bolge+halka icinde 3 ile esit-MSE; 2 ve 4 oldugu gibi (PSNR basliga).
Kullanim: python3 experiments/05_metric_validation_v2/uretec_karsilastirma.py [N_HEDEF=10] [FACTOR=32] [BAND_R=24]
Cikti:    experiments/05_metric_validation_v2/uretec_karsilastirma/valXXXX_rYY.png
"""
import importlib.util, math, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

_here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("bu", os.path.join(_here, "bolge_secim_uret.py"))
bu = importlib.util.module_from_spec(spec)
_ARGV = list(sys.argv)
sys.argv = [sys.argv[0]] + [str(100), sys.argv[2] if len(sys.argv) > 2 else "32",
                                                 sys.argv[3] if len(sys.argv) > 3 else "24"]
spec.loader.exec_module(bu)
sb, cd, ev = bu.sb, bu.cd, bu.ev
N_HEDEF = int(_ARGV[1]) if len(_ARGV) > 1 else 10
FACTOR, BAND_R = bu.FACTOR, bu.BAND_R
GF_EPS_STRONG = 0.03
OUT_DIR = os.path.join(_here, "uretec_karsilastirma")


def gauss_blur(x, sigma):
    r = max(1, int(3 * sigma))
    k = torch.exp(-torch.arange(-r, r + 1).float() ** 2 / (2 * sigma ** 2))
    k = (k / k.sum())[None, None]
    x = F.pad(x[None, None], (r, r, r, r), mode="reflect")
    x = F.conv2d(x, k[:, :, None, :])
    return F.conv2d(x, k[:, :, :, None])[0, 0]


def color_diffusion(rgb, sigma):
    y, cb, cr = sb.rgb_to_ycbcr(rgb)
    return sb.ycbcr_to_rgb(y, gauss_blur(cb, sigma), gauss_blur(cr, sigma))


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    dataset = ev.PairedCocoDataset(ev.VAL_DIR, ev.IMG_SIZE, mask_dir=ev.VAL_MASK_DIR)
    done = 0
    idx = 0
    while done < N_HEDEF:
        s = dataset[idx]; idx += 1
        h, w = s["size"]; rgb, rm = s["rgb"], s["mask"]
        _, cb, cr = sb.rgb_to_ycbcr(rgb); ab = torch.stack([cb, cr])
        best = None
        for rid in torch.unique(rm):
            rid = int(rid)
            if rid <= 0: continue
            region, edge, band, ring, core = bu.region_masks(rm, rid, h, w)
            if int(region[:h, :w].sum()) < bu.MIN_AREA or int(edge[:h, :w].sum()) < bu.MIN_BOUNDARY or ring.sum() == 0:
                continue
            d_gt = float((ab[:, region].mean(1) - ab[:, ring].mean(1)).norm() * 255)
            if d_gt >= bu.DGT_MIN and (best is None or d_gt > best[0]):
                best = (d_gt, rid)
        if best is None:
            print(f"  val #{idx-1}: aday yok"); continue
        d_gt, rid = best
        region, edge, band, ring, core = bu.region_masks(rm, rid, h, w)
        zone = region | ring
        alt = cd.chroma_subsample(rgb, FACTOR)
        v3 = bu.band_subsample(rgb, alt, band)
        target = bu.local_mse(v3, rgb, zone)
        sig, tav = bu.match_param(lambda p: torch.where(band[None], color_diffusion(rgb, p), rgb), rgb, target, zone, 0.5, 60.0)
        v1 = torch.where(band[None], color_diffusion(rgb, sig), rgb)
        v2 = alt
        bu.GF_EPS = GF_EPS_STRONG
        v4 = bu.guided_bleed(rgb, edge, h, w)
        a0, b0, ch, cw = bu.crop_box(region, h, w)
        ps = lambda v: 10 * math.log10(1 / max(bu.local_mse(v, rgb, zone), 1e-12))
        panels = [("GT (beyaz: bölge sınırı)", rgb, True),
                  (f"1 color diffusion σ={sig:.1f}{' (tavan)' if tav else ''} bant ±{BAND_R} · {ps(v1):.1f} dB", v1, False),
                  (f"2 alt-örnekleme GLOBAL ×{FACTOR} · {ps(v2):.1f} dB", v2, False),
                  (f"3 sınır-bandı ×{FACTOR} ±{BAND_R} · {ps(v3):.1f} dB", v3, False),
                  (f"4 kenar-duyarlı guided eps={GF_EPS_STRONG} ±{BAND_R} · {ps(v4):.1f} dB", v4, False)]
        fig, axes = plt.subplots(1, 5, figsize=(4.2 * 5, 4.6))
        for ax, (name, img, contour) in zip(axes, panels):
            crop = img[:, a0:a0 + ch, b0:b0 + cw].permute(1, 2, 0).numpy()
            ax.imshow(np.clip(crop, 0, 1))
            if contour:
                ax.contour(region[a0:a0 + ch, b0:b0 + cw].numpy(), levels=[0.5], colors="white", linewidths=1.0)
            ax.set_title(name, fontsize=9); ax.axis("off")
        key = f"val{idx-1:04d}_r{rid:02d}"
        fig.suptitle(f"{key} — GT bölge–çevre renk farkı {d_gt:.0f} · PSNR bölge+halka içinde", fontsize=10)
        plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, key + ".png"), dpi=100, bbox_inches="tight"); plt.close(fig)
        done += 1
        print(f"  {key} uretildi", flush=True)
    print("DONE —", OUT_DIR)


if __name__ == "__main__":
    main()
