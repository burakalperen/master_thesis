"""Adim A4 (rapor maddesi 6): Deney B'de esit-PSNR kontrolunun neden ~0.8 dB dusuk ciktigi.
SAM kosmaz; notebooks/06_eval_bleeding_sensitivity.ipynb'nin hucre 1, 3, 7 kaynagini (veri, tasma, kontrol eslemesi) salt okuma ile calistirir.
Goruntu basina: tasma MSE/PSNR, kontrol MSE/PSNR, eslemenin basarisi (hi=0.5 tavani, gidis-donus tabani).
Cikti: report/corrections/output/a4_deneyB_psnr.md, a4_deneyB_psnr.json
Kullanim: python3 a4_deneyB_psnr.py [N_IMG=500]
"""
import os, sys, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from guvenli import KOK, yaz

N = int(sys.argv[1]) if len(sys.argv) > 1 else 500
nb = json.load(open(os.path.join(KOK, "notebooks/06_eval_bleeding_sensitivity.ipynb")))
g = {}
for i in (1, 3, 7):
    src = "".join(nb["cells"][i]["source"])
    if i == 7:  # LPIPS yuklemesini atla (gereksiz)
        src = src.split("# LPIPS (AlexNet backbone)")[0]
    exec(compile(src, f"cell{i}", "exec"), g)
torch, F = g["torch"], g["F"]
dev = g["DEVICE"]
ds = g["val_dataset"] if "val_dataset" in g else None
if ds is None:
    raise SystemExit("val_dataset hucre 3'te olusmadi")
SEV = [r for r in g["SEVERITIES"] if r > 0]
rec = {r: [] for r in SEV}
t0 = time.time(); n = 0
with torch.no_grad():
    for idx in range(len(ds)):
        s = ds[idx]; rgb = s["rgb"].to(dev); reg = s["mask"].to(dev); h, w = s["size"]
        if int((reg > 0).sum()) == 0:  # notebook: prompt yoksa goruntu sayilmaz
            continue
        for r in SEV:
            bled = g["synth_bleed"](rgb, reg, r)
            tm = F.mse_loss(bled[:, :h, :w], rgb[:, :h, :w]).item()
            d = g["match_mse_shift"](rgb, tm, h, w)
            ctrl = g["chroma_shift"](rgb, d)
            cm = F.mse_loss(ctrl[:, :h, :w], rgb[:, :h, :w]).item()
            floor = F.mse_loss(g["chroma_shift"](rgb, 0.0)[:, :h, :w], rgb[:, :h, :w]).item()
            rec[r].append(dict(t=tm, c=cm, d=d, floor=floor))
        n += 1
        if n % 50 == 0: print(n, f"{time.time()-t0:.0f}s", flush=True)
        if n >= N: break

ps = lambda m: 10 * np.log10(1 / m) if m > 0 else np.inf
L = [f"# A4 — Deney B eşit-PSNR kontrolü yeniden hesap ({n} görüntü, SAM yok)", "",
     "| r | taşma PSNR (ort, inf hariç) | kontrol PSNR (ort) | fark | eşleme hatası > %1 olan görüntü | Δ tavanı (0.5) | gidiş-dönüş tabanı > hedef |",
     "|---|---|---|---|---|---|---|"]
out = {}
for r in SEV:
    t = np.array([x["t"] for x in rec[r]]); c = np.array([x["c"] for x in rec[r]]); d = np.array([x["d"] for x in rec[r]])
    fl = np.array([x["floor"] for x in rec[r]])
    pt = np.array([ps(x) for x in t]); pc = np.array([ps(x) for x in c])
    bad = np.mean(np.abs(c - t) / np.maximum(t, 1e-12) > 0.01) * 100
    L.append(f"| {r} | {pt[np.isfinite(pt)].mean():.2f} | {pc[np.isfinite(pc)].mean():.2f} | {pc[np.isfinite(pc)].mean()-pt[np.isfinite(pt)].mean():+.2f} | "
             f"%{bad:.1f} | %{np.mean(d > 0.499)*100:.1f} | %{np.mean(fl > t)*100:.1f} |")
    out[r] = dict(t=t.tolist(), c=c.tolist(), d=d.tolist(), floor=fl.tolist())
L += ["", "Notebook'un raporladığı: taşma 44.48 / 40.60 / 37.08 / 33.99 / 31.35, kontrol 43.70 / 39.81 / 36.29 / 33.21 / 30.56."]
if os.environ.get("A4_TEST"):
    print("\n".join(L))
else:
    yaz("a4_deneyB_psnr.md", "\n".join(L) + "\n")
    yaz("a4_deneyB_psnr.json", {str(k): v for k, v in out.items()})
