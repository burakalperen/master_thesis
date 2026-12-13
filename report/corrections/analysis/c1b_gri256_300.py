"""Adim C1 (yeniden). c1_gri256_300.py gece 280/300'de kesildi, hicbir sey yazamadi. Sonradan goruldu ki
gri-256 referansi (gri -> 256 -> 1024 bilinear) zaten "Gri giriş 256→1024" satiri olarak olculmus:
  - bagimsiz_segmentor_sonuc.json: SAM + M2F, 300 goruntunun hepsi (eski gri256 kaydiyla ort. fark ~2e-3, bolgeler ayni)
  - bagimsiz_segmentor_fastsam_sonuc.json: FastSAM, yalniz val 0..207 (208..299 eksik)
Bu script yalniz eksik 92 goruntude FastSAM'i (gri-256 ve GT-RGB uzerinde) kosar; ayni bolge/prompt (kayittaki
coord, rid), ayni FSAM sinifi ve ayni point_mask/best_mask. Tekrar uretim icin zaten olculmus 3 goruntu de yeniden hesaplanir.
Ara kayit: output/c1b_fsam.partial.json (her goruntuden sonra; kesilirse devam eder).
Cikti: output/c1_gri256_300_sonuc.json (birlesik gri-256 kaydi), output/c1_gri256_300.md (model − gri-256, GA)
Girdi (salt okuma): experiments/06_independent_segmentors/*.json, bagimsiz_segmentor_olcum(_fastsam).py
"""
import gc, importlib.util, json, os, sys, time
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from guvenli import BS, CIKTI, yaz, oku_json

OUT_JSON, OUT_MD = os.path.join(CIKTI, "c1_gri256_300_sonuc.json"), os.path.join(CIKTI, "c1_gri256_300.md")
PART = os.path.join(CIKTI, "c1b_fsam.partial.json")
for p in (OUT_JSON, OUT_MD):
    if os.path.exists(p): raise FileExistsError(p)
GN = "Gri giriş 256→1024"
M = oku_json(os.path.join(BS, "bagimsiz_segmentor_sonuc.json")); Fj = oku_json(os.path.join(BS, "bagimsiz_segmentor_fastsam_sonuc.json"))
IDS = [str(i) for i in range(300)]
eksik = [i for i in IDS if Fj[i]["regions"] and not all(GN in r["scores"] for r in Fj[i]["regions"])]
kontrol = [i for i in IDS if Fj[i]["regions"] and i not in eksik][:3]
print(f"FastSAM gri-256 eksik goruntu: {len(eksik)} ({eksik[0]}..{eksik[-1]}); tekrar uretim kontrolu: {kontrol}", flush=True)


def _load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(BS, fn)); m = importlib.util.module_from_spec(spec)
    a = sys.argv; sys.argv = [a[0]]; spec.loader.exec_module(m); sys.argv = a; return m


@torch.no_grad()
def fsam_olc():
    bf = _load("bf", "bagimsiz_segmentor_olcum_fastsam.py"); bo, ev, DEV = bf.bo, bf.ev, bf.DEVICE
    res = oku_json(PART) if os.path.exists(PART) else {}
    todo = [i for i in kontrol + eksik if i not in res]
    print(f"kayitli {len(res)} | yapilacak {len(todo)} | device {DEV}", flush=True)
    if not todo: return res
    ds = ev.PairedCocoDataset(ev.VAL_DIR, ev.IMG_SIZE, mask_dir=ev.VAL_MASK_DIR); fsam = bf.FSAM(); t0 = time.time()
    for n, i in enumerate(todo, 1):
        ti = time.time(); s = ds[int(i)]; h, w = s["size"]
        g256 = F.interpolate(s["gray"][None], (bo.UNET_SIZE, bo.UNET_SIZE), mode="bilinear", align_corners=False).to(DEV)
        g1024 = F.interpolate(g256, (ev.IMG_SIZE, ev.IMG_SIZE), mode="bilinear", align_corners=False)[0]
        fs_g, fs_gt = fsam.masks(g1024, h, w), fsam.masks(s["rgb"].to(DEV), h, w)
        regs = []
        for r in Fj[i]["regions"]:
            x, y = r["coord"]; tgt = (s["mask"] == r["rid"])[:h, :w] > 0
            ref, pm = bf.point_mask(*fs_gt, x, y), bf.point_mask(*fs_g, x, y)
            regs.append({"j": r["j"], "rid": r["rid"], "fsam_pt": bo.iou_bool(pm, tgt) if pm is not None else 0.0,
                         "fsam_ref": (bo.iou_bool(pm, ref) if pm is not None else 0.0) if ref is not None else None,
                         "fsam_best": bf.best_mask(fs_g[0], tgt)[0]})
        res[i] = regs
        tmp = PART + ".tmp"; json.dump(res, open(tmp, "w")); os.replace(tmp, PART)
        del g256, g1024, fs_g, fs_gt; gc.collect()
        if str(DEV).startswith("mps"): torch.mps.empty_cache()
        el = time.time() - t0
        print(f"[{n}/{len(todo)}] val {i}  {time.time()-ti:.1f}s  toplam {el/60:.1f}dk  kalan ~{el/n*(len(todo)-n)/60:.0f}dk", flush=True)
    return res


R = fsam_olc()
FK = ("fsam_pt", "fsam_ref", "fsam_best")
rep_f = max(abs((a[k] or 0) - (b["scores"][GN][k] or 0)) for i in kontrol for a, b in zip(R[i], Fj[i]["regions"]) for k in FK)
print(f"FastSAM tekrar uretim (3 goruntu) en buyuk fark: {rep_f:.2e}", flush=True)

# --- birlesik gri-256 kaydi (gri256_referans_sonuc.json bicimi) ---
G = {}
for i in IDS:
    regs = []
    for jj, r in enumerate(M[i]["regions"]):
        sc = r["scores"][GN]; fr = R[i][jj] if i in eksik else Fj[i]["regions"][jj]["scores"][GN]
        if i in eksik: assert R[i][jj]["rid"] == r["rid"]
        else: assert Fj[i]["regions"][jj]["rid"] == r["rid"]
        regs.append({"j": jj, "rid": r["rid"], "sam": sc["sam"], "m2f_pgt": sc["m2f_pgt"], "m2f_ref": sc["m2f_ref"],
                     **{k: fr[k] for k in FK}, "fsam_kaynak": "c1b" if i in eksik else "kayit"})
    G[i] = {"regions": regs}
yaz("c1_gri256_300_sonuc.json", G)

# --- model − gri-256 (300 goruntu) ---
rng = np.random.RandomState(0)
G100 = oku_json(os.path.join(BS, "gri256_referans_sonuc.json"))
rep = max(abs((x[k] or 0) - (y[k] or 0)) for i in G100 for x, y in zip(G[i]["regions"], G100[i]["regions"]) for k in ("sam", "m2f_ref", "fsam_ref"))
rid_bad = sum(1 for i in G100 if [r["rid"] for r in G[i]["regions"]] != [r["rid"] for r in G100[i]["regions"]])


def gi(i, k):
    v = [r[k] for r in G[i]["regions"] if r.get(k) is not None]; return np.mean(v) if v else np.nan


def mi(d, i, n, k):
    v = [r["scores"][n][k] for r in d[i]["regions"] if r["scores"].get(n, {}).get(k) is not None]; return np.mean(v) if v else np.nan


def ci(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]; bs = x[rng.randint(0, len(x), (5000, len(x)))].mean(1)
    lo, hi = np.percentile(bs, 2.5), np.percentile(bs, 97.5)
    return f"{'**' if (lo > 0 or hi < 0) else ''}{x.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"


ids = [i for i in IDS if G[i]["regions"]]
K = [(M, "sam"), (M, "m2f_ref"), (Fj, "fsam_ref"), (Fj, "fsam_pt"), (Fj, "fsam_best")]
H = "| SAM-IoU | M2F SAM'siz | FastSAM SAM'siz | FastSAM nokta pGT | FastSAM en-iyi |"
L = [f"# C1 — model − gri-256, {len(ids)} val görüntüsü (görüntü düzeyi bootstrap %95 GA)", "",
     f"Kaynak: SAM/M2F gri-256 değerleri ölçüm kaydındaki '{GN}' satırı (300 görüntü); FastSAM 0–207 kayıttan, "
     f"{len(eksik)} görüntü (208–299) bu scriptle ölçüldü.",
     f"Kontroller: FastSAM tekrar üretim (3 görüntü) en büyük fark = {rep_f:.2e}; eski 100 görüntülük gri-256 kaydıyla "
     f"en büyük fark = {rep:.2e} (M2F MPS belirlenimsizliği), bölge kimliği uyuşmayan = {rid_bad}.", "",
     "| ham bölge ortalaması " + H, "|---|---|---|---|---|---|",
     "| gri-256 | " + " | ".join(f"{np.mean([r[k] for i in ids for r in G[i]['regions'] if r[k] is not None]):.4f}" for _, k in K) + " |", "",
     "| model − gri-256 " + H, "|---|---|---|---|---|---|"]
for n in ("Baseline (yalnız MSE)", "+ Consistency (pseudo-GT)", "+ Consistency (kapalı döngü)", "Tam tasarım, yalnız MSE",
          "Tam tasarım, yalnız MSE (seed 1)", "Tam tasarım, yalnız MSE (seed 2)", "Tam tasarım + SC v2 (hedef GT)",
          "Tam tasarım + SC v2 (seed 1)", "Tam tasarım + SC v2 (seed 2)", "Maskesiz, yalnız MSE", "Maskesiz + SC v2 (hedef GT)"):
    L.append(f"| {n} | " + " | ".join(ci([mi(d, i, n, k) - gi(i, k) for i in ids]) for d, k in K) + " |")
for ad, ns in (("3 seed yalnız-MSE ort.", ("Tam tasarım, yalnız MSE", "Tam tasarım, yalnız MSE (seed 1)", "Tam tasarım, yalnız MSE (seed 2)")),
               ("3 seed v2 ort.", ("Tam tasarım + SC v2 (hedef GT)", "Tam tasarım + SC v2 (seed 1)", "Tam tasarım + SC v2 (seed 2)"))):
    L.append(f"| {ad} | " + " | ".join(ci([np.mean([mi(d, i, n, k) for n in ns]) - gi(i, k) for i in ids]) for d, k in K) + " |")
yaz("c1_gri256_300.md", "\n".join(L) + "\n")
print("\n".join(L)); print("DONE", flush=True)
