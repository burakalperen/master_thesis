"""I7d (08.12.2026): model ciktilarinda CDR (Cluster Discrepancy Ratio, Kim vd. 2021; SAM'den bagimsiz, literatur tasma
metrigi). 300 val, bo.MODELS'teki tum girdiler, RES cozunurlukte (varsayilan 1024 = Bolum 4 protokolu; 256 ciktilar bilinear buyutulur, GT/gri tam cozunurluk; gri-256/GT-256 referanslari 256->RES).
Yuksek iyi. Cikti: cdr_model_sonuc.json, cdr_model_ozet.md (esleşmiş farklar, goruntu-kume GA, seed havuzu).
Kullanim: python3 cdr_model_olcum.py [N_IMG=300]
"""
import importlib.util, json, os, sys, time
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import numpy as np, torch, torch.nn.functional as F
_here = os.path.dirname(os.path.abspath(__file__))
N_IMG = int(sys.argv[1]) if len(sys.argv) > 1 else 300
sys.argv = [sys.argv[0]]
def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
bo = _load("bo", os.path.join(_here, "bagimsiz_segmentor_olcum.py"))
cd = _load("cd", os.path.join(_here, "..", "..", "experiments", "04_metric_case_study", "cdr_ve_coklu_kontrol_degerlendirme.py"))
ev, DEVICE = bo.ev, bo.DEVICE
RES = int(os.environ.get("CDR_RES", 1024))
I0 = bo.I0; OUT_JSON = os.path.join(_here, f"cdr_model_sonuc{bo.OLCUM_EK}.json")   # held-out: bkz. bagimsiz_segmentor_olcum

@torch.no_grad()
def main():
    res = json.load(open(OUT_JSON)) if os.path.exists(OUT_JSON) else {}
    names = [n for n, _ in bo.MODELS]
    todo = [i for i in range(I0, N_IMG) if str(i) not in res or any(n not in res[str(i)] for n in names)]
    print(f"N_IMG {N_IMG} | yapilacak {len(todo)} | modeller {len(names)}", flush=True)
    ds = ev.PairedCocoDataset(ev.VAL_DIR, ev.IMG_SIZE, mask_dir=ev.VAL_MASK_DIR)
    unets = {n: bo.load_unet(f) for n, f in bo.MODELS if f not in bo.REF}
    rng = np.random.RandomState(0); t0 = time.time()
    for k, idx in enumerate(todo, 1):
        s = ds[idx]; h, w = s["size"]; h256, w256 = round(h * 256 / ev.IMG_SIZE), round(w * 256 / ev.IMG_SIZE)
        gray = s["gray"]; gray = gray.repeat(3, 1, 1) if gray.shape[0] == 1 else gray
        gray256 = F.interpolate(gray[None], (256, 256), mode="bilinear", align_corners=False).to(DEVICE)
        rgb256 = F.interpolate(s["rgb"][None], (256, 256), mode="bilinear", align_corners=False)
        up = lambda x: F.interpolate(x.cpu(), (RES, RES), mode="bilinear", align_corners=False)[0]
        hr, wr = round(h * RES / ev.IMG_SIZE), round(w * RES / ev.IMG_SIZE)
        gt_full = up(s["rgb"][None]) if RES != ev.IMG_SIZE else s["rgb"]
        rec = res.get(str(idx), {})
        for n, f in bo.MODELS:
            if n in rec: continue
            if f is None: out = up(gray[None]) if RES != ev.IMG_SIZE else gray
            elif f == "gt": out = gt_full
            elif f == "gray256": out = up(gray256)
            elif f == "gt256": out = up(rgb256)
            else: out = up(bo.unet_forward(s["name"], f, unets[n], gray256).clamp(0, 1))
            rec[n] = cd.cdr(gt_full, out, hr, wr, rng)
        res[str(idx)] = rec
        if k % 10 == 0 or k == len(todo):
            json.dump(res, open(OUT_JSON, "w")); el = time.time() - t0
            print(f"[{k}/{len(todo)}] toplam {el/60:.1f}dk kalan ~{el/k*(len(todo)-k)/60:.0f}dk", flush=True)
    json.dump(res, open(OUT_JSON, "w")); print("DONE")

if __name__ == "__main__":
    main()
