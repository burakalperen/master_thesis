"""Loss tabani secenekleri (C6 tasarimi icin): hedef/olcen SAM ciftleri ve hedef bicimi (yumusak/sert).
GT-RGB ve gri giris uzerinde; ne kadar dusukse loss o kadar 'renklendirme hatasi' olcer.
Kullanim: python3 loss_tabani_secenekler.py [N_IMG=30]  Cikti: loss_tabani_secenekler_ozet.md
"""
import importlib.util, os, sys
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import numpy as np, torch, torch.nn.functional as F
_here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("lt", os.path.join(_here, "loss_tabani_testi.py"))
lt = importlib.util.module_from_spec(spec); spec.loader.exec_module(lt)
ev, DEVICE = lt.ev, lt.DEVICE
N_IMG = int(sys.argv[1]) if len(sys.argv) > 1 else 30

def loss_soft(z2, t, h, w): return lt.cons_loss(z2, t, h, w)
def loss_hard(z2, t, h, w): return lt.cons_loss(z2, (t > 0.5).float(), h, w)

def main():
    sam = ev.build_sam_with_lora(); ev.set_lora_enabled(sam, False)
    lora = ev.build_sam_with_lora(); st = torch.load(lt.LORA_GRAY, map_location="cpu")
    lora.load_state_dict(st, strict=False); ev.set_lora_enabled(lora, True)
    ds = ev.PairedCocoDataset(ev.VAL_DIR, ev.IMG_SIZE, mask_dir=ev.VAL_MASK_DIR)
    acc = {}
    def add(k, v): acc.setdefault(k, []).append(v)
    for idx in range(N_IMG):
        s = ds[idx]; h, w = s["size"]; hl, wl = h // 4, w // 4
        gray = s["gray"]; gray = gray.repeat(3, 1, 1) if gray.shape[0] == 1 else gray
        gray, rgb = gray.to(DEVICE), s["rgb"].to(DEVICE); coords = lt.grid_coords(h, w)
        zg_l, zg_o = lt.lowres(lora, gray, coords), lt.lowres(sam, gray, coords)      # hedef adaylari
        zr_l, zr_o = lt.lowres(lora, rgb, coords), lt.lowres(sam, rgb, coords)        # GT-RGB'de olcen adaylari
        tl, to = torch.sigmoid(zg_l), torch.sigmoid(zg_o)
        # entropi tabani: hedef kendisiyle (ayni logit)
        add("A  yumuşak hedef, kendisiyle (entropi tabanı)        | LoRA@gri vs LoRA@gri", loss_soft(zg_l, tl, hl, wl))
        add("A' sert hedef, kendisiyle                            | LoRA@gri vs LoRA@gri", loss_hard(zg_l, tl, hl, wl))
        # mevcut notebook: hedef LoRA@gri, olcen orijinal
        add("B  mevcut: yumuşak | hedef LoRA@gri, ölçen orijinal   | GT-RGB", loss_soft(zr_o, tl, hl, wl))
        add("B  mevcut: yumuşak | hedef LoRA@gri, ölçen orijinal   | gri", loss_soft(zg_o, tl, hl, wl))
        add("B' mevcut, sert hedef                                | GT-RGB", loss_hard(zr_o, tl, hl, wl))
        add("B' mevcut, sert hedef                                | gri", loss_hard(zg_o, tl, hl, wl))
        # iki ucta LoRA
        add("C  iki uçta LoRA, yumuşak                            | GT-RGB", loss_soft(zr_l, tl, hl, wl))
        add("C  iki uçta LoRA, yumuşak                            | gri", loss_soft(zg_l, tl, hl, wl))
        add("C' iki uçta LoRA, sert hedef                         | GT-RGB", loss_hard(zr_l, tl, hl, wl))
        add("C' iki uçta LoRA, sert hedef                         | gri", loss_hard(zg_l, tl, hl, wl))
        # iki ucta orijinal
        add("D  iki uçta orijinal, yumuşak                        | GT-RGB", loss_soft(zr_o, to, hl, wl))
        add("D  iki uçta orijinal, yumuşak                        | gri", loss_soft(zg_o, to, hl, wl))
        add("D' iki uçta orijinal, sert hedef                     | GT-RGB", loss_hard(zr_o, to, hl, wl))
        add("D' iki uçta orijinal, sert hedef                     | gri", loss_hard(zg_o, to, hl, wl))
        # hedef = orijinal@GT-RGB (pseudo-GT, Deney C'nin eski hedefi), olcen orijinal
        add("E  hedef orijinal@GT-RGB (pseudo-GT), yumuşak        | gri", loss_soft(zg_o, torch.sigmoid(zr_o), hl, wl))
        add("E' hedef orijinal@GT-RGB (pseudo-GT), sert           | gri", loss_hard(zg_o, torch.sigmoid(zr_o), hl, wl))
        print(f"[{idx+1}/{N_IMG}]", flush=True)
    lines = [f"# Loss tabanı seçenekleri — n={N_IMG} val, 8×8 ızgara, BCE+Dice low-res", "",
             "GT-RGB sütunu = mükemmel renklendirmede loss (taban). gri = hiç renklendirmeme. İdeal: GT'de ≈0, gri'de yüksek.", "",
             "| seçenek | görüntü | loss |", "|---|---|---|"]
    for k, v in acc.items():
        a, b = k.rsplit("|", 1); lines.append(f"| {a.strip()} | {b.strip()} | {np.mean(v):.4f} |")
    open(os.path.join(_here, "loss_tabani_secenekler_ozet.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines)); print("DONE")

if __name__ == "__main__":
    main()
