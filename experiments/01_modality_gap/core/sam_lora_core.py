"""Asama 0 epoch taramasi: her LoRA checkpoint'inin point-prompted mIoU'sunu
olcer ve epoch-mIoU egrisini cizer.

docs/meetings/meeting2_2026-10-16.md'nin 1. bolumundeki sonuclar bu kodla uretildi (16.10.2026):
  - 20 checkpoint, 100 val goruntusu -> zirve ep7, ep8+ plato
  - dogrulama: N_IMAGES=500, EPOCHS=[7, 20] -> ep5 0.8010 / ep7 0.8027 / ep20 0.8028
  - cikti grafigi: experiments/01_modality_gap/core/epoch_miou_egrisi.png

Kullanim (proje kokunden):
    python3 experiments/01_modality_gap/core/sam_lora_core.py

Protokol, notebooks/05_eval_modality_gap.ipynb / Deney A ile birebir aynidir: goruntu basina
pseudo-GT haritadan K=8 bolge orneklenir, bolge icinden sabit seed'li bir nokta
SAM'e prompt olarak verilir, tahmin maskesi bolgenin tam maskesiyle IoU'lanir.
Sabit seed + sabit val sirasi sayesinde TUM epoch'lar birebir ayni bolge/nokta
ciftleriyle notlanir (eslesmis karsilastirma).
"""

import math
import os
import re
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from tqdm import tqdm

from segment_anything import sam_model_registry

# ---------------------------------------------------------------- konfigurasyon
BASE_DIR = os.environ.get("TEZ_BASE", "/Users/burak.ayaz/Desktop/burak_ws/master")   # bulut: TEZ_BASE=/workspace/master
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
VAL_DIR = os.path.join(DATASET_DIR, "val")
VAL_MASK_DIR = os.path.join(VAL_DIR, "masks")
CKPT_DIR = os.path.join(BASE_DIR, "checkpoints")
FIG_DIR = os.path.join(BASE_DIR, "experiments", "01_modality_gap", "core")

SAM_CHECKPOINT = os.path.join(BASE_DIR, "sam_vit_b_01ec64.pth")
SAM_MODEL_TYPE = "vit_b"
LORA_RANK = 4
LORA_ALPHA = 4

IMG_SIZE = 1024      # SAM'in dogal cozunurlugu
K_REGIONS = 8        # goruntu basina prompt sayisi
N_IMAGES = 100       # kademe basina val goruntusu (tarama 100, dogrulama 500)
SEED = 0             # Deney A/B/C ile ayni prompt protokolu
EPOCHS = None        # None -> checkpoints/ altindaki tum sam_lora_gray_epochN.pth
                     # ornegin [7, 20] -> yalniz bu epoch'lar (dogrulama modu)

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")


# ------------------------------------------------------------------------ veri
def resize_longest_and_pad(image, target_size):
    """En uzun kenari target_size olacak sekilde kucult, sag/alt sifir-pad.
    SAM'in kendi on-islemesiyle ayni (notebooks/03_sam_lora_finetune.ipynb'den kopya)."""
    w, h = image.size
    scale = target_size / max(w, h)
    new_w, new_h = round(w * scale), round(h * scale)
    image = image.resize((new_w, new_h), Image.BILINEAR)

    tensor = torch.from_numpy(np.array(image)).float() / 255.0
    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(-1)
    tensor = tensor.permute(2, 0, 1)

    pad_h, pad_w = target_size - new_h, target_size - new_w
    tensor = F.pad(tensor, (0, pad_w, 0, pad_h), value=0.0)
    return tensor, (new_h, new_w)


class PairedCocoDataset(Dataset):
    """val/{rgb,gray} ciftleri + pseudo-GT bolge haritasi (1024, pad'li)."""

    def __init__(self, split_dir, img_size=1024, mask_dir=None):
        self.rgb_dir = os.path.join(split_dir, "rgb")
        self.gray_dir = os.path.join(split_dir, "gray")
        self.mask_dir = mask_dir
        self.img_size = img_size
        self.names = sorted(n for n in os.listdir(self.rgb_dir)
                            if os.path.splitext(n)[1].lower() in (".jpg", ".jpeg", ".png"))
        if mask_dir is not None:
            self.names = [n for n in self.names
                          if os.path.exists(os.path.join(mask_dir, os.path.splitext(n)[0] + ".png"))]
        if not self.names:
            raise FileNotFoundError(f"No usable images under {self.rgb_dir}")

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        name = self.names[idx]
        with Image.open(os.path.join(self.rgb_dir, name)) as img:
            rgb, size = resize_longest_and_pad(img.convert("RGB"), self.img_size)
        with Image.open(os.path.join(self.gray_dir, name)) as img:
            gray, _ = resize_longest_and_pad(img.convert("L"), self.img_size)
        gray = gray.repeat(3, 1, 1)

        sample = {"gray": gray, "rgb": rgb, "size": size, "name": name}
        mask_path = os.path.join(self.mask_dir, os.path.splitext(name)[0] + ".png")
        with Image.open(mask_path) as m:
            scale = self.img_size / max(m.size)
            new_w, new_h = round(m.width * scale), round(m.height * scale)
            m = m.resize((new_w, new_h), Image.NEAREST)
            mask = torch.from_numpy(np.array(m).astype(np.int64))
        pad_h, pad_w = self.img_size - new_h, self.img_size - new_w
        sample["mask"] = F.pad(mask, (0, pad_w, 0, pad_h), value=0)
        return sample


# ------------------------------------------------------------------ SAM + LoRA
class LoRAqkv(torch.nn.Module):
    """SAM'in birlesik qkv Linear'ina q/v dilimlerinde dusuk-ranklı ek.
    enabled=False -> adaptorler tamamen bypass (orijinal SAM)."""

    def __init__(self, qkv, rank, alpha):
        super().__init__()
        self.qkv = qkv
        self.dim = qkv.in_features
        self.scale = alpha / rank
        self.enabled = True
        self.lora_q_A = torch.nn.Linear(self.dim, rank, bias=False)
        self.lora_q_B = torch.nn.Linear(rank, self.dim, bias=False)
        self.lora_v_A = torch.nn.Linear(self.dim, rank, bias=False)
        self.lora_v_B = torch.nn.Linear(rank, self.dim, bias=False)
        for lin in (self.lora_q_A, self.lora_v_A):
            torch.nn.init.kaiming_uniform_(lin.weight, a=math.sqrt(5))
        for lin in (self.lora_q_B, self.lora_v_B):
            torch.nn.init.zeros_(lin.weight)

    def forward(self, x):
        qkv = self.qkv(x)
        if not self.enabled:
            return qkv
        q = qkv[..., :self.dim] + self.scale * self.lora_q_B(self.lora_q_A(x))
        k = qkv[..., self.dim:2 * self.dim]
        v = qkv[..., 2 * self.dim:] + self.scale * self.lora_v_B(self.lora_v_A(x))
        return torch.cat([q, k, v], dim=-1)


def build_sam_with_lora():
    sam = sam_model_registry[SAM_MODEL_TYPE](checkpoint=SAM_CHECKPOINT)
    for p in sam.parameters():
        p.requires_grad_(False)
    for blk in sam.image_encoder.blocks:
        blk.attn.qkv = LoRAqkv(blk.attn.qkv, LORA_RANK, LORA_ALPHA)
    sam.to(DEVICE)
    sam.eval()
    return sam


def set_lora_enabled(sam, enabled):
    for blk in sam.image_encoder.blocks:
        if isinstance(blk.attn.qkv, LoRAqkv):
            blk.attn.qkv.enabled = enabled


# --------------------------------------------------------------- degerlendirme
def preprocess_for_sam(x, sam):
    return (x * 255.0 - sam.pixel_mean) / sam.pixel_std


def sample_region_prompts(region_map, k, rng):
    ids = torch.unique(region_map)
    ids = ids[ids > 0]
    if len(ids) == 0:
        return None, None
    chosen = ids[rng.choice(len(ids), size=min(k, len(ids)), replace=False)]
    coords, targets = [], []
    for rid in chosen:
        target = region_map == rid
        ys, xs = torch.where(target)
        j = rng.randint(len(ys))
        coords.append([float(xs[j]), float(ys[j])])
        targets.append(target.float())
    return torch.tensor(coords).unsqueeze(1), torch.stack(targets)


def predict_region_masks(sam, embedding, coords):
    labels = torch.ones(coords.shape[:2], device=coords.device)
    sparse, dense = sam.prompt_encoder(points=(coords, labels), boxes=None, masks=None)
    low_res, _ = sam.mask_decoder(
        image_embeddings=embedding,
        image_pe=sam.prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse,
        dense_prompt_embeddings=dense,
        multimask_output=False,
    )
    return F.interpolate(low_res, (IMG_SIZE, IMG_SIZE),
                         mode="bilinear", align_corners=False)[:, 0]


@torch.no_grad()
def evaluate_point_miou(sam, loader, input_key, max_images=N_IMAGES,
                        k=K_REGIONS, seed=SEED):
    """Deney A protokolu: ayni seed + sabit val sirasi -> her cagrida ayni
    bolge/nokta ciftleri; farkli checkpoint'ler birebir eslesmis notlanir."""
    rng = np.random.RandomState(seed)
    ious, n_images = [], 0
    for batch in tqdm(loader, desc=f"eval[{input_key}]", leave=False):
        x = batch[input_key].to(DEVICE)
        embeddings = sam.image_encoder(preprocess_for_sam(x, sam))
        for i in range(x.shape[0]):
            coords, targets = sample_region_prompts(batch["mask"][i], k, rng)
            if coords is None:
                continue
            logits = predict_region_masks(sam, embeddings[i:i + 1], coords.to(DEVICE))
            h, w = batch["size"][0][i].item(), batch["size"][1][i].item()
            pred = (logits[:, :h, :w] > 0).float()
            target = targets.to(DEVICE)[:, :h, :w]
            inter = (pred * target).sum(dim=(-2, -1))
            union = ((pred + target) > 0).float().sum(dim=(-2, -1))
            ious.extend((inter / union.clamp(min=1)).tolist())
            n_images += 1
            if max_images is not None and n_images >= max_images:
                break
        if max_images is not None and n_images >= max_images:
            break
    return float(np.mean(ious))


# ------------------------------------------------------------------------ main
def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    print(f"device: {DEVICE} | N_IMAGES={N_IMAGES} | seed={SEED}")

    dataset = PairedCocoDataset(VAL_DIR, IMG_SIZE, mask_dir=VAL_MASK_DIR)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0,
                        pin_memory=DEVICE.type == "cuda")
    sam = build_sam_with_lora()

    # Referanslar (LoRA bypass): ayni alt kume/prompt'larla tavan ve taban.
    set_lora_enabled(sam, False)
    rgb_ref = evaluate_point_miou(sam, loader, "rgb")
    gray_ref = evaluate_point_miou(sam, loader, "gray")
    print(f"REF  rgb={rgb_ref:.4f}  gray={gray_ref:.4f}")

    epochs = EPOCHS or sorted(
        int(re.search(r"epoch(\d+)\.pth", f).group(1))
        for f in os.listdir(CKPT_DIR)
        if re.match(r"sam_lora_gray_epoch\d+\.pth$", f))

    set_lora_enabled(sam, True)
    results = {}
    gap = rgb_ref - gray_ref
    for ep in epochs:
        path = os.path.join(CKPT_DIR, f"sam_lora_gray_epoch{ep}.pth")
        state = torch.load(path, map_location="cpu")
        missing, unexpected = sam.load_state_dict(state, strict=False)
        assert not unexpected, f"ep{ep}: beklenmeyen LoRA anahtarlari"
        miou = evaluate_point_miou(sam, loader, "gray")
        results[ep] = miou
        closed = (miou - gray_ref) / gap * 100 if gap > 1e-6 else float("nan")
        print(f"EPOCH {ep:>2}: mIoU={miou:.4f}  (acigin %{closed:.0f}'i kapali)")

    out_json = os.path.join(FIG_DIR, f"epoch_taramasi_n{N_IMAGES}.json")
    json.dump({"n_images": N_IMAGES, "seed": SEED, "rgb": rgb_ref,
               "gray": gray_ref, "epochs": results}, open(out_json, "w"), indent=1)

    eps = sorted(results)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(eps, [results[e] for e in eps], "o-", color="#4c72b0",
            label="SAM+LoRA @ gri")
    ax.axhline(rgb_ref, color="#55a868", ls="--",
               label=f"SAM @ RGB (tavan, {rgb_ref:.3f})")
    ax.axhline(gray_ref, color="#c44e52", ls="--",
               label=f"SAM @ gri (LoRA'siz, {gray_ref:.3f})")
    ax.set_xlabel("LoRA epoch")
    ax.set_ylabel("point-prompted mIoU")
    ax.set_xticks(eps)
    ax.set_title(f"Asama 0: epoch basina modalite-acigi kapatma (val {N_IMAGES} goruntu)")
    ax.legend(loc="lower right")
    plt.tight_layout()
    out_png = os.path.join(FIG_DIR, "epoch_miou_egrisi.png")
    plt.savefig(out_png, dpi=150)
    print(f"kaydedildi: {out_json}\n            {out_png}")


if __name__ == "__main__":
    main()
