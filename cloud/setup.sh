#!/bin/bash
# RunPod pod kurulumu (13.12.2026). Sablon: RunPod PyTorch 2.x (CUDA). Network volume /workspace'e bagli; proje /workspace/master.
# Veri S3 ile yuklendi (cloud/upload.sh). Bir pod'da bir kez calistirilir: bash /workspace/master/cloud/setup.sh
set -e
export TEZ_BASE=/workspace/master
export HF_HOME=/workspace/hf_cache TORCH_HOME=/workspace/torch_cache     # Mask2Former / Zhang / LPIPS agirliklari volume'da kalsin
mkdir -p $HF_HOME $TORCH_HOME $TEZ_BASE/experiments/08_local_series/log $TEZ_BASE/checkpoints/zhang
grep -q TEZ_BASE ~/.bashrc 2>/dev/null || cat >> ~/.bashrc <<EOF
export TEZ_BASE=/workspace/master HF_HOME=/workspace/hf_cache TORCH_HOME=/workspace/torch_cache
cd /workspace/master
EOF
pip install -q --upgrade pip
pip install -q segment-anything lpips "transformers>=4.40" scipy scikit-image timm pillow numpy
python3 - <<'EOF'
import torch, segment_anything, lpips, transformers, skimage, scipy
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
print("transformers", transformers.__version__, "skimage", skimage.__version__)
EOF
cd $TEZ_BASE
ls dataset/train/rgb | wc -l; ls dataset/val/rgb | wc -l; ls dataset/train/masks_gray_lora | wc -l; ls checkpoints/ sam_vit_b_01ec64.pth
# Zhang agirligi (model_zoo) ve Mask2Former onbellegi: ilk kullanimda iner; burada onceden indir
python3 -c "
import sys; sys.path.insert(0, 'src'); import colorizers; colorizers.eccv16(pretrained=True); print('zhang ok')
from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
AutoImageProcessor.from_pretrained('facebook/mask2former-swin-base-coco-panoptic'); Mask2FormerForUniversalSegmentation.from_pretrained('facebook/mask2former-swin-base-coco-panoptic'); print('m2f ok')
import lpips; lpips.LPIPS(net='alex', verbose=False); print('lpips ok')"
echo "=== KURULUM TAMAM"
