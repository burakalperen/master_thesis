#!/bin/bash
# K1 (13.12.2026) — Zhang ECCV16 tabaninda dort satir, pod'da (GPU). Idempotent: tamamlanmis egitim atlanir (_last.pt'den devam),
# olcum yalniz eksik modelleri hesaplar. Bitince pod'u durdurur (runpodctl). Kesilirse ayni komutla devam:
#   nohup bash /workspace/master/experiments/09_zhang_k1/run_k1.sh > /workspace/master/experiments/08_local_series/log_run_k1.txt 2>&1 &
# Satirlar: kontrol | rehber (gri-SAM LoRA haritasi) | hakem (v2 SC loss, λ=1 ve λ=5; Zhang loss ~4 oldugundan λ=0.05 anlamsiz) |
#           medyan baseline (egitimsiz; olcumde "post/zhang_median" olarak kontrol ciktisindan uretilir)
set -o pipefail
export TEZ_BASE=/workspace/master HF_HOME=/workspace/hf_cache TORCH_HOME=/workspace/torch_cache
cd $TEZ_BASE; D=experiments/06_independent_segmentors; L=experiments/08_local_series/log; mkdir -p $L
SMOKE=${SMOKE:-0}     # SMOKE=1: 64 goruntu 1 epoch + 5 val (ortam dogrulamasi, ~5 dk)
EXTRA=""; NV=300; [ "$SMOKE" = "1" ] && { EXTRA="--limit 64 --epochs 1"; NV=5; export OLCUM_EK=_smoke; }
run() { echo "=== EGIT $1 $(date)"; python3 experiments/09_zhang_k1/train_zhang.py --tag "$1" --mode "$2" --lam "$3" --n_sc "$4" $EXTRA > $L/zhang_$1.log 2>&1 || { echo "EGIT $1 EXIT $?"; tail -3 $L/zhang_$1.log; exit 1; }; tail -1 $L/zhang_$1.log; }
run kontrol    kontrol 0 0
run rehber_gri rehber  0 0
run hakem_l1   hakem   1 4
run hakem_l5   hakem   5 4
export OLCUM_MODELLER='^Zhang|^Maskesiz, yalnız MSE$|^Maskesiz \+ SC v2 \(hedef GT\)$|256→1024$|^Seri region_mse_gri \['
echo "=== CDR $(date)";    python3 $D/cdr_model_olcum.py $NV          > $L/cdr_k1.log    2>&1 || echo "CDR EXIT $?"
echo "=== COCO $(date)";   python3 $D/coco_bolge_olcum.py $NV         > $L/coco_k1.log   2>&1 || echo "COCO EXIT $?"
echo "=== SAMM2F $(date)"; python3 $D/bagimsiz_segmentor_olcum.py $NV > $L/samm2f_k1.log 2>&1 || echo "SAMM2F EXIT $?"
echo "=== BITTI $(date)"
[ "$SMOKE" = "1" ] || { command -v runpodctl >/dev/null && [ -n "$RUNPOD_POD_ID" ] && runpodctl stop pod "$RUNPOD_POD_ID"; }
