#!/bin/bash
# K1b (14.12.2026) — rehber satirinin tekrari: enjeksiyon modulune ayri lr (1e-3), omurga 1e-5. K1'de lr 1e-5 ile sifir-init modul hic hareket
# etmemisti (|W|=0.18, maks 0.004). Idempotent; olcum yalniz eksik modeli hesaplar. Sonunda pod'u durdurur (RUNPOD_API_KEY varsa).
#   nohup bash /workspace/master/experiments/09_zhang_k1/run_k1b.sh > /workspace/master/experiments/08_local_series/log_run_k1b.txt 2>&1 &
set -o pipefail
export TEZ_BASE=/workspace/master HF_HOME=/workspace/hf_cache TORCH_HOME=/workspace/torch_cache
cd $TEZ_BASE; D=experiments/06_independent_segmentors; L=experiments/08_local_series/log; mkdir -p $L
INJ_LR=${INJ_LR:-1e-3}; TAG=${TAG:-rehber_gri_injlr}
echo "=== EGIT $TAG inj_lr=$INJ_LR $(date)"
python3 experiments/09_zhang_k1/train_zhang.py --tag "$TAG" --mode rehber --inj_lr "$INJ_LR" > $L/zhang_$TAG.log 2>&1 || { echo "EGIT EXIT $?"; tail -3 $L/zhang_$TAG.log; exit 1; }
grep "enjeksiyon\|DONE" $L/zhang_$TAG.log | tail -2
export OLCUM_MODELLER="^Zhang $TAG "
echo "=== CDR $(date)";    python3 $D/cdr_model_olcum.py 300          > $L/cdr_k1b.log    2>&1 || echo "CDR EXIT $?"
echo "=== COCO $(date)";   python3 $D/coco_bolge_olcum.py 300         > $L/coco_k1b.log   2>&1 || echo "COCO EXIT $?"
echo "=== SAMM2F $(date)"; python3 $D/bagimsiz_segmentor_olcum.py 300 > $L/samm2f_k1b.log 2>&1 || echo "SAMM2F EXIT $?"
echo "=== BITTI $(date)"
[ -n "$RUNPOD_API_KEY" ] && [ -n "$RUNPOD_POD_ID" ] && runpodctl config --apiKey "$RUNPOD_API_KEY" >/dev/null 2>&1 && runpodctl stop pod "$RUNPOD_POD_ID"
